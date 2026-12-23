import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { Buggy } from "../sim/buggy.ts";
import { Excavator } from "../sim/excavator.ts";
import { MaterialId } from "../sim/materials.ts";
import {
  PLAYER_SPRINT_SPEED,
  PLAYER_WALK_SPEED,
  PlayerCharacter,
  playerStrideLength,
} from "../sim/player.ts";
import { SkidSteer } from "../sim/skidSteer.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { PlayerMeshOverlay } from "./playerMesh.ts";

function makeFlatWorld(): VoxelWorld {
  const world = new VoxelWorld(120, 32, 120, 7, 16);
  for (let z = 0; z < 120; z += 1) {
    for (let x = 0; x < 120; x += 1) {
      for (let y = 0; y <= 8; y += 1) {
        world.set(x, y, z, MaterialId.Grass);
      }
    }
  }
  return world;
}

describe("PlayerMeshOverlay", () => {
  it("tracks on-foot position, heading, walk stride, and seated vehicle cab poses cleanly", () => {
    const world = makeFlatWorld();
    const player = new PlayerCharacter(world, { x: 40, y: 9, z: 60, heading: 0.4 });
    const buggy = new Buggy(world, { x: 60, y: 9, z: 60, heading: 0 });
    const skidsteer = new SkidSteer(world, { x: 60, y: 9, z: 30, heading: 0 });
    const excavator = new Excavator(world, { x: 60, y: 9, z: 95, heading: 0 });

    const overlay = new PlayerMeshOverlay(player, () => ({
      buggy,
      skidsteer,
      excavator,
    }));

    const group = new THREE.Group();
    overlay.attach({
      scene: new THREE.Scene(),
      overlayRoot: group,
      camera: new THREE.PerspectiveCamera(),
    });
    expect(group.children).toContain(overlay.root);

    // On foot: root matches player feet position.
    expect(overlay.root.position.x).toBeCloseTo(player.x, 4);
    expect(overlay.root.position.y).toBeCloseTo(player.y, 4);
    expect(overlay.root.position.z).toBeCloseTo(player.z, 4);

    // The planted knee carries weight while the other boot swings through.
    player.step(
      {
        moveForward: 1,
        moveRight: 0,
        jump: false,
        sprint: false,
        cameraAzimuth: -Math.PI / 2,
      },
      1 / 60,
    );
    for (let i = 0; i < 12; i += 1) {
      player.step(
        {
          moveForward: 1,
          moveRight: 0,
          jump: false,
          sprint: false,
          cameraAzimuth: -Math.PI / 2,
        },
        1 / 60,
      );
    }
    overlay.update(world, 1, 0.2);
    const left = overlay.leftBoot.getWorldPosition(new THREE.Vector3());
    const right = overlay.rightBoot.getWorldPosition(new THREE.Vector3());
    expect(right.y).toBeGreaterThan(left.y + 0.6);
    // Arms drape naturally outward (positive X on left, negative X on right) with soft elbow bend.
    expect(overlay.leftArm.rotation.x).toBeGreaterThan(0.05);
    expect(overlay.rightArm.rotation.x).toBeLessThan(-0.05);
    // 2-joint knee and elbow articulation bends dynamically during stride.
    expect(overlay.leftShin.rotation.z).toBeLessThan(0);
    expect(overlay.leftForearm.rotation.z).toBeGreaterThan(0.15);

    // Verify curved body parts preserve smooth interpolated vertex normals (not flat per-triangle normals).
    const thighNorm = overlay.leftLeg.geometry.getAttribute("normal");
    let smoothTriCount = 0;
    for (let i = 0; i < thighNorm.count; i += 3) {
      const nx0 = thighNorm.getX(i);
      const ny0 = thighNorm.getY(i);
      const nz0 = thighNorm.getZ(i);
      const nx1 = thighNorm.getX(i + 1);
      const ny1 = thighNorm.getY(i + 1);
      const nz1 = thighNorm.getZ(i + 1);
      if (Math.hypot(nx0 - nx1, ny0 - ny1, nz0 - nz1) > 1e-3) {
        smoothTriCount += 1;
      }
    }
    expect(smoothTriCount).toBeGreaterThan(50);

    // Mounted in excavator: character sits inside cab with bent knees/elbows and follows turret slew.
    player.mount("excavator");
    excavator.step({ throttle: 0, steer: 0, slew: 1 }, 0.3);
    overlay.update(world, 1, 0.5);
    expect(overlay.hips.position.y).toBeLessThan(2);
    expect(overlay.leftLeg.rotation.z).toBeGreaterThan(1.2);
    expect(overlay.leftShin.rotation.z).toBeLessThan(-1.0);
    expect(overlay.leftForearm.rotation.z).toBeGreaterThan(0.5);
    expect(
      Math.hypot(
        overlay.root.position.x - excavator.chassis.x,
        overlay.root.position.z - excavator.chassis.z,
      ),
    ).toBeLessThan(20);

    overlay.dispose();
    expect(group.children).not.toContain(overlay.root);
  });

  it.each([false, true])("plants the supporting boot and lifts the other (sprint=%s)", (sprint) => {
    const world = makeFlatWorld();
    const player = new PlayerCharacter(world, { x: 25, y: 9, z: 60, heading: 0 });
    const rig = new PlayerMeshOverlay(player);
    const command = {
      moveForward: 1,
      moveRight: 0,
      sprint,
      jump: false,
      cameraAzimuth: -Math.PI / 2,
    };
    player.strideAmplitude = 1;
    player.sprintBlend = Number(sprint);
    player.vx = sprint ? PLAYER_SPRINT_SPEED : PLAYER_WALK_SPEED;
    const foot = new THREE.Vector3();
    const planted = new THREE.Vector3();
    const sole = new THREE.Box3();
    const cycle = playerStrideLength(player.sprintBlend);
    const dt = cycle / (100 * player.vx);
    for (let frame = 1; frame <= 100; frame++) {
      player.step(command, dt);
      rig.update(world, 1, frame * dt);
      const left = frame <= 50;
      const support = left ? rig.leftBoot : rig.rightBoot;
      const swing = left ? rig.rightBoot : rig.leftBoot;
      const phase = frame % 50;
      const distance = (cycle * phase) / 100;
      if (distance >= 4 && distance <= 10) {
        support.getWorldPosition(foot);
        if (distance - cycle / 100 < 4) planted.copy(foot);
        expect(foot.distanceTo(planted)).toBeLessThan(0.06);
        expect(sole.setFromObject(support, true).min.y).toBeCloseTo(player.y, 1);
        swing.updateWorldMatrix(true, false);
        expect(sole.setFromObject(swing, true).min.y).toBeGreaterThan(player.y + 0.6);
      }
    }
    rig.dispose();
  });

  it("tucks on ascent, reaches for the ground and absorbs the landing", () => {
    const world = makeFlatWorld();
    const player = new PlayerCharacter(world, { x: 40, y: 9, z: 60, heading: 0 });
    const rig = new PlayerMeshOverlay(player);
    const standing = rig.hips.position.y;
    const cmd = { moveForward: 0, moveRight: 0, jump: true, sprint: false, cameraAzimuth: 0 };
    let frame = 0;
    const tick = () => {
      player.step(cmd, 1 / 60);
      rig.update(world, 1, ++frame / 60);
    };
    for (let i = 0; i < 12; i++) tick();
    const tuck = rig.leftShin.rotation.z;
    expect(tuck).toBeLessThan(-1.3);
    expect(rig.leftLeg.rotation.z).toBeGreaterThan(rig.rightLeg.rotation.z);
    while (player.vy > -70 && frame < 60) tick();
    expect(rig.leftShin.rotation.z).toBeGreaterThan(tuck + 0.5);
    while (!player.grounded && frame < 75) tick();
    for (let i = 0; i < 4; i++) tick();
    expect(player.grounded).toBe(true);
    expect(rig.hips.position.y).toBeLessThan(standing - 1.6);
    for (let i = 0; i < 36; i++) tick();
    expect(Math.abs(rig.hips.position.y - standing)).toBeLessThan(0.15);
    rig.dispose();
  });
});
