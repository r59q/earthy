import { describe, expect, it } from "vitest";
import { BuggyWallImpact } from "./buggyWallImpact.ts";
import { CourseBallSystem } from "./courseBalls.ts";
import {
  EXCAVATOR_BOOM_MAX,
  EXCAVATOR_BOOM_MIN,
  EXCAVATOR_BOOM_STOW,
  EXCAVATOR_BUCKET_CURL_MAX,
  EXCAVATOR_BUCKET_OPEN_MIN,
  EXCAVATOR_BUCKET_STOW,
  EXCAVATOR_STICK_MAX,
  EXCAVATOR_STICK_MIN,
  EXCAVATOR_STICK_STOW,
  Excavator,
} from "./excavator.ts";
import { ExcavatorTerrain, excavatorRetentionCapacity } from "./excavatorTerrain.ts";
import { MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";
import { WheelTracks } from "./wheelTracks.ts";

function buildDeepDigArena(width = 240, height = 72, depth = 220): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 0x4e19_7a03, 16);
  for (let x = 0; x < width; x += 1) {
    for (let z = 0; z < depth; z += 1) {
      for (let y = 0; y < 3; y += 1) {
        world.set(x, y, z, MaterialId.Stone);
      }
      for (let y = 3; y < 17; y += 1) {
        world.set(x, y, z, MaterialId.Earth);
      }
      world.set(x, 17, z, MaterialId.Grass);
    }
  }
  return world;
}

describe("Excavator tracked crawler & 3D backhoe digging", () => {
  it("drives straight, counter-rotates tracks in place, carves track marks, and replays deterministically", () => {
    const run = () => {
      const world = buildDeepDigArena(180, 56, 160);
      const tracks = new WheelTracks(world);
      const initialTotal = world.gridParticles;
      const ex = new Excavator(world, { x: 80.5, y: 18, z: 80.5, heading: 0 });
      const startX = ex.chassis.x;
      const startZ = ex.chassis.z;

      for (let i = 0; i < 60; i += 1) {
        ex.step({ throttle: 0, steer: 1 }, 1 / 60, tracks.onRoll);
        world.step(1 / 60);
      }
      const spinHeading = ex.chassis.heading;
      const spinDrift = Math.hypot(ex.chassis.x - startX, ex.chassis.z - startZ);
      const leftAfterSpin = ex.leftTrackScroll;
      const rightAfterSpin = ex.rightTrackScroll;

      let carvedCells = 0;
      for (let x = 45; x <= 115; x += 1) {
        for (let z = 45; z <= 115; z += 1) {
          if (world.getSurfaceY(x, z) < 17) {
            carvedCells += 1;
          }
        }
      }
      const conserved =
        world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount ===
        initialTotal;

      for (let i = 0; i < 60; i += 1) {
        ex.step({ throttle: 1, steer: 0 }, 1 / 60, tracks.onRoll);
        world.step(1 / 60);
      }
      return {
        spinHeading,
        spinDrift,
        leftAfterSpin,
        rightAfterSpin,
        carvedCells,
        conserved,
        endX: ex.chassis.x,
        endZ: ex.chassis.z,
      };
    };

    const a = run();
    const b = run();
    expect(a).toEqual(b);
    expect(a.spinHeading).toBeGreaterThan(0.5);
    expect(a.spinDrift).toBeLessThan(0.6);
    expect(a.leftAfterSpin).toBeGreaterThan(8);
    expect(a.rightAfterSpin).toBeLessThan(-8);
    expect(a.carvedCells).toBeGreaterThan(8);
    expect(a.conserved).toBe(true);
    expect(Math.hypot(a.endX - 80.5, a.endZ - 80.5)).toBeGreaterThan(18);
  });

  it("articulates 360° turret slew, boom, stick, bucket across bounds and smoothly stows on command", () => {
    const world = buildDeepDigArena(200, 72, 180);
    const ex = new Excavator(world, { x: 90.5, y: 18, z: 90.5, heading: 0 });

    // Slew right past 90° and verify bucket world Z moves toward +Z (right of +X heading).
    for (let i = 0; i < 90; i += 1) {
      ex.step({ throttle: 0, steer: 0, slew: 1 });
    }
    expect(ex.arm.slewAngle).toBeGreaterThan(1.4);
    expect(ex.arm.edgeWorldZ).toBeGreaterThan(ex.chassis.z + 30);

    // Boom, stick, and bucket hit exact configured limits.
    for (let i = 0; i < 120; i += 1) {
      ex.step({ throttle: 0, steer: 0, excavatorBoom: 1, stick: 1, bucketTilt: 1 });
    }
    expect(ex.arm.boomAngle).toBeCloseTo(EXCAVATOR_BOOM_MAX, 4);
    expect(ex.arm.stickAngle).toBeCloseTo(EXCAVATOR_STICK_MAX, 4);
    expect(ex.arm.bucketAngle).toBeCloseTo(EXCAVATOR_BUCKET_CURL_MAX, 4);

    for (let i = 0; i < 160; i += 1) {
      ex.step({ throttle: 0, steer: 0, excavatorBoom: -1, stick: -1, bucketTilt: -1 });
    }
    expect(ex.arm.boomAngle).toBeCloseTo(EXCAVATOR_BOOM_MIN, 4);
    expect(ex.arm.stickAngle).toBeCloseTo(EXCAVATOR_STICK_MIN, 4);
    expect(ex.arm.bucketAngle).toBeCloseTo(EXCAVATOR_BUCKET_OPEN_MIN, 4);

    // One-tap stow glides turret slew back to 0 and all arm joints back to travel pose.
    ex.step({ throttle: 0, steer: 0, stow: true });
    for (let i = 0; i < 220; i += 1) {
      ex.step({ throttle: 0, steer: 0 });
    }
    expect(ex.arm.slewAngle).toBeCloseTo(0, 3);
    expect(ex.arm.boomAngle).toBeCloseTo(EXCAVATOR_BOOM_STOW, 3);
    expect(ex.arm.stickAngle).toBeCloseTo(EXCAVATOR_STICK_STOW, 3);
    expect(ex.arm.bucketAngle).toBeCloseTo(EXCAVATOR_BUCKET_STOW, 3);
  });

  it("digs a deep trench, lifts load, swings 90° right, and dumps a spoil pile with 100% voxel conservation", () => {
    const world = buildDeepDigArena(240, 72, 240);
    const initialTotal = world.gridParticles;
    const tracks = new WheelTracks(world);
    const walls = new BuggyWallImpact(world);
    const terrain = new ExcavatorTerrain(world);
    const ex = new Excavator(world, { x: 80.5, y: 18, z: 100.5, heading: 0 });

    // 1. Reach out ahead (`stick: +1`), drop boom into earth (`excavatorBoom: -1`), teeth ready.
    for (let i = 0; i < 65; i += 1) {
      ex.step(
        { throttle: 0, steer: 0, brake: 1, excavatorBoom: -1, stick: 1, bucketTilt: -0.3 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }

    // 2. Crowd stick inward (`stick: -1`) while curling bucket (`bucketTilt: +1`) to dig a trench!
    for (let i = 0; i < 90; i += 1) {
      ex.step(
        { throttle: 0, steer: 0, brake: 1, excavatorBoom: -0.25, stick: -1, bucketTilt: 1 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }

    const dugCargo = ex.arm.cargoCount;
    expect(dugCargo).toBeGreaterThan(120);
    expect(
      world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount + dugCargo,
    ).toBe(initialTotal);

    // Verify an actual trench was excavated ahead of the tracks (`surfaceY < 15`).
    let deepestTrenchY = 17;
    let trenchCols = 0;
    for (let x = 115; x <= 185; x += 1) {
      for (let z = 82; z <= 118; z += 1) {
        const sy = world.getSurfaceY(x, z);
        if (sy < 17) trenchCols += 1;
        if (sy < deepestTrenchY) deepestTrenchY = sy;
      }
    }
    expect(trenchCols).toBeGreaterThan(40);
    expect(deepestTrenchY).toBeLessThanOrEqual(14);

    // 3. Lift loaded bucket high (`excavatorBoom: +1`, curled) and swing 90° right (`slew: +1`).
    for (let i = 0; i < 95; i += 1) {
      ex.step(
        { throttle: 0, steer: 0, brake: 1, excavatorBoom: 1, slew: 1, bucketTilt: 0.4 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    expect(ex.arm.cargoCount).toBeGreaterThan(80);
    expect(ex.arm.slewAngle).toBeGreaterThan(1.1);

    // 4. Extend stick slightly and uncurl/open bucket (`bucketTilt: -1`) to dump a spoil pile to the right.
    const dumpCenterX = Math.floor(ex.arm.edgeWorldX);
    const dumpCenterZ = Math.floor(ex.arm.edgeWorldZ);
    for (let i = 0; i < 110; i += 1) {
      ex.step(
        { throttle: 0, steer: 0, brake: 1, stick: 0.5, bucketTilt: -1 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    // Let dumped clods settle completely.
    for (let i = 0; i < 60; i += 1) {
      world.step(1 / 60);
    }

    expect(ex.arm.cargoCount).toBe(0);
    expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
      initialTotal,
    );

    // Confirm a visible spoil pile formed above grade (`y > 17`) in the dump zone!
    let highestPileY = 17;
    for (let x = dumpCenterX - 24; x <= dumpCenterX + 24; x += 1) {
      for (let z = dumpCenterZ - 24; z <= dumpCenterZ + 24; z += 1) {
        if (!world.inBounds(x, 0, z)) continue;
        const sy = world.getSurfaceY(x, z);
        if (sy > highestPileY) highestPileY = sy;
      }
    }
    expect(highestPileY).toBeGreaterThanOrEqual(19);
    terrain.dispose();
  });

  it("supports the chassis when pressing the boom onto unyielding stone and pushes course balls", () => {
    const world = new VoxelWorld(200, 64, 160, 0x3311_9988, 16);
    for (let x = 0; x < 200; x += 1) {
      for (let z = 0; z < 160; z += 1) {
        for (let y = 0; y < 8; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }

    const ex = new Excavator(world, { x: 70.5, y: 8, z: 80.5, heading: 0 });
    const restFrontY = ex.tracks[0].y;

    // Push boom straight down onto solid stone -> arm supports chassis & lifts front of tracks!
    for (let i = 0; i < 95; i += 1) {
      ex.step({ throttle: 0, steer: 0, excavatorBoom: -1, stick: -0.2 });
    }
    expect(ex.arm.supportingChassis).toBe(true);
    expect(ex.arm.liftLoad).toBeGreaterThan(0.1);
    expect(ex.tracks[0].y).toBeGreaterThan(restFrontY + 2.0);

    // Raise boom back up -> tracks settle back down onto stone.
    for (let i = 0; i < 95; i += 1) {
      ex.step({ throttle: 0, steer: 0, excavatorBoom: 1 });
    }
    expect(ex.arm.supportingChassis).toBe(false);
    expect(ex.tracks.every((t) => t.grounded)).toBe(true);

    // Bucket interacts physically with a course ball placed right in front of the lowered bucket.
    ex.arm.boomAngle = 0.25;
    ex.arm.stickAngle = -1.65;
    ex.updateArmKinematics();
    const balls = new CourseBallSystem(world, [
      {
        x: Math.max(ex.arm.edgeWorldX, ex.arm.heelWorldX) + 6,
        y: 8 + 7,
        z: ex.arm.edgeWorldZ,
        radius: 7,
        color: "amber",
      },
    ]);
    const ballStartX = balls.balls[0]?.x ?? 0;
    const ballStartZ = balls.balls[0]?.z ?? 0;
    for (let i = 0; i < 45; i += 1) {
      ex.step({ throttle: 0.7, steer: 0 });
      balls.step(ex, 1 / 60, 1);
    }
    const ball = balls.balls[0];
    expect(ball).toBeDefined();
    if (ball) {
      expect(Math.hypot(ball.x - ballStartX, ball.z - ballStartZ)).toBeGreaterThan(1);
    }

    // Retention curve sanity checks.
    expect(excavatorRetentionCapacity(-0.6, 1000)).toBe(0);
    expect(excavatorRetentionCapacity(0.4, 1000)).toBe(1000);
    expect(excavatorRetentionCapacity(0, 1000)).toBeGreaterThan(500);
  });

  it("rests stably in dirt/clay and on buried bedrock without jiggling or chewing a forcefield crater", () => {
    const world = new VoxelWorld(320, 64, 160, 0x517cc1b7, 16);
    const layout = world.seedDrivingCourse();
    const tracks = new WheelTracks(world);
    const walls = new BuggyWallImpact(world);
    const terrain = new ExcavatorTerrain(world);
    const ex = new Excavator(world, {
      x: 80.5,
      y: layout.corridor.surfaceY + 1,
      z: layout.corridor.centerZ,
      heading: 0,
    });

    // 1. Gently press bucket a few voxels into Grass/Earth/Clay, then release all controls.
    for (let i = 0; i < 12; i += 1) {
      world.step(1 / 60);
      ex.step(
        { throttle: 0, steer: 0, excavatorBoom: -1 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
    }
    // Wait 25 ticks so any airborne clods from the press land, then measure 50 idle resting ticks.
    for (let i = 0; i < 25; i += 1) {
      world.step(1 / 60);
      ex.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, walls.onWallImpact, terrain.onStep);
    }
    const cargoAfterPress = ex.arm.cargoCount;
    const gridAfterPress = world.gridParticles;
    let minChassisY = Number.POSITIVE_INFINITY;
    let maxChassisY = Number.NEGATIVE_INFINITY;
    let maxAbsVy = 0;
    let maxLiftOnDirt = 0;
    for (let i = 0; i < 50; i += 1) {
      world.step(1 / 60);
      ex.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, walls.onWallImpact, terrain.onStep);
      minChassisY = Math.min(minChassisY, ex.chassis.y);
      maxChassisY = Math.max(maxChassisY, ex.chassis.y);
      maxAbsVy = Math.max(maxAbsVy, Math.abs(ex.suspension.vy));
      maxLiftOnDirt = Math.max(maxLiftOnDirt, ex.arm.liftLoad);
    }

    // Must sit rock-steady on dirt/clay with zero jiggle, zero false bedrock lift, and zero idle carving!
    expect(maxLiftOnDirt).toBe(0);
    expect(maxChassisY - minChassisY).toBeLessThan(0.02);
    expect(maxAbsVy).toBeLessThan(0.05);
    expect(ex.arm.cargoCount).toBe(cargoAfterPress);
    expect(world.gridParticles).toBe(gridAfterPress);

    // Adjacent ground right outside the side cheeks must stay intact (only natural 1-vx lip repose, no forcefield gap).
    const cheekZ = Math.floor(ex.arm.edgeWorldZ) + 12;
    const midX = Math.floor((ex.arm.edgeWorldX + ex.arm.heelWorldX) * 0.5);
    expect(world.getSurfaceY(midX, cheekZ)).toBeGreaterThanOrEqual(layout.corridor.surfaceY - 1);
    expect(world.getSurfaceY(midX, cheekZ + 1)).toBeGreaterThanOrEqual(layout.corridor.surfaceY);

    // 2. Plunge all the way down through Clay onto buried Stone bedrock, then release controls.
    for (let i = 0; i < 45; i += 1) {
      world.step(1 / 60);
      ex.step(
        { throttle: 0, steer: 0, excavatorBoom: -1 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
    }
    for (let i = 0; i < 35; i += 1) {
      world.step(1 / 60);
      ex.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, walls.onWallImpact, terrain.onStep);
    }
    let minRockY = Number.POSITIVE_INFINITY;
    let maxRockY = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < 30; i += 1) {
      world.step(1 / 60);
      ex.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, walls.onWallImpact, terrain.onStep);
      minRockY = Math.min(minRockY, ex.chassis.y);
      maxRockY = Math.max(maxRockY, ex.chassis.y);
    }
    // Resting on buried bedrock settles cleanly without oscillating up and down!
    expect(maxRockY - minRockY).toBeLessThan(0.03);
    expect(Math.abs(ex.suspension.vy)).toBeLessThan(0.05);
    terrain.dispose();
  });
});
