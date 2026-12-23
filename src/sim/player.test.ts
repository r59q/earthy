import { describe, expect, it } from "vitest";
import { Buggy } from "./buggy.ts";
import { Excavator } from "./excavator.ts";
import { MaterialId } from "./materials.ts";
import {
  PLAYER_HEIGHT,
  PLAYER_MAX_STEP_HEIGHT,
  PLAYER_SPRINT_SPEED,
  PLAYER_WALK_SPEED,
  PlayerCharacter,
  type VehicleTarget,
} from "./player.ts";
import { SkidSteer } from "./skidSteer.ts";
import {
  computeVehicleParkingLayout,
  resolveVehiclePairCollision,
  VEHICLE_ENVELOPES,
} from "./vehicleParking.ts";
import {
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "./voxelCourse.ts";
import { VoxelWorld } from "./voxelWorld.ts";

function makeFlatWorld(width = 160, height = 40, depth = 160, surfaceY = 10): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 42, 16);
  for (let z = 0; z < depth; z += 1) {
    for (let x = 0; x < width; x += 1) {
      for (let y = 0; y <= surfaceY; y += 1) {
        world.set(x, y, z, y === surfaceY ? MaterialId.Grass : MaterialId.Stone);
      }
    }
  }
  return world;
}

describe("PlayerCharacter & VehicleParking", () => {
  it("walks, sprints, jumps, steps up low ledges, and stops at tall walls", () => {
    const world = makeFlatWorld(160, 48, 160, 10);
    // Add a climbable 4-voxel step at x = 62..88 and an impassable 14-voxel wall at x = 105..110.
    for (let z = 60; z <= 100; z += 1) {
      for (let x = 62; x <= 88; x += 1) {
        for (let y = 11; y <= 14; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
      for (let x = 105; x <= 110; x += 1) {
        for (let y = 11; y <= 24; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }

    const player = new PlayerCharacter(world, { x: 40, y: 11, z: 80, heading: 0 });
    expect(player.grounded).toBe(true);
    expect(player.y).toBe(11);
    expect(player.groundMaterial).toBe(MaterialId.Grass);

    // Camera azimuth = -PI/2 means camera forward is +X.
    const walkCmd = {
      moveForward: 1,
      moveRight: 0,
      jump: false,
      sprint: false,
      cameraAzimuth: -Math.PI / 2,
    };

    for (let i = 0; i < 18; i += 1) {
      player.step(walkCmd, 1 / 60);
    }
    expect(player.x).toBeGreaterThan(50);
    expect(player.speed).toBeCloseTo(PLAYER_WALK_SPEED, 0);
    expect(player.strideAmplitude).toBeGreaterThan(0.5);

    // Continue walking onto the 4-voxel step (<= PLAYER_MAX_STEP_HEIGHT): player steps up smoothly.
    expect(4).toBeLessThanOrEqual(PLAYER_MAX_STEP_HEIGHT);
    for (let i = 0; i < 24; i += 1) {
      player.step(walkCmd, 1 / 60);
    }
    expect(player.x).toBeGreaterThan(64);
    expect(player.x).toBeLessThan(88);
    expect(player.y).toBe(15);
    expect(player.groundMaterial).toBe(MaterialId.Stone);

    // Sprint toward the tall wall: reaches sprint speed and stops cleanly in front of the wall.
    const sprintCmd = { ...walkCmd, sprint: true };
    let peakSpeed = 0;
    for (let i = 0; i < 60; i += 1) {
      player.step(sprintCmd, 1 / 60);
      peakSpeed = Math.max(peakSpeed, player.speed);
    }
    expect(peakSpeed).toBeGreaterThan(PLAYER_SPRINT_SPEED * 0.85);
    expect(player.x).toBeLessThan(105);

    // Jump reaches substantial airborne clearance and lands back on ground.
    const startY = player.y;
    player.step({ ...walkCmd, moveForward: 0, jump: true }, 1 / 60);
    expect(player.grounded).toBe(false);
    let maxY = player.y;
    for (let i = 0; i < 65; i += 1) {
      player.step({ ...walkCmd, moveForward: 0, jump: false }, 1 / 60);
      maxY = Math.max(maxY, player.y);
    }
    expect(maxY).toBeGreaterThan(startY + 14);
    expect(player.grounded).toBe(true);
    expect(player.y).toBe(startY);
    expect(player.height).toBe(PLAYER_HEIGHT);
  });

  it("buffers a late jump tap once, but discards early taps and held repeats", () => {
    const world = makeFlatWorld(64, 48, 64);
    const player = new PlayerCharacter(world, { x: 30, y: 11, z: 30, heading: 0 });
    const step = (jump: boolean) =>
      player.step(
        {
          moveForward: 0,
          moveRight: 0,
          jump,
          sprint: false,
          cameraAzimuth: 0,
        },
        1 / 60,
      );

    // From three voxels up, the next contact is just a few ticks away.
    player.y += 3;
    player.vy = -60;
    player.grounded = false;
    step(true);
    expect(player.vy).toBeLessThan(0);
    for (let i = 0; i < 5; i++) step(false);
    expect(player.vy).toBeGreaterThan(0);
    // An early tap during ascent expires, even if the key stays down through landing.
    for (let i = 0; i < 65; i++) step(true);
    expect(player.grounded).toBe(true);
    expect(player.y).toBe(11);
  });

  it("detects nearby vehicles, blocks walking through hulls, and computes clear exit poses", () => {
    const world = makeFlatWorld(240, 48, 240, 10);
    const buggy = new Buggy(world, { x: 80, y: 11, z: 120, heading: 0 });
    const skidSteer = new SkidSteer(world, { x: 80, y: 11, z: 50, heading: 0 });
    const excavator = new Excavator(world, { x: 80, y: 11, z: 195, heading: 0 });

    const targets: VehicleTarget[] = [
      { id: "buggy", vehicle: buggy, envelope: VEHICLE_ENVELOPES.buggy },
      { id: "skidsteer", vehicle: skidSteer, envelope: VEHICLE_ENVELOPES.skidsteer },
      { id: "excavator", vehicle: excavator, envelope: VEHICLE_ENVELOPES.excavator },
    ];

    // Stand far away: no enterable vehicle.
    const player = new PlayerCharacter(world, { x: 180, y: 11, z: 120, heading: 0 });
    expect(player.findNearestVehicle(targets)).toBeNull();

    // Stand beside the buggy: buggy is detected.
    player.setPose({ x: 80, y: 11, z: 90, heading: 0 });
    expect(player.findNearestVehicle(targets)).toBe("buggy");

    // Stand beside the skid-steer: skid-steer is detected.
    player.setPose({ x: 80, y: 11, z: 22, heading: 0 });
    expect(player.findNearestVehicle(targets)).toBe("skidsteer");

    // Stand beside the excavator: excavator is detected.
    player.setPose({ x: 80, y: 11, z: 162, heading: 0 });
    expect(player.findNearestVehicle(targets)).toBe("excavator");

    // Player overlapping the buggy hull is pushed cleanly outside.
    player.setPose({ x: 80, y: 11, z: 105, heading: 0 });
    expect(player.resolveVehicleCollision(buggy, VEHICLE_ENVELOPES.buggy)).toBe(true);
    expect(Math.abs(player.z - buggy.chassis.z)).toBeGreaterThanOrEqual(
      VEHICLE_ENVELOPES.buggy.halfWidth + player.radius - 0.1,
    );

    // Mount and dismount produces a clear grounded pose outside the vehicle hull.
    player.mount("buggy");
    expect(player.mountedVehicle).toBe("buggy");
    expect(player.findNearestVehicle(targets)).toBeNull();

    const exitPose = player.computeVehicleExitPose(
      "buggy",
      buggy,
      targets.filter((t) => t.id !== "buggy"),
    );
    player.dismount(exitPose);
    expect(player.mountedVehicle).toBeNull();
    expect(player.grounded).toBe(true);
    expect(Math.abs(player.z - buggy.chassis.z)).toBeGreaterThan(VEHICLE_ENVELOPES.buggy.halfWidth);
  });

  it("places all three vehicles and the player cleanly without overlaps on both default and compact courses", () => {
    const defaultLayout = computeDrivingCourseLayout(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
    );
    const defaultParking = computeVehicleParkingLayout(
      defaultLayout,
      DEFAULT_DRIVING_COURSE_HEIGHT,
    );

    expect(defaultParking.buggy.x).toBe(defaultLayout.start.x);
    expect(defaultParking.buggy.z).toBe(defaultLayout.start.z);
    // Generous separation between all three vehicles on the wide course.
    expect(
      Math.hypot(
        defaultParking.skidsteer.x - defaultParking.buggy.x,
        defaultParking.skidsteer.z - defaultParking.buggy.z,
      ),
    ).toBeGreaterThan(55);
    expect(
      Math.hypot(
        defaultParking.excavator.x - defaultParking.buggy.x,
        defaultParking.excavator.z - defaultParking.buggy.z,
      ),
    ).toBeGreaterThan(65);
    expect(
      Math.hypot(
        defaultParking.player.x - defaultParking.buggy.x,
        defaultParking.player.z - defaultParking.buggy.z,
      ),
    ).toBeGreaterThan(25);

    // Compact test world keeps all spawns strictly inside bounds.
    const compactWorld = new VoxelWorld(300, 24, 120, 777, 16);
    const compactLayout = compactWorld.seedDrivingCourse();
    const compactParking = computeVehicleParkingLayout(compactLayout, 24, compactWorld);
    for (const pose of [
      compactParking.buggy,
      compactParking.skidsteer,
      compactParking.excavator,
      compactParking.player,
    ]) {
      expect(pose.x).toBeGreaterThan(0);
      expect(pose.x).toBeLessThan(compactWorld.width);
      expect(pose.z).toBeGreaterThan(0);
      expect(pose.z).toBeLessThan(compactWorld.depth);
    }
  });

  it("separates overlapping vehicles cleanly via 2D SAT collision", () => {
    const world = makeFlatWorld(240, 48, 240, 10);
    const buggy = new Buggy(world, { x: 80, y: 11, z: 120, heading: 0 });
    const skidSteer = new SkidSteer(world, { x: 115, y: 11, z: 120, heading: 0 });

    const collided = resolveVehiclePairCollision(
      buggy,
      VEHICLE_ENVELOPES.buggy,
      skidSteer,
      VEHICLE_ENVELOPES.skidsteer,
    );
    expect(collided).toBe(true);
    expect(skidSteer.chassis.x - buggy.chassis.x).toBeGreaterThanOrEqual(
      VEHICLE_ENVELOPES.buggy.halfLength + VEHICLE_ENVELOPES.skidsteer.halfLength - 0.1,
    );
  });
});
