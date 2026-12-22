import { describe, expect, it } from "vitest";
import { Buggy, type DrivingCommand } from "./buggy.ts";
import {
  CourseBallSystem,
  createDefaultCourseBallSpawns,
  MAX_ROLLOVER_BALL_RADIUS,
} from "./courseBalls.ts";
import { MaterialId } from "./materials.ts";
import {
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "./voxelCourse.ts";
import { VoxelWorld } from "./voxelWorld.ts";

const FORWARD: DrivingCommand = { throttle: 1, steer: 0, brake: 0 };
const IDLE: DrivingCommand = { throttle: 0, steer: 0, brake: 0 };

function flatStoneWorld(width = 240, height = 40, depth = 160): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 1, 16);
  for (let z = 0; z < depth; z += 1) {
    for (let x = 0; x < width; x += 1) {
      world.set(x, 0, z, MaterialId.Stone);
      world.set(x, 1, z, MaterialId.Stone);
      world.set(x, 2, z, MaterialId.Stone);
    }
  }
  return world;
}

describe("CourseBallSystem", () => {
  it("punts a large ball forward with rolling rotation and slows the buggy slightly on impact", () => {
    const world = flatStoneWorld(300, 48, 160);
    const buggy = new Buggy(world, { x: 40, y: 3, z: 80, heading: 0 });
    const balls = new CourseBallSystem(world, [{ x: 120, z: 80, radius: 14, color: "coral" }]);
    const ball = balls.balls[0];
    if (!ball) throw new Error("Expected ball");

    expect(ball.y).toBeCloseTo(3 + 14, 5);
    expect(ball.vx).toBe(0);

    let peakBallSpeed = 0;
    let sawBallBounce = false;
    let sawSpin = false;
    for (let tick = 0; tick < 180; tick += 1) {
      balls.prepareBuggySupport(buggy);
      buggy.step(FORWARD, 1 / 60);
      balls.step(buggy, 1 / 60);
      peakBallSpeed = Math.max(peakBallSpeed, Math.hypot(ball.vx, ball.vz));
      if (ball.y > 3 + ball.radius + 1) {
        sawBallBounce = true;
      }
      if (Math.hypot(ball.wx, ball.wy, ball.wz) > 1) {
        sawSpin = true;
      }
    }

    expect(ball.x).toBeGreaterThan(180);
    expect(peakBallSpeed).toBeGreaterThan(50);
    expect(sawBallBounce).toBe(true);
    expect(sawSpin).toBe(true);
    // Quaternion rotated away from identity.
    expect(Math.abs(ball.qw)).toBeLessThan(0.99);
  });

  it("lets the buggy roll over small balls, lifting the wheel and squirting the ball out", () => {
    const world = flatStoneWorld(260, 48, 160);
    const buggy = new Buggy(world, { x: 40, y: 3, z: 80, heading: 0 });
    const flZ = buggy.wheels[0].z;
    // Place a small roll-over ball directly in front of the front-left tire.
    const ballRadius = 5.5;
    expect(ballRadius).toBeLessThanOrEqual(MAX_ROLLOVER_BALL_RADIUS);
    const balls = new CourseBallSystem(world, [
      { x: 110, z: flZ, radius: ballRadius, color: "amber" },
    ]);
    const ball = balls.balls[0];
    if (!ball) throw new Error("Expected roll-over ball");

    let maxFrontLeftLift = 0;
    let maxBallSpeed = 0;
    for (let tick = 0; tick < 180; tick += 1) {
      balls.prepareBuggySupport(buggy);
      buggy.step(FORWARD, 1 / 60);
      balls.step(buggy, 1 / 60);
      maxFrontLeftLift = Math.max(maxFrontLeftLift, buggy.wheels[0].y - buggy.wheels[0].radius - 3);
      maxBallSpeed = Math.max(maxBallSpeed, Math.hypot(ball.vx, ball.vz));
    }

    // Tire physically climbed onto the small ball and kicked/squirted it away while continuing forward.
    expect(maxFrontLeftLift).toBeGreaterThan(2);
    expect(maxBallSpeed).toBeGreaterThan(20);
    expect(buggy.chassis.x).toBeGreaterThan(150);
    expect(Math.hypot(ball.x - 110, ball.z - flZ)).toBeGreaterThan(15);
  });

  it("resolves ball-to-ball elastic chain reactions and bounces off vertical terrain walls", () => {
    const world = flatStoneWorld(260, 48, 160);
    // Add a vertical Stone wall at x >= 200.
    for (let z = 0; z < 160; z += 1) {
      for (let x = 200; x < 260; x += 1) {
        for (let y = 3; y < 32; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }

    const balls = new CourseBallSystem(world, [
      { x: 100, z: 80, radius: 10, color: "sky", vx: 120 },
      { x: 145, z: 80, radius: 10, color: "mint", vx: 0 },
    ]);
    const [cue, target] = balls.balls;
    if (!cue || !target) throw new Error("Expected two balls");

    let targetRebounded = false;
    let maxTargetX = target.x;
    for (let tick = 0; tick < 240; tick += 1) {
      balls.step(null, 1 / 60);
      maxTargetX = Math.max(maxTargetX, target.x);
      if (target.vx < -10) {
        targetRebounded = true;
      }
    }

    // Cue hit target, target struck the x=200 wall without tunneling, and bounced back in -X.
    expect(maxTargetX).toBeLessThan(200);
    expect(targetRebounded).toBe(true);
    expect(target.x).toBeLessThan(maxTargetX - 10);
  });

  it("spawns deterministic default course balls outside the straight-line center strip and replays identically", () => {
    const layout = computeDrivingCourseLayout(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
    );
    const spawns = createDefaultCourseBallSpawns(layout);
    expect(spawns.length).toBeGreaterThanOrEqual(15);

    // Every ball sits inside the driving corridor and clear of the straight center strip.
    for (const spawn of spawns) {
      expect(spawn.z - spawn.radius).toBeGreaterThanOrEqual(layout.corridor.minZ - 2);
      expect(spawn.z + spawn.radius).toBeLessThanOrEqual(layout.corridor.maxZ + 2);
      expect(Math.abs(spawn.z - layout.corridor.centerZ) - spawn.radius).toBeGreaterThan(22);
    }

    // Compact courses omit default balls.
    const compactLayout = computeDrivingCourseLayout(300, 24, 120, 777);
    expect(createDefaultCourseBallSpawns(compactLayout)).toEqual([]);

    // Determinism check on a seeded world.
    const worldA = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layoutA = worldA.seedDrivingCourse();
    const sysA = new CourseBallSystem(worldA, createDefaultCourseBallSpawns(layoutA));
    const sysB = new CourseBallSystem(worldA, createDefaultCourseBallSpawns(layoutA));
    const buggyA = new Buggy(worldA, layoutA.start);
    const buggyB = new Buggy(worldA, layoutA.start);

    for (let tick = 0; tick < 30; tick += 1) {
      sysA.prepareBuggySupport(buggyA);
      buggyA.step(IDLE, 1 / 60);
      sysA.step(buggyA, 1 / 60);

      sysB.prepareBuggySupport(buggyB);
      buggyB.step(IDLE, 1 / 60);
      sysB.step(buggyB, 1 / 60);
    }

    expect(sysA.balls.map((b) => [b.x, b.y, b.z, b.qx, b.qy, b.qz, b.qw])).toEqual(
      sysB.balls.map((b) => [b.x, b.y, b.z, b.qx, b.qy, b.qz, b.qw]),
    );
  });

  it("puts settled balls to sleep and wakes them when support beneath is excavated", () => {
    const world = new VoxelWorld(48, 24, 48, 17, 16);
    for (let z = 0; z < 48; z += 1) {
      for (let x = 0; x < 48; x += 1) {
        world.fillColumnRange(x, z, 0, 8, MaterialId.Stone);
      }
    }
    const system = new CourseBallSystem(world, [{ x: 24, z: 24, radius: 5, color: "coral" }]);
    const ball = system.balls[0];
    expect(ball).toBeDefined();
    if (!ball) return;

    for (let i = 0; i < 60; i += 1) {
      system.step(null, 1 / 60);
    }
    expect(ball.sleeping).toBe(true);
    const restingY = ball.y;

    // Excavating a pit beneath the sleeping ball must wake it so it drops into the hole.
    for (let z = 19; z <= 29; z += 1) {
      for (let x = 19; x <= 29; x += 1) {
        for (let y = 2; y < 8; y += 1) {
          world.set(x, y, z, MaterialId.Empty);
        }
      }
    }

    for (let i = 0; i < 40; i += 1) {
      system.step(null, 1 / 60);
    }
    expect(ball.y).toBeLessThan(restingY - 3);
  });
});
