import { describe, expect, it } from "vitest";
import { Buggy } from "./buggy.ts";
import {
  BuggySteering,
  MAX_COLUMN_ANGLE,
  MAX_WHEEL_STEER,
  STEERING_RATIO,
} from "./buggySteering.ts";
import { BUGGY_RANGES, BuggyTuning } from "./buggyTuning.ts";
import { MaterialId } from "./materials.ts";

const LEVEL = { getSurfaceY: () => 0, get: () => MaterialId.Stone };
const START = { x: 0, y: 1, z: 0, heading: 0 };
const DT = 1 / 60;

describe("BuggySteering", () => {
  it("rotates the steering column smoothly to lock and couples front wheels via the steering ratio", () => {
    const steering = new BuggySteering();
    const tuning = new BuggyTuning();

    // First tick moves smoothly off center without snapping to full lock.
    const firstWheelAngle = steering.step(1, tuning, DT);
    expect(steering.columnAngle).toBeGreaterThan(0);
    expect(steering.columnAngle).toBeLessThan(MAX_COLUMN_ANGLE * 0.1);
    expect(firstWheelAngle).toBeCloseTo(steering.columnAngle / STEERING_RATIO, 12);
    expect(steering.wheelAngle).toBe(firstWheelAngle);

    let prev = steering.columnAngle;
    let ticksToLock = 1;
    const maxStepPerTick = ((tuning.steeringSpeed * Math.PI) / 180) * DT + 1e-9;

    while (steering.columnAngle < MAX_COLUMN_ANGLE && ticksToLock < 120) {
      steering.step(1, tuning, DT);
      ticksToLock += 1;
      expect(steering.columnAngle).toBeGreaterThanOrEqual(prev);
      expect(steering.columnAngle - prev).toBeLessThanOrEqual(maxStepPerTick);
      expect(steering.wheelAngle).toBeCloseTo(steering.columnAngle / STEERING_RATIO, 12);
      expect(Math.abs(steering.columnAngle)).toBeLessThanOrEqual(MAX_COLUMN_ANGLE);
      prev = steering.columnAngle;
    }

    expect(ticksToLock).toBeGreaterThan(10);
    expect(ticksToLock).toBeLessThan(60);
    expect(steering.columnAngle).toBe(MAX_COLUMN_ANGLE);
    expect(steering.wheelAngle).toBeCloseTo(MAX_WHEEL_STEER, 12);
    expect(steering.columnVelocity).toBe(0);
  });

  it("sweeps smoothly across center when reversing steering direction and self-centers on release", () => {
    const steering = new BuggySteering();
    const tuning = new BuggyTuning();

    // Wind to full right lock.
    for (let i = 0; i < 60; i += 1) {
      steering.step(1, tuning, DT);
    }
    expect(steering.columnAngle).toBe(MAX_COLUMN_ANGLE);

    // Reverse full left: must pass smoothly through intermediate angles without jumping.
    let crossedCenter = false;
    let prev = steering.columnAngle;
    const maxStepPerTick = ((tuning.steeringSpeed * Math.PI) / 180) * DT + 1e-9;
    let ticks = 0;
    while (steering.columnAngle > -MAX_COLUMN_ANGLE && ticks < 180) {
      steering.step(-1, tuning, DT);
      ticks += 1;
      expect(prev - steering.columnAngle).toBeLessThanOrEqual(maxStepPerTick);
      if (prev > 0 && steering.columnAngle <= 0) {
        crossedCenter = true;
      }
      prev = steering.columnAngle;
    }
    expect(crossedCenter).toBe(true);
    expect(ticks).toBeGreaterThan(20);
    expect(steering.columnAngle).toBe(-MAX_COLUMN_ANGLE);
    expect(steering.wheelAngle).toBeCloseTo(-MAX_WHEEL_STEER, 12);

    // Release steering: smoothly unwinds back to exact zero without snapping in 1 tick.
    steering.step(0, tuning, DT);
    expect(steering.columnAngle).toBeLessThan(0);
    expect(steering.columnAngle).toBeGreaterThan(-MAX_COLUMN_ANGLE);

    for (let i = 0; i < 60; i += 1) {
      steering.step(0, tuning, DT);
    }
    expect(steering.columnAngle).toBe(0);
    expect(steering.wheelAngle).toBe(0);
    expect(steering.columnVelocity).toBe(0);

    // Fractional target converges cleanly without overshoot.
    for (let i = 0; i < 60; i += 1) {
      steering.step(0.5, tuning, DT);
      expect(steering.columnAngle).toBeLessThanOrEqual(0.5 * MAX_COLUMN_ANGLE + 1e-9);
    }
    expect(steering.columnAngle).toBeCloseTo(0.5 * MAX_COLUMN_ANGLE, 6);
    expect(steering.wheelAngle).toBeCloseTo(0.5 * MAX_WHEEL_STEER, 6);
  });

  it("responds to configurable steeringSpeed both standalone and inside Buggy driving", () => {
    const slow = new BuggySteering();
    const normal = new BuggySteering();
    const fast = new BuggySteering();
    const slowTuning = new BuggyTuning();
    const normalTuning = new BuggyTuning();
    const fastTuning = new BuggyTuning();
    slowTuning.set("steeringSpeed", BUGGY_RANGES.steeringSpeed.min);
    fastTuning.set("steeringSpeed", BUGGY_RANGES.steeringSpeed.max);

    // Even at maximum steeringSpeed, a single tick remains smooth rather than snapping to lock.
    fast.step(1, fastTuning, DT);
    expect(fast.columnAngle).toBeGreaterThan(0);
    expect(fast.columnAngle).toBeLessThan(MAX_COLUMN_ANGLE * 0.2);

    slow.step(1, slowTuning, DT);
    normal.step(1, normalTuning, DT);
    for (let i = 1; i < 10; i += 1) {
      slow.step(1, slowTuning, DT);
      normal.step(1, normalTuning, DT);
      fast.step(1, fastTuning, DT);
    }
    expect(slow.columnAngle).toBeLessThan(normal.columnAngle);
    expect(normal.columnAngle).toBeLessThan(fast.columnAngle);

    // In a full Buggy, higher steeringSpeed turns onto a tighter initial heading arc.
    const slowBuggy = new Buggy(LEVEL, START);
    const fastBuggy = new Buggy(LEVEL, START);
    slowBuggy.tuning.set("steeringSpeed", BUGGY_RANGES.steeringSpeed.min);
    fastBuggy.tuning.set("steeringSpeed", BUGGY_RANGES.steeringSpeed.max);
    for (let i = 0; i < 20; i += 1) {
      slowBuggy.step({ throttle: 1, brake: 0, steer: 1 }, DT);
      fastBuggy.step({ throttle: 1, brake: 0, steer: 1 }, DT);
    }
    expect(fastBuggy.steering.columnAngle).toBeGreaterThan(slowBuggy.steering.columnAngle);
    expect(fastBuggy.wheels[0].steering).toBeGreaterThan(slowBuggy.wheels[0].steering);
    expect(fastBuggy.chassis.heading).toBeGreaterThan(slowBuggy.chassis.heading);
  });

  it("stays bounded, finite, and deterministic across coarse ticks, zero dt, and invalid inputs", () => {
    const a = new BuggySteering();
    const b = new BuggySteering();
    const tuning = new BuggyTuning();

    tuning.set("steeringSpeed", Number.MAX_VALUE);
    expect(tuning.steeringSpeed).toBe(BUGGY_RANGES.steeringSpeed.max);
    tuning.set("steeringSpeed", -500);
    expect(tuning.steeringSpeed).toBe(BUGGY_RANGES.steeringSpeed.min);
    tuning.set("steeringSpeed", Number.NaN);
    expect(tuning.steeringSpeed).toBe(BUGGY_RANGES.steeringSpeed.initial);

    // Zero dt leaves column state untouched.
    expect(a.step(1, tuning, 0)).toBe(0);
    expect(a.columnAngle).toBe(0);

    const sequence: readonly [number, number][] = [
      [1, 0.25],
      [Number.NaN, 0.05],
      [-1, 0.25],
      [Number.POSITIVE_INFINITY, 0.1],
      [0, 0.25],
      [0.35, 1 / 60],
    ];
    for (const [input, dt] of sequence) {
      const wa = a.step(input, tuning, dt);
      const wb = b.step(input, tuning, dt);
      expect(wa).toBe(wb);
      expect(a.columnAngle).toBe(b.columnAngle);
      expect(a.columnVelocity).toBe(b.columnVelocity);
      expect(Number.isFinite(a.columnAngle)).toBe(true);
      expect(Number.isFinite(a.columnVelocity)).toBe(true);
      expect(Math.abs(a.columnAngle)).toBeLessThanOrEqual(MAX_COLUMN_ANGLE);
    }
  });
});
