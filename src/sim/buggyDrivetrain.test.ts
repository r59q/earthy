import { describe, expect, it } from "vitest";
import { Buggy, type RollingContactHandler } from "./buggy.ts";
import { MaterialId } from "./materials.ts";

const drive = { throttle: 1, brake: 0, steer: 0 };

function onSurface(left: MaterialId = MaterialId.Stone, right: MaterialId = left) {
  return new Buggy(
    { getSurfaceY: () => 0, get: (_x, _y, z) => (z < 0 ? left : right) },
    { x: 0, y: 1, z: 0, heading: 0 },
  );
}

describe("buggy drivetrain", () => {
  it("pulls through the gears, cuts torque on shifts, downshifts and reverses", () => {
    const buggy = onSurface();
    const engine = buggy.drivetrain;
    const gears = new Set<number>();
    for (let tick = 0; tick < 240; tick++) {
      const { gear, torque } = engine;
      buggy.step(drive);
      gears.add(engine.gear);
      if (gear !== engine.gear) expect(engine.torque).toBeLessThan(torque);
      expect(engine.power).toBeCloseTo((engine.torque * engine.rpm) / 7121);
      expect(engine.power).toBeLessThanOrEqual(buggy.tuning.horsepower + 1e-6);
    }
    expect([...gears]).toEqual([1, 2, 3, 4]);
    for (let tick = 0; tick < 90; tick++) buggy.step({ ...drive, brake: 1 });
    expect(engine.gear).toBe(1);
    expect(engine.rpm).toBeCloseTo(950);
    expect(engine.torque).toBe(0);
    buggy.step({ ...drive, throttle: -1 });
    expect(engine.gear).toBe(-1);
    expect(buggy.speed).toBeLessThan(0);
  });

  it("responds to power and tire friction without gear hunting under wheelspin", () => {
    const low = onSurface();
    const high = onSurface();
    const slippery = onSurface(MaterialId.Sand);
    low.tuning.set("horsepower", 60);
    high.tuning.set("horsepower", 240);
    slippery.tuning.set("horsepower", 240);
    slippery.tuning.set("friction", 0.4);
    for (let tick = 0; tick < 90; tick++) {
      for (const buggy of [low, high, slippery]) buggy.step(drive);
      expect(slippery.drivetrain.gear).toBe(1);
    }
    expect(high.speed).toBeGreaterThan(low.speed);
    expect(slippery.speed).toBeLessThan(low.speed);
    expect(slippery.wheels[0].slip).toBeGreaterThan(0);
    expect(slippery.wheels[0].roll * slippery.wheels[0].radius).toBeGreaterThan(slippery.chassis.x);
  });

  it("biases torque toward the gripping side while allowing unequal shaft speeds", () => {
    const open = onSurface(MaterialId.Sand, MaterialId.Stone);
    const biased = onSurface(MaterialId.Sand, MaterialId.Stone);
    open.tuning.set("differential", 0);
    biased.tuning.set("differential", 1);
    open.step(drive);
    biased.step(drive);
    expect(biased.speed).toBeGreaterThan(open.speed);
    expect(open.wheels[0].driveForce).toBe(open.wheels[1].driveForce);
    const [left, right] = biased.wheels;
    expect(left.driveForce).toBeLessThan(right.driveForce);
    expect(left.spin).toBeGreaterThan(right.spin);
    expect(biased.drivetrain.front.spin).toBeCloseTo((left.spin + right.spin) / 2);
  });

  it("reports stationary wheelspin and divides a coarse tick among swept contacts", () => {
    const buggy = onSurface(MaterialId.Grass);
    buggy.tuning.set("horsepower", 240);
    buggy.tuning.set("friction", 0.4);
    const durations: number[] = [];
    const sample: RollingContactHandler = (_, _command, _acceleration, dt) => {
      durations.push(dt);
      return false;
    };
    buggy.step({ ...drive, brake: 1 }, 1 / 60, sample);
    expect(durations).toHaveLength(0);
    buggy.step({ ...drive, brake: 0.7 }, 1 / 60, sample);
    expect(buggy.wheels[0].rollingSpeed).toBe(0);
    expect(buggy.wheels[0].slip).toBeGreaterThan(0);
    expect(durations).toEqual([1 / 60]);

    durations.length = 0;
    buggy.speed = 90;
    buggy.step({ ...drive, steer: 1 }, 0.25, sample);
    expect(buggy.wheels[0].rollingSpeed).toBeGreaterThan(buggy.wheels[1].rollingSpeed);
    expect(durations.length).toBeGreaterThan(1);
    expect(durations.reduce((sum, dt) => sum + dt, 0)).toBeCloseTo(0.25);
  });
});
