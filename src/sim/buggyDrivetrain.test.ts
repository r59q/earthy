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
    expect([...gears]).toEqual([1, 2, 3, 4, 5]);
    expect(buggy.speed).toBeGreaterThan(150);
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

  it("keeps airborne wheel momentum and ties driven wheels to engine, brakes, 2WD/4WD, and clutch", () => {
    const airborne = { getSurfaceY: () => -1, get: () => MaterialId.Empty };

    // 1. 4WD airborne buggy keeps takeoff momentum, accelerates under throttle, slows under engine braking, and stops under brakes.
    const awd = new Buggy(airborne, { x: 0, y: 80, z: 0, heading: 0 });
    awd.drivetrain.gear = 3;
    for (const wheel of awd.wheels) {
      wheel.spin = 8;
    }
    const rollBefore = awd.wheels[0].roll;
    awd.step({ throttle: 0, brake: 0, steer: 0 });
    expect(awd.wheels.every((w) => !w.grounded)).toBe(true);
    expect(awd.wheels[0].spin).toBeGreaterThan(7);
    expect(awd.wheels[0].roll).toBeGreaterThan(rollBefore);

    // Flooring throttle in midair spins up all four driven wheels toward 3rd-gear redline and revs the engine.
    const spinBeforeThrottle = awd.wheels[0].spin;
    for (let t = 0; t < 20; t += 1) {
      awd.step({ throttle: 1, brake: 0, steer: 0 });
    }
    expect(awd.wheels.every((w) => w.spin > spinBeforeThrottle + 2)).toBe(true);
    expect(awd.drivetrain.rpm).toBeGreaterThan(4500);

    // Hydraulic braking in midair stops all spinning wheels cleanly.
    for (let t = 0; t < 35; t += 1) {
      awd.step({ throttle: 0, brake: 1, steer: 0 });
    }
    expect(awd.wheels.every((w) => w.spin === 0)).toBe(true);

    // 2. RWD (2WD rear) only drives and engine-brakes rear wheels in the air; front wheels coast freely on inertia.
    const rwd = new Buggy(airborne, { x: 0, y: 80, z: 0, heading: 0 });
    rwd.drivetrain.driveLayout = "rwd";
    rwd.drivetrain.gear = 3;
    for (const wheel of rwd.wheels) {
      wheel.spin = 8;
    }
    for (let t = 0; t < 20; t += 1) {
      rwd.step({ throttle: 1, brake: 0, steer: 0 });
    }
    expect(rwd.wheels[2].spin).toBeGreaterThan(11);
    expect(rwd.wheels[3].spin).toBeGreaterThan(11);
    // Undriven front wheels were NOT sped up by throttle; they coast gently under bearing drag.
    expect(rwd.wheels[0].spin).toBeLessThan(8);
    expect(rwd.wheels[0].spin).toBeGreaterThan(6.5);

    // Off-throttle engine braking slows driven rear wheels faster than free-coasting front wheels.
    for (const wheel of rwd.wheels) {
      wheel.spin = 12;
    }
    for (let t = 0; t < 30; t += 1) {
      rwd.step({ throttle: 0, brake: 0, steer: 0 });
    }
    expect(rwd.wheels[2].spin).toBeLessThan(rwd.wheels[0].spin - 2);

    // 3. Disengaging the clutch (`clutch: 0`) decouples the engine from driven wheels both in air and on ground.
    const clutched = new Buggy(airborne, { x: 0, y: 80, z: 0, heading: 0 });
    clutched.drivetrain.gear = 3;
    for (const wheel of clutched.wheels) {
      wheel.spin = 8;
    }
    for (let t = 0; t < 20; t += 1) {
      clutched.step({ throttle: 1, brake: 0, steer: 0, clutch: 0 });
    }
    // Engine revs freely toward redline while wheels coast purely on inertia.
    expect(clutched.drivetrain.rpm).toBeGreaterThan(5500);
    expect(clutched.wheels[0].spin).toBeLessThan(8);
    expect(clutched.wheels[0].spin).toBeGreaterThan(6.5);

    // Grounded with clutch disengaged delivers zero drive thrust to the chassis.
    const groundedClutched = onSurface();
    groundedClutched.step({ throttle: 1, brake: 0, steer: 0, clutch: 0 });
    expect(groundedClutched.speed).toBe(0);
    expect(groundedClutched.drivetrain.rpm).toBeGreaterThan(1200);
  });
});
