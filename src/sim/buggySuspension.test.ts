import { describe, expect, it } from "vitest";
import { Buggy } from "./buggy.ts";
import { MaterialId } from "./materials.ts";

const level = { getSurfaceY: () => 0, get: () => MaterialId.Stone };
const start = { x: 0, y: 1, z: 0, heading: 0 };
const launch = { throttle: 1, brake: 0, steer: 1 };
const brake = { throttle: 0, brake: 1, steer: 0 };

describe("buggy suspension", () => {
  it("transfers load, bends the antenna in both axes and rebounds after braking", () => {
    const buggy = new Buggy(level, start);
    const [front, , rear, inside] = buggy.wheels;
    const { antennaForward, antennaRight } = buggy.suspension;
    for (let i = 0; i < 12; i++) buggy.step(launch);
    expect(front.compression).toBeLessThan(0);
    expect(rear.compression).toBeGreaterThan(0);
    expect(rear.load).toBeGreaterThan(inside.load);
    expect(rear.flatLength).toBeGreaterThan(front.flatLength);
    expect(antennaForward.angle).toBeLessThan(0);
    expect(antennaRight.angle).toBeLessThan(0);
    for (let i = 0; i < 19; i++) buggy.step(brake);
    expect(front.compression).toBeGreaterThan(0);
    expect(antennaForward.angle).toBeGreaterThan(0);
    for (let i = 0; i < 240; i++) buggy.step(brake);
    expect(antennaForward.angle).toBeCloseTo(0, 3);
    expect(antennaRight.angle).toBeCloseTo(0, 3);
    expect(front.compression).toBeCloseTo(0, 5);
  });

  it("responds to spring rate, damping and tire pressure", () => {
    const soft = new Buggy(level, start);
    const firm = new Buggy(level, start);
    soft.tuning.set("pressure", 0.5);
    firm.tuning.set("pressure", 1.5);
    for (const buggy of [soft, firm]) buggy.step(brake);
    expect(soft.wheels[0].contact.count).toBeGreaterThan(firm.wheels[0].contact.count);

    soft.tuning.set("stiffness", 0.5);
    firm.tuning.set("stiffness", 2);
    for (const buggy of [soft, firm]) {
      for (let i = 0; i < 12; i++) buggy.step(launch);
    }
    expect(soft.chassis.pitch).toBeGreaterThan(firm.chassis.pitch);

    const rebound = (damping: number) => {
      const buggy = new Buggy(level, start);
      buggy.tuning.set("damping", damping);
      for (let i = 0; i < 12; i++) buggy.step(launch);
      for (let i = 0; i < 30; i++) buggy.step(brake);
      return Math.abs(buggy.wheels[0].compression);
    };
    expect(rebound(0.2)).toBeGreaterThan(rebound(1));
  });

  it("keeps the suspension bounded through coarse ticks and extreme inputs", () => {
    const buggy = new Buggy(level, start);
    buggy.tuning.set("stiffness", Number.MAX_VALUE);
    buggy.tuning.set("damping", Number.NaN);
    expect(buggy.tuning.stiffness).toBe(2);
    expect(buggy.tuning.damping).toBe(0.65);
    for (let i = 0; i < 100; i++) {
      buggy.step(i % 3 ? launch : brake, 0.25);
      for (const wheel of buggy.wheels) {
        expect(Math.abs(wheel.compression)).toBeLessThanOrEqual(4);
        expect(wheel.contact.contactY).toBeCloseTo(wheel.y - wheel.radius);
      }
    }
  });
});
