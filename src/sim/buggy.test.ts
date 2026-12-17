import { describe, expect, it } from "vitest";
import { Buggy, type DrivingCommand } from "./buggy.ts";
import { MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";

const START = { x: 8.25, y: 1, z: 10.5, heading: 0 };
const FORWARD = { throttle: 1, brake: 0, steer: 0 };
const BRAKE = { throttle: 0, brake: 1, steer: 0 };
const REVERSE = { throttle: -1, brake: 0, steer: 0 };

function flatWorld(material: MaterialId): VoxelWorld {
  const world = new VoxelWorld(32, 8, 20);
  for (let z = 0; z < world.depth; z += 1) {
    for (let x = 0; x < world.width; x += 1) {
      world.set(x, 0, z, material);
    }
  }
  return world;
}

function drive(buggy: Buggy, command: DrivingCommand, ticks: number): void {
  for (let i = 0; i < ticks; i += 1) {
    buggy.step(command);
  }
}

describe("Buggy driving", () => {
  it("drives along the starting heading, brakes to rest and reverses wheel roll", () => {
    const buggy = new Buggy(flatWorld(MaterialId.Stone), { ...START, heading: Math.PI / 2 });
    const body = buggy.chassis;
    const [fl, fr, rl] = buggy.wheels;
    expect(buggy.speed).toBe(0);
    expect(fl.x).toBeGreaterThan(fr.x);
    expect(fl.z).toBeGreaterThan(rl.z);
    expect(body.y).toBeGreaterThan(fl.y);
    drive(buggy, FORWARD, 45);
    expect(body.x).toBeCloseTo(START.x);
    expect(body.z).toBeGreaterThan(START.z + 1);
    expect(buggy.speed).toBeGreaterThan(0);
    for (const wheel of buggy.wheels) {
      expect(wheel.radius).toBeGreaterThan(0);
      expect(wheel.roll * wheel.radius).toBeCloseTo(body.z - START.z);
      expect(wheel.y - wheel.radius).toBeCloseTo(START.y);
    }

    const speed = buggy.speed;
    buggy.step(BRAKE);
    expect(buggy.speed).toBeLessThan(speed);
    expect(buggy.speed).toBeGreaterThan(0);
    drive(buggy, BRAKE, 30);
    expect(buggy.speed).toBe(0);
    const stoppedZ = body.z;
    const stoppedRoll = fl.roll;
    drive(buggy, BRAKE, 5);
    expect(body.z).toBe(stoppedZ);
    drive(buggy, REVERSE, 30);
    expect(buggy.speed).toBeLessThan(0);
    expect(body.z).toBeLessThan(stoppedZ);
    expect(fl.roll).toBeLessThan(stoppedRoll);
    drive(buggy, BRAKE, 30);
    expect(buggy.speed).toBe(0);
  });

  it.each([-1, 1])("turns with steer %i and rolls the outside tires farther", (steer) => {
    const buggy = new Buggy(flatWorld(MaterialId.Grass), START);
    drive(buggy, { ...FORWARD, steer }, 45);
    const { heading, x, z } = buggy.chassis;
    const [fl, fr, rl, rr] = buggy.wheels;
    expect(x).toBeGreaterThan(START.x);
    expect((z - START.z) * steer).toBeGreaterThan(0);
    expect(heading * steer).toBeGreaterThan(0);
    expect(fl.steering * steer).toBeGreaterThan(0);
    expect(fr.steering).toBe(fl.steering);
    expect(rl.steering).toBe(0);
    expect(rr.steering).toBe(0);
    expect((fl.roll - fr.roll) * steer).toBeGreaterThan(0);
    expect((rl.roll - rr.roll) * steer).toBeGreaterThan(0);
    expect(Math.atan2(fl.z - rl.z, fl.x - rl.x)).toBeCloseTo(heading);
    expect((fl.x + rr.x) / 2).toBeCloseTo(x);
    expect((fl.z + rr.z) / 2).toBeCloseTo(z);
  });

  it("replays the same commands with identical chassis and wheel state at every tick", () => {
    const a = new Buggy(flatWorld(MaterialId.Sand), START);
    const b = new Buggy(flatWorld(MaterialId.Sand), START);
    for (const command of [FORWARD, { ...FORWARD, steer: 0.6 }, BRAKE, { ...REVERSE, steer: -1 }]) {
      for (let tick = 0; tick < 30; tick += 1) {
        a.step(command);
        b.step(command);
        expect(a.speed).toBe(b.speed);
        expect(a.chassis).toStrictEqual(b.chassis);
        expect(a.wheels).toStrictEqual(b.wheels);
      }
    }
  });
});
