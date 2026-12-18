import { describe, expect, it } from "vitest";
import { Buggy, type DrivingCommand, emitBuggyTireSpray } from "./buggy.ts";
import { MATERIALS, MaterialId, type MaterialSpec } from "./materials.ts";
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

describe("Buggy tire contact", () => {
  it("travels measurably farther on grass than sand and farthest on stone under equal input", () => {
    function distanceOn(material: MaterialId): number {
      const buggy = new Buggy(flatWorld(material), START);
      drive(buggy, FORWARD, 60);
      return buggy.chassis.x - START.x;
    }

    const sand = distanceOn(MaterialId.Sand);
    const grass = distanceOn(MaterialId.Grass);
    const stone = distanceOn(MaterialId.Stone);
    expect(sand).toBeGreaterThan(1);
    expect(grass).toBeGreaterThan(sand + 0.5);
    expect(stone).toBeGreaterThan(grass + 0.5);
  });

  it("uses each tire's live material for the very next acceleration", () => {
    const world = flatWorld(MaterialId.Sand);
    const mixed = new Buggy(world, START);
    const sand = new Buggy(flatWorld(MaterialId.Sand), START);
    const stone = new Buggy(flatWorld(MaterialId.Stone), START);
    // Change only the two right tire columns. The chassis still sits over sand.
    world.set(9, 0, 11, MaterialId.Stone);
    world.set(6, 0, 11, MaterialId.Stone);
    mixed.step(FORWARD);
    sand.step(FORWARD);
    stone.step(FORWARD);
    expect(mixed.wheels.map((wheel) => wheel.material)).toEqual([
      MaterialId.Sand,
      MaterialId.Stone,
      MaterialId.Sand,
      MaterialId.Stone,
    ]);
    expect(mixed.speed).toBeCloseTo((sand.speed + stone.speed) / 2, 10);
  });

  it("reports the new height and material as each axle crosses a one-voxel step", () => {
    const world = flatWorld(MaterialId.Grass);
    for (let x = 10; x < world.width; x += 1) {
      for (let z = 0; z < world.depth; z += 1) {
        world.set(x, 1, z, MaterialId.Stone);
      }
    }
    const buggy = new Buggy(world, START);
    const initialY = buggy.chassis.y;
    let straddled = false;
    for (let tick = 0; tick < 60; tick += 1) {
      buggy.step(FORWARD);
      for (const wheel of buggy.wheels) {
        const raised = wheel.x >= 10;
        expect(wheel.grounded).toBe(true);
        expect(wheel.material).toBe(raised ? MaterialId.Stone : MaterialId.Grass);
        expect(wheel.y - wheel.radius).toBeCloseTo(raised ? 2 : 1);
      }
      const [front, , rear] = buggy.wheels;
      if (front.x >= 10 && rear.x < 10) {
        straddled = true;
        expect(buggy.chassis.pitch).toBeGreaterThan(0);
        expect(buggy.chassis.bank).toBe(0);
        expect(buggy.chassis.y).toBeCloseTo(initialY + 0.5);
      }
    }
    expect(straddled).toBe(true);
    expect(buggy.chassis.y).toBeCloseTo(initialY + 1);
    expect(buggy.chassis.pitch).toBe(0);
  });

  it("loses support over a hole and recovers when the column is filled", () => {
    const world = flatWorld(MaterialId.Grass);
    const buggy = new Buggy(world, START);
    const [fl, fr, rl, rr] = buggy.wheels;
    world.set(9, 0, 9, MaterialId.Empty);
    buggy.step(FORWARD);
    expect(fl.grounded).toBe(false);
    expect(fl.material).toBe(MaterialId.Empty);
    expect(fl.roll).toBe(0);
    for (const wheel of [fr, rl, rr]) {
      expect(wheel.grounded).toBe(true);
      expect(wheel.roll).toBeGreaterThan(0);
    }
    world.set(9, 0, 9, MaterialId.Stone);
    buggy.step(FORWARD);
    expect(fl.material).toBe(MaterialId.Stone);
    expect(fl.grounded).toBe(true);
    expect(fl.roll).toBeGreaterThan(0);
  });

  it("banks on a side slope and loses contact when the ground drops out of reach", () => {
    const world = flatWorld(MaterialId.Stone);
    for (const x of [6, 9]) {
      world.set(x, 1, 9, MaterialId.Grass);
      world.set(x, 2, 9, MaterialId.Water);
      world.set(x, 1, 11, MaterialId.Stone);
      world.set(x, 2, 11, MaterialId.Stone);
    }
    const buggy = new Buggy(world, { ...START, y: 2 });
    const [fl, fr, rl, rr] = buggy.wheels;
    expect(fl.material).toBe(MaterialId.Grass);
    expect(fl.y - fl.radius).toBeCloseTo(2);
    expect(buggy.chassis.bank).toBeGreaterThan(0);
    expect(buggy.chassis.pitch).toBe(0);

    for (const x of [6, 9]) {
      world.set(x, 1, 9, MaterialId.Empty);
    }
    buggy.step(BRAKE);
    expect(fl.grounded).toBe(false);
    expect(rl.grounded).toBe(false);
    expect(fr.grounded).toBe(true);
    expect(rr.grounded).toBe(true);
  });

  it("treats the world edge as open air, including fractional negative coordinates", () => {
    const buggy = new Buggy(flatWorld(MaterialId.Stone), { ...START, x: 1.25 });
    const [fl, fr, rl, rr] = buggy.wheels;
    expect(fl.grounded && fr.grounded).toBe(true);
    expect(rl.x).toBeCloseTo(-0.25);
    expect(rl.grounded).toBe(false);
    expect(rr.grounded).toBe(false);

    drive(buggy, REVERSE, 90);
    expect(fl.x).toBeLessThan(0);
    const speed = buggy.speed;
    const height = buggy.chassis.y;
    drive(buggy, { ...REVERSE, steer: 1 }, 60);
    expect(buggy.chassis.y).toBeLessThan(height);
    expect(buggy.chassis.heading).toBe(0);
    expect(Math.abs(buggy.speed)).toBeLessThan(Math.abs(speed));
    expect(Object.values(buggy.chassis).every(Number.isFinite)).toBe(true);
    for (const wheel of buggy.wheels) {
      expect(wheel.grounded).toBe(false);
      expect(wheel.material).toBe(MaterialId.Empty);
      expect([wheel.x, wheel.y, wheel.z, wheel.steering, wheel.roll].every(Number.isFinite)).toBe(
        true,
      );
    }
  });

  it("reads tire grip and liquid non-support directly from MaterialSpec for custom materials", () => {
    const lowGripSolid = 11 as MaterialId;
    const highGripSolid = 12 as MaterialId;
    const customLiquid = 13 as MaterialId;
    const registry = MATERIALS as Record<number, MaterialSpec>;
    registry[lowGripSolid] = {
      ...MATERIALS[MaterialId.Stone],
      id: lowGripSolid,
      key: "ice",
      label: "Ice",
      tireGrip: 0.25,
    };
    registry[highGripSolid] = {
      ...MATERIALS[MaterialId.Stone],
      id: highGripSolid,
      key: "asphalt",
      label: "Asphalt",
      tireGrip: 0.95,
    };
    registry[customLiquid] = {
      ...MATERIALS[MaterialId.Water],
      id: customLiquid,
      key: "oil",
      label: "Oil",
      tireGrip: 0,
    };

    try {
      const lowGripBuggy = new Buggy(flatWorld(lowGripSolid), START);
      const highGripBuggy = new Buggy(flatWorld(highGripSolid), START);
      drive(lowGripBuggy, FORWARD, 45);
      drive(highGripBuggy, FORWARD, 45);
      expect(highGripBuggy.chassis.x).toBeGreaterThan(lowGripBuggy.chassis.x + 1);

      // Tires ignore custom liquid voxels just like Water and rest on the solid layer beneath.
      const submergedWorld = flatWorld(highGripSolid);
      for (let z = 0; z < submergedWorld.depth; z += 1) {
        for (let x = 0; x < submergedWorld.width; x += 1) {
          submergedWorld.set(x, 1, z, customLiquid);
        }
      }
      const wadingBuggy = new Buggy(submergedWorld, START);
      for (const wheel of wadingBuggy.wheels) {
        expect(wheel.grounded).toBe(true);
        expect(wheel.material).toBe(highGripSolid);
        expect(wheel.y - wheel.radius).toBeCloseTo(1);
      }
    } finally {
      delete registry[lowGripSolid];
      delete registry[highGripSolid];
      delete registry[customLiquid];
    }
  });
});

describe("Buggy tire spray", () => {
  it("emits more spray on sand than grass, stays clean cruising on stone, and scuffs when braking", () => {
    function collectSpray(material: MaterialId, command: DrivingCommand, ticks: number) {
      const world = flatWorld(material);
      const beforeCells = world.cells.slice();
      const buggy = new Buggy(world, START);
      let spawned = 0;
      const materials = new Set<MaterialId>();

      const spyTarget = {
        nextFloat: () => world.nextFloat(),
        nextInt: (max: number) => world.nextInt(max),
        spawnDust: (
          x: number,
          y: number,
          z: number,
          vx: number,
          vy: number,
          vz: number,
          mat: MaterialId,
          shade: number,
          size: number,
          maxAge: number,
        ) => {
          spawned += 1;
          materials.add(mat);
          world.spawnDust(x, y, z, vx, vy, vz, mat, shade, size, maxAge);
        },
      };

      for (let i = 0; i < ticks; i += 1) {
        buggy.step(command);
        emitBuggyTireSpray(spyTarget, buggy, command);
      }
      expect(world.cells).toEqual(beforeCells);
      return { world, buggy, spawned, materials };
    }

    const sand = collectSpray(MaterialId.Sand, FORWARD, 45);
    const grass = collectSpray(MaterialId.Grass, FORWARD, 45);
    const stone = collectSpray(MaterialId.Stone, FORWARD, 45);

    expect(sand.spawned).toBeGreaterThan(grass.spawned);
    expect(grass.spawned).toBeGreaterThan(0);
    expect(stone.spawned).toBe(0);
    expect(sand.materials).toEqual(new Set([MaterialId.Sand]));
    expect(grass.materials.has(MaterialId.Grass)).toBe(true);

    // Braking on stone from speed produces light stone scuff dust.
    const stoneBeforeBrake = stone.world.dustCount;
    for (let i = 0; i < 12; i += 1) {
      stone.buggy.step(BRAKE);
      emitBuggyTireSpray(stone.world, stone.buggy, BRAKE);
    }
    expect(stone.world.dustCount).toBeGreaterThan(stoneBeforeBrake);
    expect(stone.world.dust.material[0]).toBe(MaterialId.Stone);
  });

  it("emits nothing at rest or in air and replays deterministically", () => {
    const worldA = flatWorld(MaterialId.Sand);
    const worldB = flatWorld(MaterialId.Sand);
    const a = new Buggy(worldA, START);
    const b = new Buggy(worldB, START);

    const idle: DrivingCommand = { throttle: 0, brake: 0, steer: 0 };
    emitBuggyTireSpray(worldA, a, idle);
    expect(worldA.dustCount).toBe(0);

    // Airborne over empty world emits nothing even under throttle.
    const empty = new VoxelWorld(16, 8, 16);
    const falling = new Buggy(empty, START);
    falling.step(FORWARD);
    emitBuggyTireSpray(empty, falling, FORWARD);
    expect(empty.dustCount).toBe(0);

    for (let i = 0; i < 20; i += 1) {
      worldA.step();
      a.step(FORWARD);
      emitBuggyTireSpray(worldA, a, FORWARD);

      worldB.step();
      b.step(FORWARD);
      emitBuggyTireSpray(worldB, b, FORWARD);
    }
    expect(worldA.dustCount).toBeGreaterThan(0);
    expect(worldA.dustCount).toBe(worldB.dustCount);
    expect(worldA.dust.x.slice(0, worldA.dustCount)).toEqual(
      worldB.dust.x.slice(0, worldB.dustCount),
    );
    expect(worldA.dust.material.slice(0, worldA.dustCount)).toEqual(
      worldB.dust.material.slice(0, worldB.dustCount),
    );
  });
});
