import { describe, expect, it } from "vitest";
import { BUGGY_WHEEL_WIDTH, Buggy, type DrivingCommand, emitBuggyTireSpray } from "./buggy.ts";
import { MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";
import { WheelTracks } from "./wheelTracks.ts";

const forward = { throttle: 1, steer: 0, brake: 0 };
const coast = { ...forward, throttle: 0 };
const reverse = { ...forward, throttle: -1 };
const start = { x: 90.5, y: 8, z: 64, heading: 0 };

function slab(surface: MaterialId = MaterialId.Earth) {
  const world = new VoxelWorld(192, 32, 128, 123);
  for (let z = 0; z < world.depth; z++) {
    for (let x = 0; x < world.width; x++) {
      for (let y = 0; y < start.y; y++) {
        world.set(x, y, z, y === start.y - 1 ? surface : MaterialId.Earth);
      }
    }
  }
  world.clearDirtyChunks();
  return { world, buggy: new Buggy(world, start), tracks: new WheelTracks(world) };
}

function drive(
  { world, buggy, tracks }: ReturnType<typeof slab>,
  command: DrivingCommand,
  ticks: number,
) {
  const total = world.activeParticles + world.exitedDebrisVoxelCount;
  for (let i = 0; i < ticks; i++) {
    world.step();
    buggy.step(command, 1 / 60, tracks.onRoll);
    emitBuggyTireSpray(world, buggy, command);
    expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
      total,
    );
  }
}

function settle(world: VoxelWorld) {
  for (let i = 0; i < 300 && world.isSettling; i++) world.step();
  expect(world.isSettling).toBe(false);
  expect(world.airborneVoxelCount).toBe(0);
}

describe("rolling tire tracks", () => {
  it("leaves two lowered treads across the Grass section after both axles and debris have passed", () => {
    const world = new VoxelWorld(480, 32, 192, undefined, 16);
    const layout = world.seedDrivingCourse();
    const buggy = new Buggy(world, layout.start);
    const total = world.gridParticles;
    const initialHeight = buggy.chassis.y;
    const tracks = new WheelTracks(world);
    const { surfaceY, centerZ } = layout.corridor;
    drive({ world, buggy, tracks }, forward, 230);
    expect(buggy.wheels[2].x).toBeGreaterThan(layout.sections[0].maxX);
    settle(world);
    expect(world.depositedDebrisVoxelCount).toBeGreaterThan(0);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
    for (let x = 40; x < 150; x++) {
      for (const wheel of [buggy.wheels[2], buggy.wheels[3]]) {
        let lowered = 0;
        for (
          let z = Math.floor(wheel.z - BUGGY_WHEEL_WIDTH / 2);
          z <= Math.ceil(wheel.z + BUGGY_WHEEL_WIDTH / 2);
          z++
        ) {
          const y = world.getSurfaceY(x, z);
          expect(y).toBeGreaterThanOrEqual(surfaceY - 2);
          if (y < surfaceY) lowered++;
        }
        expect(lowered).toBeGreaterThanOrEqual(BUGGY_WHEEL_WIDTH - 2);
        expect(lowered).toBeLessThanOrEqual(BUGGY_WHEEL_WIDTH);
      }
      expect(world.getSurfaceY(x, centerZ)).toBe(surfaceY);
      expect(world.get(x, surfaceY, centerZ)).toBe(MaterialId.Grass);
    }
    const later = new Buggy(world, { ...layout.start, x: 100 });
    expect(later.chassis.y).toBeLessThan(initialHeight);
    expect(later.wheels.some((w) => w.material === MaterialId.Earth)).toBe(true);
    drive({ world, buggy: later, tracks }, reverse, 90);
    settle(world);
    for (let x = 40; x < 150; x++) {
      expect(world.getSurfaceY(x, Math.floor(later.wheels[0].z))).toBeGreaterThanOrEqual(
        surfaceY - 2,
      );
    }
  });

  it.each([forward, reverse])(
    "sweeps exposed Earth between distant contacts at throttle $throttle",
    (command) => {
      const { world, buggy, tracks } = slab();
      const [wheel] = buggy.wheels;
      const x0 = wheel.x;
      const z = Math.floor(wheel.z);
      buggy.speed = command.throttle * 90;
      buggy.step(command, 0.25, tracks.onRoll);
      expect(Math.abs(wheel.x - x0)).toBeGreaterThan(16);
      for (let x = Math.floor(Math.min(wheel.x, x0)); x <= Math.floor(Math.max(wheel.x, x0)); x++) {
        const y = world.getSurfaceY(x, z);
        expect(y).toBeLessThan(start.y - 1);
        expect(world.get(x, y, z)).toBe(MaterialId.Earth);
        expect(world.isChunkDirty(Math.floor(x / 8), 0, Math.floor(z / 8))).toBe(true);
        expect(world.isChunkDirty(Math.floor(x / 8), 1, Math.floor(z / 8))).toBe(true);
      }
      expect(world.activeChunkCount).toBeGreaterThan(0);
      expect(world.airborneVoxelCount).toBeGreaterThan(0);
      for (const pool of [world.ejecta, world.clods]) {
        for (let i = 0; i < pool.count; i++) {
          expect((pool.vx[i] ?? 0) * command.throttle).toBeLessThan(0);
          expect(pool.vy[i]).toBeGreaterThan(0);
        }
      }
    },
  );

  it("follows steered contacts and reproduces the same settled course", () => {
    function turn() {
      const scene = slab(MaterialId.Grass);
      const { world, buggy } = scene;
      const wheel = buggy.wheels[0];
      const originalZ = Math.floor(wheel.z);
      drive(scene, { ...forward, steer: 1 }, 75);
      const x = Math.floor(wheel.x);
      const z = Math.floor(wheel.z);
      drive(scene, { ...forward, steer: 1 }, 35);
      settle(world);
      expect(z - originalZ).toBeGreaterThan(BUGGY_WHEEL_WIDTH);
      expect(world.getSurfaceY(x, z)).toBeLessThan(start.y - 1);
      expect(world.getSurfaceY(x, originalZ)).toBeGreaterThanOrEqual(start.y - 1);
      return world;
    }
    const a = turn();
    const b = turn();
    expect(a.cells.every((cell, i) => cell === b.cells[i])).toBe(true);
    expect(a.shades.every((shade, i) => shade === b.shades[i])).toBe(true);
  });

  it("leaves parked and unsupported tires, Stone and Sand alone", () => {
    const scene = slab();
    const { buggy, world } = scene;
    drive(scene, { ...forward, brake: 1, steer: 1 }, 60);
    expect(buggy.speed).toBe(0);
    buggy.chassis.y += 30;
    buggy.speed = 25;
    drive(scene, forward, 10);
    expect(buggy.wheels.every((w) => !w.grounded)).toBe(true);
    expect(world.dirtyChunkCount).toBe(0);
    for (const material of [MaterialId.Sand, MaterialId.Stone]) {
      const other = slab(material);
      drive(other, forward, 50);
      expect(other.world.dirtyChunkCount).toBe(0);
      expect(other.world.airborneVoxelCount).toBe(0);
    }
  });

  it("throws more soil under power than when coasting at comparable speed", () => {
    const powered = slab();
    const rolling = slab();
    powered.buggy.speed = rolling.buggy.speed = 30;
    drive(powered, forward, 10);
    drive(rolling, coast, 10);
    expect(powered.world.airborneVoxelCount).toBeGreaterThan(rolling.world.airborneVoxelCount * 2);
  });
});
