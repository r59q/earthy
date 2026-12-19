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

function sandBed(layers = 4, height = 32) {
  const world = new VoxelWorld(192, height, 128, 123);
  const sandBottom = Math.max(0, start.y - layers);
  for (let z = 0; z < world.depth; z++) {
    for (let x = 0; x < world.width; x++) {
      for (let y = 0; y < start.y; y++) {
        world.set(x, y, z, y >= sandBottom ? MaterialId.Sand : MaterialId.Earth);
      }
    }
  }
  settle(world);
  world.clearDirtyChunks();
  return { world, buggy: new Buggy(world, start), tracks: new WheelTracks(world) };
}

function settle(world: VoxelWorld) {
  for (let i = 0; i < 300 && (world.isSettling || world.activeChunkCount > 0); i++) world.step();
  expect(world.isSettling).toBe(false);
  expect(world.airborneVoxelCount).toBe(0);
  expect(world.activeChunkCount).toBe(0);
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

  it("leaves parked and unsupported tires and Stone alone", () => {
    const scene = slab();
    const { buggy, world } = scene;
    drive(scene, { ...forward, brake: 1, steer: 1 }, 60);
    expect(buggy.speed).toBe(0);
    buggy.chassis.y += 30;
    buggy.speed = 25;
    drive(scene, forward, 10);
    expect(buggy.wheels.every((w) => !w.grounded)).toBe(true);
    expect(world.dirtyChunkCount).toBe(0);
    const stone = slab(MaterialId.Stone);
    drive(stone, forward, 50);
    expect(stone.world.dirtyChunkCount).toBe(0);
    expect(stone.world.airborneVoxelCount).toBe(0);
  });

  it("displaces real sand voxels into neighboring cells and physical debris, settles mobile grains, and replays identically", () => {
    function runSandPass() {
      const { world, buggy, tracks } = sandBed();
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      let cutBeforeRefill = 0;
      let raisedBeforeRefill = 0;
      let peakAirborne = 0;
      let sawSandDebris = false;

      // Drive under power without calling emitBuggyTireSpray to verify real voxel displacement
      // independently of cosmetic dust.
      for (let tick = 0; tick < 45; tick++) {
        world.step();
        buggy.step(forward, 1 / 60, tracks.onRoll);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
        if (tick === 5) {
          // Inspect immediately after rolling contact, before the next cellular step refills ruts.
          for (const wheel of buggy.wheels) {
            const wx = Math.floor(wheel.x);
            const wz = Math.floor(wheel.z);
            for (let dz = -Math.ceil(BUGGY_WHEEL_WIDTH); dz <= Math.ceil(BUGGY_WHEEL_WIDTH); dz++) {
              const y = world.getSurfaceY(wx, wz + dz);
              if (y < start.y - 1) cutBeforeRefill++;
              if (y >= start.y && world.get(wx, y, wz + dz) === MaterialId.Sand) {
                raisedBeforeRefill++;
              }
            }
          }
          expect(world.dirtyChunkCount).toBeGreaterThan(0);
          expect(world.activeChunkCount).toBeGreaterThan(0);
        }
        if (world.airborneVoxelCount > peakAirborne) {
          peakAirborne = world.airborneVoxelCount;
        }
        if (!sawSandDebris) {
          for (let i = 0; i < world.ejecta.count; i++) {
            if (world.ejecta.material[i] === MaterialId.Sand) sawSandDebris = true;
          }
          for (let i = 0; i < world.clods.count; i++) {
            const base = i * world.clods.maxVoxelsPerClod;
            const n = world.clods.voxelCount[i] ?? 0;
            for (let k = 0; k < n; k++) {
              if (world.clods.voxelMaterial[base + k] === MaterialId.Sand) sawSandDebris = true;
            }
          }
        }
      }

      expect(cutBeforeRefill).toBeGreaterThan(0);
      expect(raisedBeforeRefill > 0 || peakAirborne > 0).toBe(true);
      expect(peakAirborne).toBeGreaterThan(0);
      expect(sawSandDebris).toBe(true);

      // After the buggy leaves, verify moved sand remains mobile (cellular swaps move more cells
      // than airborne debris deposits) and that the disturbed bed settles completely while
      // conserving total voxels throughout.
      let cellularMotionTicks = 0;
      for (let i = 0; i < 300 && (world.isSettling || world.activeChunkCount > 0); i++) {
        const before = new Uint8Array(world.cells);
        const depositedBefore = world.depositedDebrisVoxelCount;
        world.step();
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
        let changedCells = 0;
        for (let idx = 0; idx < world.cells.length; idx++) {
          if (world.cells[idx] !== before[idx]) changedCells++;
        }
        const deltaDeposited = world.depositedDebrisVoxelCount - depositedBefore;
        if (changedCells > deltaDeposited) {
          cellularMotionTicks++;
        }
      }

      expect(cellularMotionTicks).toBeGreaterThan(0);
      expect(world.isSettling).toBe(false);
      expect(world.airborneVoxelCount).toBe(0);
      expect(world.activeChunkCount).toBe(0);
      expect(world.depositedDebrisVoxelCount).toBeGreaterThan(0);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
      return world;
    }

    const a = runSandPass();
    const b = runSandPass();
    expect(a.cells.every((cell, i) => cell === b.cells[i])).toBe(true);
    expect(a.shades.every((shade, i) => shade === b.shades[i])).toBe(true);
  });

  it("conserves sand voxels when shoulders are blocked or displaced grains cannot launch", () => {
    for (const { height, command, initialSpeed } of [
      { height: start.y, command: forward, initialSpeed: 20 },
      { height: start.y, command: coast, initialSpeed: 0.2 },
    ]) {
      const scene = sandBed(4, height);
      const { world, buggy, tracks } = scene;
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      buggy.speed = initialSpeed;
      for (let i = 0; i < 20; i++) {
        world.step();
        buggy.step(command, 1 / 60, tracks.onRoll);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
    }
  });

  it("moves Sand without cutting adjacent Stone during mixed-material contact", () => {
    const world = new VoxelWorld(192, 32, 128, 321);
    const probe = new Buggy(world, start);
    // Split directly across the left wheels' contact patches with Stone on the left (majority)
    // and multi-layer Sand on the right so wheels straddle both materials at once.
    const splitZ = Math.floor(probe.wheels[0].z) + 1;
    const sandBottom = start.y - 4;
    const stoneIndices: number[] = [];
    for (let z = 0; z < world.depth; z++) {
      for (let x = 0; x < world.width; x++) {
        for (let y = 0; y < start.y; y++) {
          if (z < splitZ) {
            world.set(x, y, z, MaterialId.Stone);
            stoneIndices.push(world.indexOf(x, y, z));
          } else {
            world.set(x, y, z, y >= sandBottom ? MaterialId.Sand : MaterialId.Earth);
          }
        }
      }
    }
    settle(world);
    world.clearDirtyChunks();

    const buggy = new Buggy(world, start);
    const tracks = new WheelTracks(world);
    const total = world.activeParticles + world.exitedDebrisVoxelCount;

    // Confirm the left front wheel straddles both Stone and Sand simultaneously.
    const patch = buggy.wheels[0].contact;
    let sawStone = false;
    let sawSand = false;
    for (let i = 0; i < patch.count; i++) {
      if (patch.cellMaterial[i] === MaterialId.Stone) sawStone = true;
      if (patch.cellMaterial[i] === MaterialId.Sand) sawSand = true;
    }
    expect(sawStone).toBe(true);
    expect(sawSand).toBe(true);

    let sandCutUnderMixedWheel = 0;
    for (let tick = 0; tick < 35; tick++) {
      world.step();
      buggy.step(forward, 1 / 60, tracks.onRoll);
      expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
        total,
      );
      if (tick === 8) {
        const wx = Math.floor(buggy.wheels[0].x);
        for (let z = splitZ; z <= Math.ceil(buggy.wheels[0].z + BUGGY_WHEEL_WIDTH / 2); z++) {
          if (world.getSurfaceY(wx, z) < start.y - 1) sandCutUnderMixedWheel++;
        }
      }
    }

    expect(sandCutUnderMixedWheel).toBeGreaterThan(0);
    expect(world.dirtyChunkCount).toBeGreaterThan(0);
    settle(world);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
    for (const idx of stoneIndices) {
      expect(world.cells[idx]).toBe(MaterialId.Stone);
    }
  });

  it("preserves non-mutating cosmetic Sand spray when rolling tracks are not active", () => {
    const { world, buggy } = sandBed();
    const beforeCells = new Uint8Array(world.cells);
    const beforeShades = new Uint8Array(world.shades);

    for (let i = 0; i < 20; i++) {
      world.step();
      buggy.step(forward, 1 / 60);
      emitBuggyTireSpray(world, buggy, forward);
    }

    expect(world.dustCount).toBeGreaterThan(0);
    expect(world.dirtyChunkCount).toBe(0);
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.activeChunkCount).toBe(0);
    expect(world.cells.every((cell, i) => cell === beforeCells[i])).toBe(true);
    expect(world.shades.every((shade, i) => shade === beforeShades[i])).toBe(true);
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
