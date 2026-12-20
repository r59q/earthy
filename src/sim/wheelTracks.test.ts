import { describe, expect, it } from "vitest";
import {
  BUGGY_WHEEL_WIDTH,
  Buggy,
  type DrivingCommand,
  emitBuggyTireSpray,
  type RollingContactHandler,
} from "./buggy.ts";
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
  onRoll: RollingContactHandler = tracks.onRoll,
) {
  const total = world.activeParticles + world.exitedDebrisVoxelCount;
  for (let i = 0; i < ticks; i++) {
    world.step();
    buggy.step(command, 1 / 60, onRoll);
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

function cutVolume(world: VoxelWorld) {
  let cut = 0;
  for (let z = 0; z < world.depth; z++) {
    for (let x = 0; x < world.width; x++) {
      cut += Math.max(0, start.y - 1 - world.getSurfaceY(x, z));
    }
  }
  return cut;
}

describe("rolling tire tracks", () => {
  it("scales settled cuts with traction and soil resistance over the same travel", () => {
    function pass(surface: MaterialId, throttle: number) {
      const scene = slab(surface);
      const { buggy, world } = scene;
      const total = world.gridParticles;
      buggy.speed = 30;
      for (let i = 0; i < 90 && buggy.chassis.x < start.x + 20; i++) {
        drive(scene, { ...forward, throttle }, 1);
        expect(buggy.wheels.every((wheel) => wheel.slip === 0)).toBe(true);
      }
      expect(buggy.chassis.x - start.x).toBeGreaterThanOrEqual(20);
      expect(buggy.chassis.x - start.x).toBeLessThan(21);
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
      return cutVolume(world);
    }

    const earth = pass(MaterialId.Earth, 1);
    const clay = pass(MaterialId.Clay, 1);
    expect(earth).toBeGreaterThan(80);
    expect(clay).toBeGreaterThan(0);
    expect(clay).toBeLessThan(earth / 2);
    expect(pass(MaterialId.Grass, 1)).toBeGreaterThan(earth);
    expect(pass(MaterialId.Earth, 0.15)).toBeLessThan(earth / 10);
    expect(pass(MaterialId.Earth, 0)).toBe(0);
  });

  it("digs progressively under stationary wheelspin and refreshes the supporting contacts", () => {
    const scene = slab(MaterialId.Grass);
    const { buggy, world } = scene;
    buggy.tuning.set("horsepower", 240);
    buggy.tuning.set("friction", 0.4);
    // Partial braking balances thrust while the shafts still spin.
    const spin = { ...forward, brake: 0.65 };
    drive(scene, spin, 60);
    expect(buggy.wheels[0].slip).toBeGreaterThan(0);
    const first = cutVolume(world);
    expect(first).toBeGreaterThan(0);
    drive(scene, spin, 540);
    expect(buggy.chassis.x).toBe(start.x);
    expect(cutVolume(world)).toBeGreaterThan(first * 2);
    for (const wheel of buggy.wheels) {
      expect(wheel.grounded).toBe(true);
      expect(wheel.y - wheel.radius).toBeCloseTo(wheel.contact.contactY);
      expect(wheel.contact.contactY).toBeLessThan(start.y - 2);
      const patch = wheel.contact;
      for (let i = 0; i < patch.count; i++) {
        const x = patch.cellX[i] ?? -1;
        const z = patch.cellZ[i] ?? -1;
        expect(patch.cellY[i]).toBe(world.getSurfaceY(x, z));
      }
    }
    settle(world);
    expect(cutVolume(world)).toBeGreaterThan(first * 2);
  });

  it("leaves two lowered treads across the Grass section after both axles and debris have passed", () => {
    const world = new VoxelWorld(480, 32, 192, undefined, 16);
    const layout = world.seedDrivingCourse();
    const buggy = new Buggy(world, layout.start);
    const total = world.gridParticles;
    const tracks = new WheelTracks(world);
    const { surfaceY, centerZ } = layout.corridor;
    drive({ world, buggy, tracks }, forward, 230);
    expect(buggy.wheels[2].x).toBeGreaterThan(layout.sections[0].maxX);
    settle(world);
    expect(world.depositedDebrisVoxelCount).toBeGreaterThan(0);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
    for (const wheel of [buggy.wheels[2], buggy.wheels[3]]) {
      let loweredRows = 0;
      for (let x = 40; x < 150; x++) {
        let lowered = 0;
        for (let z = Math.floor(wheel.z) - 5; z <= Math.floor(wheel.z) + 5; z++) {
          const depth = surfaceY - world.getSurfaceY(x, z);
          if (depth <= 0) continue;
          expect(Math.abs(z + 0.5 - wheel.z)).toBeLessThanOrEqual(BUGGY_WHEEL_WIDTH / 2);
          expect(depth).toBeLessThanOrEqual(2);
          lowered++;
        }
        if (lowered) loweredRows++;
        expect(world.getSurfaceY(x, centerZ)).toBe(surfaceY);
        expect(world.get(x, surfaceY, centerZ)).toBe(MaterialId.Grass);
      }
      expect(loweredRows).toBeGreaterThan(90);
    }
    const later = new Buggy(world, { ...layout.start, x: 100 });
    drive({ world, buggy: later, tracks }, reverse, 90);
    expect(later.chassis.x).toBeLessThan(60);
    expect(later.wheels.every((wheel) => wheel.grounded)).toBe(true);
    settle(world);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
  });

  it.each([forward, reverse])(
    "sweeps exposed Earth between distant contacts at throttle $throttle",
    (command) => {
      const { world, buggy, tracks } = slab();
      const [wheel] = buggy.wheels;
      const x0 = wheel.x;
      const z = Math.floor(wheel.z);
      const total = world.gridParticles;
      buggy.tuning.set("horsepower", 240);
      buggy.speed = command.throttle * 90;
      buggy.step(command, 0.25, tracks.onRoll);
      expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
        total,
      );
      expect(Math.abs(wheel.x - x0)).toBeGreaterThan(16);
      // Every four-column strip along the sweep should see cuts, including
      // the gap between the initial and final contact patches.
      const firstX = Math.floor(Math.min(wheel.x, x0));
      const lastX = Math.floor(Math.max(wheel.x, x0));
      for (let strip = firstX; strip <= lastX - 3; strip += 4) {
        let cut = 0;
        for (let x = strip; x < strip + 4; x++) {
          for (let tz = z - 4; tz < z + 4; tz++) {
            const y = world.getSurfaceY(x, tz);
            if (y >= start.y - 1) continue;
            cut++;
            expect(world.get(x, y, tz)).toBe(MaterialId.Earth);
            expect(world.isChunkDirty(Math.floor(x / 8), 0, Math.floor(tz / 8))).toBe(true);
            expect(world.isChunkDirty(Math.floor(x / 8), 1, Math.floor(tz / 8))).toBe(true);
          }
        }
        expect(cut).toBeGreaterThan(0);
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

  it.each([forward, reverse])(
    "cuts only steered support and replays at throttle $throttle",
    (command) => {
      function turn() {
        const scene = slab(MaterialId.Grass);
        const { world, buggy, tracks } = scene;
        const wheel = buggy.wheels[0];
        const originalZ = wheel.z;
        const supported = new Set<number>();
        drive(scene, { ...command, steer: 1 }, 90, (...args) => {
          for (const { contact } of buggy.wheels) {
            for (let i = 0; i < contact.count; i++) {
              supported.add((contact.cellZ[i] ?? -1) * world.width + (contact.cellX[i] ?? -1));
            }
          }
          return tracks.onRoll(...args);
        });
        settle(world);
        expect(Math.abs(wheel.z - originalZ)).toBeGreaterThan(BUGGY_WHEEL_WIDTH);
        let turnedCuts = 0;
        for (let z = 0; z < world.depth; z++) {
          for (let x = 0; x < world.width; x++) {
            if (world.getSurfaceY(x, z) >= start.y - 1) continue;
            expect(supported.has(z * world.width + x)).toBe(true);
            if (Math.abs(z - wheel.z) < 4 && Math.abs(x - wheel.x) < 6) turnedCuts++;
          }
        }
        expect(turnedCuts).toBeGreaterThan(0);
        return world;
      }
      const a = turn();
      const b = turn();
      expect(a.cells.every((cell, i) => cell === b.cells[i])).toBe(true);
      expect(a.shades.every((shade, i) => shade === b.shades[i])).toBe(true);
    },
  );

  it("leaves parked and unsupported tires and Stone alone", () => {
    const scene = slab();
    const { buggy, world } = scene;
    drive(scene, coast, 60);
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
      // Mobile Sand may refill between ticks. Inspect the supported half
      // of the mixed tread immediately after each powered contact.
      const wx = Math.floor(buggy.wheels[0].x);
      for (let z = splitZ; z <= Math.floor(buggy.wheels[0].z + BUGGY_WHEEL_WIDTH / 2); z++) {
        if (world.getSurfaceY(wx, z) < start.y - 1) sandCutUnderMixedWheel++;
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

  it("carves skid tracks under hard braking from speed on soil and Sand while leaving coasting, Stone, and parked stops intact", () => {
    const hardBrake = { throttle: 0, steer: 0, brake: 1 };

    function runStop(
      scene: ReturnType<typeof slab>,
      command: DrivingCommand,
      initialSpeed: number,
    ) {
      const { world, buggy } = scene;
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      buggy.speed = initialSpeed;
      drive(scene, command, 45);
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
      return { world, buggy, cut: cutVolume(world) };
    }

    const grassCoast = runStop(slab(MaterialId.Grass), coast, 55);
    const grassBrakeA = runStop(slab(MaterialId.Grass), hardBrake, 55);
    const grassBrakeB = runStop(slab(MaterialId.Grass), hardBrake, 55);
    const grassReverseBrake = runStop(slab(MaterialId.Grass), hardBrake, -55);
    const sandCoast = runStop(sandBed(), coast, 55);
    const sandBrake = runStop(sandBed(), hardBrake, 55);
    const stoneBrake = runStop(slab(MaterialId.Stone), hardBrake, 55);

    expect(grassCoast.cut).toBe(0);
    expect(grassBrakeA.cut).toBeGreaterThan(80);
    expect(grassBrakeA.buggy.speed).toBe(0);
    expect(grassReverseBrake.cut).toBeGreaterThan(80);
    expect(grassReverseBrake.buggy.speed).toBe(0);
    expect(sandCoast.cut).toBe(0);
    expect(sandBrake.cut).toBeGreaterThan(80);
    expect(sandBrake.buggy.speed).toBe(0);
    expect(stoneBrake.cut).toBe(0);
    expect(stoneBrake.world.dirtyChunkCount).toBe(0);

    // Continued braking after stopping does no additional digging.
    const cutBeforeParkedBrake = grassBrakeA.cut;
    const cellsBeforeParkedBrake = grassBrakeA.world.cells.slice();
    drive(
      {
        world: grassBrakeA.world,
        buggy: grassBrakeA.buggy,
        tracks: new WheelTracks(grassBrakeA.world),
      },
      hardBrake,
      30,
    );
    expect(grassBrakeA.buggy.wheels.every((w) => w.brakeForce === 0)).toBe(true);
    expect(cutVolume(grassBrakeA.world)).toBe(cutBeforeParkedBrake);
    expect(grassBrakeA.world.cells.every((cell, i) => cell === cellsBeforeParkedBrake[i])).toBe(
      true,
    );

    // Deterministic replay for hard braking.
    expect(grassBrakeA.world.cells.every((cell, i) => cell === grassBrakeB.world.cells[i])).toBe(
      true,
    );
    expect(
      grassBrakeA.world.shades.every((shade, i) => shade === grassBrakeB.world.shades[i]),
    ).toBe(true);
  });
});
