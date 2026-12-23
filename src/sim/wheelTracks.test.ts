import { describe, expect, it } from "vitest";
import {
  BUGGY_WHEEL_WIDTH,
  Buggy,
  type DrivingCommand,
  emitBuggyTireSpray,
  type RollingContactHandler,
} from "./buggy.ts";
import { MaterialId } from "./materials.ts";
import { SkidSteer } from "./skidSteer.ts";
import { findSupportSurfaceY } from "./voxelTypes.ts";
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
      buggy.drivetrain.gear = 2;
      buggy.speed = 45;
      for (let i = 0; i < 90 && buggy.chassis.x < start.x + 20; i++) {
        drive(scene, { ...forward, throttle }, 1);
        expect(buggy.wheels.every((wheel) => wheel.slip === 0)).toBe(true);
      }
      expect(buggy.chassis.x - start.x).toBeGreaterThanOrEqual(20);
      expect(buggy.chassis.x - start.x).toBeLessThan(21.5);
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
        expect(patch.cellY[i]).toBe(findSupportSurfaceY(world, x, z));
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
      const grassEndX = layout.sections[0].maxX - 5;
      for (let x = 40; x < grassEndX; x++) {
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
      expect(loweredRows).toBeGreaterThan(60);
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
      expect(a.matchesWorld(b, true)).toBe(true);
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
        const before = new Uint8Array(world.size);
        for (let y = 0; y < world.height; y++) {
          for (let z = 0; z < world.depth; z++) {
            for (let x = 0; x < world.width; x++) {
              before[world.indexOf(x, y, z)] = world.getCell(x, y, z);
            }
          }
        }
        const depositedBefore = world.depositedDebrisVoxelCount;
        world.step();
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
        let changedCells = 0;
        for (let y = 0; y < world.height; y++) {
          for (let z = 0; z < world.depth; z++) {
            for (let x = 0; x < world.width; x++) {
              if (world.getCell(x, y, z) !== before[world.indexOf(x, y, z)]) changedCells++;
            }
          }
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
    expect(a.matchesWorld(b, true)).toBe(true);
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
    const stoneCoords: Array<readonly [number, number, number]> = [];
    for (let z = 0; z < world.depth; z++) {
      for (let x = 0; x < world.width; x++) {
        for (let y = 0; y < start.y; y++) {
          if (z < splitZ) {
            world.set(x, y, z, MaterialId.Stone);
            stoneCoords.push([x, y, z]);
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
    for (const [sx, sy, sz] of stoneCoords) {
      expect(world.getCell(sx, sy, sz)).toBe(MaterialId.Stone);
    }
  });

  it("preserves non-mutating cosmetic Sand spray when rolling tracks are not active", () => {
    const { world, buggy } = sandBed();
    const beforeSnapshot = world.snapshot();

    for (let i = 0; i < 20; i++) {
      world.step();
      buggy.step(forward, 1 / 60);
      emitBuggyTireSpray(world, buggy, forward);
    }

    expect(world.dustCount).toBeGreaterThan(0);
    expect(world.dirtyChunkCount).toBe(0);
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.activeChunkCount).toBe(0);
    expect(world.matchesSnapshot(beforeSnapshot, true)).toBe(true);
  });

  it("throws more soil under power than when coasting at comparable speed", () => {
    const powered = slab();
    const rolling = slab();
    powered.buggy.speed = rolling.buggy.speed = 30;
    drive(powered, forward, 10);
    drive(rolling, coast, 10);
    expect(powered.world.airborneVoxelCount).toBeGreaterThan(rolling.world.airborneVoxelCount * 2);
  });

  it("carves skid tracks under hard braking on soil and Sand, sinks gently while coasting on loose Sand, and leaves firm coasting, Stone, and parked stops intact", () => {
    const hardBrake = { throttle: 0, steer: 0, brake: 1 };

    function runStop(
      scene: ReturnType<typeof slab>,
      command: DrivingCommand,
      initialSpeed: number,
    ) {
      const { world, buggy } = scene;
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      const startX = buggy.chassis.x;
      buggy.speed = initialSpeed;
      drive(scene, command, 45);
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
      const travel = Math.max(1, Math.abs(buggy.chassis.x - startX));
      const cut = cutVolume(world);
      return { world, buggy, cut, cutPerVoxel: cut / travel };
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
    // Loose dry sand yields under heavy rolling tires even while coasting, and digs markedly deeper per voxel under hard braking.
    expect(sandCoast.cut).toBeGreaterThan(50);
    expect(sandBrake.cut).toBeGreaterThan(80);
    expect(sandBrake.cutPerVoxel).toBeGreaterThan(sandCoast.cutPerVoxel * 1.4);
    expect(sandBrake.buggy.speed).toBe(0);
    expect(stoneBrake.cut).toBe(0);
    expect(stoneBrake.world.dirtyChunkCount).toBe(0);

    // Continued braking after stopping does no additional digging.
    const cutBeforeParkedBrake = grassBrakeA.cut;
    const beforeParkedBrake = grassBrakeA.world.snapshot();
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
    expect(grassBrakeA.world.matchesSnapshot(beforeParkedBrake, false)).toBe(true);

    // Deterministic replay for hard braking.
    expect(grassBrakeA.world.matchesWorld(grassBrakeB.world, true)).toBe(true);
  });

  it("locks the rear tires under handbrake, carves deep rear skid tracks at speed, and sharpens steered turns", () => {
    const pullHandbrake: DrivingCommand = { throttle: 0, steer: 0, brake: 0, handbrake: 1 };
    const scene = slab(MaterialId.Grass);
    const { world, buggy } = scene;
    const total = world.activeParticles + world.exitedDebrisVoxelCount;
    buggy.speed = 95;
    const frontRollBefore = buggy.wheels[0].roll;
    const rearRollBefore = buggy.wheels[2].roll;

    drive(scene, pullHandbrake, 35);

    // Front wheels keep rolling freely while the rear wheels lock solid and drag across the turf.
    expect(buggy.wheels[0].roll).toBeGreaterThan(frontRollBefore + 2);
    expect(buggy.wheels[1].roll).toBeGreaterThan(frontRollBefore + 2);
    expect(buggy.wheels[2].roll).toBe(rearRollBefore);
    expect(buggy.wheels[3].roll).toBe(rearRollBefore);
    expect(buggy.wheels[2].spin).toBe(0);
    expect(buggy.wheels[3].spin).toBe(0);
    expect(buggy.speed).toBeLessThan(70);

    settle(world);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
    expect(cutVolume(world)).toBeGreaterThan(120);

    // Pulling handbrake while steering at speed swings the rear out into a tighter turn than coasting.
    const coastTurn = slab(MaterialId.Stone);
    const handbrakeTurn = slab(MaterialId.Stone);
    coastTurn.buggy.speed = 90;
    handbrakeTurn.buggy.speed = 90;
    drive(coastTurn, { throttle: 0, steer: 1, brake: 0 }, 20);
    drive(handbrakeTurn, { throttle: 0, steer: 1, brake: 0, handbrake: 1 }, 20);
    expect(handbrakeTurn.buggy.chassis.heading).toBeGreaterThan(coastTurn.buggy.chassis.heading);
  });

  it("drags soil forward and pools a mound directly in front of locked rear wheels during straight handbrake skids", () => {
    const pullHandbrake: DrivingCommand = { throttle: 0, steer: 0, brake: 0, handbrake: 1 };

    function measureWheelZones(
      world: VoxelWorld,
      wheel: { readonly x: number; readonly z: number },
      startX: number,
      dir: 1 | -1,
    ) {
      const wx = Math.round(wheel.x);
      const wz = Math.round(wheel.z);
      const minX = Math.max(0, Math.min(Math.floor(startX), wx) - 14);
      const maxX = Math.min(world.width - 1, Math.max(Math.ceil(startX), wx) + 16);
      let aheadPool = 0;
      let sidePool = 0;
      let behindPool = 0;
      for (let z = Math.max(0, wz - 10); z <= Math.min(world.depth - 1, wz + 10); z += 1) {
        for (let x = minX; x <= maxX; x += 1) {
          const dy = world.getSurfaceY(x, z) - (start.y - 1);
          if (dy <= 0) continue;
          const inTrack = Math.abs(z - wz) <= 4;
          const along = (x - wx) * dir;
          if (inTrack && along >= 5 && along <= 15) {
            aheadPool += dy;
          } else if (inTrack && along < 5) {
            behindPool += dy;
          } else {
            sidePool += dy;
          }
        }
      }
      return { aheadPool, sidePool, behindPool };
    }

    // 1. Short straight-line handbrake stop on Earth pools the bulk of displaced soil right ahead of the rear tires.
    const runEarthSkid = () => {
      const scene = slab(MaterialId.Earth);
      const { world, buggy } = scene;
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      buggy.speed = 60;
      const startRLX = buggy.wheels[2].x;
      const startRRX = buggy.wheels[3].x;
      drive(scene, pullHandbrake, 90);
      expect(buggy.speed).toBe(0);
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);
      return {
        world,
        rl: measureWheelZones(world, buggy.wheels[2], startRLX, 1),
        rr: measureWheelZones(world, buggy.wheels[3], startRRX, 1),
      };
    };

    const earthA = runEarthSkid();
    const earthB = runEarthSkid();
    expect(earthA.rl.aheadPool).toBeGreaterThan(80);
    expect(earthA.rr.aheadPool).toBeGreaterThan(80);
    expect(earthA.rl.aheadPool).toBeGreaterThan(earthA.rl.sidePool * 2);
    expect(earthA.rr.aheadPool).toBeGreaterThan(earthA.rr.sidePool * 2);
    expect(earthA.rl.behindPool).toBeLessThan(10);
    expect(earthA.rr.behindPool).toBeLessThan(10);
    // Deterministic replay.
    expect(earthA.world.matchesWorld(earthB.world, true)).toBe(true);

    // 2. Longer high-speed skid on Sand snowplows the pooled dune forward with the sliding rear tires.
    const sandScene = sandBed();
    const sandTotal = sandScene.world.activeParticles + sandScene.world.exitedDebrisVoxelCount;
    sandScene.buggy.speed = 95;
    const sandStartRLX = sandScene.buggy.wheels[2].x;
    drive(sandScene, pullHandbrake, 120);
    settle(sandScene.world);
    expect(sandScene.world.gridParticles + sandScene.world.exitedDebrisVoxelCount).toBe(sandTotal);
    const sandEndRLX = sandScene.buggy.wheels[2].x;
    expect(sandEndRLX - sandStartRLX).toBeGreaterThan(35);
    const sandZones = measureWheelZones(
      sandScene.world,
      sandScene.buggy.wheels[2],
      sandStartRLX,
      1,
    );
    expect(sandZones.aheadPool).toBeGreaterThan(80);

    // 3. Reversing and pulling the handbrake pools soil symmetrically at the trailing (travel-leading) edge.
    const reverseScene = slab(MaterialId.Earth);
    const reverseTotal =
      reverseScene.world.activeParticles + reverseScene.world.exitedDebrisVoxelCount;
    reverseScene.buggy.speed = -60;
    const revStartRLX = reverseScene.buggy.wheels[2].x;
    drive(reverseScene, pullHandbrake, 90);
    settle(reverseScene.world);
    expect(reverseScene.world.gridParticles + reverseScene.world.exitedDebrisVoxelCount).toBe(
      reverseTotal,
    );
    const revZones = measureWheelZones(
      reverseScene.world,
      reverseScene.buggy.wheels[2],
      revStartRLX,
      -1,
    );
    expect(revZones.aheadPool).toBeGreaterThan(80);
    expect(revZones.aheadPool).toBeGreaterThan(revZones.sidePool * 2);
  });

  it("compacts loose Snow into dirt-like PackedSnow under rolling tires and glazes PackedSnow into Ice under repeated spin", () => {
    function snowBed(surface: MaterialId = MaterialId.Snow, layers = 3) {
      const world = new VoxelWorld(192, 32, 128, 456);
      const bottom = Math.max(0, start.y - layers);
      for (let z = 0; z < world.depth; z++) {
        for (let x = 0; x < world.width; x++) {
          for (let y = 0; y < start.y; y++) {
            world.set(x, y, z, y >= bottom ? surface : MaterialId.Earth);
          }
        }
      }
      settle(world);
      world.clearDirtyChunks();
      return { world, buggy: new Buggy(world, start), tracks: new WheelTracks(world) };
    }

    function countMat(world: VoxelWorld, material: MaterialId): number {
      return world.countMaterial(material);
    }

    // 1. Even coasting across loose Snow compacts tire tracks into PackedSnow while conserving voxels.
    const coastSnow = snowBed(MaterialId.Snow, 3);
    coastSnow.buggy.speed = 35;
    drive(coastSnow, coast, 35);
    settle(coastSnow.world);
    expect(countMat(coastSnow.world, MaterialId.PackedSnow)).toBeGreaterThan(150);
    expect(countMat(coastSnow.world, MaterialId.Ice)).toBeLessThan(
      countMat(coastSnow.world, MaterialId.PackedSnow) / 2,
    );

    // 2. Powered driving across loose Snow kicks up snow spray/ridges and compacts a firm PackedSnow
    //    rut floor deterministically.
    function poweredSnowPass() {
      const scene = snowBed(MaterialId.Snow, 3);
      drive(scene, forward, 50);
      settle(scene.world);
      return scene;
    }
    const poweredA = poweredSnowPass();
    const poweredB = poweredSnowPass();
    expect(poweredA.world.matchesWorld(poweredB.world, true)).toBe(true);
    expect(countMat(poweredA.world, MaterialId.PackedSnow)).toBeGreaterThan(100);
    expect(cutVolume(poweredA.world)).toBeGreaterThan(0);

    // 3. PackedSnow behaves like dirt under powered driving (carves ruts & throws clods)
    //    and compresses further into slippery Ice under sustained heavy wheelspin.
    const packedScene = snowBed(MaterialId.PackedSnow, 3);
    packedScene.buggy.tuning.set("horsepower", 240);
    packedScene.buggy.tuning.set("friction", 0.4);
    const spin = { ...forward, brake: 0.65 };
    drive(packedScene, spin, 120);
    settle(packedScene.world);
    expect(cutVolume(packedScene.world)).toBeGreaterThan(20);
    expect(countMat(packedScene.world, MaterialId.Ice)).toBeGreaterThan(10);
  });

  it("scrapes and displaces soft ridges when grazed by the underbody and axles at speed with exact voxel conservation", () => {
    function runUnderbodyPass() {
      const world = new VoxelWorld(260, 32, 160, 777, 16);
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          world.fillColumnRange(x, z, 0, 8, MaterialId.Grass);
        }
      }
      // Build an 8-voxel center Grass ridge between the left and right wheel tracks.
      let initialRidgeVoxels = 0;
      for (let x = 110; x <= 160; x += 1) {
        const t = x < 120 ? (x - 109) / 11 : x > 150 ? (161 - x) / 11 : 1;
        const h = Math.round(8 * t);
        for (let z = 73; z <= 87; z += 1) {
          world.fillColumnRange(x, z, 8, 8 + h, MaterialId.Grass);
          initialRidgeVoxels += h;
        }
      }
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      const buggy = new Buggy(world, { x: 70.5, y: 8, z: 80.5, heading: 0 });
      const tracks = new WheelTracks(world);
      buggy.speed = 65;

      let sawUnderbodyContact = false;
      let peakAirborne = 0;
      for (let tick = 0; tick < 100; tick += 1) {
        world.step(1 / 60);
        buggy.step({ throttle: 0.25, brake: 0, steer: 0 }, 1 / 60, tracks.onRoll);
        if (buggy.underbody.count > 0) sawUnderbodyContact = true;
        peakAirborne = Math.max(peakAirborne, world.airborneVoxelCount);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);

      let remainingRidgeVoxels = 0;
      for (let x = 110; x <= 160; x += 1) {
        for (let z = 73; z <= 87; z += 1) {
          remainingRidgeVoxels += Math.max(0, world.getSurfaceY(x, z) - 7);
        }
      }
      return {
        world,
        buggy,
        sawUnderbodyContact,
        peakAirborne,
        scrapedVoxels: initialRidgeVoxels - remainingRidgeVoxels,
      };
    }

    const runA = runUnderbodyPass();
    const runB = runUnderbodyPass();
    expect(runA.sawUnderbodyContact).toBe(true);
    expect(runA.scrapedVoxels).toBeGreaterThan(80);
    expect(runA.peakAirborne).toBeGreaterThan(0);
    expect(runA.buggy.chassis.x).toBeGreaterThan(175);
    expect(runA.buggy.speed).toBeGreaterThan(30);
    expect(runA.world.matchesWorld(runB.world, true)).toBe(true);
  });

  it("crushes deeper through a Sand bump with softer suspension kick and bigger berms than an identical Earth bump", () => {
    function runBumpPass(surface: MaterialId) {
      const world = new VoxelWorld(260, 32, 144, 515, 16);
      const baseTop = 9;
      const bumpStartX = 116;
      const bumpEndX = 148;
      const bumpMidX = (bumpStartX + bumpEndX) * 0.5;
      const initialHeights = new Int16Array(world.strideY);

      for (let z = 0; z < world.depth; z += 1) {
        const row = z * world.width;
        for (let x = 0; x < world.width; x += 1) {
          let rise = 0;
          if (x >= bumpStartX && x <= bumpEndX) {
            const u = (x - bumpStartX) / (bumpEndX - bumpStartX);
            rise = Math.round(Math.sin(u * Math.PI) * 4);
          }
          const topY = baseTop + rise;
          initialHeights[row + x] = topY;
          const bedBottom = Math.max(1, topY - 5);
          for (let y = 0; y <= topY; y += 1) {
            world.set(x, y, z, y >= bedBottom ? surface : MaterialId.Earth);
          }
        }
      }
      settle(world);
      const total = world.activeParticles + world.exitedDebrisVoxelCount;

      const buggy = new Buggy(world, { x: 64.5, y: baseTop + 1, z: 72, heading: 0 });
      const tracks = new WheelTracks(world);
      buggy.drivetrain.gear = 2;
      buggy.speed = 55;
      const baseChassisY = buggy.chassis.y;
      let peakLift = 0;
      let peakUpVy = 0;
      let peakAirborne = 0;

      for (let tick = 0; tick < 110; tick += 1) {
        world.step(1 / 60);
        buggy.step({ throttle: 0.7, steer: 0, brake: 0 }, 1 / 60, tracks.onRoll);
        peakLift = Math.max(peakLift, buggy.chassis.y - baseChassisY);
        peakUpVy = Math.max(peakUpVy, buggy.suspension.vy);
        peakAirborne = Math.max(peakAirborne, world.airborneVoxelCount);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);

      let bumpCut = 0;
      let bumpRaised = 0;
      let crestDrop = 0;
      let maxRutDepth = 0;
      for (let z = 0; z < world.depth; z += 1) {
        const row = z * world.width;
        for (let x = bumpStartX; x <= bumpEndX; x += 1) {
          const orig = initialHeights[row + x] ?? baseTop;
          const now = world.getSurfaceY(x, z);
          if (now < orig) {
            const drop = orig - now;
            bumpCut += drop;
            if (drop > maxRutDepth) maxRutDepth = drop;
            if (Math.abs(x - bumpMidX) <= 4) crestDrop += drop;
          } else if (now > orig) {
            bumpRaised += now - orig;
          }
        }
      }

      return {
        world,
        endX: buggy.chassis.x,
        endSpeed: buggy.speed,
        peakLift,
        peakUpVy,
        peakAirborne,
        bumpCut,
        bumpRaised,
        crestDrop,
        maxRutDepth,
      };
    }

    const sandA = runBumpPass(MaterialId.Sand);
    const sandB = runBumpPass(MaterialId.Sand);
    const earth = runBumpPass(MaterialId.Earth);

    // Deterministic replay on Sand bumps.
    expect(sandA.world.matchesWorld(sandB.world, true)).toBe(true);
    // Both vehicles traverse the bump cleanly, while Sand drags slightly more and cushions the bounce.
    expect(sandA.endX).toBeGreaterThan(165);
    expect(earth.endX).toBeGreaterThan(165);
    expect(sandA.peakLift).toBeLessThan(earth.peakLift);
    expect(sandA.peakUpVy).toBeLessThan(earth.peakUpVy);
    // Sand leaves a dramatically bigger physical impact on the bump than Earth (deeper trenches, crest cut, berms).
    expect(sandA.bumpCut).toBeGreaterThan(earth.bumpCut * 2.5);
    expect(sandA.crestDrop).toBeGreaterThan(earth.crestDrop * 2);
    expect(sandA.maxRutDepth).toBeGreaterThanOrEqual(3);
    expect(sandA.bumpRaised).toBeGreaterThan(80);
    expect(sandA.peakAirborne).toBeGreaterThan(0);
  });

  it("leaves deep sand trenches and flanking berms under the tracked SkidSteer while conserving every voxel", () => {
    const world = new VoxelWorld(220, 32, 128, 616, 16);
    const baseTop = 9;
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        for (let y = 0; y <= baseTop; y += 1) {
          world.set(x, y, z, y >= baseTop - 5 ? MaterialId.Sand : MaterialId.Earth);
        }
      }
    }
    settle(world);
    const total = world.activeParticles + world.exitedDebrisVoxelCount;

    const loader = new SkidSteer(world, { x: 60.5, y: baseTop + 1, z: 64, heading: 0 });
    const tracks = new WheelTracks(world);
    for (let tick = 0; tick < 80; tick += 1) {
      world.step(1 / 60);
      loader.step({ throttle: 1, steer: tick >= 45 ? 0.8 : 0 }, 1 / 60, tracks.onRoll);
      expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
        total,
      );
    }
    settle(world);
    expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);

    let cut = 0;
    let maxDepth = 0;
    let raised = 0;
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const dy = world.getSurfaceY(x, z) - baseTop;
        if (dy < 0) {
          cut += -dy;
          if (-dy > maxDepth) maxDepth = -dy;
        } else if (dy > 0) {
          raised += dy;
        }
      }
    }
    expect(cut).toBeGreaterThan(400);
    expect(maxDepth).toBeGreaterThanOrEqual(2);
    expect(raised).toBeGreaterThan(150);
  });

  it("crushes a thin soft dirt crest at the rear axle and tire face from standstill with exact voxel conservation", () => {
    function runStandstillCrest(crestMat: MaterialId) {
      const world = new VoxelWorld(220, 32, 128, 707, 16);
      const floorTop = 7;
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          for (let y = 0; y <= floorTop; y += 1) {
            world.set(x, y, z, MaterialId.Earth);
          }
        }
      }
      // Build a 3-voxel-thick transverse dirt crest directly under the rear axle (x ≈ 65,
      // rising 8 voxels above the floor to intrude into the 6.4-voxel axle clearance) and
      // extending across the rear tire face (x = 72..74, rising 7 voxels above the floor).
      const axleCrestMinX = 64;
      const axleCrestMaxX = 66;
      const tireCrestMinX = 72;
      const tireCrestMaxX = 74;
      for (let z = 44; z <= 84; z += 1) {
        if (z >= 56 && z <= 72) {
          for (let x = axleCrestMinX; x <= axleCrestMaxX; x += 1) {
            for (let y = floorTop + 1; y <= floorTop + 8; y += 1) {
              world.set(x, y, z, crestMat);
            }
          }
        }
        for (let x = tireCrestMinX; x <= tireCrestMaxX; x += 1) {
          for (let y = floorTop + 1; y <= floorTop + 7; y += 1) {
            world.set(x, y, z, crestMat);
          }
        }
      }

      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      const buggy = new Buggy(world, { x: 90.5, y: floorTop + 1, z: 64.5, heading: 0 });
      const tracks = new WheelTracks(world);

      const countCrestAboveFloor = () => {
        let count = 0;
        for (let z = 44; z <= 84; z += 1) {
          for (let x = axleCrestMinX; x <= tireCrestMaxX; x += 1) {
            count += Math.max(0, world.getSurfaceY(x, z) - floorTop);
          }
        }
        return count;
      };

      const initialCrest = countCrestAboveFloor();
      const initialCrestMaterial = world.countMaterial(crestMat);
      // First rest briefly at speed = 0 so weight crushes the soft crest under the rear axle.
      for (let tick = 0; tick < 30; tick += 1) {
        world.step(1 / 60);
        buggy.step(coast, 1 / 60, tracks.onRoll);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      const afterRestCrest = countCrestAboveFloor();

      // Then apply forward throttle from standstill to clear the crest cleanly.
      const startX = buggy.chassis.x;
      for (let tick = 0; tick < 120; tick += 1) {
        world.step(1 / 60);
        buggy.step(forward, 1 / 60, tracks.onRoll);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      settle(world);
      expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);

      return {
        world,
        crushedAtRest: initialCrest - afterRestCrest,
        totalCrushed: initialCrest - countCrestAboveFloor(),
        crestMaterialIntact: world.countMaterial(crestMat) === initialCrestMaterial,
        travel: buggy.chassis.x - startX,
      };
    }

    const grassA = runStandstillCrest(MaterialId.Grass);
    const grassB = runStandstillCrest(MaterialId.Grass);
    const stone = runStandstillCrest(MaterialId.Stone);

    expect(grassA.crushedAtRest).toBeGreaterThan(5);
    expect(grassA.totalCrushed).toBeGreaterThan(30);
    expect(grassA.travel).toBeGreaterThan(35);
    expect(grassA.world.matchesWorld(grassB.world, true)).toBe(true);

    // Stone crests never crush at standstill and block the rear tire cleanly.
    expect(stone.crushedAtRest).toBe(0);
    expect(stone.crestMaterialIntact).toBe(true);
    expect(stone.travel).toBeLessThan(10);
  });
});
