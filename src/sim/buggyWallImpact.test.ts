import { describe, expect, it } from "vitest";
import { Buggy, type DrivingCommand } from "./buggy.ts";
import { BuggyWallImpact, wallFractureSpeedForHardness } from "./buggyWallImpact.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";

const COAST: DrivingCommand = { throttle: 0, brake: 0, steer: 0 };

function createWallArena(
  wallMaterial: MaterialId,
  options: {
    readonly thickness?: number;
    readonly height?: number;
    readonly minZ?: number;
    readonly maxZ?: number;
    readonly wallMinX?: number;
    readonly seed?: number;
  } = {},
) {
  const width = 220;
  const height = 32;
  const depth = 160;
  const floorTop = 8;
  const wallMinX = options.wallMinX ?? 120;
  const thickness = options.thickness ?? 6;
  const wallHeight = options.height ?? 14;
  const minZ = options.minZ ?? 40;
  const maxZ = options.maxZ ?? 120;
  const world = new VoxelWorld(width, height, depth, options.seed ?? 0x517cc1b7, 16);

  for (let z = 0; z < depth; z += 1) {
    for (let x = 0; x < width; x += 1) {
      for (let y = 0; y < floorTop; y += 1) {
        world.set(x, y, z, y === floorTop - 1 ? MaterialId.Grass : MaterialId.Stone);
      }
    }
  }

  for (let y = floorTop; y < floorTop + wallHeight; y += 1) {
    for (let z = minZ; z < maxZ; z += 1) {
      for (let x = wallMinX; x < wallMinX + thickness; x += 1) {
        world.set(x, y, z, wallMaterial);
      }
    }
  }

  const wall = {
    minX: wallMinX,
    maxX: wallMinX + thickness,
    minZ,
    maxZ,
    baseY: floorTop,
    topY: floorTop + wallHeight,
  };

  function countWallVoxels(): number {
    let count = 0;
    for (let y = wall.baseY; y < wall.topY; y += 1) {
      for (let z = wall.minZ; z < wall.maxZ; z += 1) {
        for (let x = wall.minX; x < wall.maxX; x += 1) {
          if (world.get(x, y, z) !== MaterialId.Empty) {
            count += 1;
          }
        }
      }
    }
    return count;
  }

  return { world, floorTop, wall, countWallVoxels };
}

describe("BuggyWallImpact", () => {
  it("blocks gentle impacts below fracture threshold, dents at medium speed, and blasts through at high speed with exact voxel conservation", () => {
    // 1. Slow bump below Clay fracture speed stops cleanly with zero broken bricks.
    const slow = createWallArena(MaterialId.Clay);
    const slowBuggy = new Buggy(slow.world, {
      x: slow.wall.minX - 42,
      y: slow.floorTop,
      z: 80,
      heading: 0,
    });
    const slowImpact = new BuggyWallImpact(slow.world);
    const clayThreshold = wallFractureSpeedForHardness(MATERIALS[MaterialId.Clay].hardness);
    slowBuggy.speed = clayThreshold - 12;
    const slowBefore = slow.countWallVoxels();
    for (let t = 0; t < 40; t += 1) {
      slow.world.step(1 / 60);
      slowBuggy.step(COAST, 1 / 60, undefined, slowImpact.onWallImpact);
    }
    expect(slow.countWallVoxels()).toBe(slowBefore);
    expect(slowBuggy.wheels[0].x).toBeLessThan(slow.wall.minX);
    expect(slowBuggy.speed).toBe(0);

    // 2. Medium ram cracks into the wall, launches flying debris, and stops before exiting; a second ram completes the breach.
    const med = createWallArena(MaterialId.Clay);
    const medTotal = med.world.gridParticles;
    const medBuggy = new Buggy(med.world, {
      x: med.wall.minX - 42,
      y: med.floorTop,
      z: 80,
      heading: 0,
    });
    const medImpact = new BuggyWallImpact(med.world);
    const medBefore = med.countWallVoxels();
    medBuggy.speed = 60;
    for (let t = 0; t < 40; t += 1) {
      med.world.step(1 / 60);
      medBuggy.step(COAST, 1 / 60, undefined, medImpact.onWallImpact);
    }
    const medAfterFirst = med.countWallVoxels();
    expect(medBefore - medAfterFirst).toBeGreaterThan(200);
    expect(medBuggy.wheels[0].x).toBeLessThan(med.wall.maxX);
    expect(
      med.world.gridParticles + med.world.airborneVoxelCount + med.world.exitedDebrisVoxelCount,
    ).toBe(medTotal);

    // Second ram punches through the weakened breach.
    medBuggy.speed = 90;
    for (let t = 0; t < 60; t += 1) {
      med.world.step(1 / 60);
      medBuggy.step(COAST, 1 / 60, undefined, medImpact.onWallImpact);
    }
    expect(med.countWallVoxels()).toBeLessThan(medAfterFirst);
    expect(medBuggy.wheels[0].x).toBeGreaterThan(med.wall.maxX);

    // 3. High-speed ram blasts clean through in one hit, slows realistically, launches 3D clods/ejecta/dust, and leaves floor intact.
    const fast = createWallArena(MaterialId.Clay);
    const fastTotal = fast.world.gridParticles;
    const fastBuggy = new Buggy(fast.world, {
      x: fast.wall.minX - 42,
      y: fast.floorTop,
      z: 80,
      heading: 0,
    });
    const fastImpact = new BuggyWallImpact(fast.world);
    const fastBefore = fast.countWallVoxels();
    fastBuggy.speed = 120;
    let maxClods = 0;
    let maxEjecta = 0;
    let maxDust = 0;
    for (let t = 0; t < 45; t += 1) {
      fast.world.step(1 / 60);
      fastBuggy.step(COAST, 1 / 60, undefined, fastImpact.onWallImpact);
      maxClods = Math.max(maxClods, fast.world.clodCount);
      maxEjecta = Math.max(maxEjecta, fast.world.ejectaCount);
      maxDust = Math.max(maxDust, fast.world.dustCount);
    }
    expect(fastBuggy.wheels[0].x).toBeGreaterThan(fast.wall.maxX + 10);
    expect(fastBuggy.speed).toBeGreaterThan(25);
    expect(fastBuggy.speed).toBeLessThan(110);
    expect(fastBefore - fast.countWallVoxels()).toBeGreaterThan(2000);
    expect(maxClods).toBeGreaterThan(20);
    expect(maxEjecta).toBeGreaterThan(20);
    expect(maxDust).toBeGreaterThan(20);
    expect(
      fast.world.gridParticles + fast.world.airborneVoxelCount + fast.world.exitedDebrisVoxelCount,
    ).toBe(fastTotal);
    // Floor underneath the breach remains intact Grass.
    for (let x = fast.wall.minX; x < fast.wall.maxX; x += 1) {
      expect(fast.world.get(x, fast.floorTop - 1, 80)).toBe(MaterialId.Grass);
    }
  });

  it("scales resistance with material hardness and never fractures unyielding Stone walls", () => {
    // Softer Earth wall loses less momentum than a sturdy Clay wall at equal impact speed.
    const earth = createWallArena(MaterialId.Earth);
    const clay = createWallArena(MaterialId.Clay);
    const earthBuggy = new Buggy(earth.world, {
      x: earth.wall.minX - 42,
      y: earth.floorTop,
      z: 80,
      heading: 0,
    });
    const clayBuggy = new Buggy(clay.world, {
      x: clay.wall.minX - 42,
      y: clay.floorTop,
      z: 80,
      heading: 0,
    });
    const earthImpact = new BuggyWallImpact(earth.world);
    const clayImpact = new BuggyWallImpact(clay.world);
    earthBuggy.speed = 115;
    clayBuggy.speed = 115;
    for (let t = 0; t < 40; t += 1) {
      earth.world.step(1 / 60);
      clay.world.step(1 / 60);
      earthBuggy.step(COAST, 1 / 60, undefined, earthImpact.onWallImpact);
      clayBuggy.step(COAST, 1 / 60, undefined, clayImpact.onWallImpact);
    }
    expect(earthBuggy.wheels[0].x).toBeGreaterThan(earth.wall.maxX);
    expect(clayBuggy.wheels[0].x).toBeGreaterThan(clay.wall.maxX);
    expect(earthBuggy.speed).toBeGreaterThan(clayBuggy.speed);

    // Unyielding Stone wall never shatters even at extreme impact speed.
    const stone = createWallArena(MaterialId.Stone);
    const stoneBuggy = new Buggy(stone.world, {
      x: stone.wall.minX - 42,
      y: stone.floorTop,
      z: 80,
      heading: 0,
    });
    const stoneImpact = new BuggyWallImpact(stone.world);
    const stoneBefore = stone.countWallVoxels();
    stoneBuggy.speed = 175;
    for (let t = 0; t < 40; t += 1) {
      stone.world.step(1 / 60);
      stoneBuggy.step(COAST, 1 / 60, undefined, stoneImpact.onWallImpact);
    }
    expect(stone.countWallVoxels()).toBe(stoneBefore);
    expect(stoneBuggy.wheels[0].x).toBeLessThan(stone.wall.minX);
    expect(stoneBuggy.speed).toBe(0);
  });

  it("supports reversing through walls, narrow pillar center-bumper impacts, and deterministic replay", () => {
    function runReverseSmash() {
      const arena = createWallArena(MaterialId.Earth, { thickness: 4, minZ: 74, maxZ: 86 });
      const buggy = new Buggy(arena.world, {
        x: arena.wall.maxX + 42,
        y: arena.floorTop,
        z: 80,
        heading: 0,
      });
      const impact = new BuggyWallImpact(arena.world);
      buggy.speed = -95;
      for (let t = 0; t < 40; t += 1) {
        arena.world.step(1 / 60);
        buggy.step(COAST, 1 / 60, undefined, impact.onWallImpact);
      }
      return { arena, buggy };
    }

    const runA = runReverseSmash();
    const runB = runReverseSmash();

    // Narrow 12-voxel pillar directly between the wheels was struck and shattered by the rear bumper.
    expect(runA.buggy.wheels[2].x).toBeLessThan(runA.arena.wall.minX);
    expect(runA.arena.countWallVoxels()).toBe(0);

    // Bit-for-bit deterministic replay across identical seeds and commands.
    expect(runA.buggy.chassis).toEqual(runB.buggy.chassis);
    expect(runA.buggy.speed).toBe(runB.buggy.speed);
    expect(runA.arena.world.matchesWorld(runB.arena.world, false)).toBe(true);
  });
});
