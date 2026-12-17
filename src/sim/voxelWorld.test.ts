import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import {
  DEFAULT_CHUNK_SIZE,
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "./voxelWorld.ts";

function countMaterial(world: VoxelWorld, material: MaterialId): number {
  let count = 0;
  for (let i = 0; i < world.cells.length; i += 1) {
    if (world.cells[i] === material) {
      count += 1;
    }
  }
  return count;
}

describe("VoxelWorld", () => {
  it("constructs with sensible defaults and validates dimensions and chunkSize", () => {
    const world = new VoxelWorld();
    expect(world.width).toBe(DEFAULT_VOXEL_WORLD_WIDTH);
    expect(world.height).toBe(DEFAULT_VOXEL_WORLD_HEIGHT);
    expect(world.depth).toBe(DEFAULT_VOXEL_WORLD_DEPTH);
    expect(world.chunkSize).toBe(DEFAULT_CHUNK_SIZE);
    expect(world.size).toBe(
      DEFAULT_VOXEL_WORLD_WIDTH * DEFAULT_VOXEL_WORLD_HEIGHT * DEFAULT_VOXEL_WORLD_DEPTH,
    );
    expect(world.cells.length).toBe(world.size);
    expect(world.shades.length).toBe(world.size);

    expect(() => new VoxelWorld(0, 8, 8)).toThrow(RangeError);
    expect(() => new VoxelWorld(8, -1, 8)).toThrow(RangeError);
    expect(() => new VoxelWorld(8, 8, 2.5)).toThrow(RangeError);
    expect(() => new VoxelWorld(8, 8, 8, 1, 0)).toThrow(RangeError);
    expect(() => new VoxelWorld(8, 8, 8, 1, 1.5)).toThrow(RangeError);
  });

  it("enforces bounds, indexing, and out-of-bounds Stone containment semantics", () => {
    const world = new VoxelWorld(6, 5, 4, 42);
    const seen = new Set<number>();
    for (let y = 0; y < world.height; y += 1) {
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          expect(world.inBounds(x, y, z)).toBe(true);
          const idx = world.indexOf(x, y, z);
          expect(idx).toBeGreaterThanOrEqual(0);
          expect(idx).toBeLessThan(world.size);
          seen.add(idx);
        }
      }
    }
    expect(seen.size).toBe(world.size);

    // Out-of-bounds get() returns Stone for cellular containment, while inBounds() is false.
    expect(world.inBounds(-1, 0, 0)).toBe(false);
    expect(world.inBounds(6, 0, 0)).toBe(false);
    expect(world.inBounds(0, -1, 0)).toBe(false);
    expect(world.inBounds(0, 5, 0)).toBe(false);
    expect(world.inBounds(0, 0, -1)).toBe(false);
    expect(world.inBounds(0, 0, 4)).toBe(false);

    expect(world.get(-1, 0, 0)).toBe(MaterialId.Stone);
    expect(world.get(0, 5, 0)).toBe(MaterialId.Stone);
    expect(world.get(0, 0, 4)).toBe(MaterialId.Stone);
    expect(world.getShade(-1, 0, 0)).toBe(0);

    // Out-of-bounds set() is a no-op.
    world.set(-1, 0, 0, MaterialId.Sand);
    expect(world.activeParticles).toBe(0);
  });

  it("tracks activeParticles and gridParticles accurately across set, sphere, stroke, and clear", () => {
    const world = new VoxelWorld(16, 16, 16, 42);
    expect(world.activeParticles).toBe(0);
    expect(world.gridParticles).toBe(0);

    world.set(4, 5, 6, MaterialId.Sand);
    world.set(4, 5, 6, MaterialId.Sand);
    expect(world.activeParticles).toBe(1);
    expect(world.gridParticles).toBe(1);

    world.set(4, 5, 6, MaterialId.Stone);
    expect(world.activeParticles).toBe(1);
    expect(world.get(4, 5, 6)).toBe(MaterialId.Stone);

    // Non-empty paintSphere must not overwrite existing Stone, only fill Empty voxels.
    world.paintSphere(4, 5, 6, 2, MaterialId.Water);
    expect(world.get(4, 5, 6)).toBe(MaterialId.Stone);
    expect(world.get(6, 5, 6)).toBe(MaterialId.Water);
    expect(world.get(4, 7, 6)).toBe(MaterialId.Water);
    expect(world.get(4, 5, 8)).toBe(MaterialId.Water);
    // Corner at distance sqrt(12) > 2 should remain Empty.
    expect(world.get(6, 7, 8)).toBe(MaterialId.Empty);
    expect(world.activeParticles).toBe(
      countMaterial(world, MaterialId.Stone) + countMaterial(world, MaterialId.Water),
    );

    // Erase sphere removes occupied voxels including Stone.
    world.paintSphere(4, 5, 6, 1, MaterialId.Empty);
    expect(world.get(4, 5, 6)).toBe(MaterialId.Empty);
    expect(world.activeParticles).toBe(countMaterial(world, MaterialId.Water));

    // Continuous 3D stroke fills along a diagonal path in X, Y, Z.
    world.clear();
    expect(world.activeParticles).toBe(0);
    expect(world.tick).toBe(0);

    world.paintStroke(2, 2, 2, 10, 8, 12, 0, MaterialId.Stone);
    expect(world.get(2, 2, 2)).toBe(MaterialId.Stone);
    expect(world.get(6, 5, 7)).toBe(MaterialId.Stone);
    expect(world.get(10, 8, 12)).toBe(MaterialId.Stone);
    expect(world.activeParticles).toBe(countMaterial(world, MaterialId.Stone));
  });

  it("seeds natural stratified 3D terrain with organic relief and undulating strata", () => {
    const world = new VoxelWorld(32, 28, 32, 1337);
    world.seedTerrain();

    const surfaceHeights = new Set<number>();
    const stoneTops = new Set<number>();
    const clayTops = new Set<number>();
    const earthTops = new Set<number>();

    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const topY = world.getSurfaceY(x, z);
        expect(topY).toBeGreaterThanOrEqual(3);
        expect(topY).toBeLessThan(world.height - 1);
        surfaceHeights.add(topY);

        // Verify contiguous bottom-to-top geological strata: Stone -> Clay -> Earth -> Grass.
        const order: MaterialId[] = [];
        let stoneTop = 0;
        let clayTop = 0;
        let earthTop = 0;
        for (let y = 0; y <= topY; y += 1) {
          const mat = world.get(x, y, z);
          if (order[order.length - 1] !== mat) {
            order.push(mat);
          }
          if (mat === MaterialId.Stone) stoneTop = y + 1;
          if (mat === MaterialId.Clay) clayTop = y + 1;
          if (mat === MaterialId.Earth) earthTop = y + 1;
        }
        expect(order).toEqual([
          MaterialId.Stone,
          MaterialId.Clay,
          MaterialId.Earth,
          MaterialId.Grass,
        ]);
        // Sky above surface must be Empty.
        expect(world.get(x, topY + 1, z)).toBe(MaterialId.Empty);

        stoneTops.add(stoneTop);
        clayTops.add(clayTop);
        earthTops.add(earthTop);
      }
    }

    // Terrain must have organic relief and undulating strata rather than a flat slab.
    expect(surfaceHeights.size).toBeGreaterThanOrEqual(3);
    expect(stoneTops.size).toBeGreaterThanOrEqual(2);
    expect(clayTops.size).toBeGreaterThanOrEqual(2);
    expect(earthTops.size).toBeGreaterThanOrEqual(2);

    // Seeded solid terrain should remain stable and quiescent when stepped.
    const snapshot = world.cells.slice();
    const count = world.activeParticles;
    expect(world.activeChunkCount).toBe(0);
    for (let i = 0; i < 10; i += 1) {
      world.step();
      expect(world.lastStepVisitedChunks).toBe(0);
    }
    expect(world.cells).toEqual(snapshot);
    expect(world.activeParticles).toBe(count);
  });

  it("drops sand under gravity and slides it into a 3D conical pile across X, Z, and diagonals", () => {
    const world = new VoxelWorld(17, 16, 17, 77);
    // Solid floor at y = 0.
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
      }
    }

    // Drop a steady stream of sand grains from the center column.
    const center = 8;
    const totalSand = 80;
    for (let i = 0; i < totalSand; i += 1) {
      world.set(center, 14, center, MaterialId.Sand);
      world.step();
    }
    for (let i = 0; i < 60; i += 1) {
      world.step();
    }

    expect(countMaterial(world, MaterialId.Sand)).toBe(totalSand);

    let minX = world.width;
    let maxX = -1;
    let minZ = world.depth;
    let maxZ = -1;
    let diagonalBaseCount = 0;

    for (let y = 1; y < world.height; y += 1) {
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          if (world.get(x, y, z) === MaterialId.Sand) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
            if (y === 1 && x !== center && z !== center) {
              diagonalBaseCount += 1;
            }
          }
        }
      }
    }

    // Pile spreads outward along both X and Z axes and fills diagonal base quadrants.
    expect(minX).toBeLessThan(center - 1);
    expect(maxX).toBeGreaterThan(center + 1);
    expect(minZ).toBeLessThan(center - 1);
    expect(maxZ).toBeGreaterThan(center + 1);
    expect(diagonalBaseCount).toBeGreaterThan(4);

    // Center peak is taller than the outer base.
    const peakHeight = world.getSurfaceY(center, center);
    const edgeHeight = world.getSurfaceY(maxX, center);
    expect(peakHeight).toBeGreaterThan(edgeHeight);
  });

  it("sinks dense sand through water via 3D density displacement", () => {
    const world = new VoxelWorld(5, 7, 5, 123);
    // Build a 1x1 stone chimney at (2, y, 2) with a stone floor at y = 0.
    for (let y = 0; y < 6; y += 1) {
      for (let z = 1; z <= 3; z += 1) {
        for (let x = 1; x <= 3; x += 1) {
          if (y === 0 || x !== 2 || z !== 2) {
            world.set(x, y, z, MaterialId.Stone);
          }
        }
      }
    }

    world.set(2, 1, 2, MaterialId.Water);
    world.set(2, 2, 2, MaterialId.Water);
    world.set(2, 3, 2, MaterialId.Sand);

    for (let i = 0; i < 6; i += 1) {
      world.step();
    }

    expect(world.get(2, 1, 2)).toBe(MaterialId.Sand);
    expect(world.get(2, 2, 2)).toBe(MaterialId.Water);
    expect(world.get(2, 3, 2)).toBe(MaterialId.Water);
    expect(countMaterial(world, MaterialId.Sand)).toBe(1);
    expect(countMaterial(world, MaterialId.Water)).toBe(2);
  });

  it("spreads and levels water laterally across both X and Z axes on a flat surface", () => {
    const world = new VoxelWorld(13, 8, 13, 99);
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
      }
    }

    // Stack a 3x3 column of water 3 voxels tall in the center.
    for (let y = 1; y <= 3; y += 1) {
      for (let z = 5; z <= 7; z += 1) {
        for (let x = 5; x <= 7; x += 1) {
          world.set(x, y, z, MaterialId.Water);
        }
      }
    }
    const initialWater = countMaterial(world, MaterialId.Water);
    expect(initialWater).toBe(27);

    for (let i = 0; i < 40; i += 1) {
      world.step();
    }

    expect(countMaterial(world, MaterialId.Water)).toBe(initialWater);

    let minX = world.width;
    let maxX = -1;
    let minZ = world.depth;
    let maxZ = -1;
    let floorWater = 0;

    for (let y = 1; y < world.height; y += 1) {
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          if (world.get(x, y, z) === MaterialId.Water) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (z < minZ) minZ = z;
            if (z > maxZ) maxZ = z;
            if (y === 1) {
              floorWater += 1;
            }
          }
        }
      }
    }

    // Water levels down onto y = 1 and spreads wide across both X and Z axes.
    expect(floorWater).toBe(initialWater);
    expect(maxX - minX).toBeGreaterThanOrEqual(6);
    expect(maxZ - minZ).toBeGreaterThanOrEqual(6);
    expect(world.get(6, 2, 6)).toBe(MaterialId.Empty);
  });

  it("flows water around terrain features and pours cleanly into depressions", () => {
    const world = new VoxelWorld(13, 8, 13, 101);
    // Flat stone platform at y = 2, with a depression basin at x = 9..11, z = 5..7.
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
        const inPit = x >= 9 && x <= 11 && z >= 5 && z <= 7;
        if (!inPit) {
          world.set(x, 1, z, MaterialId.Stone);
          world.set(x, 2, z, MaterialId.Stone);
        }
      }
    }

    // Place a small stone pillar obstacle between source and pit.
    world.set(8, 3, 6, MaterialId.Stone);
    world.set(8, 4, 6, MaterialId.Stone);

    for (let y = 3; y <= 6; y += 1) {
      world.set(6, y, 6, MaterialId.Water);
      world.set(7, y, 6, MaterialId.Water);
    }
    const initialWater = countMaterial(world, MaterialId.Water);

    for (let i = 0; i < 45; i += 1) {
      world.step();
    }

    expect(countMaterial(world, MaterialId.Water)).toBe(initialWater);

    let waterInPit = 0;
    for (let y = 1; y <= 2; y += 1) {
      for (let z = 5; z <= 7; z += 1) {
        for (let x = 9; x <= 11; x += 1) {
          if (world.get(x, y, z) === MaterialId.Water) {
            waterInPit += 1;
          }
        }
      }
    }

    expect(waterInPit).toBeGreaterThan(0);
    expect(world.get(6, 6, 6)).toBe(MaterialId.Empty);
  });

  it("tracks dirty chunks including boundary neighbors and skips quiescent chunks during step()", () => {
    const world = new VoxelWorld(24, 24, 24, 55, 8);
    expect(world.chunksX).toBe(3);
    expect(world.chunksY).toBe(3);
    expect(world.chunksZ).toBe(3);
    expect(world.chunkCount).toBe(27);
    expect(world.dirtyChunkCount).toBe(0);

    // Interior voxel edit marks only its owning chunk (1, 1, 1).
    world.set(12, 12, 12, MaterialId.Stone);
    expect(world.dirtyChunkCount).toBe(1);
    expect(world.isChunkDirty(1, 1, 1)).toBe(true);
    expect(world.isChunkDirty(0, 1, 1)).toBe(false);

    const consumed: number[] = [];
    const consumedCount = world.consumeDirtyChunks((_cx, _cy, _cz, idx) => {
      consumed.push(idx);
    });
    expect(consumedCount).toBe(1);
    expect(consumed).toEqual([world.chunkIndexOf(1, 1, 1)]);
    expect(world.dirtyChunkCount).toBe(0);

    // Boundary voxel at (8, 8, 8) sits on the min faces of chunk (1, 1, 1),
    // so it must mark (1, 1, 1) plus neighbors (0, 1, 1), (1, 0, 1), and (1, 1, 0).
    world.set(8, 8, 8, MaterialId.Stone);
    expect(world.isChunkDirty(1, 1, 1)).toBe(true);
    expect(world.isChunkDirty(0, 1, 1)).toBe(true);
    expect(world.isChunkDirty(1, 0, 1)).toBe(true);
    expect(world.isChunkDirty(1, 1, 0)).toBe(true);
    expect(world.dirtyChunkCount).toBe(4);
    world.clearDirtyChunks();
    expect(world.dirtyChunkCount).toBe(0);

    // Active chunk tracking: drop a single sand grain across a Y chunk boundary (y = 9 -> 0).
    world.clear();
    world.clearDirtyChunks();
    world.set(12, 9, 12, MaterialId.Sand);
    expect(world.activeChunkCount).toBeGreaterThan(0);
    expect(world.activeChunkCount).toBeLessThan(world.chunkCount);

    for (let i = 0; i < 15; i += 1) {
      world.step();
      expect(world.lastStepVisitedChunks).toBeLessThan(world.chunkCount);
    }

    // Sand should have crossed the y = 8 chunk boundary and landed at y = 0.
    expect(world.get(12, 0, 12)).toBe(MaterialId.Sand);
    expect(world.get(12, 9, 12)).toBe(MaterialId.Empty);

    // Once settled, active chunks drop to zero and step() visits zero chunks.
    world.step();
    expect(world.activeChunkCount).toBe(0);
    world.step();
    expect(world.lastStepVisitedChunks).toBe(0);
  });

  it("produces identical results for identical seeds across terrain, edits, and simulation", () => {
    const run = (seed: number) => {
      const world = new VoxelWorld(24, 20, 24, seed, 8);
      world.seedTerrain();
      world.paintSphere(12, 17, 12, 2, MaterialId.Sand);
      world.paintSphere(8, 16, 10, 2, MaterialId.Water);
      world.paintSphere(12, 10, 12, 2, MaterialId.Empty);
      for (let i = 0; i < 25; i += 1) {
        world.step();
      }
      return {
        cells: Array.from(world.cells),
        shades: Array.from(world.shades),
        activeParticles: world.activeParticles,
        tick: world.tick,
      };
    };

    expect(run(2026)).toEqual(run(2026));
    expect(run(2026).cells).not.toEqual(run(9999).cells);
  });
});
