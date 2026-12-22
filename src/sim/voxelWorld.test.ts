import { describe, expect, it } from "vitest";
import { MATERIALS, MaterialId, type MaterialSpec } from "./materials.ts";
import {
  DEFAULT_CHUNK_SIZE,
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "./voxelWorld.ts";

function countMaterial(world: VoxelWorld, material: MaterialId): number {
  return world.countMaterial(material);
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
    expect(world.countMaterial(MaterialId.Empty)).toBe(world.size);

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
    const snapshot = world.snapshot();
    const count = world.activeParticles;
    expect(world.activeChunkCount).toBe(0);
    for (let i = 0; i < 10; i += 1) {
      world.step();
      expect(world.lastStepVisitedChunks).toBe(0);
    }
    expect(world.matchesSnapshot(snapshot, false)).toBe(true);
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
        world,
        activeParticles: world.activeParticles,
        tick: world.tick,
      };
    };

    const runA = run(2026);
    const runB = run(2026);
    const runC = run(9999);
    expect(runA.activeParticles).toBe(runB.activeParticles);
    expect(runA.tick).toBe(runB.tick);
    expect(runA.world.matchesWorld(runB.world, true)).toBe(true);
    expect(runA.world.matchesWorld(runC.world, false)).toBe(false);
  });

  it("dispatches cellular powder, liquid, and solid simulation strictly by MaterialSpec.phase and density", () => {
    const heavyPowder = 11 as MaterialId;
    const lightPowder = 12 as MaterialId;
    const lightLiquid = 13 as MaterialId;
    const denseLiquid = 14 as MaterialId;
    const customSolid = 15 as MaterialId;

    const registry = MATERIALS as Record<number, MaterialSpec>;
    registry[heavyPowder] = {
      id: heavyPowder,
      key: "gravel",
      label: "Gravel",
      shortcut: "",
      phase: "powder",
      density: 2.2,
      hardness: 0.25,
      clodCohesion: 0.1,
      slumpChance: 0,
      tireGrip: 0.6,
      swatch: "#999999",
      palette: [[153, 153, 153]],
    };
    registry[lightPowder] = {
      id: lightPowder,
      key: "sawdust",
      label: "Sawdust",
      shortcut: "",
      phase: "powder",
      density: 0.6,
      hardness: 0.1,
      clodCohesion: 0,
      slumpChance: 0,
      tireGrip: 0.4,
      swatch: "#c8a97e",
      palette: [[200, 169, 126]],
    };
    registry[lightLiquid] = {
      id: lightLiquid,
      key: "oil",
      label: "Oil",
      shortcut: "",
      phase: "liquid",
      density: 0.7,
      hardness: 0.01,
      clodCohesion: 0,
      slumpChance: 0,
      tireGrip: 0,
      swatch: "#4a3b2c",
      palette: [[74, 59, 44]],
    };
    registry[denseLiquid] = {
      id: denseLiquid,
      key: "brine",
      label: "Brine",
      shortcut: "",
      phase: "liquid",
      density: 1.5,
      hardness: 0.03,
      clodCohesion: 0,
      slumpChance: 0,
      tireGrip: 0,
      swatch: "#2c7a8c",
      palette: [[44, 122, 140]],
    };
    registry[customSolid] = {
      id: customSolid,
      key: "loam",
      label: "Loam",
      shortcut: "",
      phase: "solid",
      density: 1.7,
      hardness: 0.35,
      clodCohesion: 1,
      slumpChance: 0.85,
      tireGrip: 0.8,
      swatch: "#5e4632",
      palette: [[94, 70, 50]],
    };

    try {
      // 1. New powder material falls under gravity and piles in 3D without referencing MaterialId.Sand.
      const powderWorld = new VoxelWorld(11, 10, 11, 77);
      for (let z = 0; z < powderWorld.depth; z += 1) {
        for (let x = 0; x < powderWorld.width; x += 1) {
          powderWorld.set(x, 0, z, MaterialId.Stone);
        }
      }
      for (let i = 0; i < 20; i += 1) {
        powderWorld.set(5, 8, 5, heavyPowder);
        powderWorld.step();
      }
      for (let i = 0; i < 30; i += 1) {
        powderWorld.step();
      }
      expect(countMaterial(powderWorld, heavyPowder)).toBe(20);
      expect(powderWorld.get(5, 1, 5)).toBe(heavyPowder);
      expect(powderWorld.get(5, 8, 5)).toBe(MaterialId.Empty);

      // 2. Powder density displacement uses the actual material's density (not hardcoded Sand):
      // heavyPowder (2.2) sinks through Water (1.0), whereas lightPowder (0.6) stays afloat on Water.
      const chimney = new VoxelWorld(7, 7, 5, 123);
      for (let y = 0; y < 6; y += 1) {
        for (let z = 1; z <= 3; z += 1) {
          for (let x = 1; x <= 5; x += 1) {
            const isHeavyCol = x === 2 && z === 2;
            const isLightCol = x === 4 && z === 2;
            if (y === 0 || (!isHeavyCol && !isLightCol)) {
              chimney.set(x, y, z, MaterialId.Stone);
            }
          }
        }
      }
      chimney.set(2, 1, 2, MaterialId.Water);
      chimney.set(2, 2, 2, heavyPowder);
      chimney.set(4, 1, 2, MaterialId.Water);
      chimney.set(4, 2, 2, lightPowder);
      for (let i = 0; i < 6; i += 1) {
        chimney.step();
      }
      expect(chimney.get(2, 1, 2)).toBe(heavyPowder);
      expect(chimney.get(2, 2, 2)).toBe(MaterialId.Water);
      expect(chimney.get(4, 1, 2)).toBe(MaterialId.Water);
      expect(chimney.get(4, 2, 2)).toBe(lightPowder);

      // 3. New liquid material falls, spreads laterally across X/Z, and sinks through lighter liquids.
      const liquidWorld = new VoxelWorld(11, 8, 11, 99);
      for (let z = 0; z < liquidWorld.depth; z += 1) {
        for (let x = 0; x < liquidWorld.width; x += 1) {
          liquidWorld.set(x, 0, z, MaterialId.Stone);
        }
      }
      for (let y = 1; y <= 3; y += 1) {
        liquidWorld.set(5, y, 5, lightLiquid);
        liquidWorld.set(6, y, 5, lightLiquid);
      }
      for (let i = 0; i < 30; i += 1) {
        liquidWorld.step();
      }
      expect(countMaterial(liquidWorld, lightLiquid)).toBe(6);
      expect(liquidWorld.get(5, 3, 5)).toBe(MaterialId.Empty);
      let spreadWidth = 0;
      for (let z = 0; z < liquidWorld.depth; z += 1) {
        for (let x = 0; x < liquidWorld.width; x += 1) {
          if (liquidWorld.get(x, 1, z) === lightLiquid) {
            spreadWidth += 1;
          }
        }
      }
      expect(spreadWidth).toBe(6);

      // Denser liquid (1.5) sinks through lighter liquid (0.7) in a sealed chimney.
      const liquidChimney = new VoxelWorld(5, 7, 5, 55);
      for (let y = 0; y < 6; y += 1) {
        for (let z = 1; z <= 3; z += 1) {
          for (let x = 1; x <= 3; x += 1) {
            if (y === 0 || x !== 2 || z !== 2) {
              liquidChimney.set(x, y, z, MaterialId.Stone);
            }
          }
        }
      }
      liquidChimney.set(2, 1, 2, lightLiquid);
      liquidChimney.set(2, 2, 2, denseLiquid);
      for (let i = 0; i < 6; i += 1) {
        liquidChimney.step();
      }
      expect(liquidChimney.get(2, 1, 2)).toBe(denseLiquid);
      expect(liquidChimney.get(2, 2, 2)).toBe(lightLiquid);

      // 4. New solid material stays static during cellular steps and uses MaterialSpec for impact debris.
      const solidWorld = new VoxelWorld(20, 16, 20, 42);
      for (let y = 0; y <= 6; y += 1) {
        const mat = y === 0 ? MaterialId.Stone : customSolid;
        for (let z = 0; z < solidWorld.depth; z += 1) {
          for (let x = 0; x < solidWorld.width; x += 1) {
            solidWorld.set(x, y, z, mat);
          }
        }
      }
      expect(solidWorld.activeChunkCount).toBe(0);
      const beforeImpact = solidWorld.snapshot();
      solidWorld.step();
      expect(solidWorld.matchesSnapshot(beforeImpact, false)).toBe(true);

      const initialCustomSolid = countMaterial(solidWorld, customSolid);
      solidWorld.applyImpact({ cellX: 10, cellY: 6, cellZ: 10, scale: 4 });
      expect(solidWorld.clodCount).toBeGreaterThan(0);
      for (let i = 0; i < 300 && solidWorld.isSettling; i += 1) {
        solidWorld.step(1 / 60);
      }
      expect(solidWorld.isSettling).toBe(false);
      expect(countMaterial(solidWorld, customSolid)).toBe(initialCustomSolid);
    } finally {
      delete registry[heavyPowder];
      delete registry[lightPowder];
      delete registry[lightLiquid];
      delete registry[denseLiquid];
      delete registry[customSolid];
    }
  });

  it("supports zero-allocation uniform solid chunks, lazy materialization on edit, and empty-chunk collapse", () => {
    const world = new VoxelWorld(32, 32, 32, 42, 16);
    expect(world.isChunkEmpty(0, 0, 0)).toBe(true);
    expect(world.storage.cells[0]).toBeNull();

    world.fillUniformChunk(0, 0, 0, MaterialId.Stone);
    expect(world.isChunkEmpty(0, 0, 0)).toBe(false);
    expect(world.storage.cells[0]).toBeNull();
    expect(world.activeParticles).toBe(16 * 16 * 16);
    expect(world.get(7, 8, 9)).toBe(MaterialId.Stone);
    expect(world.getSurfaceY(7, 9)).toBe(15);
    expect(world.countMaterial(MaterialId.Stone)).toBe(4096);

    // Editing a single voxel inside a uniform chunk materializes only that chunk cleanly.
    world.set(7, 15, 9, MaterialId.Empty);
    expect(world.storage.cells[0]).not.toBeNull();
    expect(world.get(7, 15, 9)).toBe(MaterialId.Empty);
    expect(world.get(7, 14, 9)).toBe(MaterialId.Stone);
    expect(world.getSurfaceY(7, 9)).toBe(14);
    expect(world.activeParticles).toBe(4095);

    // Erasing every voxel in a dense chunk collapses it back to an empty chunk (null buffers).
    const small = new VoxelWorld(8, 8, 8, 7, 8);
    small.set(2, 2, 2, MaterialId.Earth);
    expect(small.storage.cells[0]).not.toBeNull();
    small.set(2, 2, 2, MaterialId.Empty);
    expect(small.isChunkEmpty(0, 0, 0)).toBe(true);
    expect(small.storage.cells[0]).toBeNull();
    expect(small.activeParticles).toBe(0);
  });

  it("matches set() bit-for-bit in fillColumnRange and settles mobile sand across chunk boundaries", () => {
    const fast = new VoxelWorld(24, 24, 24, 0x2468ace1, 8);
    const slow = new VoxelWorld(24, 24, 24, 0x2468ace1, 8);

    for (let z = 0; z < 24; z += 1) {
      for (let x = 0; x < 24; x += 1) {
        fast.fillColumnRange(x, z, 0, 6, MaterialId.Stone);
        fast.fillColumnRange(x, z, 6, 10, MaterialId.Earth);
        fast.fillColumnRange(x, z, 10, 14, x >= 12 ? MaterialId.Sand : MaterialId.Grass);

        for (let y = 0; y < 6; y += 1) slow.set(x, y, z, MaterialId.Stone);
        for (let y = 6; y < 10; y += 1) slow.set(x, y, z, MaterialId.Earth);
        for (let y = 10; y < 14; y += 1) {
          slow.set(x, y, z, x >= 12 ? MaterialId.Sand : MaterialId.Grass);
        }
      }
    }

    expect(fast.matchesWorld(slow, true)).toBe(true);
    expect(fast.activeParticles).toBe(slow.activeParticles);
    expect(fast.dirtyChunkCount).toBe(slow.dirtyChunkCount);
    expect(fast.activeChunkCount).toBe(slow.activeChunkCount);

    // Excavate a hole below the Grass side (immobile only) and below the Sand side (cross-chunk fall).
    fast.paintSphere(4, 10, 12, 2, MaterialId.Empty);
    slow.paintSphere(4, 10, 12, 2, MaterialId.Empty);
    fast.paintSphere(16, 7, 12, 3, MaterialId.Empty);
    slow.paintSphere(16, 7, 12, 3, MaterialId.Empty);

    for (let i = 0; i < 40; i += 1) {
      fast.step();
      slow.step();
    }

    expect(fast.matchesWorld(slow, true)).toBe(true);
    expect(fast.activeParticles).toBe(slow.activeParticles);
    expect(fast.activeChunkCount).toBe(slow.activeChunkCount);
  });

  it("compacts snow across three stages via compactVoxel and deep snowpack overburden while staying loose when shallow", () => {
    // 1. Direct stage-by-stage compaction via compactVoxel conserves particles and updates mobility.
    const direct = new VoxelWorld(8, 8, 8, 55);
    direct.set(3, 1, 3, MaterialId.Snow);
    expect(direct.activeParticles).toBe(1);
    expect(direct.compactVoxel(3, 1, 3)).toBe(true);
    expect(direct.get(3, 1, 3)).toBe(MaterialId.PackedSnow);
    expect(direct.activeParticles).toBe(1);
    expect(direct.compactVoxel(3, 1, 3)).toBe(true);
    expect(direct.get(3, 1, 3)).toBe(MaterialId.Ice);
    expect(direct.activeParticles).toBe(1);
    expect(direct.compactVoxel(3, 1, 3)).toBe(false);
    expect(direct.get(3, 1, 3)).toBe(MaterialId.Ice);

    // 2. Shallow loose snow bed (4 voxels thick) stays loose powder and settles cleanly.
    const shallow = new VoxelWorld(10, 12, 10, 77);
    for (let z = 0; z < 10; z += 1) {
      for (let x = 0; x < 10; x += 1) {
        shallow.fillColumnRange(x, z, 0, 2, MaterialId.Stone);
        shallow.fillColumnRange(x, z, 2, 6, MaterialId.Snow);
      }
    }
    for (let i = 0; i < 30 && shallow.activeChunkCount > 0; i += 1) {
      shallow.step();
    }
    expect(shallow.activeChunkCount).toBe(0);
    expect(countMaterial(shallow, MaterialId.Snow)).toBe(400);
    expect(countMaterial(shallow, MaterialId.PackedSnow)).toBe(0);
    expect(countMaterial(shallow, MaterialId.Ice)).toBe(0);

    // 3. Deep snowpack (14 voxels deep in a contained shaft) self-compacts deterministically into
    //    loose Snow on top, Dense Snow (PackedSnow) in the middle, and Ice at the bottom.
    function runDeepSnowpack() {
      const world = new VoxelWorld(9, 18, 9, 101);
      for (let z = 0; z < 9; z += 1) {
        for (let x = 0; x < 9; x += 1) {
          world.set(x, 0, z, MaterialId.Stone);
          const isWall = x === 0 || x === 8 || z === 0 || z === 8;
          if (isWall) {
            world.fillColumnRange(x, z, 1, 17, MaterialId.Stone);
          } else {
            world.fillColumnRange(x, z, 1, 15, MaterialId.Snow);
          }
        }
      }
      const initialParticles = world.activeParticles;
      for (let i = 0; i < 60 && world.activeChunkCount > 0; i += 1) {
        world.step();
      }
      expect(world.activeChunkCount).toBe(0);
      expect(world.activeParticles).toBe(initialParticles);
      return world;
    }

    const packA = runDeepSnowpack();
    const packB = runDeepSnowpack();
    expect(packA.matchesWorld(packB, true)).toBe(true);

    // Top 5 layers (y=10..14) remain loose Snow; middle layers (y=4..9) compact to PackedSnow;
    // deepest layers (y=1..3) with >= 11 voxels of overburden compact to Ice.
    expect(packA.get(4, 14, 4)).toBe(MaterialId.Snow);
    expect(packA.get(4, 10, 4)).toBe(MaterialId.Snow);
    expect(packA.get(4, 9, 4)).toBe(MaterialId.PackedSnow);
    expect(packA.get(4, 4, 4)).toBe(MaterialId.PackedSnow);
    expect(packA.get(4, 3, 4)).toBe(MaterialId.Ice);
    expect(packA.get(4, 1, 4)).toBe(MaterialId.Ice);
    expect(countMaterial(packA, MaterialId.Snow)).toBeGreaterThan(0);
    expect(countMaterial(packA, MaterialId.PackedSnow)).toBeGreaterThan(0);
    expect(countMaterial(packA, MaterialId.Ice)).toBeGreaterThan(0);

    // 4. Loose Snow is lighter than Water so it rests atop water instead of sinking like Sand.
    const pool = new VoxelWorld(7, 8, 7, 19);
    for (let z = 0; z < 7; z += 1) {
      for (let x = 0; x < 7; x += 1) {
        pool.set(x, 0, z, MaterialId.Stone);
        pool.set(x, 1, z, MaterialId.Water);
        pool.set(x, 2, z, MaterialId.Water);
      }
    }
    pool.set(3, 5, 3, MaterialId.Snow);
    for (let i = 0; i < 30; i += 1) {
      pool.step();
    }
    expect(pool.get(3, 3, 3)).toBe(MaterialId.Snow);
    expect(pool.get(3, 2, 3)).toBe(MaterialId.Water);
  });

  it("keeps O(1) surface heightmap exact across set, fillColumnRange, cellular swaps, and clear", () => {
    const world = new VoxelWorld(8, 12, 8, 55);
    expect(world.getSurfaceY(2, 3)).toBe(-1);

    // Build a 3x3 flat floor at y=0..4 so falling Sand lands cleanly at (2, 4, 3).
    for (let z = 1; z <= 5; z += 1) {
      for (let x = 0; x <= 4; x += 1) {
        world.fillColumnRange(x, z, 0, 5, MaterialId.Earth);
      }
    }
    expect(world.getSurfaceY(2, 3)).toBe(4);

    // Clearing the top voxel updates the heightmap downward to the next occupied voxel.
    world.set(2, 4, 3, MaterialId.Empty);
    expect(world.getSurfaceY(2, 3)).toBe(3);

    // Placing a falling Sand grain above raises surfaceY immediately and tracks its fall.
    world.set(2, 10, 3, MaterialId.Sand);
    expect(world.getSurfaceY(2, 3)).toBe(10);
    for (let i = 0; i < 12; i += 1) {
      world.step();
    }
    expect(world.getSurfaceY(2, 3)).toBe(4);
    expect(world.get(2, 4, 3)).toBe(MaterialId.Sand);

    // Verify O(1) heightmap matches brute-force scan across every column in the world.
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        let expected = -1;
        for (let y = world.height - 1; y >= 0; y -= 1) {
          if (world.get(x, y, z) !== MaterialId.Empty) {
            expected = y;
            break;
          }
        }
        expect(world.getSurfaceY(x, z)).toBe(expected);
      }
    }

    // Clearing resets all surface heights to -1 cleanly.
    world.clear();
    expect(world.getSurfaceY(2, 3)).toBe(-1);
  });

  it("settles sand across 32x32x32 X/Y/Z/corner chunk boundaries, compacts snow across a Y seam, and handles dynamic liquid transitions", () => {
    // 1. Sand column straddling the (x=31|32, y=31|32, z=31|32) 8-chunk corner in a chunkSize=32 world.
    const world = new VoxelWorld(64, 64, 64, 31415, 32);
    for (let z = 24; z <= 39; z += 1) {
      for (let x = 24; x <= 39; x += 1) {
        world.fillColumnRange(x, z, 0, 29, MaterialId.Stone);
      }
    }
    const sandTotal = 160;
    for (let i = 0; i < sandTotal; i += 1) {
      // Alternate drops directly across the x=31|32 and z=31|32 seams above y=32.
      world.set(31 + (i & 1), 35, 31 + ((i >> 1) & 1), MaterialId.Sand);
      world.step();
    }
    for (let i = 0; i < 120 && world.activeChunkCount > 0; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    expect(countMaterial(world, MaterialId.Sand)).toBe(sandTotal);

    // Sand must have crossed into all four XZ quadrants around (31|32, 31|32) and down across y=32.
    let q00 = 0;
    let q10 = 0;
    let q01 = 0;
    let q11 = 0;
    for (let y = 29; y < 38; y += 1) {
      for (let z = 24; z <= 39; z += 1) {
        for (let x = 24; x <= 39; x += 1) {
          if (world.get(x, y, z) !== MaterialId.Sand) continue;
          if (x < 32 && z < 32) q00 += 1;
          else if (x >= 32 && z < 32) q10 += 1;
          else if (x < 32 && z >= 32) q01 += 1;
          else q11 += 1;
        }
      }
    }
    expect(q00).toBeGreaterThan(20);
    expect(q10).toBeGreaterThan(20);
    expect(q01).toBeGreaterThan(20);
    expect(q11).toBeGreaterThan(20);

    // Excavating beneath the chunk-corner pile wakes the neighbor chunks across X/Y/Z and settles cleanly.
    world.set(31, 29, 31, MaterialId.Empty);
    world.set(32, 29, 32, MaterialId.Empty);
    for (let i = 0; i < 80 && world.activeChunkCount > 0; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    expect(countMaterial(world, MaterialId.Sand)).toBe(sandTotal - 2);

    // 2. Deep snowpack straddling the y = 31 | 32 chunk boundary compacts across the seam.
    const snowWorld = new VoxelWorld(64, 64, 64, 2718, 32);
    for (let z = 29; z <= 34; z += 1) {
      for (let x = 29; x <= 34; x += 1) {
        snowWorld.fillColumnRange(x, z, 0, 26, MaterialId.Stone);
        const wall = x === 29 || x === 34 || z === 29 || z === 34;
        if (wall) {
          snowWorld.fillColumnRange(x, z, 26, 44, MaterialId.Stone);
        } else {
          snowWorld.fillColumnRange(x, z, 26, 40, MaterialId.Snow);
        }
      }
    }
    const snowParticles = snowWorld.activeParticles;
    for (let i = 0; i < 80 && snowWorld.activeChunkCount > 0; i += 1) {
      snowWorld.step();
    }
    expect(snowWorld.activeChunkCount).toBe(0);
    expect(snowWorld.activeParticles).toBe(snowParticles);
    expect(snowWorld.get(31, 39, 31)).toBe(MaterialId.Snow);
    expect(snowWorld.get(31, 32, 31)).toBe(MaterialId.PackedSnow);
    expect(snowWorld.get(31, 31, 31)).toBe(MaterialId.PackedSnow);
    expect(snowWorld.get(31, 26, 31)).toBe(MaterialId.Ice);

    // 3. Adding water to a previously liquid-free world enables sand-through-water sinking,
    //    and removing all water restores normal liquid-free powder settling.
    const poolWorld = new VoxelWorld(64, 32, 64, 9001, 32);
    for (let y = 0; y < 8; y += 1) {
      for (let z = 30; z <= 32; z += 1) {
        for (let x = 30; x <= 32; x += 1) {
          if (y === 0 || x !== 31 || z !== 31) {
            poolWorld.set(x, y, z, MaterialId.Stone);
          }
        }
      }
    }
    expect(poolWorld.hasLiquidVoxels).toBe(false);
    poolWorld.set(31, 4, 31, MaterialId.Sand);
    for (let i = 0; i < 10; i += 1) poolWorld.step();
    expect(poolWorld.get(31, 1, 31)).toBe(MaterialId.Sand);

    poolWorld.set(31, 2, 31, MaterialId.Water);
    poolWorld.set(31, 3, 31, MaterialId.Water);
    poolWorld.set(31, 4, 31, MaterialId.Sand);
    expect(poolWorld.hasLiquidVoxels).toBe(true);
    for (let i = 0; i < 10; i += 1) poolWorld.step();
    expect(poolWorld.get(31, 2, 31)).toBe(MaterialId.Sand);
    expect(poolWorld.get(31, 3, 31)).toBe(MaterialId.Water);
    expect(poolWorld.get(31, 4, 31)).toBe(MaterialId.Water);

    poolWorld.set(31, 3, 31, MaterialId.Empty);
    poolWorld.set(31, 4, 31, MaterialId.Empty);
    expect(poolWorld.hasLiquidVoxels).toBe(false);
    poolWorld.set(31, 6, 31, MaterialId.Sand);
    for (let i = 0; i < 10; i += 1) poolWorld.step();
    expect(poolWorld.get(31, 3, 31)).toBe(MaterialId.Sand);
  });
});
