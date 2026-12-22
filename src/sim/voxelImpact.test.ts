import { describe, expect, it } from "vitest";
import { MATERIALS, MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";

/** Build a layered 3D slab from `y = 0 .. surfaceY` with Grass -> Earth -> Clay -> Stone top-down. */
function layeredSlab3D(width = 40, height = 36, depth = 40, surfaceY = 16, seed = 42): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, seed);
  const topDown = [
    MaterialId.Grass,
    MaterialId.Earth,
    MaterialId.Earth,
    MaterialId.Clay,
    MaterialId.Clay,
  ];
  for (let y = 0; y <= surfaceY; y += 1) {
    const depthFromSurface = surfaceY - y;
    const mat = topDown[depthFromSurface] ?? MaterialId.Stone;
    for (let z = 0; z < depth; z += 1) {
      for (let x = 0; x < width; x += 1) {
        world.set(x, y, z, mat);
      }
    }
  }
  return world;
}

/**
 * Exact material + shade inventory across the 3D voxel grid, airborne single-voxel sprays,
 * and every constituent voxel inside airborne tumbling multi-voxel clods.
 */
function inventory3D(world: VoxelWorld): Map<number, number> {
  const counts = new Map<number, number>();
  let occupied = 0;

  for (let y = 0; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const mat = world.getCell(x, y, z);
        const shade = world.getShade(x, y, z);
        if (shade >= MATERIALS[mat].palette.length) {
          throw new Error(`Invalid grid shade ${shade} for material ${mat}`);
        }
        if (mat !== MaterialId.Empty) {
          occupied += 1;
          const key = mat * 256 + shade;
          counts.set(key, (counts.get(key) ?? 0) + 1);
        }
      }
    }
  }

  const { ejecta, clods } = world;
  for (let i = 0; i < ejecta.count; i += 1) {
    const mat = (ejecta.material[i] ?? MaterialId.Empty) as MaterialId;
    const shade = ejecta.shade[i] ?? 0;
    if (shade >= MATERIALS[mat].palette.length) {
      throw new Error(`Invalid ejecta shade ${shade} at index ${i}`);
    }
    const key = mat * 256 + shade;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }

  let clodVoxels = 0;
  for (let c = 0; c < clods.count; c += 1) {
    const vc = clods.voxelCount[c] ?? 0;
    const base = c * clods.maxVoxelsPerClod;
    for (let k = 0; k < vc; k += 1) {
      const mat = (clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId;
      const shade = clods.voxelShade[base + k] ?? 0;
      if (shade >= MATERIALS[mat].palette.length) {
        throw new Error(`Invalid clod voxel shade ${shade} at clod ${c}:${k}`);
      }
      const key = mat * 256 + shade;
      counts.set(key, (counts.get(key) ?? 0) + 1);
      clodVoxels += 1;
    }
  }

  expect(clods.totalVoxels).toBe(clodVoxels);
  expect(world.gridParticles).toBe(occupied);
  expect(world.airborneVoxelCount).toBe(ejecta.count + clodVoxels);
  expect(world.activeParticles).toBe(occupied + ejecta.count + clodVoxels);
  return counts;
}

function settle3D(world: VoxelWorld, maxTicks = 400): void {
  for (let i = 0; i < maxTicks && world.isSettling; i += 1) {
    world.step(1 / 60);
  }
  expect(world.isSettling).toBe(false);
}

/** Assert zero floating voxels above `minY`: every occupied voxel at `y > minY` rests on solid support below. */
function assertZeroFloatingVoxels(world: VoxelWorld, minY = 0): void {
  for (let y = minY + 1; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        if (world.get(x, y, z) !== MaterialId.Empty) {
          expect(world.get(x, y - 1, z)).not.toBe(MaterialId.Empty);
        }
      }
    }
  }
}

describe("VoxelWorld 3D terrain impact, clods, and 3D settling", () => {
  it("carves an irregular 3D bowl, launches 360° clods/sprays/dust, builds rim mounds, and settles with zero floating voxels", () => {
    const world = layeredSlab3D(44, 38, 44, 16, 42);
    const before = inventory3D(world);
    world.clearDirtyChunks();

    const hit = { cellX: 22, cellY: 16, cellZ: 22, scale: 8 };
    world.applyImpact(hit);

    expect(world.isSettling).toBe(true);
    expect(world.dirtyChunkCount).toBeGreaterThan(0);
    expect(world.get(22, 16, 22)).toBe(MaterialId.Empty);
    expect(world.get(22, 13, 22)).toBe(MaterialId.Empty);
    expect(world.get(22, 10, 22)).toBe(MaterialId.Stone);

    // Exact material + shade accounting holds immediately after excavation across grid + sprays + clods.
    expect(inventory3D(world)).toEqual(before);

    // Both multi-voxel clods (voxelCount >= 2) and single-voxel sprays + dust launch on impact.
    expect(world.clodCount).toBeGreaterThan(0);
    expect(world.ejectaCount).toBeGreaterThan(0);
    expect(world.dustCount).toBeGreaterThan(0);

    for (let c = 0; c < world.clodCount; c += 1) {
      expect(world.clods.voxelCount[c]).toBeGreaterThanOrEqual(2);
    }

    // Track 3D motion, clod tumbling quaternion evolution, and full 360° quadrant spread.
    const clodInitialQw = world.clods.qw.slice(0, world.clodCount);
    const seenMaterials = new Set<MaterialId>();
    for (let t = 0; t < 5; t += 1) {
      world.step(1 / 60);
      for (let i = 0; i < world.ejectaCount; i += 1) {
        seenMaterials.add((world.ejecta.material[i] ?? MaterialId.Empty) as MaterialId);
      }
      for (let c = 0; c < world.clodCount; c += 1) {
        const vc = world.clods.voxelCount[c] ?? 0;
        const base = c * world.clods.maxVoxelsPerClod;
        for (let k = 0; k < vc; k += 1) {
          seenMaterials.add(
            (world.clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId,
          );
        }
      }
      expect(inventory3D(world)).toEqual(before);
    }
    expect(seenMaterials.has(MaterialId.Grass)).toBe(true);
    expect(seenMaterials.has(MaterialId.Earth)).toBe(true);
    expect(seenMaterials.has(MaterialId.Clay)).toBe(true);

    // Clods actively tumble in 3D during flight.
    if (world.clodCount > 0) {
      const movedQuat = world.clods.qw
        .subarray(0, Math.min(clodInitialQw.length, world.clodCount))
        .some((qw, idx) => Math.abs(qw - (clodInitialQw[idx] ?? 1)) > 1e-4);
      expect(movedQuat).toBe(true);
    }

    // Settle completely into a calm resting state.
    settle3D(world);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    expect(world.airborneVoxelCount).toBe(0);

    // Exact mass & shade conservation after full 3D landing and rim slumping.
    expect(inventory3D(world)).toEqual(before);

    // Crater center stays excavated, and 360° rim mounds exist in all four horizontal quadrants!
    expect(world.get(22, 16, 22)).toBe(MaterialId.Empty);
    let qPP = 0;
    let qPN = 0;
    let qNP = 0;
    let qNN = 0;
    const rimMaterials = new Set<MaterialId>();
    for (let y = 17; y < world.height; y += 1) {
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          const mat = world.get(x, y, z);
          if (mat !== MaterialId.Empty) {
            rimMaterials.add(mat);
            if (x > 22 && z > 22) qPP += 1;
            else if (x > 22 && z < 22) qPN += 1;
            else if (x < 22 && z > 22) qNP += 1;
            else if (x < 22 && z < 22) qNN += 1;
          }
        }
      }
    }
    expect(qPP).toBeGreaterThan(5);
    expect(qPN).toBeGreaterThan(5);
    expect(qNP).toBeGreaterThan(5);
    expect(qNN).toBeGreaterThan(5);
    // Mixed-layer rim mounds contain excavated Grass and Earth/Clay.
    expect(rimMaterials.has(MaterialId.Grass)).toBe(true);
    expect(rimMaterials.has(MaterialId.Earth)).toBe(true);

    // Zero floating disconnected voxels anywhere in the settled 3D world.
    assertZeroFloatingVoxels(world);

    // Settled state remains completely calm on further ticks.
    const settledSnapshot = world.snapshot();
    for (let i = 0; i < 60; i += 1) {
      world.step(1 / 60);
    }
    expect(world.matchesSnapshot(settledSnapshot, true)).toBe(true);
  });

  it("accommodates cubic O(r^3) large 3D excavations without silently dropping material", () => {
    const world = layeredSlab3D(64, 48, 64, 22, 99);
    const before = inventory3D(world);

    // Large scale = 14 carves thousands of voxels in 3D (O(r^3)).
    world.applyImpact({ cellX: 32, cellY: 22, cellZ: 32, scale: 14 });
    expect(world.airborneVoxelCount).toBeGreaterThan(1500);
    expect(world.clodCount).toBeGreaterThan(100);
    expect(inventory3D(world)).toEqual(before);

    settle3D(world, 500);
    expect(inventory3D(world)).toEqual(before);
    assertZeroFloatingVoxels(world);
  });

  it("handles small 1-voxel hits and clips edge/corner strikes without disturbing distant voxels", () => {
    const small = layeredSlab3D(24, 24, 24, 10, 7);
    const smallBefore = inventory3D(small);
    small.applyImpact({ cellX: 0, cellY: 10, cellZ: 0, scale: 1 });
    expect(small.isSettling).toBe(true);
    settle3D(small);
    expect(small.get(0, 10, 0)).toBe(MaterialId.Empty);
    expect(small.get(0, 9, 0)).toBe(MaterialId.Earth);
    expect(inventory3D(small)).toEqual(smallBefore);
    assertZeroFloatingVoxels(small);

    const edge = layeredSlab3D(36, 28, 36, 12, 13);
    const orig = layeredSlab3D(36, 28, 36, 12, 13);
    edge.applyImpact({ cellX: 0, cellY: 12, cellZ: 18, scale: 5 });
    settle3D(edge);
    assertZeroFloatingVoxels(edge);
    for (let y = 0; y < edge.height; y += 1) {
      for (let z = 0; z < edge.depth; z += 1) {
        for (let x = 0; x < edge.width; x += 1) {
          if (Math.hypot(x - 0, z - 18) > 2 * 5 + 1.5) {
            expect(edge.getCell(x, y, z)).toBe(orig.getCell(x, y, z));
            expect(edge.getShade(x, y, z)).toBe(orig.getShade(x, y, z));
          }
        }
      }
    }
  });

  it("ignores invalid/empty contacts and cancels cleanly on resetImpact() and clear()", () => {
    const world = layeredSlab3D(28, 24, 28, 12, 5);
    const snapshot = world.snapshot();
    world.applyImpact({ cellX: 14, cellY: 13, cellZ: 14, scale: 4 });
    world.applyImpact({ cellX: -1, cellY: 12, cellZ: 14, scale: 4 });
    world.applyImpact({ cellX: 14, cellY: 12, cellZ: 28, scale: 4 });
    world.applyImpact({ cellX: 14, cellY: 12, cellZ: 14, scale: 0 });
    expect(world.isSettling).toBe(false);
    expect(world.matchesSnapshot(snapshot, false)).toBe(true);

    world.applyImpact({ cellX: 14, cellY: 12, cellZ: 14, scale: 4 });
    world.step(1 / 60);
    expect(world.isSettling).toBe(true);
    const midSnapshot = world.snapshot();
    world.resetImpact();
    expect(world.isSettling).toBe(false);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    for (let i = 0; i < 20; i += 1) world.step(1 / 60);
    expect(world.matchesSnapshot(midSnapshot, false)).toBe(true);

    world.applyImpact({ cellX: 18, cellY: 12, cellZ: 18, scale: 4 });
    expect(world.isSettling).toBe(true);
    world.clear();
    expect(world.isSettling).toBe(false);
    expect(world.activeParticles).toBe(0);
    expect(world.countMaterial(MaterialId.Empty)).toBe(world.size);
  });

  it("replays identical 3D cells, shades, sprays, and clods for equal seeds", () => {
    const a = layeredSlab3D(32, 28, 32, 12, 2026);
    const b = layeredSlab3D(32, 28, 32, 12, 2026);
    const hit = { cellX: 16, cellY: 12, cellZ: 16, scale: 5 };
    a.applyImpact(hit);
    b.applyImpact(hit);

    for (let i = 0; i < 300; i += 1) {
      expect(b.matchesWorld(a, true)).toBe(true);
      expect(b.ejectaCount).toBe(a.ejectaCount);
      expect(b.clodCount).toBe(a.clodCount);
      expect(b.dustCount).toBe(a.dustCount);
      expect(b.isSettling).toBe(a.isSettling);
      if (!a.isSettling) break;
      a.step(1 / 60);
      b.step(1 / 60);
    }
    expect(a.isSettling).toBe(false);
  });

  it("compacts loose Snow into PackedSnow and high-speed PackedSnow into Ice around a crashing boulder", () => {
    const world = new VoxelWorld(32, 32, 32, 2027);
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        world.fillColumnRange(x, z, 0, 8, MaterialId.Stone);
        world.fillColumnRange(x, z, 8, 12, MaterialId.PackedSnow);
        world.fillColumnRange(x, z, 12, 16, MaterialId.Snow);
      }
    }
    for (let i = 0; i < 30 && world.activeChunkCount > 0; i += 1) {
      world.step(1 / 60);
    }

    const totalBefore = world.activeParticles;
    world.spawnBoulder(
      { x: 16, y: 26, z: 16, radius: 3, vy: -35, wx: 0.5, wy: 0.2, wz: -0.4 },
      { gravity: 96, maxSpeed: 150, restitution: 0.2 },
    );

    for (let i = 0; i < 300; i += 1) {
      world.step(1 / 60);
      if (world.boulder?.state === "landed" && !world.isSettling && world.activeChunkCount === 0) {
        break;
      }
    }

    let packedInSnowZone = 0;
    let iceCount = 0;
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        for (let y = 12; y < 16; y += 1) {
          if (world.get(x, y, z) === MaterialId.PackedSnow) packedInSnowZone += 1;
        }
        for (let y = 8; y < 16; y += 1) {
          if (world.get(x, y, z) === MaterialId.Ice) iceCount += 1;
        }
      }
    }

    expect(packedInSnowZone).toBeGreaterThan(20);
    expect(iceCount).toBeGreaterThan(5);
    expect(world.activeParticles + world.exitedDebrisVoxelCount).toBe(totalBefore);
  });
});
