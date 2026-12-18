import { describe, expect, it } from "vitest";
import { MATERIALS, MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE, srgbChannelToLinear } from "./materialPalette.ts";
import {
  ChunkMeshScratch,
  ChunkRebuildQueue,
  computeCornerAo,
  type LayerMeshBuffer,
  meshVoxelChunk,
  VOXEL_AO_CURVE,
  WATER_AO_CURVE,
} from "./voxelMesher.ts";

interface ExtractedQuad {
  nx: number;
  ny: number;
  nz: number;
  positions: [number, number, number][];
  colors: [number, number, number][];
  uvs: [number, number][] | null;
  indices: [number, number, number, number, number, number];
}

function extractQuads(layer: LayerMeshBuffer): ExtractedQuad[] {
  const quads: ExtractedQuad[] = [];
  const quadCount = layer.vertexCount / 4;
  for (let q = 0; q < quadCount; q += 1) {
    const vStart = q * 4;
    const iStart = q * 6;
    const positions: [number, number, number][] = [];
    const colors: [number, number, number][] = [];
    const uvs: [number, number][] | null = layer.uvs ? [] : null;
    for (let c = 0; c < 4; c += 1) {
      const off = (vStart + c) * 3;
      positions.push([
        layer.positions[off] ?? 0,
        layer.positions[off + 1] ?? 0,
        layer.positions[off + 2] ?? 0,
      ]);
      colors.push([layer.colors[off] ?? 0, layer.colors[off + 1] ?? 0, layer.colors[off + 2] ?? 0]);
      if (layer.uvs && uvs) {
        const uvOff = (vStart + c) * 2;
        uvs.push([layer.uvs[uvOff] ?? 0, layer.uvs[uvOff + 1] ?? 0]);
      }
    }
    const nOff = vStart * 3;
    quads.push({
      nx: layer.normals[nOff] ?? 0,
      ny: layer.normals[nOff + 1] ?? 0,
      nz: layer.normals[nOff + 2] ?? 0,
      positions,
      colors,
      uvs,
      indices: [
        (layer.indices[iStart] ?? 0) - vStart,
        (layer.indices[iStart + 1] ?? 0) - vStart,
        (layer.indices[iStart + 2] ?? 0) - vStart,
        (layer.indices[iStart + 3] ?? 0) - vStart,
        (layer.indices[iStart + 4] ?? 0) - vStart,
        (layer.indices[iStart + 5] ?? 0) - vStart,
      ],
    });
  }
  return quads;
}

function cross(
  ax: number,
  ay: number,
  az: number,
  bx: number,
  by: number,
  bz: number,
): [number, number, number] {
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}

describe("voxelMesher — hidden-face culling & water/opaque boundaries", () => {
  it("emits 6 outward-wound CCW faces for an isolated voxel and culls all interior faces of a 3x3x3 cube", () => {
    const world = new VoxelWorld(8, 8, 8, 1, 8);
    const scratch = new ChunkMeshScratch(8);

    world.set(3, 3, 3, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch);

    expect(scratch.opaque.vertexCount).toBe(24);
    expect(scratch.opaque.indexCount).toBe(36);
    expect(scratch.water.vertexCount).toBe(0);
    expect(scratch.water.indexCount).toBe(0);

    // Every triangle must have CCW winding matching its declared face normal.
    const quads = extractQuads(scratch.opaque);
    expect(quads).toHaveLength(6);
    for (const quad of quads) {
      for (const [i0, i1, i2] of [
        [quad.indices[0], quad.indices[1], quad.indices[2]],
        [quad.indices[3], quad.indices[4], quad.indices[5]],
      ] as const) {
        const p0 = quad.positions[i0];
        const p1 = quad.positions[i1];
        const p2 = quad.positions[i2];
        expect(p0 && p1 && p2).toBeTruthy();
        if (p0 && p1 && p2) {
          const [cx, cy, cz] = cross(
            p1[0] - p0[0],
            p1[1] - p0[1],
            p1[2] - p0[2],
            p2[0] - p0[0],
            p2[1] - p0[1],
            p2[2] - p0[2],
          );
          const dot = cx * quad.nx + cy * quad.ny + cz * quad.nz;
          expect(dot).toBeGreaterThan(0);
        }
      }
    }

    // Fill a 3x3x3 solid cube: outer surface has 6 * 9 = 54 faces, interior center voxel adds 0 faces.
    for (let y = 2; y <= 4; y += 1) {
      for (let z = 2; z <= 4; z += 1) {
        for (let x = 2; x <= 4; x += 1) {
          world.set(x, y, z, MaterialId.Earth);
        }
      }
    }
    meshVoxelChunk(world, 0, 0, 0, scratch);
    expect(scratch.opaque.vertexCount).toBe(54 * 4);
    expect(scratch.opaque.indexCount).toBe(54 * 6);
  });

  it("culls shared faces across chunk boundaries and emits outer diorama world-boundary faces", () => {
    const world = new VoxelWorld(16, 8, 8, 2, 8);
    const scratch = new ChunkMeshScratch(8);

    // Place two adjacent Stone voxels straddling the x = 7 | x = 8 chunk boundary.
    world.set(7, 0, 0, MaterialId.Stone);
    world.set(8, 0, 0, MaterialId.Stone);

    // Chunk (0,0,0) voxel at (7,0,0) touches -Y, -Z world boundaries (emitted as diorama walls),
    // and +X is occupied by (8,0,0) in chunk (1,0,0) (culled) -> 5 faces emitted.
    meshVoxelChunk(world, 0, 0, 0, scratch);
    const leftQuads = extractQuads(scratch.opaque);
    expect(leftQuads).toHaveLength(5);
    expect(leftQuads.some((q) => q.nx === 1)).toBe(false);
    expect(leftQuads.some((q) => q.ny === -1)).toBe(true);
    expect(leftQuads.some((q) => q.nz === -1)).toBe(true);

    // Chunk (1,0,0) voxel at (8,0,0) has -X culled by (7,0,0) -> 5 faces emitted.
    meshVoxelChunk(world, 1, 0, 0, scratch);
    const rightQuads = extractQuads(scratch.opaque);
    expect(rightQuads).toHaveLength(5);
    expect(rightQuads.some((q) => q.nx === -1)).toBe(false);
  });

  it("keeps submerged opaque faces visible against water while preventing coplanar water-vs-opaque faces", () => {
    const world = new VoxelWorld(8, 8, 8, 3, 8);
    const scratch = new ChunkMeshScratch(8);

    // Stone floor at (3, 2, 3), Water directly on top at (3, 3, 3) and adjacent at (4, 3, 3).
    world.set(3, 2, 3, MaterialId.Stone);
    world.set(3, 3, 3, MaterialId.Water);
    world.set(4, 3, 3, MaterialId.Water);

    meshVoxelChunk(world, 0, 0, 0, scratch);

    // Stone at (3,2,3) MUST emit all 6 faces, including +Y facing the water above it.
    const opaqueQuads = extractQuads(scratch.opaque);
    expect(opaqueQuads).toHaveLength(6);
    expect(opaqueQuads.some((q) => q.ny === 1)).toBe(true);

    // Water at (3,3,3) has:
    // - -Y bordering Stone -> CULLED (zero z-fighting!)
    // - +X bordering Water -> CULLED (internal liquid face)
    // - +Y, -X, +Z, -Z bordering Air -> 4 emitted faces
    // Water at (4,3,3) has -X bordering Water -> 5 emitted faces
    // Total water faces = 9.
    const waterQuads = extractQuads(scratch.water);
    expect(waterQuads).toHaveLength(9);

    // Confirm no water face sits at y = 3 with normal -Y (coplanar with stone top at x=3,z=3).
    const coplanarWaterBottom = waterQuads.filter(
      (q) =>
        q.ny === -1 &&
        q.positions.every((p) => p[0] >= 3 && p[0] <= 4 && p[1] === 3 && p[2] >= 3 && p[2] <= 4),
    );
    expect(coplanarWaterBottom).toHaveLength(0);
    expect(scratch.water.uvs).not.toBeNull();
  });
});

describe("voxelMesher — per-vertex ambient occlusion, diagonal flip, and palette mapping", () => {
  it("computes standard 4-level corner AO accurately", () => {
    expect(computeCornerAo(false, false, false)).toBe(3);
    expect(computeCornerAo(true, false, false)).toBe(2);
    expect(computeCornerAo(false, true, false)).toBe(2);
    expect(computeCornerAo(false, false, true)).toBe(2);
    expect(computeCornerAo(true, false, true)).toBe(1);
    expect(computeCornerAo(false, true, true)).toBe(1);
    expect(computeCornerAo(true, true, false)).toBe(0);
    expect(computeCornerAo(true, true, true)).toBe(0);
  });

  it("darkens vertices inside corners/crevices and flips quad diagonals based on AO anisotropy", () => {
    const world = new VoxelWorld(8, 8, 8, 7, 8);
    const scratch = new ChunkMeshScratch(8);

    // Flat floor voxel at (3, 2, 3) with a single step block at (2, 3, 2) touching the (-X, -Z) corner.
    // On +Y face:
    //   v0 = (3, 3, 4) (-X,+Z), v1 = (4, 3, 4) (+X,+Z), v2 = (4, 3, 3) (+X,-Z), v3 = (3, 3, 3) (-X,-Z).
    // Only v3 has corner occluder (2, 3, 2) -> ao = [3, 3, 3, 2].
    // ao0 + ao2 = 6 > ao1 + ao3 = 5 -> diagonal 0-2: [0,1,2, 0,2,3].
    world.set(3, 2, 3, MaterialId.Grass);
    world.set(2, 3, 2, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch);

    const topFaceA = extractQuads(scratch.opaque).find(
      (q) => q.ny === 1 && q.positions.every((p) => p[0] >= 3 && p[0] <= 4 && p[1] === 3),
    );
    expect(topFaceA).toBeDefined();
    if (topFaceA) {
      expect(topFaceA.indices).toEqual([0, 1, 2, 0, 2, 3]);
      // v3 (occluded corner) must be darker than v1 (open corner) by exact AO curve ratio.
      const ratio = (topFaceA.colors[3]?.[1] ?? 0) / (topFaceA.colors[1]?.[1] ?? 1);
      expect(ratio).toBeCloseTo(VOXEL_AO_CURVE[2] / VOXEL_AO_CURVE[3], 5);
    }

    // Now move the single occluder to (2, 3, 4) touching v0 (-X, +Z) instead:
    // ao = [2, 3, 3, 3] -> ao0 + ao2 = 5 < ao1 + ao3 = 6 -> flipped diagonal 1-3: [1,2,3, 1,3,0].
    world.set(2, 3, 2, MaterialId.Empty);
    world.set(2, 3, 4, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch);

    const topFaceB = extractQuads(scratch.opaque).find(
      (q) => q.ny === 1 && q.positions.every((p) => p[0] >= 3 && p[0] <= 4 && p[1] === 3),
    );
    expect(topFaceB).toBeDefined();
    if (topFaceB) {
      expect(topFaceB.indices).toEqual([1, 2, 3, 1, 3, 0]);
      const ratio = (topFaceB.colors[0]?.[1] ?? 0) / (topFaceB.colors[2]?.[1] ?? 1);
      expect(ratio).toBeCloseTo(VOXEL_AO_CURVE[2] / VOXEL_AO_CURVE[3], 5);
    }

    // Place both edge walls at (2, 3, 3) and (3, 3, 4) around v0 -> side1 && side2 -> AO level 0!
    world.set(2, 3, 4, MaterialId.Empty);
    world.set(2, 3, 3, MaterialId.Stone);
    world.set(3, 3, 4, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch);

    const topFaceC = extractQuads(scratch.opaque).find(
      (q) => q.ny === 1 && q.positions.every((p) => p[0] >= 3 && p[0] <= 4 && p[1] === 3),
    );
    expect(topFaceC).toBeDefined();
    if (topFaceC) {
      const ratio = (topFaceC.colors[0]?.[1] ?? 0) / (topFaceC.colors[2]?.[1] ?? 1);
      expect(ratio).toBeCloseTo(VOXEL_AO_CURVE[0] / VOXEL_AO_CURVE[3], 5);
    }
  });

  it("maps per-voxel material palette shades to linear RGB accurately and reuses scratch buffers", () => {
    const world = new VoxelWorld(8, 8, 8, 19, 8);
    const scratch = new ChunkMeshScratch(8);

    // Pin specific shades directly to test exact palette mapping.
    world.set(1, 1, 1, MaterialId.Sand);
    world.shades[world.indexOf(1, 1, 1)] = 0;

    world.set(5, 1, 1, MaterialId.Sand);
    world.shades[world.indexOf(5, 1, 1)] = 3;

    const initialPosRef = scratch.opaque.positions;
    const initialColRef = scratch.opaque.colors;
    const initialIdxRef = scratch.opaque.indices;

    meshVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);
    const quads = extractQuads(scratch.opaque);

    const shade0Quad = quads.find((q) => q.ny === 1 && q.positions.every((p) => p[0] <= 2));
    const shade3Quad = quads.find((q) => q.ny === 1 && q.positions.every((p) => p[0] >= 5));
    expect(shade0Quad).toBeDefined();
    expect(shade3Quad).toBeDefined();

    const expected0 = MATERIALS[MaterialId.Sand].palette[0];
    const expected3 = MATERIALS[MaterialId.Sand].palette[3];
    expect(expected0 && expected3).toBeTruthy();

    if (shade0Quad && shade3Quad && expected0 && expected3) {
      expect(shade0Quad.colors[0]?.[0]).toBeCloseTo(srgbChannelToLinear(expected0[0]), 5);
      expect(shade0Quad.colors[0]?.[1]).toBeCloseTo(srgbChannelToLinear(expected0[1]), 5);
      expect(shade0Quad.colors[0]?.[2]).toBeCloseTo(srgbChannelToLinear(expected0[2]), 5);

      expect(shade3Quad.colors[0]?.[0]).toBeCloseTo(srgbChannelToLinear(expected3[0]), 5);
      expect(shade3Quad.colors[0]?.[1]).toBeCloseTo(srgbChannelToLinear(expected3[1]), 5);
      expect(shade3Quad.colors[0]?.[2]).toBeCloseTo(srgbChannelToLinear(expected3[2]), 5);
      expect(shade0Quad.colors[0]?.[0]).not.toBeCloseTo(shade3Quad.colors[0]?.[0] ?? 0, 3);
    }

    // Subsequent remesh must reuse the exact same pre-allocated typed arrays (zero reallocation).
    world.set(3, 3, 3, MaterialId.Clay);
    meshVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);
    expect(scratch.opaque.positions).toBe(initialPosRef);
    expect(scratch.opaque.colors).toBe(initialColRef);
    expect(scratch.opaque.indices).toBe(initialIdxRef);
  });

  it("applies softer shoreline AO, diagonal flipping, depth tinting, CCW winding, and world UVs on water quads", () => {
    const world = new VoxelWorld(8, 8, 8, 29, 8);
    const scratch = new ChunkMeshScratch(8);

    const initialPosRef = scratch.water.positions;
    const initialUvRef = scratch.water.uvs;
    const initialIdxRef = scratch.water.indices;

    // Shallow water at (3, 2, 3) with a shoreline occluder at (2, 3, 2) touching v3 of the +Y face.
    world.set(3, 2, 3, MaterialId.Water);
    world.shades[world.indexOf(3, 2, 3)] = 0;
    world.set(2, 3, 2, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);

    const waterQuadsA = extractQuads(scratch.water);
    expect(waterQuadsA).toHaveLength(6);
    expect(scratch.opaque.uvs).toBeNull();

    // Every water triangle must have outward CCW winding matching its declared face normal.
    for (const quad of waterQuadsA) {
      for (const [i0, i1, i2] of [
        [quad.indices[0], quad.indices[1], quad.indices[2]],
        [quad.indices[3], quad.indices[4], quad.indices[5]],
      ] as const) {
        const p0 = quad.positions[i0];
        const p1 = quad.positions[i1];
        const p2 = quad.positions[i2];
        expect(p0 && p1 && p2).toBeTruthy();
        if (p0 && p1 && p2) {
          const [cx, cy, cz] = cross(
            p1[0] - p0[0],
            p1[1] - p0[1],
            p1[2] - p0[2],
            p2[0] - p0[0],
            p2[1] - p0[1],
            p2[2] - p0[2],
          );
          expect(cx * quad.nx + cy * quad.ny + cz * quad.nz).toBeGreaterThan(0);
        }
      }
    }

    const topFaceA = waterQuadsA.find((q) => q.ny === 1);
    expect(topFaceA).toBeDefined();
    if (topFaceA) {
      expect(topFaceA.indices).toEqual([0, 1, 2, 0, 2, 3]);
      // v3 (occluded corner) uses WATER_AO_CURVE[2], softer than opaque VOXEL_AO_CURVE[2].
      const ratio = (topFaceA.colors[3]?.[2] ?? 0) / (topFaceA.colors[1]?.[2] ?? 1);
      expect(ratio).toBeCloseTo(WATER_AO_CURVE[2] / WATER_AO_CURVE[3], 5);
      expect(ratio).toBeGreaterThan(VOXEL_AO_CURVE[2] / VOXEL_AO_CURVE[3]);

      // +Y face maps uAxis=x, vAxis=z scaled by WATER_UV_SCALE (0.125).
      expect(topFaceA.uvs).toEqual([
        [3 * 0.125, 4 * 0.125],
        [4 * 0.125, 4 * 0.125],
        [4 * 0.125, 3 * 0.125],
        [3 * 0.125, 3 * 0.125],
      ]);
    }

    // Move shoreline occluder to (2, 3, 4) touching v0 -> diagonal flips to [1, 2, 3, 1, 3, 0].
    world.set(2, 3, 2, MaterialId.Empty);
    world.set(2, 3, 4, MaterialId.Stone);
    meshVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);

    const topFaceB = extractQuads(scratch.water).find((q) => q.ny === 1);
    expect(topFaceB).toBeDefined();
    if (topFaceB) {
      expect(topFaceB.indices).toEqual([1, 2, 3, 1, 3, 0]);
      const ratio = (topFaceB.colors[0]?.[2] ?? 0) / (topFaceB.colors[2]?.[2] ?? 1);
      expect(ratio).toBeCloseTo(WATER_AO_CURVE[2] / WATER_AO_CURVE[3], 5);
    }

    // Deepen the water column below (3, 2, 3) and verify optical depth tinting attenuates red faster than blue.
    const shallowColor = topFaceB?.colors[2];
    world.set(3, 1, 3, MaterialId.Water);
    world.set(3, 0, 3, MaterialId.Water);
    meshVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);

    const deepTopFace = extractQuads(scratch.water).find(
      (q) => q.ny === 1 && q.positions.every((p) => p[1] === 3),
    );
    expect(deepTopFace).toBeDefined();
    if (shallowColor && deepTopFace) {
      const deepColor = deepTopFace.colors[2];
      expect(deepColor).toBeDefined();
      if (deepColor) {
        const redRatio = deepColor[0] / shallowColor[0];
        const blueRatio = deepColor[2] / shallowColor[2];
        expect(redRatio).toBeLessThan(blueRatio);
        expect(deepColor[0]).toBeLessThanOrEqual(1);
        expect(deepColor[1]).toBeLessThanOrEqual(1);
        expect(deepColor[2]).toBeLessThanOrEqual(1);
      }
    }

    // Water scratch buffers are reused across remeshes without reallocation.
    expect(scratch.water.positions).toBe(initialPosRef);
    expect(scratch.water.uvs).toBe(initialUvRef);
    expect(scratch.water.indices).toBe(initialIdxRef);
  });
});

describe("ChunkRebuildQueue — incremental dirty-chunk invalidation", () => {
  it("performs an initial full build, skips quiescent frames, and expands boundary/AO diagonal neighbors", () => {
    const world = new VoxelWorld(24, 24, 24, 42, 8);
    const queue = new ChunkRebuildQueue();
    const rebuilt: string[] = [];

    const runSync = (): string[] => {
      rebuilt.length = 0;
      queue.sync(world, (cx, cy, cz) => {
        rebuilt.push(`${cx},${cy},${cz}`);
      });
      return [...rebuilt].sort();
    };

    // Initial sync builds all 27 chunks and clears world dirty flags.
    const initial = runSync();
    expect(initial).toHaveLength(27);
    expect(world.dirtyChunkCount).toBe(0);

    // Quiescent frame rebuilds zero chunks.
    expect(runSync()).toEqual([]);
    expect(queue.lastRebuiltCount).toBe(0);

    // Interior voxel edit -> exactly 1 chunk rebuilt.
    world.set(12, 12, 12, MaterialId.Stone);
    expect(runSync()).toEqual(["1,1,1"]);
    expect(world.dirtyChunkCount).toBe(0);

    // Single face-boundary voxel edit at x = 8 -> exactly 2 chunks rebuilt.
    world.set(8, 12, 12, MaterialId.Stone);
    expect(runSync()).toEqual(["0,1,1", "1,1,1"]);

    // Edge-boundary voxel edit at x = 8, y = 8 -> 4 chunks including diagonal AO neighbor (0,0,1).
    world.set(8, 8, 12, MaterialId.Stone);
    expect(runSync()).toEqual(["0,0,1", "0,1,1", "1,0,1", "1,1,1"]);

    // Corner-boundary voxel edit at (8, 8, 8) -> all 8 surrounding chunks including 3D diagonal (0,0,0).
    world.set(8, 8, 8, MaterialId.Stone);
    expect(runSync()).toEqual([
      "0,0,0",
      "0,0,1",
      "0,1,0",
      "0,1,1",
      "1,0,0",
      "1,0,1",
      "1,1,0",
      "1,1,1",
    ]);

    // Switching to a new world instance triggers a clean full build.
    const otherWorld = new VoxelWorld(16, 16, 16, 99, 8);
    rebuilt.length = 0;
    const count = queue.sync(otherWorld, (cx, cy, cz) => {
      rebuilt.push(`${cx},${cy},${cz}`);
    });
    expect(count).toBe(8);
    expect(rebuilt).toHaveLength(8);

    // Switching across different chunk sizes and back to a larger chunk layout rebuilds cleanly without stale state.
    const largeChunkWorld = new VoxelWorld(64, 32, 32, 100, 16);
    rebuilt.length = 0;
    const largeCount = queue.sync(largeChunkWorld, (cx, cy, cz) => {
      rebuilt.push(`${cx},${cy},${cz}`);
    });
    expect(largeCount).toBe(16);
    expect(largeChunkWorld.dirtyChunkCount).toBe(0);
    expect(queue.sync(largeChunkWorld, () => {})).toBe(0);

    // Switching back to the smaller-chunkSize world rebuilds all 27 chunks cleanly.
    rebuilt.length = 0;
    expect(
      queue.sync(world, (cx, cy, cz) => {
        rebuilt.push(`${cx},${cy},${cz}`);
      }),
    ).toBe(27);
    expect(rebuilt).toHaveLength(27);
  });
});
