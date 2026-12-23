import { describe, expect, it } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { ChunkRebuildQueue } from "./chunkRebuildQueue.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import { ChunkMeshScratch, type LayerMeshBuffer } from "./voxelMeshBuffers.ts";

interface VertexData {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly r: number;
  readonly g: number;
  readonly b: number;
  readonly roughness: number;
}

function readVertex(layer: LayerMeshBuffer, index: number): VertexData {
  const o = index * 3;
  return {
    x: layer.positions[o] ?? 0,
    y: layer.positions[o + 1] ?? 0,
    z: layer.positions[o + 2] ?? 0,
    nx: layer.normals[o] ?? 0,
    ny: layer.normals[o + 1] ?? 0,
    nz: layer.normals[o + 2] ?? 0,
    r: layer.colors[o] ?? 0,
    g: layer.colors[o + 1] ?? 0,
    b: layer.colors[o + 2] ?? 0,
    roughness: layer.roughness ? (layer.roughness[index] ?? 0) : 0,
  };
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

describe("smoothVoxelMesher — Surface Nets geometry, winding, alignment, and seams", () => {
  it("aligns flat terrain exactly to y = surfaceY + 1 with upward unit normals and CCW triangles", () => {
    const world = new VoxelWorld(24, 16, 24, 11, 8);
    for (let z = 0; z < 24; z += 1) {
      for (let x = 0; x < 24; x += 1) {
        for (let y = 0; y <= 4; y += 1) {
          world.set(x, y, z, y === 4 ? MaterialId.Grass : MaterialId.Earth);
        }
      }
    }

    const scratch = new ChunkMeshScratch(8);
    meshSmoothVoxelChunk(world, 1, 0, 1, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    expect(scratch.opaque.vertexCount).toBeGreaterThan(0);
    expect(scratch.opaque.indexCount).toBeGreaterThan(0);

    // Every flat top-surface vertex in the interior chunk must sit at exact physical height
    // y = 5.0 with pure upward normal (0, 1, 0).
    let interiorTopCount = 0;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      interiorTopCount += 1;
      expect(v.y).toBeCloseTo(5.0, 5);
      expect(v.nx).toBeCloseTo(0, 5);
      expect(v.ny).toBeCloseTo(1, 5);
      expect(v.nz).toBeCloseTo(0, 5);
      expect(v.roughness).toBeCloseTo(DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Grass), 5);
    }
    expect(interiorTopCount).toBeGreaterThanOrEqual(64);

    // Every triangle must be outward-wound CCW (consistent with its vertices' averaged normal).
    for (let i = 0; i < scratch.opaque.indexCount; i += 3) {
      const v0 = readVertex(scratch.opaque, scratch.opaque.indices[i] ?? 0);
      const v1 = readVertex(scratch.opaque, scratch.opaque.indices[i + 1] ?? 0);
      const v2 = readVertex(scratch.opaque, scratch.opaque.indices[i + 2] ?? 0);
      const [cx, cy, cz] = cross(
        v1.x - v0.x,
        v1.y - v0.y,
        v1.z - v0.z,
        v2.x - v0.x,
        v2.y - v0.y,
        v2.z - v0.z,
      );
      const avgNx = v0.nx + v1.nx + v2.nx;
      const avgNy = v0.ny + v1.ny + v2.ny;
      const avgNz = v0.nz + v1.nz + v2.nz;
      expect(cx * avgNx + cy * avgNy + cz * avgNz).toBeGreaterThan(0);
    }
  });

  it("smooths staircase slopes into continuous ramps with tilted normals and zero stair-stepping", () => {
    const world = new VoxelWorld(16, 16, 16, 17, 16);
    // Build a 1:1 diagonal ramp along +X (height = 2 + floor(x / 2)).
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        const topY = 2 + Math.floor(x / 2);
        for (let y = 0; y <= topY; y += 1) {
          world.set(x, y, z, MaterialId.Sand);
        }
      }
    }

    const scratch = new ChunkMeshScratch(16);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    // Collect midline profile vertices along z ≈ 8.
    const profile: VertexData[] = [];
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (Math.abs(v.z - 8) < 0.15 && v.x > 2.5 && v.x < 13.5) {
        profile.push(v);
      }
    }
    profile.sort((a, b) => a.x - b.x);
    expect(profile.length).toBeGreaterThanOrEqual(8);

    // Heights must rise monotonically with smooth intermediate fractional values (no 90° steps)
    // and normals must lean backward (-X, +Y) smoothly along the climb.
    let fractionalCount = 0;
    for (let i = 1; i < profile.length; i += 1) {
      const prev = profile[i - 1];
      const curr = profile[i];
      if (!prev || !curr) continue;
      expect(curr.y).toBeGreaterThanOrEqual(prev.y - 1e-4);
      const fracY = curr.y - Math.floor(curr.y);
      if (fracY > 0.05 && fracY < 0.95) {
        fractionalCount += 1;
      }
      expect(curr.nx).toBeLessThan(-0.15);
      expect(curr.ny).toBeGreaterThan(0.5);
    }
    expect(fractionalCount).toBeGreaterThanOrEqual(4);
  });

  it("eliminates stair-step normal banding on gentle 1-in-5 ramps via bilateral smoothing", () => {
    const world = new VoxelWorld(32, 16, 16, 21, 32);
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 32; x += 1) {
        const topY = 2 + Math.floor(x / 5);
        for (let y = 0; y <= topY; y += 1) {
          world.set(x, y, z, MaterialId.Grass);
        }
      }
    }

    const scratch = new ChunkMeshScratch(32);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    const tiltAnglesDeg: number[] = [];
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (Math.abs(v.z - 8) < 0.25 && v.x >= 9 && v.x <= 22) {
        const deg = (Math.atan2(-v.nx, v.ny) * 180) / Math.PI;
        tiltAnglesDeg.push(deg);
      }
    }

    expect(tiltAnglesDeg.length).toBeGreaterThanOrEqual(10);
    const minDeg = Math.min(...tiltAnglesDeg);
    const maxDeg = Math.max(...tiltAnglesDeg);
    // True 1:5 ramp angle is ~11.3°; bilateral normal smoothing collapses the raw 0°..31° banding.
    expect(minDeg).toBeGreaterThan(5.0);
    expect(maxDeg - minDeg).toBeLessThan(8.0);
  });

  it("preserves isolated single voxels and thin 1-voxel walls without vanishing or collapsing", () => {
    const world = new VoxelWorld(16, 16, 16, 23, 16);
    // Single isolated voxel at (4, 6, 4).
    world.set(4, 6, 4, MaterialId.Stone);
    // Thin 1-voxel-thick vertical wall at x = 11, y = 4..8, z = 4..8.
    for (let y = 4; y <= 8; y += 1) {
      for (let z = 4; z <= 8; z += 1) {
        world.set(11, y, z, MaterialId.Clay);
      }
    }

    const scratch = new ChunkMeshScratch(16);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE);

    // Isolated voxel produces 8 dual vertices and 6 quads (12 triangles) with finite outward normals.
    const pebbleVerts: VertexData[] = [];
    let leftWallCount = 0;
    let rightWallCount = 0;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (v.x < 7) {
        pebbleVerts.push(v);
      } else if (v.x < 11.45) {
        leftWallCount += 1;
      } else if (v.x > 11.55) {
        rightWallCount += 1;
      }
    }
    expect(pebbleVerts).toHaveLength(8);
    // Both sides of the 1-voxel wall remain distinctly separated (not collapsed into a plane).
    expect(leftWallCount).toBeGreaterThan(8);
    expect(rightWallCount).toBeGreaterThan(8);

    // Every single triangle has positive volume/outward CCW winding.
    for (let i = 0; i < scratch.opaque.indexCount; i += 3) {
      const v0 = readVertex(scratch.opaque, scratch.opaque.indices[i] ?? 0);
      const v1 = readVertex(scratch.opaque, scratch.opaque.indices[i + 1] ?? 0);
      const v2 = readVertex(scratch.opaque, scratch.opaque.indices[i + 2] ?? 0);
      const [cx, cy, cz] = cross(
        v1.x - v0.x,
        v1.y - v0.y,
        v1.z - v0.z,
        v2.x - v0.x,
        v2.y - v0.y,
        v2.z - v0.z,
      );
      expect(Math.hypot(cx, cy, cz)).toBeGreaterThan(1e-4);
      expect(
        cx * (v0.nx + v1.nx + v2.nx) + cy * (v0.ny + v1.ny + v2.ny) + cz * (v0.nz + v1.nz + v2.nz),
      ).toBeGreaterThan(0);
    }
  });

  it("matches shared chunk-boundary vertices bit-for-bit across same-material seams and keeps mixed-material seams watertight and crisp", () => {
    const world = new VoxelWorld(16, 16, 16, 31, 8);
    // Rolling mound straddling the x = 8 chunk seam: uniform Grass for z < 5, mixed Grass/Ice for z >= 5.
    for (let z = 1; z < 15; z += 1) {
      for (let x = 1; x < 15; x += 1) {
        const h = 3 + Math.round(Math.sin(x * 0.45) * 2 + Math.cos(z * 0.4) * 1.5);
        for (let y = 0; y <= h; y += 1) {
          const mat = z < 5 ? MaterialId.Grass : x < 8 ? MaterialId.Grass : MaterialId.Ice;
          world.set(x, y, z, mat);
        }
      }
    }

    const scratchLeft = new ChunkMeshScratch(8);
    const scratchRight = new ChunkMeshScratch(8);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratchLeft, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });
    meshSmoothVoxelChunk(world, 1, 0, 0, scratchRight, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    // Gather drawn vertices lying on the shared dual-cell plane gx = 7 (strictly inside (7.5, 8.5)).
    const collectSeam = (layer: LayerMeshBuffer): Map<string, VertexData> => {
      const map = new Map<string, VertexData>();
      for (let i = 0; i < layer.indexCount; i += 1) {
        const vIdx = layer.indices[i] ?? 0;
        const v = readVertex(layer, vIdx);
        if (v.x > 7.51 && v.x < 8.49 && v.z > 0.5 && v.z < 7.5) {
          const key = `${Math.round(v.y * 16)},${Math.round(v.z * 16)}`;
          map.set(key, v);
        }
      }
      return map;
    };

    const leftSeam = collectSeam(scratchLeft.opaque);
    const rightSeam = collectSeam(scratchRight.opaque);
    expect(leftSeam.size).toBeGreaterThan(4);
    expect(rightSeam.size).toBeGreaterThan(4);

    let sharedCount = 0;
    let sameMatCount = 0;
    let mixedMatCount = 0;
    const grassRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Grass);
    const iceRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Ice);
    for (const [key, vl] of leftSeam) {
      const vr = rightSeam.get(key);
      if (!vr) continue;
      sharedCount += 1;
      // Positions and normals must ALWAYS match bit-for-bit across chunks (zero cracks/creases).
      expect(vl.x).toBe(vr.x);
      expect(vl.y).toBe(vr.y);
      expect(vl.z).toBe(vr.z);
      expect(vl.nx).toBeCloseTo(vr.nx, 6);
      expect(vl.ny).toBeCloseTo(vr.ny, 6);
      expect(vl.nz).toBeCloseTo(vr.nz, 6);

      if (vl.z < 4.5) {
        sameMatCount += 1;
        expect(vl.r).toBeCloseTo(vr.r, 6);
        expect(vl.g).toBeCloseTo(vr.g, 6);
        expect(vl.b).toBeCloseTo(vr.b, 6);
        expect(vl.roughness).toBeCloseTo(vr.roughness, 6);
      } else if (vl.z > 5.5) {
        mixedMatCount += 1;
        // Across the Grass|Ice material boundary, each side keeps its crisp unblurred roughness.
        expect(vl.roughness).toBeCloseTo(grassRough, 5);
        expect(vr.roughness).toBeCloseTo(iceRough, 5);
      }
    }
    expect(sharedCount).toBeGreaterThan(6);
    expect(sameMatCount).toBeGreaterThan(2);
    expect(mixedMatCount).toBeGreaterThan(1);

    // Mutate an interior voxel at x = 9 (lx = 1 in chunk 1) WITHOUT rebuilding chunk 0:
    // shared boundary vertex positions in chunk 1 must remain identical to chunk 0 (zero cracks!).
    world.set(9, 6, 4, MaterialId.Stone);
    meshSmoothVoxelChunk(world, 1, 0, 0, scratchRight, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });
    const rightSeamAfterEdit = collectSeam(scratchRight.opaque);
    for (const [key, vl] of leftSeam) {
      const vr = rightSeamAfterEdit.get(key);
      if (!vr) continue;
      expect(vr.x).toBe(vl.x);
      expect(vr.y).toBe(vl.y);
      expect(vr.z).toBe(vl.z);
    }
  });

  it("applies smooth crevice AO in ruts, blends material roughness, and seats smooth water flush without z-fighting", () => {
    const world = new VoxelWorld(16, 16, 16, 43, 16);
    // Flat stone floor at y = 0..4 with a 2-voxel-deep recessed channel at x = 6..7 and water inside.
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        const isTrench = x === 6 || x === 7;
        const maxSolidY = isTrench ? 2 : 4;
        for (let y = 0; y <= maxSolidY; y += 1) {
          world.set(x, y, z, x < 10 ? MaterialId.Stone : MaterialId.Ice);
          world.setShade(x, y, z, 0);
        }
        if (isTrench) {
          world.set(x, 3, z, MaterialId.Water);
          world.set(x, 4, z, MaterialId.Water);
        }
      }
    }

    const scratch = new ChunkMeshScratch(16);
    const posRef = scratch.opaque.positions;
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    // Compare luminance of open flat stone (x = 2, y = 5) vs trench floor stone (x = 7, y = 3).
    let openStoneLum = 0;
    let trenchStoneLum = 0;
    let stoneRough = 0;
    let iceRough = 0;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (Math.abs(v.z - 8) > 0.25) continue;
      if (Math.abs(v.x - 2) < 0.2 && Math.abs(v.y - 5) < 0.2) {
        openStoneLum = v.r + v.g + v.b;
        stoneRough = v.roughness;
      }
      if (Math.abs(v.x - 7) < 0.2 && v.y < 3.5) {
        trenchStoneLum = v.r + v.g + v.b;
      }
      if (Math.abs(v.x - 13) < 0.2 && Math.abs(v.y - 5) < 0.2) {
        iceRough = v.roughness;
      }
    }
    expect(openStoneLum).toBeGreaterThan(0);
    expect(trenchStoneLum).toBeGreaterThan(0);
    expect(trenchStoneLum).toBeLessThan(openStoneLum * 0.88);
    expect(iceRough).toBeLessThan(0.25);
    expect(stoneRough).toBeGreaterThan(0.75);

    // Water top surface must sit cleanly at y = 5.0 with UVs and zero bottom faces against stone.
    expect(scratch.water.vertexCount).toBeGreaterThan(0);
    expect(scratch.water.indexCount).toBeGreaterThan(0);
    expect(scratch.water.uvs).not.toBeNull();
    let waterTopCount = 0;
    for (let i = 0; i < scratch.water.vertexCount; i += 1) {
      const v = readVertex(scratch.water, i);
      if (v.z > 2 && v.z < 14) {
        expect(v.y).toBeCloseTo(5.0, 5);
        expect(v.ny).toBeGreaterThan(0.95);
        waterTopCount += 1;
      }
    }
    expect(waterTopCount).toBeGreaterThan(10);

    // Remeshing reuses pre-allocated scratch buffers without reallocation.
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });
    expect(scratch.opaque.positions).toBe(posRef);
  });

  it("meshes a 32x32x32 Drive-scale terrain chunk well within real-time frame budget", () => {
    const world = new VoxelWorld(64, 64, 64, 99, 32);
    for (let z = 0; z < 64; z += 1) {
      for (let x = 0; x < 64; x += 1) {
        const h = 13 + Math.round(Math.sin(x * 0.15) * 3 + Math.cos(z * 0.12) * 2);
        for (let y = 0; y <= h; y += 1) {
          world.set(x, y, z, y === h ? MaterialId.Grass : MaterialId.Earth);
        }
      }
    }

    const scratch = new ChunkMeshScratch(32);
    // Warm up JIT + workspace buffers.
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    const iterations = 10;
    const t0 = performance.now();
    for (let i = 0; i < iterations; i += 1) {
      meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
        cullBottomBoundary: true,
      });
    }
    const avgMs = (performance.now() - t0) / iterations;
    // Generous CI threshold under parallel Vitest worker load while guarding against regressions.
    expect(avgMs).toBeLessThan(25);
    expect(scratch.opaque.vertexCount).toBeGreaterThan(900);
    expect(scratch.opaque.indexCount).toBeGreaterThan(5000);
  });

  it("keeps brick wall mortar textures, material boundaries, and 90-degree edges crisp", () => {
    const world = new VoxelWorld(32, 32, 32, 71, 32);
    // Flat Grass ground at y = 0..3.
    for (let z = 0; z < 32; z += 1) {
      for (let x = 0; x < 32; x += 1) {
        for (let y = 0; y <= 3; y += 1) {
          world.set(x, y, z, MaterialId.Grass);
          world.setShade(x, y, z, 0);
        }
      }
    }

    // Masonry brick wall (6 thick x 12 tall x 16 wide) with 1-voxel Earth mortar lines.
    const minX = 10;
    const maxX = 16;
    const minZ = 8;
    const maxZ = 24;
    const baseY = 4;
    const topY = 16;
    for (let y = baseY; y < topY; y += 1) {
      const relY = y - baseY;
      const isTopCap = y === topY - 1;
      const isHorizontalMortar = !isTopCap && relY % 4 === 3;
      const jointShift = (Math.floor(relY / 4) & 1) * 4;
      for (let z = minZ; z < maxZ; z += 1) {
        const relZ = z - minZ;
        const isVerticalMortar =
          !isTopCap && !isHorizontalMortar && relZ > 0 && (relZ + jointShift) % 8 === 0;
        for (let x = minX; x < maxX; x += 1) {
          const isFace = x === minX || x === maxX - 1;
          const mat = isTopCap
            ? MaterialId.Clay
            : isFace
              ? isHorizontalMortar || isVerticalMortar
                ? MaterialId.Earth
                : MaterialId.Clay
              : MaterialId.Earth;
          world.set(x, y, z, mat);
          world.setShade(x, y, z, 0);
        }
      }
    }

    const scratch = new ChunkMeshScratch(32);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    const clayOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Clay, 0);
    const earthOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Earth, 0);
    const clayR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[clayOff] ?? 0;
    const earthR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[earthOff] ?? 0;
    const clayRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Clay);
    const earthRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Earth);
    const grassRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Grass);

    let frontWallClayTris = 0;
    let frontWallMortarTris = 0;
    let topCapTris = 0;
    let baseGrassTris = 0;

    for (let i = 0; i < scratch.opaque.indexCount; i += 3) {
      const v0 = readVertex(scratch.opaque, scratch.opaque.indices[i] ?? 0);
      const v1 = readVertex(scratch.opaque, scratch.opaque.indices[i + 1] ?? 0);
      const v2 = readVertex(scratch.opaque, scratch.opaque.indices[i + 2] ?? 0);

      // Every triangle must remain strictly outward-wound CCW.
      const [cx, cy, cz] = cross(
        v1.x - v0.x,
        v1.y - v0.y,
        v1.z - v0.z,
        v2.x - v0.x,
        v2.y - v0.y,
        v2.z - v0.z,
      );
      expect(
        cx * (v0.nx + v1.nx + v2.nx) + cy * (v0.ny + v1.ny + v2.ny) + cz * (v0.nz + v1.nz + v2.nz),
      ).toBeGreaterThan(0);

      const cxTri = (v0.x + v1.x + v2.x) / 3;
      const cyTri = (v0.y + v1.y + v2.y) / 3;
      const czTri = (v0.z + v1.z + v2.z) / 3;

      // Front -X brick wall face: must sit dead flat at x = minX with crisp (-1, 0, 0) normals.
      if (
        Math.abs(cxTri - minX) < 0.05 &&
        cyTri > baseY &&
        cyTri < topY &&
        czTri > minZ &&
        czTri < maxZ
      ) {
        for (const v of [v0, v1, v2]) {
          expect(v.x).toBeCloseTo(minX, 5);
          expect(v.nx).toBeCloseTo(-1, 5);
          expect(v.ny).toBeCloseTo(0, 5);
          expect(v.nz).toBeCloseTo(0, 5);
        }
        // Check a mid-wall horizontal mortar row (relY = 3 => y in [7, 8]) vs adjacent brick row (y in [8, 9]).
        if (cyTri > 7.05 && cyTri < 7.95 && czTri > minZ + 1 && czTri < maxZ - 1) {
          frontWallMortarTris += 1;
          for (const v of [v0, v1, v2]) {
            // Pure unblurred Earth mortar (full contrast, zero Clay bleed).
            expect(v.roughness).toBeCloseTo(earthRough, 5);
            expect(v.r).toBeCloseTo(earthR, 2);
          }
        } else if (cyTri > 8.05 && cyTri < 8.95 && czTri > minZ + 1 && czTri < minZ + 3.9) {
          frontWallClayTris += 1;
          for (const v of [v0, v1, v2]) {
            // Pure unblurred Clay brick (full contrast, zero Earth bleed).
            expect(v.roughness).toBeCloseTo(clayRough, 5);
            expect(v.r).toBeCloseTo(clayR, 2);
          }
        }
      }

      // Top +Y wall cap: must sit dead flat at y = topY with crisp (0, 1, 0) normals right to its 90° edges.
      if (
        Math.abs(cyTri - topY) < 0.05 &&
        cxTri > minX &&
        cxTri < maxX &&
        czTri > minZ &&
        czTri < maxZ
      ) {
        topCapTris += 1;
        for (const v of [v0, v1, v2]) {
          expect(v.y).toBeCloseTo(topY, 5);
          expect(v.nx).toBeCloseTo(0, 5);
          expect(v.ny).toBeCloseTo(1, 5);
          expect(v.nz).toBeCloseTo(0, 5);
          expect(v.roughness).toBeCloseTo(clayRough, 5);
        }
      }

      // Grass floor directly touching the base of the front brick wall: no Clay/Earth bleed or normal tilt.
      if (
        Math.abs(cyTri - baseY) < 0.05 &&
        cxTri > minX - 1 &&
        cxTri < minX &&
        czTri > minZ + 1 &&
        czTri < maxZ - 1
      ) {
        baseGrassTris += 1;
        for (const v of [v0, v1, v2]) {
          expect(v.y).toBeCloseTo(baseY, 5);
          expect(v.ny).toBeCloseTo(1, 5);
          expect(v.roughness).toBeCloseTo(grassRough, 5);
        }
      }
    }

    expect(frontWallMortarTris).toBeGreaterThanOrEqual(20);
    expect(frontWallClayTris).toBeGreaterThanOrEqual(4);
    expect(topCapTris).toBeGreaterThanOrEqual(60);
    expect(baseGrassTris).toBeGreaterThanOrEqual(20);
  });

  it("prevents 1-voxel vertical remnants from collapsing into thin needle spikes", () => {
    const world = new VoxelWorld(16, 16, 16, 83, 16);
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        for (let y = 0; y <= 2; y += 1) {
          world.set(x, y, z, MaterialId.Grass);
        }
      }
    }
    // Isolated 1-voxel-wide vertical remnant pillar (like smashed brick wall debris).
    for (let y = 3; y <= 6; y += 1) {
      world.set(8, y, 8, MaterialId.Earth);
    }

    const scratch = new ChunkMeshScratch(16);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    let minTopX = Number.POSITIVE_INFINITY;
    let maxTopX = Number.NEGATIVE_INFINITY;
    let minTopZ = Number.POSITIVE_INFINITY;
    let maxTopZ = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (v.y > 6.2) {
        if (v.x < minTopX) minTopX = v.x;
        if (v.x > maxTopX) maxTopX = v.x;
        if (v.z < minTopZ) minTopZ = v.z;
        if (v.z > maxTopZ) maxTopZ = v.z;
      }
    }
    expect(maxTopX - minTopX).toBeGreaterThanOrEqual(0.4);
    expect(maxTopZ - minTopZ).toBeGreaterThanOrEqual(0.4);
  });

  it("keeps flat masonry wall normals exact across chunk boundaries with zero seam tilt", () => {
    const world = new VoxelWorld(16, 16, 16, 97, 8);
    // Flat floor at y = 0..1 and a 4-thick x 8-tall brick wall straddling the z = 8 chunk seam.
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        world.set(x, 0, z, MaterialId.Grass);
        world.set(x, 1, z, MaterialId.Grass);
      }
    }
    for (let y = 2; y < 10; y += 1) {
      for (let z = 2; z < 14; z += 1) {
        for (let x = 6; x < 10; x += 1) {
          const isMortar = y % 4 === 1;
          world.set(x, y, z, isMortar ? MaterialId.Earth : MaterialId.Clay);
        }
      }
    }

    const scratchA = new ChunkMeshScratch(8);
    const scratchB = new ChunkMeshScratch(8);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratchA, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });
    meshSmoothVoxelChunk(world, 0, 0, 1, scratchB, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    let seamWallVerts = 0;
    for (const layer of [scratchA.opaque, scratchB.opaque]) {
      for (let i = 0; i < layer.indexCount; i += 1) {
        const v = readVertex(layer, layer.indices[i] ?? 0);
        if (Math.abs(v.x - 6) < 0.05 && Math.abs(v.z - 8) < 0.05 && v.y > 2.5 && v.y < 9.5) {
          seamWallVerts += 1;
          expect(v.nx).toBeCloseTo(-1, 5);
          expect(v.ny).toBeCloseTo(0, 5);
          expect(v.nz).toBeCloseTo(0, 5);
        }
      }
    }
    expect(seamWallVerts).toBeGreaterThan(8);
  });

  it("preserves exact seam continuity, flat-interior normals/AO, and shade-filtered colors across a rutted 32x32x32 boundary", () => {
    const world = new VoxelWorld(64, 32, 32, 4242, 32);
    // Multi-material layered terrain (Stone -> Earth -> Sand/Snow/PackedSnow) across x = 32 chunk seam.
    for (let z = 0; z < 32; z += 1) {
      for (let x = 0; x < 64; x += 1) {
        world.fillColumnRange(x, z, 0, 8, MaterialId.Stone);
        world.fillColumnRange(x, z, 8, 12, MaterialId.Earth);
        const topMat = z < 16 ? MaterialId.Sand : MaterialId.Snow;
        world.fillColumnRange(x, z, 12, 16, topMat);
      }
    }
    // Carve a 2-voxel-deep rut with a PackedSnow floor and raised side berms straddling x = 32.
    for (let x = 22; x < 42; x += 1) {
      for (let z = 14; z <= 17; z += 1) {
        world.set(x, 15, z, MaterialId.Empty);
        world.set(x, 14, z, MaterialId.Empty);
        if (z === 16 || z === 17) {
          world.set(x, 13, z, MaterialId.PackedSnow);
        }
      }
      world.set(x, 16, 12, MaterialId.Sand);
      world.set(x, 16, 19, MaterialId.Snow);
    }

    const scratchL = new ChunkMeshScratch(32);
    const scratchR = new ChunkMeshScratch(32);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratchL, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });
    meshSmoothVoxelChunk(world, 1, 0, 0, scratchR, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    // 1. Collect all vertices lying on the x = 32 chunk boundary and verify bit-for-bit seam parity.
    const mapSeam = (layer: typeof scratchL.opaque) => {
      const byKey = new Map<string, ReturnType<typeof readVertex>[]>();
      for (let i = 0; i < layer.vertexCount; i += 1) {
        const v = readVertex(layer, i);
        if (Math.abs(v.x - 32) < 1e-4) {
          const key = `${Math.round(v.y * 100)}_${Math.round(v.z * 100)}_${Math.round(v.roughness * 100)}`;
          const list = byKey.get(key) ?? [];
          list.push(v);
          byKey.set(key, list);
        }
      }
      return byKey;
    };
    const seamL = mapSeam(scratchL.opaque);
    const seamR = mapSeam(scratchR.opaque);
    expect(seamL.size).toBeGreaterThan(20);
    expect(seamL.size).toBe(seamR.size);
    for (const [key, vertsL] of seamL) {
      const vertsR = seamR.get(key);
      expect(vertsR).toBeDefined();
      expect(vertsR?.length).toBe(vertsL.length);
      if (vertsR && vertsL[0] && vertsR[0]) {
        expect(vertsL[0].y).toBeCloseTo(vertsR[0].y, 5);
        expect(vertsL[0].z).toBeCloseTo(vertsR[0].z, 5);
        expect(vertsL[0].nx).toBeCloseTo(vertsR[0].nx, 5);
        expect(vertsL[0].ny).toBeCloseTo(vertsR[0].ny, 5);
        expect(vertsL[0].nz).toBeCloseTo(vertsR[0].nz, 5);
        expect(vertsL[0].r).toBeCloseTo(vertsR[0].r, 5);
        expect(vertsL[0].g).toBeCloseTo(vertsR[0].g, 5);
        expect(vertsL[0].b).toBeCloseTo(vertsR[0].b, 5);
      }
    }

    // 2. Flat interior Sand vertices far from the rut (x in [4..16], z in [4..8]) must have exact
    //    (0, 1, 0) normal, y = 16, Sand roughness, and un-occluded AO (matching palette luminance).
    const sandRough = DEFAULT_MATERIAL_PALETTE.roughnessOf(MaterialId.Sand);
    let minSandR = Number.POSITIVE_INFINITY;
    let maxSandR = Number.NEGATIVE_INFINITY;
    for (let s = 0; s < 4; s += 1) {
      const off = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Sand, s);
      const r = DEFAULT_MATERIAL_PALETTE.linearRgbLut[off] ?? 0;
      if (r < minSandR) minSandR = r;
      if (r > maxSandR) maxSandR = r;
    }

    let flatChecked = 0;
    let rutSlopeChecked = 0;
    let rutFloorChecked = 0;
    for (let i = 0; i < scratchL.opaque.vertexCount; i += 1) {
      const v = readVertex(scratchL.opaque, i);
      if (v.x >= 4 && v.x <= 16 && v.z >= 4 && v.z <= 8 && v.y > 15.5) {
        flatChecked += 1;
        expect(v.y).toBeCloseTo(16, 5);
        expect(v.nx).toBeCloseTo(0, 5);
        expect(v.ny).toBeCloseTo(1, 5);
        expect(v.nz).toBeCloseTo(0, 5);
        expect(v.roughness).toBeCloseTo(sandRough, 5);
        expect(v.r).toBeGreaterThanOrEqual(minSandR - 1e-4);
        expect(v.r).toBeLessThanOrEqual(maxSandR + 1e-4);
      }
      if (v.x >= 24 && v.x <= 30 && v.z >= 13.2 && v.z <= 14.8 && v.y > 14.1 && v.y < 15.9) {
        rutSlopeChecked += 1;
        expect(v.ny).toBeLessThan(0.99);
        expect(v.nz).toBeGreaterThan(0.05);
      }
      if (v.x >= 25 && v.x <= 29 && v.z >= 14.5 && v.z <= 15.5 && v.y > 13.5 && v.y < 14.5) {
        rutFloorChecked += 1;
        // Rut floor receives hemisphere AO darkening compared to open flat terrain.
        expect(v.r).toBeLessThan(maxSandR * 0.96);
      }
    }
    expect(flatChecked).toBeGreaterThan(30);
    expect(rutSlopeChecked).toBeGreaterThan(4);
    expect(rutFloorChecked).toBeGreaterThan(2);
  });

  it("keeps shared chunk seam vertices aligned after incremental rebuilds of PAD=2 edits at lx=1", () => {
    const world = new VoxelWorld(32, 16, 16, 101, 16);
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 32; x += 1) {
        for (let y = 0; y <= 3; y += 1) {
          world.set(x, y, z, MaterialId.Sand);
        }
      }
    }
    for (let z = 0; z < 16; z += 1) {
      for (let x = 16; x < 32; x += 1) {
        for (let y = 4; y <= 6; y += 1) {
          world.set(x, y, z, MaterialId.Sand);
        }
      }
    }

    const meshes = new Map<string, [number, number, number][]>();
    const scratch = new ChunkMeshScratch(16);
    const rebuild = (cx: number, cy: number, cz: number): void => {
      meshSmoothVoxelChunk(world, cx, cy, cz, scratch, DEFAULT_MATERIAL_PALETTE, {
        cullBottomBoundary: true,
      });
      const seamVerts: [number, number, number][] = [];
      for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
        const v = readVertex(scratch.opaque, i);
        if (Math.abs(v.x - 16) < 0.501 && Math.abs(v.z - 8) < 0.501) {
          seamVerts.push([v.x, v.y, v.z]);
        }
      }
      meshes.set(`${cx},${cy},${cz}`, seamVerts);
    };

    const queue = new ChunkRebuildQueue();
    queue.sync(world, rebuild);

    // Remove only lx = 1 (x = 17) inside chunk (1,0,0), flipping detectSharpCrease on the x = 16 seam.
    for (let z = 0; z < 16; z += 1) {
      for (let y = 4; y <= 6; y += 1) {
        world.set(17, y, z, MaterialId.Empty);
      }
    }
    const rebuiltKeys: string[] = [];
    queue.sync(world, (cx, cy, cz) => {
      rebuiltKeys.push(`${cx},${cy},${cz}`);
      rebuild(cx, cy, cz);
    });

    expect(rebuiltKeys.sort()).toEqual(["0,0,0", "1,0,0"]);
    const leftVerts = meshes.get("0,0,0") ?? [];
    const rightVerts = meshes.get("1,0,0") ?? [];
    expect(leftVerts.length).toBeGreaterThan(0);
    for (const lv of leftVerts) {
      if (Math.abs(lv[0] - 16) >= 0.499) continue;
      let nearest = Number.POSITIVE_INFINITY;
      for (const rv of rightVerts) {
        const d = Math.hypot(lv[0] - rv[0], lv[1] - rv[1], lv[2] - rv[2]);
        if (d < nearest) nearest = d;
      }
      expect(nearest).toBeLessThan(1e-4);
    }
  });

  it("blends mixed organic soils (Grass, Earth, Clay) seamlessly without harsh per-voxel split seams", () => {
    const world = new VoxelWorld(16, 16, 16, 137, 16);
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        for (let y = 0; y <= 3; y += 1) {
          world.set(x, y, z, MaterialId.Earth);
          world.setShade(x, y, z, 0);
        }
        // Intermixed Grass, Earth, and Clay across the top surface (like a dug/dumped dirt pile).
        const topMat =
          (x + z) % 3 === 0
            ? MaterialId.Grass
            : (x + z) % 3 === 1
              ? MaterialId.Clay
              : MaterialId.Earth;
        world.set(x, 4, z, topMat);
        world.setShade(x, 4, z, 0);
      }
    }

    const scratch = new ChunkMeshScratch(16);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    const grassOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Grass, 0);
    const clayOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Clay, 0);
    const grassR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[grassOff] ?? 0;
    const clayR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[clayOff] ?? 0;

    // Collect interior top-surface vertices by rounded XZ position: there must be NO duplicated
    // material-split vertices at the same position, and colors must blend smoothly between Grass & Clay.
    const byPos = new Map<string, VertexData[]>();
    let intermediateBlendedCount = 0;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (v.x > 2 && v.x < 14 && v.z > 2 && v.z < 14 && Math.abs(v.y - 5) < 0.1) {
        const key = `${Math.round(v.x * 100)}_${Math.round(v.z * 100)}`;
        const list = byPos.get(key) ?? [];
        list.push(v);
        byPos.set(key, list);
        if (v.r > Math.min(grassR, clayR) + 0.01 && v.r < Math.max(grassR, clayR) - 0.01) {
          intermediateBlendedCount += 1;
        }
      }
    }

    expect(byPos.size).toBeGreaterThan(50);
    for (const verts of byPos.values()) {
      expect(verts).toHaveLength(1);
    }
    expect(intermediateBlendedCount).toBeGreaterThan(40);
  });

  it("blends steep vertical excavated soil berms (Grass, Earth, Clay) smoothly without pixelated 1x1 squares or harsh 90-degree edges", () => {
    const world = new VoxelWorld(16, 16, 16, 193, 16);
    for (let z = 0; z < 16; z += 1) {
      for (let x = 0; x < 16; x += 1) {
        for (let y = 0; y <= 3; y += 1) {
          world.set(x, y, z, y === 3 ? MaterialId.Grass : MaterialId.Earth);
          world.setShade(x, y, z, 0);
        }
      }
    }
    // Raise a 4-voxel-tall dug soil berm at z = 8..11 mixing Grass, Earth, and Clay across its vertical face.
    for (let z = 8; z <= 11; z += 1) {
      for (let x = 3; x <= 12; x += 1) {
        for (let y = 4; y <= 7; y += 1) {
          const mat =
            (x + y + z) % 3 === 0
              ? MaterialId.Grass
              : (x + y + z) % 3 === 1
                ? MaterialId.Clay
                : MaterialId.Earth;
          world.set(x, y, z, mat);
          world.setShade(x, y, z, 0);
        }
      }
    }

    const scratch = new ChunkMeshScratch(16);
    meshSmoothVoxelChunk(world, 0, 0, 0, scratch, DEFAULT_MATERIAL_PALETTE, {
      cullBottomBoundary: true,
    });

    const grassOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Grass, 0);
    const clayOff = DEFAULT_MATERIAL_PALETTE.colorOffset(MaterialId.Clay, 0);
    const grassR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[grassOff] ?? 0;
    const clayR = DEFAULT_MATERIAL_PALETTE.linearRgbLut[clayOff] ?? 0;

    // Every vertex along the vertical front face of the dug berm (z ≈ 8, y in [4.5..7.5]) must
    // stay smoothly merged (no duplicated material-split seams) and carry blended soil colors.
    const byPos = new Map<string, VertexData[]>();
    let blendedCount = 0;
    let curvedCrestCount = 0;
    for (let i = 0; i < scratch.opaque.vertexCount; i += 1) {
      const v = readVertex(scratch.opaque, i);
      if (v.x > 4 && v.x < 11 && v.z > 7.4 && v.z < 8.6 && v.y > 4.4 && v.y < 8.1) {
        const key = `${Math.round(v.x * 100)}_${Math.round(v.y * 100)}_${Math.round(v.z * 100)}`;
        const list = byPos.get(key) ?? [];
        list.push(v);
        byPos.set(key, list);
        if (v.r > Math.min(grassR, clayR) + 0.008 && v.r < Math.max(grassR, clayR) - 0.008) {
          blendedCount += 1;
        }
        if (v.y > 7.2 && v.ny > 0.15 && v.ny < 0.98) {
          curvedCrestCount += 1;
        }
      }
    }

    expect(byPos.size).toBeGreaterThan(15);
    for (const verts of byPos.values()) {
      expect(verts).toHaveLength(1);
    }
    expect(blendedCount).toBeGreaterThan(10);
    expect(curvedCrestCount).toBeGreaterThan(3);
  });
});
