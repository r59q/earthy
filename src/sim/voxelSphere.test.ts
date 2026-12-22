import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import {
  hasSphereVoxelOverlap,
  type MutableNormal3,
  normalizeOutwardNormal,
  scanOccupiedSphereVoxels,
  type VoxelSphereGrid,
} from "./voxelSphere.ts";

function makeGrid(width: number, height: number, depth: number) {
  const strideZ = width;
  const strideY = width * depth;
  const cells = new Uint8Array(width * height * depth);
  const grid: VoxelSphereGrid & {
    set(x: number, y: number, z: number, mat: MaterialId): void;
  } = {
    width,
    height,
    depth,
    strideZ,
    strideY,
    getCell(x, y, z) {
      if (x < 0 || x >= width || y < 0 || y >= height || z < 0 || z >= depth) {
        return MaterialId.Empty;
      }
      return (cells[y * strideY + z * strideZ + x] ?? MaterialId.Empty) as MaterialId;
    },
    set(x, y, z, mat) {
      cells[y * strideY + z * strideZ + x] = mat;
    },
  };
  return grid;
}

interface RecordedHit {
  x: number;
  y: number;
  z: number;
  ox: number;
  oy: number;
  oz: number;
  material: MaterialId;
}

function recordHit(
  x: number,
  y: number,
  z: number,
  ox: number,
  oy: number,
  oz: number,
  material: MaterialId,
  hits: RecordedHit[],
): boolean {
  hits.push({ x, y, z, ox, oy, oz, material });
  return false;
}

function stopAfterTwo(
  x: number,
  y: number,
  z: number,
  ox: number,
  oy: number,
  oz: number,
  material: MaterialId,
  hits: RecordedHit[],
): boolean {
  hits.push({ x, y, z, ox, oy, oz, material });
  return hits.length >= 2;
}

describe("voxelSphere helpers", () => {
  it("visits occupied voxels inside the clamped sphere in deterministic (y, z, x) order", () => {
    const grid = makeGrid(10, 10, 10);
    // Center at (4.5, 4.5, 4.5), radius = 1.5 -> voxel centers within distance 1.5.
    grid.set(4, 4, 4, MaterialId.Earth); // dist = 0 (inside)
    grid.set(5, 4, 4, MaterialId.Clay); // dist = 1 (inside)
    grid.set(4, 3, 4, MaterialId.Stone); // dist = 1 (inside)
    grid.set(5, 4, 5, MaterialId.Grass); // dist = sqrt(2) <= 1.5 (inside)
    grid.set(5, 5, 5, MaterialId.Sand); // dist = sqrt(3) > 1.5 (outside)
    grid.set(2, 4, 4, MaterialId.Stone); // dist = 2 > 1.5 (outside)

    const hits: RecordedHit[] = [];
    const stoppedEarly = scanOccupiedSphereVoxels(grid, 4.5, 4.5, 4.5, 1.5, recordHit, hits);

    expect(stoppedEarly).toBe(false);
    expect(hits).toEqual([
      { x: 4, y: 3, z: 4, ox: 0, oy: -1, oz: 0, material: MaterialId.Stone },
      { x: 4, y: 4, z: 4, ox: 0, oy: 0, oz: 0, material: MaterialId.Earth },
      { x: 5, y: 4, z: 4, ox: 1, oy: 0, oz: 0, material: MaterialId.Clay },
      { x: 5, y: 4, z: 5, ox: 1, oy: 0, oz: 1, material: MaterialId.Grass },
    ]);
  });

  it("supports early exit from visitor and fast overlap queries", () => {
    const grid = makeGrid(8, 8, 8);
    expect(hasSphereVoxelOverlap(grid, 4, 4, 4, 2)).toBe(false);

    grid.set(3, 3, 3, MaterialId.Earth);
    grid.set(4, 3, 3, MaterialId.Clay);
    grid.set(4, 4, 4, MaterialId.Stone);

    expect(hasSphereVoxelOverlap(grid, 4, 4, 4, 2)).toBe(true);

    const hits: RecordedHit[] = [];
    const stoppedEarly = scanOccupiedSphereVoxels(grid, 4, 4, 4, 2, stopAfterTwo, hits);
    expect(stoppedEarly).toBe(true);
    expect(hits).toHaveLength(2);
    expect(hits[0]?.material).toBe(MaterialId.Earth);
    expect(hits[1]?.material).toBe(MaterialId.Clay);
  });

  it("treats out-of-bounds space as open air and guards non-positive/NaN radii", () => {
    const grid = makeGrid(6, 6, 6);
    grid.set(0, 0, 0, MaterialId.Stone);
    grid.set(5, 5, 5, MaterialId.Stone);

    // Sphere completely outside bounds.
    expect(hasSphereVoxelOverlap(grid, -4, 0.5, 0.5, 2)).toBe(false);
    expect(hasSphereVoxelOverlap(grid, 10, 5.5, 5.5, 2)).toBe(false);
    // Sphere straddling corner hits boundary voxel.
    expect(hasSphereVoxelOverlap(grid, -0.5, 0.5, 0.5, 1.0)).toBe(true);
    // Exact center match at radius 0.
    expect(hasSphereVoxelOverlap(grid, 0.5, 0.5, 0.5, 0)).toBe(true);
    expect(hasSphereVoxelOverlap(grid, 0.6, 0.5, 0.5, 0)).toBe(false);
    // Negative and NaN radii safely return false.
    expect(hasSphereVoxelOverlap(grid, 0.5, 0.5, 0.5, -1)).toBe(false);
    expect(hasSphereVoxelOverlap(grid, 0.5, 0.5, 0.5, Number.NaN)).toBe(false);
  });

  it("normalizes outward normals in place with a +Y fallback for degenerate vectors", () => {
    const out: MutableNormal3 = { normalX: 0, normalY: 0, normalZ: 0 };

    const res = normalizeOutwardNormal(3, 4, 0, out);
    expect(res).toBe(out);
    expect(out.normalX).toBeCloseTo(0.6, 6);
    expect(out.normalY).toBeCloseTo(0.8, 6);
    expect(out.normalZ).toBe(0);

    normalizeOutwardNormal(0, 0, 0, out);
    expect(out).toEqual({ normalX: 0, normalY: 1, normalZ: 0 });

    normalizeOutwardNormal(1e-9, -1e-9, 1e-9, out);
    expect(out).toEqual({ normalX: 0, normalY: 1, normalZ: 0 });
  });
});
