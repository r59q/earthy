import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import { ClodPool, DustPool, EjectaPool, SoaPool } from "./voxelDebrisPools.ts";

describe("SoaPool and debris pool wrappers", () => {
  it("allocates, swap-removes flat and strided columns intact, and resets with SoaPool", () => {
    const pool = new SoaPool(
      3,
      { pos: Float32Array, id: Uint16Array, signed: Int16Array },
      { sub: Float32Array, tag: Uint8Array },
      2,
    );

    const s0 = pool.allocate();
    const s1 = pool.allocate();
    const s2 = pool.allocate();
    expect([s0, s1, s2]).toEqual([0, 1, 2]);
    expect(pool.allocate()).toBe(-1);
    expect(pool.count).toBe(3);

    for (let i = 0; i < 3; i += 1) {
      pool.data.pos[i] = (i + 1) * 10.5;
      pool.data.id[i] = 100 + i;
      pool.data.signed[i] = -5 - i;
      pool.strided.sub[i * 2] = i * 2 + 0.25;
      pool.strided.sub[i * 2 + 1] = i * 2 + 0.75;
      pool.strided.tag[i * 2] = i + 1;
      pool.strided.tag[i * 2 + 1] = i + 11;
    }

    // Out-of-bounds swapRemove is a safe no-op.
    pool.swapRemove(-1);
    pool.swapRemove(3);
    expect(pool.count).toBe(3);

    // Removing slot 0 moves slot 2 into slot 0 across all flat and strided columns.
    pool.swapRemove(0);
    expect(pool.count).toBe(2);
    expect(pool.data.pos[0]).toBeCloseTo(31.5, 5);
    expect(pool.data.id[0]).toBe(102);
    expect(pool.data.signed[0]).toBe(-7);
    expect(pool.strided.sub[0]).toBeCloseTo(4.25, 5);
    expect(pool.strided.sub[1]).toBeCloseTo(4.75, 5);
    expect(pool.strided.tag[0]).toBe(3);
    expect(pool.strided.tag[1]).toBe(13);

    // Slot 1 remains untouched.
    expect(pool.data.id[1]).toBe(101);
    expect(pool.strided.tag[2]).toBe(2);

    // Removing the last slot decrements count without touching slot 0.
    pool.swapRemove(1);
    expect(pool.count).toBe(1);
    expect(pool.data.id[0]).toBe(102);

    pool.reset();
    expect(pool.count).toBe(0);
    expect(pool.allocate()).toBe(0);
  });

  it("manages EjectaPool spawning, capacity limits, swap-remove across all fields, and view syncing", () => {
    const pool = new EjectaPool(2);
    expect(pool.view.count).toBe(0);
    expect(pool.view.capacity).toBe(2);

    expect(pool.spawn(1, 2, 3, 4, 5, 6, MaterialId.Grass, 1, 2, 10, 11, 5, 12, 20, -3)).toBe(true);
    expect(pool.spawn(7, 8, 9, -4, 15, -6, MaterialId.Clay, 3, 1, 14, 15, 6, 16, 25, 4)).toBe(true);
    expect(pool.spawn(0, 0, 0, 0, 0, 0, MaterialId.Earth, 0, 0, 0, 0, 1, 1, 0, 0)).toBe(false);

    pool.data.age[1] = 42;
    pool.data.previousX[1] = 6.5;
    expect(pool.view.count).toBe(2);

    pool.removeAt(0);
    expect(pool.count).toBe(1);
    expect(pool.view.count).toBe(1);
    expect(pool.view.x[0]).toBe(7);
    expect(pool.view.y[0]).toBe(8);
    expect(pool.view.z[0]).toBe(9);
    expect(pool.view.previousX[0]).toBe(6.5);
    expect(pool.view.vx[0]).toBe(-4);
    expect(pool.view.vy[0]).toBe(15);
    expect(pool.view.vz[0]).toBe(-6);
    expect(pool.view.material[0]).toBe(MaterialId.Clay);
    expect(pool.view.shade[0]).toBe(3);
    expect(pool.data.age[0]).toBe(42);
    expect(pool.data.bounces[0]).toBe(1);
    expect(pool.data.craterX[0]).toBe(14);
    expect(pool.data.craterZ[0]).toBe(15);
    expect(pool.data.craterRadius[0]).toBe(6);
    expect(pool.data.surfaceY[0]).toBe(16);
    expect(pool.data.maxRange[0]).toBe(25);
    expect(pool.data.minY[0]).toBe(4);

    pool.reset();
    expect(pool.count).toBe(0);
    expect(pool.view.count).toBe(0);
  });

  it("tracks ClodPool sub-voxels and totalVoxels accurately across append, swap-remove, and reset", () => {
    const pool = new ClodPool(2, 3);

    const c0 = pool.allocateWithFirstVoxel(1.5, 2.5, 3.5, MaterialId.Earth, 1);
    expect(c0).toBe(0);
    expect(pool.appendVoxel(c0, 2.5, 2.5, 3.5, MaterialId.Grass, 2)).toBe(true);
    expect(pool.appendVoxel(c0, 3.5, 2.5, 3.5, MaterialId.Clay, 0)).toBe(true);
    // Exceeding maxVoxelsPerClod returns false without mutating totalVoxels.
    expect(pool.appendVoxel(c0, 4.5, 2.5, 3.5, MaterialId.Sand, 0)).toBe(false);

    const c1 = pool.allocateWithFirstVoxel(9.5, 8.5, 7.5, MaterialId.Clay, 3);
    expect(c1).toBe(1);
    expect(pool.appendVoxel(c1, 10.5, 8.5, 7.5, MaterialId.Stone, 1)).toBe(true);
    // Exceeding clod capacity returns -1.
    expect(pool.allocateWithFirstVoxel(0, 0, 0, MaterialId.Earth, 0)).toBe(-1);

    pool.data.x[1] = 10;
    pool.data.qw[1] = 0.5;
    pool.data.wx[1] = 2.25;
    pool.data.minY[1] = -2;

    expect(pool.count).toBe(2);
    expect(pool.totalVoxels).toBe(5);
    expect(pool.view.count).toBe(2);
    expect(pool.view.totalVoxels).toBe(5);

    // Removing clod 0 (3 voxels) moves clod 1 (2 voxels) into slot 0 and updates totalVoxels.
    pool.removeAt(0);
    expect(pool.count).toBe(1);
    expect(pool.totalVoxels).toBe(2);
    expect(pool.view.totalVoxels).toBe(2);
    expect(pool.data.voxelCount[0]).toBe(2);
    expect(pool.data.x[0]).toBe(10);
    expect(pool.data.qw[0]).toBe(0.5);
    expect(pool.data.wx[0]).toBe(2.25);
    expect(pool.data.minY[0]).toBe(-2);
    expect(pool.voxels.voxelOffsetX[0]).toBe(9.5);
    expect(pool.voxels.voxelOffsetX[1]).toBe(10.5);
    expect(pool.voxels.voxelMaterial[0]).toBe(MaterialId.Clay);
    expect(pool.voxels.voxelMaterial[1]).toBe(MaterialId.Stone);
    expect(pool.voxels.voxelShade[0]).toBe(3);
    expect(pool.voxels.voxelShade[1]).toBe(1);

    pool.reset();
    expect(pool.count).toBe(0);
    expect(pool.totalVoxels).toBe(0);
    expect(pool.view.totalVoxels).toBe(0);
  });

  it("manages DustPool spawning, swap-remove, capacity limits, and reset", () => {
    const pool = new DustPool(2);
    expect(pool.spawn(1, 2, 3, 4, 5, 6, MaterialId.Sand, 2, 0.4, 20)).toBe(true);
    expect(pool.spawn(9, 8, 7, -1, 2, -3, MaterialId.Water, 1, 0.75, 35)).toBe(true);
    expect(pool.spawn(0, 0, 0, 0, 0, 0, MaterialId.Earth, 0, 0.2, 10)).toBe(false);

    pool.data.age[1] = 12;
    pool.removeAt(0);

    expect(pool.count).toBe(1);
    expect(pool.view.count).toBe(1);
    expect(pool.view.x[0]).toBe(9);
    expect(pool.view.y[0]).toBe(8);
    expect(pool.view.z[0]).toBe(7);
    expect(pool.view.size[0]).toBeCloseTo(0.75, 5);
    expect(pool.view.age[0]).toBe(12);
    expect(pool.view.maxAge[0]).toBe(35);
    expect(pool.view.material[0]).toBe(MaterialId.Water);
    expect(pool.view.shade[0]).toBe(1);

    pool.reset();
    expect(pool.count).toBe(0);
    expect(pool.view.count).toBe(0);
  });
});
