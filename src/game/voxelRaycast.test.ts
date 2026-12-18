import { describe, expect, it } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { intersectHorizontalPlane, raycastVoxelWorld, resolveBrushTarget } from "./voxelRaycast.ts";

describe("3D voxel DDA raycaster & fallback plane", () => {
  it("hits the top face of an occupied voxel and resolves adjacent paint vs direct erase targets", () => {
    const world = new VoxelWorld(16, 16, 16, 1, 8);
    world.set(8, 4, 8, MaterialId.Stone);

    const hit = raycastVoxelWorld(world, {
      origin: { x: 8.5, y: 20, z: 8.5 },
      direction: { x: 0, y: -1, z: 0 },
    });

    expect(hit).not.toBeNull();
    expect(hit?.kind).toBe("voxel");
    expect(hit?.voxel).toEqual({ x: 8, y: 4, z: 8 });
    expect(hit?.normal).toEqual({ x: 0, y: 1, z: 0 });
    expect(hit?.adjacent).toEqual({ x: 8, y: 5, z: 8 });

    if (hit) {
      expect(resolveBrushTarget(hit, MaterialId.Sand)).toEqual({ x: 8, y: 5, z: 8 });
      expect(resolveBrushTarget(hit, MaterialId.Empty)).toEqual({ x: 8, y: 4, z: 8 });
    }
  });

  it("hits a vertical side face of a voxel column with accurate outward normal", () => {
    const world = new VoxelWorld(16, 16, 16, 1, 8);
    for (let y = 0; y <= 6; y += 1) {
      world.set(10, y, 7, MaterialId.Earth);
    }

    const hit = raycastVoxelWorld(world, {
      origin: { x: 24, y: 3.5, z: 7.5 },
      direction: { x: -1, y: 0, z: 0 },
    });

    expect(hit).not.toBeNull();
    expect(hit?.kind).toBe("voxel");
    expect(hit?.voxel).toEqual({ x: 10, y: 3, z: 7 });
    expect(hit?.normal).toEqual({ x: 1, y: 0, z: 0 });
    expect(hit?.adjacent).toEqual({ x: 11, y: 3, z: 7 });
  });

  it("handles oblique rays across multiple voxel boundaries without skipping thin walls", () => {
    const world = new VoxelWorld(20, 20, 20, 1, 8);
    for (let y = 0; y < 10; y += 1) {
      for (let z = 0; z < 20; z += 1) {
        world.set(10, y, z, MaterialId.Clay);
      }
    }

    const inv = 1 / Math.hypot(-1, -0.5, -0.4);
    const hit = raycastVoxelWorld(world, {
      origin: { x: 18.2, y: 8.6, z: 13.1 },
      direction: { x: -1 * inv, y: -0.5 * inv, z: -0.4 * inv },
    });

    expect(hit).not.toBeNull();
    expect(hit?.kind).toBe("voxel");
    expect(hit?.voxel.x).toBe(10);
    expect(hit?.normal).toEqual({ x: 1, y: 0, z: 0 });
    expect(hit?.adjacent.x).toBe(11);
  });

  it("falls back to the interactive horizontal plane when the world is empty or ray misses voxels", () => {
    const world = new VoxelWorld(32, 24, 32, 1, 8);
    const inv = 1 / Math.hypot(0, -1, -1);

    const hit = raycastVoxelWorld(world, {
      origin: { x: 16.5, y: 12, z: 28.5 },
      direction: { x: 0, y: -1 * inv, z: -1 * inv },
    });

    expect(hit).not.toBeNull();
    expect(hit?.kind).toBe("plane");
    expect(hit?.voxel).toEqual({ x: 16, y: 0, z: 16 });
    expect(hit?.normal).toEqual({ x: 0, y: 1, z: 0 });
    expect(hit?.adjacent).toEqual({ x: 16, y: 0, z: 16 });

    // Disable plane fallback returns null on empty world.
    const miss = raycastVoxelWorld(
      world,
      {
        origin: { x: 16.5, y: 12, z: 28.5 },
        direction: { x: 0, y: -1 * inv, z: -1 * inv },
      },
      { allowPlaneFallback: false },
    );
    expect(miss).toBeNull();
  });

  it("returns null when the ray points away from both the world volume and target plane", () => {
    const world = new VoxelWorld(16, 16, 16, 1, 8);
    const missUp = raycastVoxelWorld(world, {
      origin: { x: 8, y: 20, z: 8 },
      direction: { x: 0, y: 1, z: 0 },
    });
    expect(missUp).toBeNull();

    const missOutside = intersectHorizontalPlane(world, {
      origin: { x: 40, y: 10, z: 40 },
      direction: { x: 0, y: -1, z: 0 },
    });
    expect(missOutside).toBeNull();
  });

  it("computes accurate AABB entry normals across all six world boundary faces", () => {
    const world = new VoxelWorld(8, 8, 8, 1, 8);
    world.set(0, 4, 4, MaterialId.Stone);
    world.set(7, 4, 4, MaterialId.Stone);
    world.set(4, 0, 4, MaterialId.Stone);
    world.set(4, 7, 4, MaterialId.Stone);
    world.set(4, 4, 0, MaterialId.Stone);
    world.set(4, 4, 7, MaterialId.Stone);

    const cases = [
      {
        origin: { x: -4, y: 4.5, z: 4.5 },
        direction: { x: 1, y: 0, z: 0 },
        voxel: { x: 0, y: 4, z: 4 },
        normal: { x: -1, y: 0, z: 0 },
      },
      {
        origin: { x: 12, y: 4.5, z: 4.5 },
        direction: { x: -1, y: 0, z: 0 },
        voxel: { x: 7, y: 4, z: 4 },
        normal: { x: 1, y: 0, z: 0 },
      },
      {
        origin: { x: 4.5, y: -4, z: 4.5 },
        direction: { x: 0, y: 1, z: 0 },
        voxel: { x: 4, y: 0, z: 4 },
        normal: { x: 0, y: -1, z: 0 },
      },
      {
        origin: { x: 4.5, y: 12, z: 4.5 },
        direction: { x: 0, y: -1, z: 0 },
        voxel: { x: 4, y: 7, z: 4 },
        normal: { x: 0, y: 1, z: 0 },
      },
      {
        origin: { x: 4.5, y: 4.5, z: -4 },
        direction: { x: 0, y: 0, z: 1 },
        voxel: { x: 4, y: 4, z: 0 },
        normal: { x: 0, y: 0, z: -1 },
      },
      {
        origin: { x: 4.5, y: 4.5, z: 12 },
        direction: { x: 0, y: 0, z: -1 },
        voxel: { x: 4, y: 4, z: 7 },
        normal: { x: 0, y: 0, z: 1 },
      },
    ];

    for (const testCase of cases) {
      const hit = raycastVoxelWorld(world, {
        origin: testCase.origin,
        direction: testCase.direction,
      });
      expect(hit?.kind).toBe("voxel");
      expect(hit?.voxel).toEqual(testCase.voxel);
      expect(hit?.normal).toEqual(testCase.normal);
    }
  });

  it("handles degenerate rays and axis-parallel rays outside the world slabs", () => {
    const world = new VoxelWorld(8, 8, 8, 1, 8);
    world.set(4, 4, 4, MaterialId.Stone);

    expect(
      raycastVoxelWorld(world, {
        origin: { x: 4.5, y: 4.5, z: 4.5 },
        direction: { x: 0, y: 0, z: 0 },
      }),
    ).toBeNull();

    // Parallel to X and outside [0, width].
    expect(
      raycastVoxelWorld(
        world,
        {
          origin: { x: -2, y: 4.5, z: 4.5 },
          direction: { x: 0, y: -1, z: 0 },
        },
        { allowPlaneFallback: true },
      ),
    ).toBeNull();

    // Parallel to Z and outside [0, depth], pointing horizontally.
    expect(
      raycastVoxelWorld(world, {
        origin: { x: 4.5, y: 4.5, z: 12 },
        direction: { x: -1, y: 0, z: 0 },
      }),
    ).toBeNull();
  });
});
