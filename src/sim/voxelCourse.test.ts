import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import {
  computeDrivingCourseLayout,
  type DrivingCourseLayout,
  type DrivingCourseMaterial,
} from "./voxelCourse.ts";
import {
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "./voxelWorld.ts";

interface RouteSample {
  readonly x: number;
  readonly z: number;
  readonly surfaceY: number;
  readonly material: MaterialId;
  readonly above: MaterialId;
}

function sampleExposedColumn(world: VoxelWorld, x: number, z: number): RouteSample {
  const surfaceY = world.getSurfaceY(x, z);
  return {
    x,
    z,
    surfaceY,
    material: surfaceY >= 0 ? world.get(x, surfaceY, z) : MaterialId.Empty,
    above: surfaceY >= 0 ? world.get(x, surfaceY + 1, z) : MaterialId.Empty,
  };
}

function assertRouteAndBoundariesUsable(world: VoxelWorld, layout: DrivingCourseLayout): void {
  const { start, corridor, sections, boundaries } = layout;
  const startCellX = Math.floor(start.x);
  const startCellZ = Math.floor(start.z);

  // Start pad and surrounding buggy clearance must be unobstructed above ground.
  for (let dz = -2; dz <= 2; dz += 1) {
    for (let dx = -2; dx <= 2; dx += 1) {
      const x = startCellX + dx;
      const z = startCellZ + dz;
      const sample = sampleExposedColumn(world, x, z);
      expect(sample.surfaceY).toBe(corridor.surfaceY);
      expect(sample.material).toBe(sections[0].material);
      for (let clearY = corridor.surfaceY + 1; clearY <= corridor.surfaceY + 6; clearY += 1) {
        expect(world.get(x, clearY, z)).toBe(MaterialId.Empty);
      }
    }
  }

  // Trace a continuous route from the supplied start along the heading across all three regions.
  const lateralOffsets = [-6, -2, 0, 2, 6];
  for (const offsetZ of lateralOffsets) {
    const z = startCellZ + offsetZ;
    expect(z).toBeGreaterThanOrEqual(corridor.minZ);
    expect(z).toBeLessThan(corridor.maxZ);

    const visitedOrder: DrivingCourseMaterial[] = [];
    let prevSurfaceY: number | null = null;

    for (let step = 0; ; step += 1) {
      const wx = start.x + start.forwardX * step;
      const wz = z + start.forwardZ * step;
      const cx = Math.floor(wx);
      const cz = Math.floor(wz);
      if (cx < 0 || cx >= world.width || cz < 0 || cz >= world.depth) {
        break;
      }

      const sample = sampleExposedColumn(world, cx, cz);
      expect(sample.surfaceY).toBeGreaterThanOrEqual(0);
      expect(sample.above).toBe(MaterialId.Empty);
      if (prevSurfaceY !== null) {
        expect(Math.abs(sample.surfaceY - prevSurfaceY)).toBeLessThanOrEqual(1);
      }
      prevSurfaceY = sample.surfaceY;

      const expectedSection = sections.find((s) => cx >= s.minX && cx < s.maxX);
      expect(expectedSection).toBeDefined();
      expect(sample.material).toBe(expectedSection?.material);

      if (visitedOrder[visitedOrder.length - 1] !== sample.material) {
        visitedOrder.push(sample.material as DrivingCourseMaterial);
      }
    }

    expect(visitedOrder).toEqual(sections.map((s) => s.material));
  }

  // Sample both sides of both boundaries across the full driving corridor width.
  for (const boundary of boundaries) {
    for (let z = corridor.minZ; z < corridor.maxZ; z += 1) {
      const before = sampleExposedColumn(world, boundary.x - 1, z);
      const after = sampleExposedColumn(world, boundary.x, z);
      expect(before.material).toBe(boundary.fromMaterial);
      expect(after.material).toBe(boundary.toMaterial);
      expect(before.above).toBe(MaterialId.Empty);
      expect(after.above).toBe(MaterialId.Empty);
      expect(Math.abs(after.surfaceY - before.surfaceY)).toBeLessThanOrEqual(1);
    }
  }
}

describe("VoxelWorld driving course seeder", () => {
  it("seeds a connected 80x64x80 course with broad Sand, Grass, and Stone interiors and an unobstructed start", () => {
    const world = new VoxelWorld(
      DEFAULT_VOXEL_WORLD_WIDTH,
      DEFAULT_VOXEL_WORLD_HEIGHT,
      DEFAULT_VOXEL_WORLD_DEPTH,
      0x517cc1b7,
    );
    const layout = world.seedDrivingCourse();

    expect(world.boulder).toBeNull();
    expect(world.isSettling).toBe(false);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);

    // Start pose is in world coordinates resting on the ground plane and pointing into the route.
    expect(layout.start.x).toBeGreaterThan(2);
    expect(layout.start.x).toBeLessThan(layout.sections[0].maxX - 8);
    expect(layout.start.y).toBe(layout.corridor.surfaceY + 1);
    expect(layout.start.z).toBe(layout.corridor.centerZ);
    expect(Math.hypot(layout.start.forwardX, layout.start.forwardZ)).toBeCloseTo(1, 6);
    expect(layout.start.forwardX).toBeCloseTo(Math.cos(layout.start.heading), 6);
    expect(layout.start.forwardZ).toBeCloseTo(Math.sin(layout.start.heading), 6);

    // All three distinct materials are present with broad interiors (room for all four tires).
    const materials = new Set(layout.sections.map((s) => s.material));
    expect(materials).toEqual(new Set([MaterialId.Sand, MaterialId.Grass, MaterialId.Stone]));
    for (const section of layout.sections) {
      const lengthX = section.maxX - section.minX;
      const widthZ = section.maxZ - section.minZ;
      expect(lengthX).toBeGreaterThanOrEqual(20);
      expect(widthZ).toBeGreaterThanOrEqual(20);

      // Verify the entire broad interior of each section exposes its target MaterialId.
      for (let z = section.minZ; z < section.maxZ; z += 1) {
        for (let x = section.minX; x < section.maxX; x += 1) {
          const sample = sampleExposedColumn(world, x, z);
          expect(sample.surfaceY).toBe(section.surfaceY);
          expect(sample.material).toBe(section.material);
          expect(sample.above).toBe(MaterialId.Empty);
        }
      }
    }

    // Verify Sand is a real multi-voxel bed over solid strata, and Stone reaches the exposed surface.
    const sandSection = layout.sections.find((s) => s.material === MaterialId.Sand);
    expect(sandSection).toBeDefined();
    if (sandSection) {
      const midX = Math.floor((sandSection.minX + sandSection.maxX) / 2);
      const midZ = Math.floor((sandSection.minZ + sandSection.maxZ) / 2);
      let sandDepth = 0;
      for (let y = sandSection.surfaceY; y >= 0; y -= 1) {
        if (world.get(midX, y, midZ) === MaterialId.Sand) {
          sandDepth += 1;
        } else {
          break;
        }
      }
      expect(sandDepth).toBeGreaterThanOrEqual(3);
      expect(world.get(midX, 0, midZ)).toBe(MaterialId.Stone);
    }

    assertRouteAndBoundariesUsable(world, layout);
  });

  it("keeps all three regions and both boundaries intact before and after sand settles", () => {
    const world = new VoxelWorld(
      DEFAULT_VOXEL_WORLD_WIDTH,
      DEFAULT_VOXEL_WORLD_HEIGHT,
      DEFAULT_VOXEL_WORLD_DEPTH,
      20261217,
    );
    const layout = world.seedDrivingCourse();

    // Verify route and boundaries immediately after seeding (before stepping).
    assertRouteAndBoundariesUsable(world, layout);

    // Mobile sand wakes chunks on placement; advance long enough for any sand to settle completely.
    expect(world.activeChunkCount).toBeGreaterThan(0);
    for (let i = 0; i < 180; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    expect(world.isSettling).toBe(false);

    // Verify route, broad interiors, and both boundaries remain usable after settling.
    assertRouteAndBoundariesUsable(world, layout);

    // Also verify flanking banks never suffered overhangs or avalanche gaps across the world.
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const topY = world.getSurfaceY(x, z);
        expect(topY).toBeGreaterThanOrEqual(layout.corridor.surfaceY);
        expect(world.get(x, topY + 1, z)).toBe(MaterialId.Empty);
      }
    }
  });

  it("reproduces start, cells, and shades on reseed after boulder demo and manual edits with no residual state", () => {
    const seed = 0x1337c0de;
    const reference = new VoxelWorld(36, 32, 30, seed);
    const expectedLayout = reference.seedDrivingCourse();
    const expectedCells = reference.cells.slice();
    const expectedShades = reference.shades.slice();
    const expectedParticles = reference.activeParticles;

    // Dirty a second world with the boulder demo, active crash/debris, and brush edits.
    const world = new VoxelWorld(36, 32, 30, seed);
    world.seedDemoScene();
    expect(world.boulder).not.toBeNull();
    for (let i = 0; i < 45; i += 1) {
      world.step();
    }
    world.paintSphere(10, 20, 15, 4, MaterialId.Water);
    world.paintSphere(22, 16, 15, 3, MaterialId.Empty);

    // Reseed the driving course and verify exact reproduction with zero leftover boulder/debris.
    const reseededLayout = world.seedDrivingCourse();
    expect(reseededLayout).toEqual(expectedLayout);
    expect(world.boulder).toBeNull();
    expect(world.isSettling).toBe(false);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.tick).toBe(0);
    expect(world.activeParticles).toBe(expectedParticles);
    expect(world.cells).toEqual(expectedCells);
    expect(world.shades).toEqual(expectedShades);
  });

  it("supports custom sectionOrder and validates dimensions and section order", () => {
    const world = new VoxelWorld(30, 24, 24, 99);
    const layout = world.seedDrivingCourse({
      sectionOrder: [MaterialId.Sand, MaterialId.Grass, MaterialId.Stone],
      sandDepth: 3,
      corridorWidth: 16,
    });

    expect(layout.sections.map((s) => s.material)).toEqual([
      MaterialId.Sand,
      MaterialId.Grass,
      MaterialId.Stone,
    ]);
    assertRouteAndBoundariesUsable(world, layout);

    for (let i = 0; i < 120; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    assertRouteAndBoundariesUsable(world, layout);

    expect(() => computeDrivingCourseLayout(2, 16, 16, 1)).toThrow(RangeError);
    expect(() => computeDrivingCourseLayout(16, 1, 16, 1)).toThrow(RangeError);
    expect(() =>
      computeDrivingCourseLayout(16, 16, 16, 1, {
        sectionOrder: [MaterialId.Sand, MaterialId.Sand, MaterialId.Stone],
      }),
    ).toThrow(RangeError);
  });
});
