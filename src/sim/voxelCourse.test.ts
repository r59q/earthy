import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import {
  BUGGY_PLANNING_ENVELOPE,
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
  type DrivingCourseLayout,
  type DrivingCourseMaterial,
} from "./voxelCourse.ts";
import {
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "./voxelWorld.ts";

function footprintCorners(
  cx: number,
  cz: number,
  heading: number,
  length = BUGGY_PLANNING_ENVELOPE.length,
  width = BUGGY_PLANNING_ENVELOPE.width,
): Array<{ readonly x: number; readonly z: number }> {
  const halfLen = length * 0.5;
  const halfWid = width * 0.5;
  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  return [
    { x: cx + halfLen * cos - halfWid * sin, z: cz + halfLen * sin + halfWid * cos },
    { x: cx + halfLen * cos + halfWid * sin, z: cz + halfLen * sin - halfWid * cos },
    { x: cx - halfLen * cos - halfWid * sin, z: cz - halfLen * sin + halfWid * cos },
    { x: cx - halfLen * cos + halfWid * sin, z: cz - halfLen * sin - halfWid * cos },
  ];
}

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
  it("expands the default driving course beyond 80x80 so the 70x42 buggy footprint starts on Grass, fits every section, and has room to turn", () => {
    expect(DEFAULT_DRIVING_COURSE_WIDTH).toBeGreaterThan(DEFAULT_VOXEL_WORLD_WIDTH);
    expect(DEFAULT_DRIVING_COURSE_DEPTH).toBeGreaterThan(DEFAULT_VOXEL_WORLD_DEPTH);
    expect(DEFAULT_DRIVING_COURSE_HEIGHT).toBeLessThanOrEqual(DEFAULT_VOXEL_WORLD_HEIGHT);

    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = world.seedDrivingCourse();
    const { start, corridor, sections } = layout;

    // Expanded corridor offers much wider steering clearance than the 80x80 baseline (40 voxels).
    const baselineLayout = computeDrivingCourseLayout(
      DEFAULT_VOXEL_WORLD_WIDTH,
      DEFAULT_VOXEL_WORLD_HEIGHT,
      DEFAULT_VOXEL_WORLD_DEPTH,
      0x517cc1b7,
    );
    expect(corridor.maxZ - corridor.minZ).toBeGreaterThan(
      baselineLayout.corridor.maxZ - baselineLayout.corridor.minZ,
    );
    expect(sections.map((s) => s.material)).toEqual([
      MaterialId.Grass,
      MaterialId.Sand,
      MaterialId.Stone,
    ]);

    // Start pose places the entire 70x42 planning footprint fully inside Section 0 (Grass) and the level corridor.
    const startCorners = footprintCorners(start.x, start.z, start.heading);
    for (const corner of startCorners) {
      expect(corner.x).toBeGreaterThanOrEqual(sections[0].minX);
      expect(corner.x).toBeLessThan(sections[0].maxX);
      expect(corner.z).toBeGreaterThanOrEqual(corridor.minZ);
      expect(corner.z).toBeLessThan(corridor.maxZ);
    }
    const startMinX = Math.floor(Math.min(...startCorners.map((c) => c.x)));
    const startMaxX = Math.floor(Math.max(...startCorners.map((c) => c.x)));
    const startMinZ = Math.floor(Math.min(...startCorners.map((c) => c.z)));
    const startMaxZ = Math.floor(Math.max(...startCorners.map((c) => c.z)));
    for (let z = startMinZ; z <= startMaxZ; z += 1) {
      for (let x = startMinX; x <= startMaxX; x += 1) {
        const sample = sampleExposedColumn(world, x, z);
        expect(sample.surfaceY).toBe(corridor.surfaceY);
        expect(sample.material).toBe(MaterialId.Grass);
        expect(sample.above).toBe(MaterialId.Empty);
      }
    }

    // The full 70x42 footprint fits inside each of the three sections with unobstructed terrain underneath.
    for (const section of sections) {
      const lengthX = section.maxX - section.minX;
      const widthZ = section.maxZ - section.minZ;
      expect(lengthX).toBeGreaterThan(BUGGY_PLANNING_ENVELOPE.length);
      expect(widthZ).toBeGreaterThan(BUGGY_PLANNING_ENVELOPE.width);

      const centerX = (section.minX + section.maxX) * 0.5;
      const corners = footprintCorners(centerX, corridor.centerZ, 0);
      for (const corner of corners) {
        expect(corner.x).toBeGreaterThanOrEqual(section.minX);
        expect(corner.x).toBeLessThan(section.maxX);
        expect(corner.z).toBeGreaterThanOrEqual(section.minZ);
        expect(corner.z).toBeLessThan(section.maxZ);
        const sample = sampleExposedColumn(world, Math.floor(corner.x), Math.floor(corner.z));
        expect(sample.surfaceY).toBe(section.surfaceY);
        expect(sample.material).toBe(section.material);
        expect(sample.above).toBe(MaterialId.Empty);
      }
    }

    // Turning away from the straight line (kinematic full-lock arc at 30 deg steer, R = wheelbase / tan(30 deg))
    // keeps the full 70x42 footprint inside the level corridor through a 45 deg turn and inside the map through 60 deg.
    const turnRadius = BUGGY_PLANNING_ENVELOPE.wheelbase / Math.tan(Math.PI / 6);
    for (const sign of [-1, 1]) {
      for (const angleDeg of [30, 45]) {
        const angle = (angleDeg * Math.PI) / 180;
        const turnCenterX = start.x + turnRadius * Math.sin(angle);
        const turnCenterZ = start.z + sign * turnRadius * (1 - Math.cos(angle));
        for (const corner of footprintCorners(turnCenterX, turnCenterZ, sign * angle)) {
          expect(corner.x).toBeGreaterThanOrEqual(0);
          expect(corner.x).toBeLessThan(world.width);
          expect(corner.z).toBeGreaterThanOrEqual(corridor.minZ);
          expect(corner.z).toBeLessThan(corridor.maxZ);
        }
      }

      const angle60 = Math.PI / 3;
      const turn60X = start.x + turnRadius * Math.sin(angle60);
      const turn60Z = start.z + sign * turnRadius * (1 - Math.cos(angle60));
      for (const corner of footprintCorners(turn60X, turn60Z, sign * angle60)) {
        expect(corner.x).toBeGreaterThanOrEqual(0);
        expect(corner.x).toBeLessThan(world.width);
        expect(corner.z).toBeGreaterThanOrEqual(0);
        expect(corner.z).toBeLessThan(world.depth);
      }
    }

    // Even rotated 90 degrees perpendicular to the straight line at corridor center, the footprint stays well inside the corridor.
    for (const corner of footprintCorners(start.x + 80, corridor.centerZ, Math.PI * 0.5)) {
      expect(corner.z).toBeGreaterThanOrEqual(corridor.minZ);
      expect(corner.z).toBeLessThan(corridor.maxZ);
    }

    // Settle mobile sand and confirm the straight route crosses Grass -> Sand -> Stone with intact boundaries.
    expect(world.activeChunkCount).toBeGreaterThan(0);
    for (let i = 0; i < 60 && world.activeChunkCount > 0; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    expect(world.isSettling).toBe(false);
    assertRouteAndBoundariesUsable(world, layout);

    // Grass section has Earth/Clay/Stone strata beneath Grass; Sand has a multi-voxel Sand bed over solid strata.
    const grassMidX = Math.floor((sections[0].minX + sections[0].maxX) * 0.5);
    const midZ = Math.floor(corridor.centerZ);
    const grassColumn = Array.from({ length: corridor.surfaceY + 1 }, (_, y) =>
      world.get(grassMidX, y, midZ),
    );
    expect(grassColumn.at(-1)).toBe(MaterialId.Grass);
    expect(grassColumn).toContain(MaterialId.Earth);
    expect(grassColumn[0]).toBe(MaterialId.Stone);

    const sandMidX = Math.floor((sections[1].minX + sections[1].maxX) * 0.5);
    let sandDepth = 0;
    for (let y = corridor.surfaceY; y >= 0; y -= 1) {
      if (world.get(sandMidX, y, midZ) === MaterialId.Sand) {
        sandDepth += 1;
      } else {
        break;
      }
    }
    expect(sandDepth).toBeGreaterThanOrEqual(3);
    expect(world.get(sandMidX, 0, midZ)).toBe(MaterialId.Stone);
  });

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
