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
  sampleDrivingCourseSurfaceY,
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
  const { start, corridor, sections, boundaries, jump } = layout;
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
      const expectedY = sampleDrivingCourseSurfaceY(cx, cz, layout, world.height);
      expect(sample.surfaceY).toBe(expectedY);
      expect(sample.surfaceY).toBeGreaterThanOrEqual(0);
      expect(sample.above).toBe(MaterialId.Empty);
      const isJumpLipDrop =
        jump !== null &&
        jump.lipDropSlope === 0 &&
        cx === jump.landingStartX &&
        cz >= jump.minZ &&
        cz < jump.maxZ;
      if (prevSurfaceY !== null && !isJumpLipDrop) {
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
      expect(before.surfaceY).toBe(corridor.surfaceY);
      expect(after.surfaceY).toBe(corridor.surfaceY);
      expect(Math.abs(after.surfaceY - before.surfaceY)).toBeLessThanOrEqual(1);
    }
  }
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

describe("VoxelWorld driving course seeder", () => {
  it("expands the default driving course with a playable jump, uneven rough terrain, full turning clearance, and stable strata", () => {
    expect(DEFAULT_DRIVING_COURSE_WIDTH).toBeGreaterThan(DEFAULT_VOXEL_WORLD_WIDTH);
    expect(DEFAULT_DRIVING_COURSE_WIDTH).toBeGreaterThanOrEqual(960);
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
    const { start, corridor, sections, jump, rough } = layout;

    // Substantially longer usable route than the original 480x32x192 flat course.
    const originalCourseLayout = computeDrivingCourseLayout(480, 32, 192, 0x517cc1b7);
    expect(originalCourseLayout.jump).toBeNull();
    expect(originalCourseLayout.rough).toBeNull();
    expect(world.width - start.x).toBeGreaterThan((480 - originalCourseLayout.start.x) * 2);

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

    // Both obstacle features are present and separated along the route.
    expect(jump).not.toBeNull();
    expect(rough).not.toBeNull();
    if (!jump || !rough) throw new Error("Expected jump and rough section on default course");

    expect(jump.rampStartX).toBeGreaterThan(start.x + BUGGY_PLANNING_ENVELOPE.length * 0.5 + 40);
    expect(jump.crestSurfaceY).toBeGreaterThanOrEqual(corridor.surfaceY + 12);
    expect(jump.troughSurfaceY).toBeLessThan(corridor.surfaceY);
    expect(jump.landingEndX).toBeLessThan(sections[0].maxX);
    expect(rough.minX).toBeGreaterThan(sections[1].minX + BUGGY_PLANNING_ENVELOPE.length);
    expect(rough.maxX).toBeLessThan(sections[1].maxX);
    expect(rough.minSurfaceY).toBeLessThan(corridor.surfaceY);
    expect(rough.maxSurfaceY).toBeGreaterThan(corridor.surfaceY);
    expect(sections[2].maxX - sections[2].minX).toBeGreaterThanOrEqual(300);

    // Start pose places the entire 70x42 planning footprint fully inside flat Section 0 (Grass) before the jump.
    const startCorners = footprintCorners(start.x, start.z, start.heading);
    for (const corner of startCorners) {
      expect(corner.x).toBeGreaterThanOrEqual(sections[0].minX);
      expect(corner.x).toBeLessThan(jump.rampStartX);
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

    // The full 70x42 footprint fits inside each of the three sections with actual exposed surface matching layout.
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
        const cx = Math.floor(corner.x);
        const cz = Math.floor(corner.z);
        const sample = sampleExposedColumn(world, cx, cz);
        expect(sample.surfaceY).toBe(sampleDrivingCourseSurfaceY(cx, cz, layout, world.height));
        expect(sample.material).toBe(section.material);
        expect(sample.above).toBe(MaterialId.Empty);
      }
    }

    // Verify actual voxel surface heights across jump crest, landing trough, and multiple rough rises/dips.
    const midZ = Math.floor(corridor.centerZ);
    const crestSample = sampleExposedColumn(world, jump.rampEndX - 1, midZ);
    const troughSample = sampleExposedColumn(world, jump.landingStartX + 4, midZ);
    expect(crestSample.surfaceY).toBe(jump.crestSurfaceY);
    expect(crestSample.material).toBe(MaterialId.Grass);
    expect(crestSample.above).toBe(MaterialId.Empty);
    expect(troughSample.surfaceY).toBe(jump.troughSurfaceY);
    expect(troughSample.material).toBe(MaterialId.Grass);
    expect(troughSample.above).toBe(MaterialId.Empty);

    // Count distinct rough-section rises above and dips below nominal surface along wheel tracks.
    let risesCount = 0;
    let dipsCount = 0;
    let roughMinActual = Number.POSITIVE_INFINITY;
    let roughMaxActual = Number.NEGATIVE_INFINITY;
    for (const trackZ of [midZ - 17, midZ + 17]) {
      let inRise = false;
      let inDip = false;
      for (let x = rough.minX; x < rough.maxX; x += 1) {
        const y = world.getSurfaceY(x, trackZ);
        roughMinActual = Math.min(roughMinActual, y);
        roughMaxActual = Math.max(roughMaxActual, y);
        if (y >= corridor.surfaceY + 2) {
          if (!inRise) risesCount += 1;
          inRise = true;
          inDip = false;
        } else if (y <= corridor.surfaceY - 2) {
          if (!inDip) dipsCount += 1;
          inDip = true;
          inRise = false;
        } else {
          inRise = false;
          inDip = false;
        }
      }
    }
    expect(risesCount).toBeGreaterThanOrEqual(4);
    expect(dipsCount).toBeGreaterThanOrEqual(4);
    expect(roughMinActual).toBeLessThanOrEqual(corridor.surfaceY - 2);
    expect(roughMaxActual).toBeGreaterThanOrEqual(corridor.surfaceY + 2);

    // Turning away from the straight line (kinematic full-lock arc at 30 deg steer, R = wheelbase / tan(30 deg))
    // keeps the full 70x42 footprint inside the corridor through a 45 deg turn and inside the map through 60 deg.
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

    // Settle mobile sand and confirm zero avalanche displacement and intact route/obstacles/boundaries.
    const cellsBeforeSettle = world.cells.slice();
    expect(world.activeChunkCount).toBeGreaterThan(0);
    for (let i = 0; i < 60 && world.activeChunkCount > 0; i += 1) {
      world.step();
    }
    expect(world.activeChunkCount).toBe(0);
    expect(world.isSettling).toBe(false);
    expect(world.cells.every((cell, idx) => cell === cellsBeforeSettle[idx])).toBe(true);
    assertRouteAndBoundariesUsable(world, layout);

    // Grass section (including jump ramp & landing basin) preserves Stone/Clay/Earth/Grass strata.
    for (const sampleX of [Math.floor(start.x), jump.rampEndX - 1, jump.landingStartX + 4]) {
      const topY = world.getSurfaceY(sampleX, midZ);
      const grassColumn = Array.from({ length: topY + 1 }, (_, y) => world.get(sampleX, y, midZ));
      expect(grassColumn.at(-1)).toBe(MaterialId.Grass);
      expect(grassColumn).toContain(MaterialId.Earth);
      expect(grassColumn).toContain(MaterialId.Clay);
      expect(grassColumn[0]).toBe(MaterialId.Stone);
    }

    // Sand section (both smooth entry and rough dips/crests) preserves a multi-voxel Sand bed over solid strata.
    for (const sampleX of [sections[1].minX + 40, Math.floor((rough.minX + rough.maxX) * 0.5)]) {
      const topY = world.getSurfaceY(sampleX, midZ);
      let sandDepth = 0;
      for (let y = topY; y >= 0; y -= 1) {
        if (world.get(sampleX, y, midZ) === MaterialId.Sand) {
          sandDepth += 1;
        } else {
          break;
        }
      }
      expect(sandDepth).toBeGreaterThanOrEqual(3);
      expect(world.get(sampleX, 0, midZ)).toBe(MaterialId.Stone);
    }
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

  it("handles valid custom sizes from minimum 3x2x1 through large obstacle and flat courses cleanly", () => {
    // Minimum valid dimensions still seed all three materials deterministically without obstacles.
    const tiny = new VoxelWorld(3, 2, 1, 7, 4);
    const tinyLayout = tiny.seedDrivingCourse();
    expect(tinyLayout.jump).toBeNull();
    expect(tinyLayout.rough).toBeNull();
    expect(tiny.get(0, tinyLayout.corridor.surfaceY, 0)).toBe(MaterialId.Grass);
    expect(tiny.get(1, tinyLayout.corridor.surfaceY, 0)).toBe(MaterialId.Sand);
    expect(tiny.get(2, tinyLayout.corridor.surfaceY, 0)).toBe(MaterialId.Stone);

    // Compact 480x32x192 custom world remains flat (preserving legacy custom courses).
    const compact = computeDrivingCourseLayout(480, 32, 192, 0x517cc1b7);
    expect(compact.jump).toBeNull();
    expect(compact.rough).toBeNull();

    // Large custom world (900x32x112) enables both obstacles, settles stably, and reproduces identically on reset.
    const large = new VoxelWorld(900, 32, 112, 0x2468ace0, 24);
    const largeLayout = large.seedDrivingCourse();
    expect(largeLayout.jump).not.toBeNull();
    expect(largeLayout.rough).not.toBeNull();
    const expectedCells = large.cells.slice();
    const expectedShades = large.shades.slice();
    for (let i = 0; i < 60 && large.activeChunkCount > 0; i += 1) {
      large.step();
    }
    expect(large.activeChunkCount).toBe(0);
    assertRouteAndBoundariesUsable(large, largeLayout);

    // Explicit obstacles: false produces a flat large course.
    const flatLargeLayout = large.seedDrivingCourse({ obstacles: false });
    expect(flatLargeLayout.jump).toBeNull();
    expect(flatLargeLayout.rough).toBeNull();
    expect(large.getSurfaceY(Math.floor(large.width * 0.25), Math.floor(large.depth * 0.5))).toBe(
      flatLargeLayout.corridor.surfaceY,
    );

    // Reseeding with default options reproduces the exact obstacle course cells, shades, and layout.
    const reseeded = large.seedDrivingCourse();
    expect(reseeded).toEqual(largeLayout);
    expect(large.tick).toBe(0);
    expect(bytesEqual(large.cells, expectedCells)).toBe(true);
    expect(bytesEqual(large.shades, expectedShades)).toBe(true);

    // Custom Sand-first sectionOrder on an obstacle course uses a 45-degree jump back-slope and settles cleanly.
    const sandFirst = new VoxelWorld(900, 32, 112, 0x10203040, 24);
    const sandFirstLayout = sandFirst.seedDrivingCourse({
      sectionOrder: [MaterialId.Sand, MaterialId.Grass, MaterialId.Stone],
    });
    expect(sandFirstLayout.jump?.lipDropSlope).toBe(1);
    for (let i = 0; i < 120 && sandFirst.activeChunkCount > 0; i += 1) {
      sandFirst.step();
    }
    expect(sandFirst.activeChunkCount).toBe(0);
    expect(sandFirst.isSettling).toBe(false);
  });
});
