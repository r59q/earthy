import { MaterialId } from "./materials.ts";
import { fbm2D } from "./prng.ts";
import type { TerrainWriteTarget } from "./voxelTerrain.ts";

export type DrivingCourseMaterial =
  typeof MaterialId.Sand | typeof MaterialId.Grass | typeof MaterialId.Stone;

export type DrivingCourseOrder = readonly [
  DrivingCourseMaterial,
  DrivingCourseMaterial,
  DrivingCourseMaterial,
];

export const DEFAULT_COURSE_SECTION_ORDER: DrivingCourseOrder = [
  MaterialId.Grass,
  MaterialId.Sand,
  MaterialId.Stone,
];

/**
 * Default dimensions and chunk size for the expanded Drive buggy scene (`480 × 32 × 192`).
 *
 * Sized around the full-size buggy planning envelope (`70` voxels long × `42` voxels wide,
 * scaled from the baseline buggy to ~20-voxel-diameter tires):
 * - `width = 480`: three 160-voxel sections (Grass, Sand, Stone), each >2.2× the 70-voxel
 *   envelope length, with `start.x = 56.5` (21.5 voxels rear margin, 68.5 voxels forward
 *   run-up on Grass before Sand).
 * - `height = 32`: avoids a blanket 3D memory increase while keeping 14 voxels of geological
 *   strata (`surfaceY = 13`, 4-voxel Sand bed over Earth/Clay/Stone), 6-voxel banks, and
 *   18 voxels of in-bounds air headroom above the level corridor.
 * - `depth = 192`: produces a 152-voxel level corridor flanked by 20-voxel gentle banks,
 *   giving >3.6× the 42-voxel envelope width so the full footprint can turn away from the
 *   straight line without immediately leaving the map.
 * - `chunkSize = 16`: keeps the expanded course at 30 × 2 × 12 = 720 chunks (fewer than
 *   the 80 × 64 × 80 sandbox's 800 chunks) for responsive loading and WebGL2 rendering.
 */
export const DEFAULT_DRIVING_COURSE_WIDTH = 480;
export const DEFAULT_DRIVING_COURSE_HEIGHT = 32;
export const DEFAULT_DRIVING_COURSE_DEPTH = 192;
export const DEFAULT_DRIVING_COURSE_CHUNK_SIZE = 16;

/**
 * Geometric planning envelope (in voxels) for a full-size buggy with ~20-voxel-diameter tires,
 * scaled proportionally from the baseline buggy (1.2 tire diameter, 3 wheelbase, 2 hub track).
 */
export const BUGGY_PLANNING_ENVELOPE = {
  tireDiameter: 20,
  wheelbase: 50,
  track: 100 / 3,
  length: 70,
  width: 42,
} as const;

/** Flanking banks crest (`maxRise = 6` at `0.3` slope) within ~20 voxels, so wider maps expand the flat corridor. */
const MAX_DEFAULT_BANK_WIDTH = 20;

export interface DrivingCourseOptions {
  /** Target driving-surface height as a fraction of world height (default `0.44`). */
  baseHeightRatio?: number;
  /** Width of the level driving corridor along Z in voxels (default scales with world depth). */
  corridorWidth?: number;
  /** Depth of the mobile sand bed in voxels (default `4`, clamped to available depth). */
  sandDepth?: number;
  /** Custom ordering of the three surface regions along +X (default `[Grass, Sand, Stone]`). */
  sectionOrder?: DrivingCourseOrder;
}

export interface CoursePose {
  /** World X coordinate in voxel units (voxel `i` spans `[i, i + 1)`). */
  readonly x: number;
  /** World Y coordinate of the supporting ground plane (`surfaceY + 1`). */
  readonly y: number;
  /** World Z coordinate in voxel units (voxel `k` spans `[k, k + 1)`). */
  readonly z: number;
  /**
   * Initial heading in radians in the XZ plane (`0` points along `+X`, `Math.PI / 2` along `+Z`),
   * matching `forwardX = Math.cos(heading)` and `forwardZ = Math.sin(heading)`.
   */
  readonly heading: number;
  /** Unit forward direction X component (`cos(heading)`). */
  readonly forwardX: number;
  /** Unit forward direction Z component (`sin(heading)`). */
  readonly forwardZ: number;
}

export interface DrivingCourseCorridor {
  /** Inclusive starting X voxel index of the course. */
  readonly minX: number;
  /** Exclusive ending X voxel index of the course. */
  readonly maxX: number;
  /** Inclusive starting Z voxel index of the level driving corridor. */
  readonly minZ: number;
  /** Exclusive ending Z voxel index of the level driving corridor. */
  readonly maxZ: number;
  /** Center Z coordinate of the driving corridor in world units. */
  readonly centerZ: number;
  /** Integer Y index of the top exposed voxel along the level driving corridor. */
  readonly surfaceY: number;
}

export interface DrivingCourseSection {
  readonly material: DrivingCourseMaterial;
  /** Inclusive starting X voxel index of this surface section. */
  readonly minX: number;
  /** Exclusive ending X voxel index of this surface section. */
  readonly maxX: number;
  /** Inclusive starting Z voxel index of the level driving corridor. */
  readonly minZ: number;
  /** Exclusive ending Z voxel index of the level driving corridor. */
  readonly maxZ: number;
  /** Integer Y index of the top exposed voxel in this section's corridor. */
  readonly surfaceY: number;
}

export interface DrivingCourseBoundary {
  /** X voxel index where `toMaterial` begins (`x - 1` is `fromMaterial`, `x` is `toMaterial`). */
  readonly x: number;
  readonly fromMaterial: DrivingCourseMaterial;
  readonly toMaterial: DrivingCourseMaterial;
}

export interface DrivingCourseLayout {
  readonly seed: number;
  readonly start: CoursePose;
  readonly corridor: DrivingCourseCorridor;
  readonly sections: readonly [DrivingCourseSection, DrivingCourseSection, DrivingCourseSection];
  readonly boundaries: readonly [DrivingCourseBoundary, DrivingCourseBoundary];
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function validateSectionOrder(order: DrivingCourseOrder): void {
  const seen = new Set<MaterialId>();
  for (const material of order) {
    if (
      material !== MaterialId.Sand &&
      material !== MaterialId.Grass &&
      material !== MaterialId.Stone
    ) {
      throw new RangeError("Driving course sections must only use Sand, Grass, and Stone");
    }
    seen.add(material);
  }
  if (seen.size !== 3) {
    throw new RangeError("Driving course sectionOrder must contain all three distinct materials");
  }
}

/**
 * Compute deterministic layout metadata (sections, boundaries, corridor, and start pose)
 * for a three-surface voxel driving course without mutating any world state.
 */
export function computeDrivingCourseLayout(
  width: number,
  height: number,
  depth: number,
  seed: number,
  options: DrivingCourseOptions = {},
): DrivingCourseLayout {
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    !Number.isInteger(depth) ||
    width < 3 ||
    height < 2 ||
    depth < 1
  ) {
    throw new RangeError(
      "Driving course requires integer dimensions with width >= 3, height >= 2, depth >= 1",
    );
  }

  const sectionOrder = options.sectionOrder ?? DEFAULT_COURSE_SECTION_ORDER;
  validateSectionOrder(sectionOrder);

  const baseHeightRatio = clamp(options.baseHeightRatio ?? 0.44, 0.15, 0.8);
  const minSurfaceHeight = height >= 6 ? 4 : 1;
  const maxSurfaceHeight = Math.max(minSurfaceHeight, height - 1);
  const surfaceHeight = clamp(
    Math.round(height * baseHeightRatio),
    minSurfaceHeight,
    maxSurfaceHeight,
  );
  const surfaceY = surfaceHeight - 1;

  const defaultBankWidth =
    depth >= 6 ? Math.min(Math.floor(depth * 0.25), MAX_DEFAULT_BANK_WIDTH) : 0;
  const defaultCorridorWidth = depth >= 6 ? Math.max(4, depth - defaultBankWidth * 2) : depth;
  const corridorWidth = clamp(Math.floor(options.corridorWidth ?? defaultCorridorWidth), 1, depth);
  const minZ = Math.floor((depth - corridorWidth) / 2);
  const maxZ = minZ + corridorWidth;
  const centerZ = minZ + corridorWidth * 0.5;

  const boundary1 = Math.floor(width / 3);
  const boundary2 = Math.floor((width * 2) / 3);

  const sections: readonly [DrivingCourseSection, DrivingCourseSection, DrivingCourseSection] = [
    {
      material: sectionOrder[0],
      minX: 0,
      maxX: boundary1,
      minZ,
      maxZ,
      surfaceY,
    },
    {
      material: sectionOrder[1],
      minX: boundary1,
      maxX: boundary2,
      minZ,
      maxZ,
      surfaceY,
    },
    {
      material: sectionOrder[2],
      minX: boundary2,
      maxX: width,
      minZ,
      maxZ,
      surfaceY,
    },
  ];

  const boundaries: readonly [DrivingCourseBoundary, DrivingCourseBoundary] = [
    {
      x: boundary1,
      fromMaterial: sectionOrder[0],
      toMaterial: sectionOrder[1],
    },
    {
      x: boundary2,
      fromMaterial: sectionOrder[1],
      toMaterial: sectionOrder[2],
    },
  ];

  const firstSectionSpan = boundary1;
  const startCellX = clamp(Math.floor(firstSectionSpan * 0.35), 0, Math.max(0, boundary1 - 1));
  const heading = 0;

  return {
    seed,
    start: {
      x: startCellX + 0.5,
      y: surfaceY + 1,
      z: centerZ,
      heading,
      forwardX: Math.cos(heading),
      forwardZ: Math.sin(heading),
    },
    corridor: {
      minX: 0,
      maxX: width,
      minZ,
      maxZ,
      centerZ,
      surfaceY,
    },
    sections,
    boundaries,
  };
}

/**
 * Compute the height of flanking terrain outside the level driving corridor.
 * The slope and noise frequency are Lipschitz-bounded so adjacent 8-connected columns
 * never differ by more than 1 voxel, preventing mobile Sand on banks from avalanching.
 */
function sampleColumnSurfaceY(
  x: number,
  z: number,
  corridor: DrivingCourseCorridor,
  worldHeight: number,
  seed: number,
): number {
  if (z >= corridor.minZ && z < corridor.maxZ) {
    return corridor.surfaceY;
  }

  const dist = z < corridor.minZ ? corridor.minZ - z : z - (corridor.maxZ - 1);
  if (dist <= 1) {
    return corridor.surfaceY;
  }

  const maxRise = Math.min(6, Math.max(0, worldHeight - 2 - corridor.surfaceY));
  if (maxRise <= 0) {
    return corridor.surfaceY;
  }

  const baseSlope = (dist - 1) * 0.3;
  const bankNoise = (fbm2D(x * 0.05, z * 0.05, seed ^ 0x45d9f3b, 2, 2.0, 0.5) + 1) * 0.5;
  const noiseScale = Math.min(2.0, (dist - 1) * 0.25);
  const rise = clamp(Math.round(baseSlope + bankNoise * noiseScale), 0, maxRise);
  return corridor.surfaceY + rise;
}

function sectionMaterialAtX(
  x: number,
  sections: DrivingCourseLayout["sections"],
): DrivingCourseMaterial {
  if (x < sections[0].maxX) {
    return sections[0].material;
  }
  if (x < sections[1].maxX) {
    return sections[1].material;
  }
  return sections[2].material;
}

/**
 * Populate a 3D voxel world with a deterministic connected driving course featuring
 * adjacent exposed Grass, Sand, and Stone sections over realistic geological strata.
 *
 * Clears any previous world state, boulder, or debris and resets the world PRNG to
 * `world.initialSeed` so reseeding reproduces identical cells, shades, and start pose.
 */
export function seedDrivingCourse(
  world: TerrainWriteTarget,
  options: DrivingCourseOptions = {},
): DrivingCourseLayout {
  const layout = computeDrivingCourseLayout(
    world.width,
    world.height,
    world.depth,
    world.initialSeed,
    options,
  );

  world.clear();
  world.resetRng(world.initialSeed);

  const seed = world.initialSeed;
  const horizontalSpan = Math.max(1, Math.min(world.width, world.depth));
  const strataFreq = 1 / Math.max(5, horizontalSpan * 0.28);
  const requestedSandDepth = Math.max(1, Math.floor(options.sandDepth ?? 4));
  const { corridor, sections } = layout;

  for (let z = 0; z < world.depth; z += 1) {
    for (let x = 0; x < world.width; x += 1) {
      const surfaceMaterial = sectionMaterialAtX(x, sections);
      const colSurfaceY = sampleColumnSurfaceY(x, z, corridor, world.height, seed);
      const colHeight = colSurfaceY + 1;

      if (surfaceMaterial === MaterialId.Stone) {
        for (let y = 0; y < colHeight; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
        continue;
      }

      if (colHeight < 4) {
        for (let y = 0; y < colHeight - 1; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
        world.set(x, colHeight - 1, z, surfaceMaterial);
        continue;
      }

      const earthNoise = fbm2D(x * strataFreq - 19.7, z * strataFreq + 23.4, seed ^ 0xc2b2ae35, 2);
      const clayNoise = fbm2D(x * strataFreq + 31.1, z * strataFreq + 13.9, seed ^ 0x27d4eb2f, 2);

      if (surfaceMaterial === MaterialId.Sand) {
        const maxSand = Math.max(1, colHeight - 3);
        const sandThickness = clamp(requestedSandDepth, 1, maxSand);
        const remainingAfterSand = colHeight - sandThickness;
        const maxEarth = Math.max(1, remainingAfterSand - 2);
        const earthThickness = clamp(
          Math.round(colHeight * 0.22 + earthNoise * Math.max(1, colHeight * 0.06)),
          1,
          maxEarth,
        );
        const remainingAfterEarth = remainingAfterSand - earthThickness;
        const maxClay = Math.max(1, remainingAfterEarth - 1);
        const clayThickness = clamp(
          Math.round(colHeight * 0.26 + clayNoise * Math.max(1, colHeight * 0.06)),
          1,
          maxClay,
        );
        const stoneTop = remainingAfterEarth - clayThickness;
        const clayTop = stoneTop + clayThickness;
        const earthTop = clayTop + earthThickness;

        for (let y = 0; y < colHeight; y += 1) {
          let mat: MaterialId;
          if (y < stoneTop) {
            mat = MaterialId.Stone;
          } else if (y < clayTop) {
            mat = MaterialId.Clay;
          } else if (y < earthTop) {
            mat = MaterialId.Earth;
          } else {
            mat = MaterialId.Sand;
          }
          world.set(x, y, z, mat);
        }
        continue;
      }

      // Grass section: Stone bedrock -> Clay -> Earth -> Grass.
      const grassNoise = fbm2D(x * strataFreq + 11.3, z * strataFreq - 7.1, seed ^ 0x85ebca6b, 2);
      const maxGrass = Math.max(1, colHeight - 3);
      const grassThickness = clamp(
        Math.round(colHeight * 0.08 + grassNoise * Math.max(0.5, colHeight * 0.03)),
        1,
        Math.min(3, maxGrass),
      );
      const remainingAfterGrass = colHeight - grassThickness;
      const maxEarth = Math.max(1, remainingAfterGrass - 2);
      const earthThickness = clamp(
        Math.round(colHeight * 0.26 + earthNoise * Math.max(1, colHeight * 0.07)),
        1,
        maxEarth,
      );
      const remainingAfterEarth = remainingAfterGrass - earthThickness;
      const maxClay = Math.max(1, remainingAfterEarth - 1);
      const clayThickness = clamp(
        Math.round(colHeight * 0.28 + clayNoise * Math.max(1, colHeight * 0.07)),
        1,
        maxClay,
      );
      const stoneTop = remainingAfterEarth - clayThickness;
      const clayTop = stoneTop + clayThickness;
      const earthTop = clayTop + earthThickness;

      for (let y = 0; y < colHeight; y += 1) {
        let mat: MaterialId;
        if (y < stoneTop) {
          mat = MaterialId.Stone;
        } else if (y < clayTop) {
          mat = MaterialId.Clay;
        } else if (y < earthTop) {
          mat = MaterialId.Earth;
        } else {
          mat = MaterialId.Grass;
        }
        world.set(x, y, z, mat);
      }
    }
  }

  return layout;
}
