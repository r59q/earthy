import { isMobileMaterial, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import { fbm2D } from "./prng.ts";
import {
  computeStrataFrequency,
  computeStratifiedLayers,
  fillStratifiedColumn,
  type NoiseStrataLayerSpec,
  type StratifiedLayerConfig,
} from "./voxelTerrain.ts";
import type { TerrainWriteTarget } from "./voxelTypes.ts";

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
 * Default dimensions and chunk size for the expanded Drive buggy course (`1200 × 32 × 192`).
 *
 * Sized around the full-size buggy planning envelope (`70` voxels long × `42` voxels wide,
 * ~20-voxel-diameter tires) with a playable jump, uneven rough terrain, and full runout:
 * - `width = 1200`: three 400-voxel sections (Grass, Sand, Stone), giving ~1,135 voxels of
 *   usable forward route from `start.x = 64.5` (2.68× the previous 480-wide course):
 *   approach runway + jump ramp + landing basin on Grass, smooth entry + 260-voxel uneven
 *   moguls on Sand, and a 400-voxel smooth Stone runout to regain control before the edge.
 * - `height = 32`: keeps dense array volume lean (~7.37M cells across 2 vertical chunk layers)
 *   while supporting `surfaceY = 13`, a 15-voxel jump ramp crest (`y = 28`) with headroom,
 *   a 6-voxel landing basin (`y = 7`) over full strata, and ±3–4 voxel rough bumps.
 * - `depth = 192`: produces a 152-voxel driving corridor flanked by 20-voxel gentle banks,
 *   giving >3.6× the 42-voxel envelope width for steering and turns.
 * - `chunkSize = 24`: divides the expanded course into 50 × 2 × 8 = 800 chunks (matching
 *   the 80 × 64 × 80 sandbox chunk count) with ~424 active GPU chunk meshes for smooth
 *   WebGL2 loading and frame pacing.
 */
export const DEFAULT_DRIVING_COURSE_WIDTH = 1200;
export const DEFAULT_DRIVING_COURSE_HEIGHT = 32;
export const DEFAULT_DRIVING_COURSE_DEPTH = 192;
export const DEFAULT_DRIVING_COURSE_CHUNK_SIZE = 24;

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

/** Minimum world dimensions required to fit full-size buggy approach, jump, rough stretch, and runout. */
const MIN_OBSTACLE_COURSE_WIDTH = 900;
const MIN_OBSTACLE_COURSE_HEIGHT = 28;
const MIN_OBSTACLE_CORRIDOR_WIDTH = 60;
const EXPANDED_COURSE_START_CELL_X = 64;

export interface DrivingCourseOptions {
  /** Target driving-surface height as a fraction of world height (default `0.44`). */
  baseHeightRatio?: number;
  /** Width of the level driving corridor along Z in voxels (default scales with world depth). */
  corridorWidth?: number;
  /** Depth of the mobile sand bed in voxels (default `4`, clamped to available depth). */
  sandDepth?: number;
  /** Custom ordering of the three surface regions along +X (default `[Grass, Sand, Stone]`). */
  sectionOrder?: DrivingCourseOrder;
  /**
   * Enable or disable the playable jump and rough-terrain obstacles.
   * Defaults to `true` when dimensions can comfortably fit full-size buggy obstacles, and `false`
   * on compact custom worlds.
   */
  obstacles?: boolean;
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
  /** Inclusive starting Z voxel index of the driving corridor. */
  readonly minZ: number;
  /** Exclusive ending Z voxel index of the driving corridor. */
  readonly maxZ: number;
  /** Center Z coordinate of the driving corridor in world units. */
  readonly centerZ: number;
  /** Integer Y index of the nominal level driving surface along the corridor. */
  readonly surfaceY: number;
}

export interface DrivingCourseSection {
  readonly material: DrivingCourseMaterial;
  /** Inclusive starting X voxel index of this surface section. */
  readonly minX: number;
  /** Exclusive ending X voxel index of this surface section. */
  readonly maxX: number;
  /** Inclusive starting Z voxel index of the driving corridor. */
  readonly minZ: number;
  /** Exclusive ending Z voxel index of the driving corridor. */
  readonly maxZ: number;
  /** Integer Y index of the nominal level driving surface in this section. */
  readonly surfaceY: number;
}

export interface DrivingCourseBoundary {
  /** X voxel index where `toMaterial` begins (`x - 1` is `fromMaterial`, `x` is `toMaterial`). */
  readonly x: number;
  readonly fromMaterial: DrivingCourseMaterial;
  readonly toMaterial: DrivingCourseMaterial;
}

export interface DrivingCourseJump {
  /** Inclusive X index where the approach ramp begins climbing from `corridor.surfaceY`. */
  readonly rampStartX: number;
  /** Exclusive X index of the ramp lip (crest voxel is at `rampEndX - 1`). */
  readonly rampEndX: number;
  /** Peak exposed voxel Y index at the ramp lip (`rampEndX - 1`). */
  readonly crestSurfaceY: number;
  /** Inclusive X index where the landing basin begins (`rampEndX`). */
  readonly landingStartX: number;
  /** Exclusive X index where the landing floor finishes before the exit ramp rises back to level. */
  readonly landingFlatEndX: number;
  /** Exclusive X index where the landing exit slope returns to `corridor.surfaceY`. */
  readonly landingEndX: number;
  /** Lowest exposed voxel Y index in the landing basin. */
  readonly troughSurfaceY: number;
  /** Back-slope drop per column behind the lip (`0` = sheer lip on solid rock/turf, `1` = 45° for powder). */
  readonly lipDropSlope: number;
  /** Inclusive Z start of the jump span. */
  readonly minZ: number;
  /** Exclusive Z end of the jump span. */
  readonly maxZ: number;
}

export interface DrivingCourseRoughSection {
  /** Inclusive X index where the uneven bump field begins. */
  readonly minX: number;
  /** Exclusive X index where the uneven bump field ends. */
  readonly maxX: number;
  /** Inclusive Z start of the uneven bump field. */
  readonly minZ: number;
  /** Exclusive Z end of the uneven bump field. */
  readonly maxZ: number;
  /** Minimum exposed voxel Y index reached across the rough section. */
  readonly minSurfaceY: number;
  /** Maximum exposed voxel Y index reached across the rough section. */
  readonly maxSurfaceY: number;
  /** Maximum upward bump amplitude above `corridor.surfaceY` in voxels. */
  readonly maxRise: number;
  /** Maximum downward dip amplitude below `corridor.surfaceY` in voxels. */
  readonly maxDip: number;
}

export interface DrivingCourseLayout {
  readonly seed: number;
  readonly start: CoursePose;
  readonly corridor: DrivingCourseCorridor;
  readonly sections: readonly [DrivingCourseSection, DrivingCourseSection, DrivingCourseSection];
  readonly boundaries: readonly [DrivingCourseBoundary, DrivingCourseBoundary];
  /** Playable jump ramp and landing basin metadata, or `null` on compact/flat courses. */
  readonly jump: DrivingCourseJump | null;
  /** Separate uneven rough-terrain stretch metadata, or `null` on compact/flat courses. */
  readonly rough: DrivingCourseRoughSection | null;
}

function smoothstep(t: number): number {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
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

function canFitCourseObstacles(width: number, height: number, corridorWidth: number): boolean {
  return (
    width >= MIN_OBSTACLE_COURSE_WIDTH &&
    height >= MIN_OBSTACLE_COURSE_HEIGHT &&
    corridorWidth >= MIN_OBSTACLE_CORRIDOR_WIDTH
  );
}

function sampleRoughOffset(
  x: number,
  z: number,
  rough: Pick<DrivingCourseRoughSection, "minX" | "maxX" | "minZ" | "maxZ" | "maxRise" | "maxDip">,
  centerZ: number,
): number {
  if (x < rough.minX || x >= rough.maxX || z < rough.minZ || z >= rough.maxZ) {
    return 0;
  }

  const spanX = rough.maxX - rough.minX;
  const spanZ = rough.maxZ - rough.minZ;
  const xFade = Math.min(28, Math.max(8, Math.floor(spanX * 0.14)));
  const zFade = Math.min(14, Math.max(4, Math.floor(spanZ * 0.14)));

  const envX = Math.min(
    smoothstep((x - rough.minX) / xFade),
    smoothstep((rough.maxX - 1 - x) / xFade),
  );
  const envZ = Math.min(
    smoothstep((z - rough.minZ) / zFade),
    smoothstep((rough.maxZ - 1 - z) / zFade),
  );
  const env = envX * envZ;
  if (env <= 0) {
    return 0;
  }

  const lx = x - rough.minX;
  const lz = z - centerZ;
  // Multi-wavelength asymmetric moguls: low slope (|Δy| <= 1 across all 8 neighbors so mobile
  // Sand stays stable) while exciting pitch, bank, and independent left/right wheel compression.
  const longWave = Math.sin(lx * ((2 * Math.PI) / 64)) * 1.6;
  const staggeredMoguls =
    Math.sin(lx * ((2 * Math.PI) / 44) + 1.1) * Math.sin(lz * ((2 * Math.PI) / 72)) * 2.4;
  const diagonalRidge = Math.cos(lx * ((2 * Math.PI) / 92) - lz * ((2 * Math.PI) / 84)) * 1.2;
  const raw = env * (longWave + staggeredMoguls + diagonalRidge);
  return clamp(Math.round(raw), -rough.maxDip, rough.maxRise);
}

function sampleCorridorSurfaceY(
  x: number,
  z: number,
  corridor: DrivingCourseCorridor,
  jump: DrivingCourseJump | null,
  rough: DrivingCourseRoughSection | null,
): number {
  if (jump && z >= jump.minZ && z < jump.maxZ) {
    if (x >= jump.rampStartX && x < jump.rampEndX) {
      const denom = Math.max(1, jump.rampEndX - 1 - jump.rampStartX);
      const t = (x - jump.rampStartX) / denom;
      return corridor.surfaceY + Math.round((jump.crestSurfaceY - corridor.surfaceY) * t);
    }
    if (x >= jump.landingStartX && x < jump.landingFlatEndX) {
      if (jump.lipDropSlope > 0) {
        const dropOffset = x - jump.landingStartX + 1;
        return Math.max(jump.troughSurfaceY, jump.crestSurfaceY - dropOffset * jump.lipDropSlope);
      }
      return jump.troughSurfaceY;
    }
    if (x >= jump.landingFlatEndX && x < jump.landingEndX) {
      const denom = Math.max(1, jump.landingEndX - 1 - jump.landingFlatEndX);
      const t = (x - jump.landingFlatEndX) / denom;
      return Math.round(
        jump.troughSurfaceY + (corridor.surfaceY - jump.troughSurfaceY) * smoothstep(t),
      );
    }
  }

  if (rough) {
    const offset = sampleRoughOffset(x, z, rough, corridor.centerZ);
    if (offset !== 0) {
      return corridor.surfaceY + offset;
    }
  }

  return corridor.surfaceY;
}

function computeJumpLayout(
  section0: DrivingCourseSection,
  corridor: DrivingCourseCorridor,
  startCellX: number,
  worldHeight: number,
): DrivingCourseJump {
  const span0 = section0.maxX - section0.minX;
  const exitBuffer = Math.min(12, Math.max(8, Math.floor(span0 * 0.03)));
  const rampStartX = clamp(
    Math.max(startCellX + 64, section0.minX + Math.floor(span0 * 0.45)),
    startCellX + 48,
    section0.maxX - 140,
  );
  const availForJump = section0.maxX - exitBuffer - rampStartX;
  const rampLength = clamp(Math.round(availForJump * 0.56), 72, 116);
  const rampEndX = rampStartX + rampLength;

  const remaining = availForJump - rampLength;
  const exitLength = clamp(Math.round(remaining * 0.43), 24, 40);
  const landingStartX = rampEndX;
  const landingFlatEndX = rampEndX + Math.max(24, remaining - exitLength);
  const landingEndX = Math.min(section0.maxX - exitBuffer, landingFlatEndX + exitLength);

  // Leave >= 3 empty voxels above crest so even Grass tire ridges fit strictly in bounds.
  const crestSurfaceY = Math.min(corridor.surfaceY + 15, worldHeight - 4);
  const troughSurfaceY = Math.max(6, corridor.surfaceY - 6);
  const lipDropSlope = isMobileMaterial(section0.material) ? 1 : 0;

  return {
    rampStartX,
    rampEndX,
    crestSurfaceY,
    landingStartX,
    landingFlatEndX,
    landingEndX,
    troughSurfaceY,
    lipDropSlope,
    minZ: corridor.minZ,
    maxZ: corridor.maxZ,
  };
}

function computeRoughLayout(
  section1: DrivingCourseSection,
  corridor: DrivingCourseCorridor,
  worldHeight: number,
): DrivingCourseRoughSection {
  const span1 = section1.maxX - section1.minX;
  const entryMargin = Math.min(100, Math.floor(span1 * 0.25));
  const exitMargin = Math.min(40, Math.floor(span1 * 0.1));
  const minX = section1.minX + entryMargin;
  const maxX = section1.maxX - exitMargin;

  const corridorWidth = corridor.maxZ - corridor.minZ;
  const zInset = clamp(Math.floor((corridorWidth - 44) * 0.25), 2, 10);
  const minZ = corridor.minZ + zInset;
  const maxZ = corridor.maxZ - zInset;

  const maxRise = clamp(worldHeight - 4 - corridor.surfaceY, 2, 4);
  const maxDip = clamp(corridor.surfaceY - 7, 2, 3);

  const spec = { minX, maxX, minZ, maxZ, maxRise, maxDip };
  let minOffset = 0;
  let maxOffset = 0;
  for (let z = minZ; z < maxZ; z += 1) {
    for (let x = minX; x < maxX; x += 1) {
      const offset = sampleRoughOffset(x, z, spec, corridor.centerZ);
      if (offset < minOffset) minOffset = offset;
      if (offset > maxOffset) maxOffset = offset;
    }
  }

  return {
    minX,
    maxX,
    minZ,
    maxZ,
    minSurfaceY: corridor.surfaceY + minOffset,
    maxSurfaceY: corridor.surfaceY + maxOffset,
    maxRise,
    maxDip,
  };
}

/**
 * Compute deterministic layout metadata (sections, boundaries, corridor, obstacles, and start pose)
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

  const corridor: DrivingCourseCorridor = {
    minX: 0,
    maxX: width,
    minZ,
    maxZ,
    centerZ,
    surfaceY,
  };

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

  const includeObstacles =
    (options.obstacles ?? true) && canFitCourseObstacles(width, height, corridorWidth);

  const firstSectionSpan = boundary1;
  const rawStartCellX = Math.floor(firstSectionSpan * 0.35);
  const startCellX = clamp(
    includeObstacles ? Math.min(rawStartCellX, EXPANDED_COURSE_START_CELL_X) : rawStartCellX,
    0,
    Math.max(0, boundary1 - 1),
  );
  const heading = 0;

  const jump = includeObstacles
    ? computeJumpLayout(sections[0], corridor, startCellX, height)
    : null;
  const rough = includeObstacles ? computeRoughLayout(sections[1], corridor, height) : null;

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
    corridor,
    sections,
    boundaries,
    jump,
    rough,
  };
}

/**
 * Compute the deterministic exposed surface Y index for any `(x, z)` column in a driving course.
 *
 * Inside the corridor, returns the nominal level surface plus any jump or rough-terrain relief.
 * Outside the corridor, flanking terrain rises gently with Lipschitz-bounded slope and noise so
 * mobile Sand on banks never avalanches.
 */
export function sampleDrivingCourseSurfaceY(
  x: number,
  z: number,
  layout: DrivingCourseLayout,
  worldHeight: number,
): number {
  const { corridor, jump, rough, seed } = layout;
  if (z >= corridor.minZ && z < corridor.maxZ) {
    return sampleCorridorSurfaceY(x, z, corridor, jump, rough);
  }

  const clampedZ = z < corridor.minZ ? corridor.minZ : corridor.maxZ - 1;
  const edgeSurfaceY = sampleCorridorSurfaceY(x, clampedZ, corridor, jump, rough);

  const dist = z < corridor.minZ ? corridor.minZ - z : z - (corridor.maxZ - 1);
  if (dist <= 1) {
    return edgeSurfaceY;
  }

  const maxRise = clamp(worldHeight - 2 - corridor.surfaceY, 0, 6);
  const baseSlope = (dist - 1) * 0.3;
  const bankNoise = (fbm2D(x * 0.05, z * 0.05, seed ^ 0x45d9f3b, 2, 2.0, 0.5) + 1) * 0.5;
  const noiseScale = Math.min(2.0, (dist - 1) * 0.25);
  const bankTargetY =
    corridor.surfaceY +
    (maxRise > 0 ? clamp(Math.round(baseSlope + bankNoise * noiseScale), 0, maxRise) : 0);

  if (edgeSurfaceY === corridor.surfaceY) {
    return bankTargetY;
  }

  // Smoothly taper jump embankments or landing basins into the flanking studio banks.
  const taper = smoothstep((dist - 1) / 14);
  return clamp(Math.round(edgeSurfaceY + (bankTargetY - edgeSurfaceY) * taper), 1, worldHeight - 2);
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

const COURSE_SAND_EARTH_LAYER: NoiseStrataLayerSpec = {
  ratio: 0.22,
  noiseRatio: 0.06,
  minNoiseAmplitude: 1,
};

const COURSE_SAND_CLAY_LAYER: NoiseStrataLayerSpec = {
  ratio: 0.26,
  noiseRatio: 0.06,
  minNoiseAmplitude: 1,
};

const COURSE_GRASS_LAYER_CONFIG: StratifiedLayerConfig = {
  surface: { ratio: 0.08, noiseRatio: 0.03, minNoiseAmplitude: 0.5, maxThickness: 3 },
  earth: { ratio: 0.26, noiseRatio: 0.07, minNoiseAmplitude: 1 },
  clay: { ratio: 0.28, noiseRatio: 0.07, minNoiseAmplitude: 1 },
};

/**
 * Populate a 3D voxel world with a deterministic connected driving course featuring
 * adjacent exposed Grass, Sand, and Stone sections over realistic geological strata,
 * plus a playable jump and rough-terrain stretch on expanded courses.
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
  const strataFreq = computeStrataFrequency(world.width, world.depth);
  const requestedSandDepth = Math.max(1, Math.floor(options.sandDepth ?? 4));
  const sandLayerConfig: StratifiedLayerConfig = {
    surface: { fixedThickness: requestedSandDepth },
    earth: COURSE_SAND_EARTH_LAYER,
    clay: COURSE_SAND_CLAY_LAYER,
  };
  const { sections } = layout;

  for (let z = 0; z < world.depth; z += 1) {
    for (let x = 0; x < world.width; x += 1) {
      const surfaceMaterial = sectionMaterialAtX(x, sections);
      const colSurfaceY = sampleDrivingCourseSurfaceY(x, z, layout, world.height);
      const colHeight = colSurfaceY + 1;

      if (surfaceMaterial === MaterialId.Stone) {
        if (world.fillColumnRange) {
          world.fillColumnRange(x, z, 0, colHeight, MaterialId.Stone);
        } else {
          for (let y = 0; y < colHeight; y += 1) {
            world.set(x, y, z, MaterialId.Stone);
          }
        }
        continue;
      }

      const layerConfig =
        surfaceMaterial === MaterialId.Sand ? sandLayerConfig : COURSE_GRASS_LAYER_CONFIG;
      const profile = computeStratifiedLayers(x, z, colHeight, strataFreq, seed, layerConfig);
      fillStratifiedColumn(world, x, z, profile, surfaceMaterial);
    }
  }

  return layout;
}
