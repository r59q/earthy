import { isMobileMaterial, MaterialId } from "./materials.ts";
import { clamp, smoothstep } from "./math.ts";
import { fbm2D } from "./prng.ts";
import {
  computeStrataFrequency,
  computeStratifiedLayers,
  fillStratifiedColumn,
  type MutableTerrainColumnProfile,
  type NoiseStrataLayerSpec,
  type StratifiedLayerConfig,
} from "./voxelTerrain.ts";
import type { TerrainWriteTarget } from "./voxelTypes.ts";

export type DrivingCourseMaterial =
  | typeof MaterialId.Sand
  | typeof MaterialId.Grass
  | typeof MaterialId.Stone
  | typeof MaterialId.Snow;

export type DrivingCourseOrder = readonly DrivingCourseMaterial[];

export const DEFAULT_COURSE_SECTION_ORDER: DrivingCourseOrder = [
  MaterialId.Grass,
  MaterialId.Sand,
  MaterialId.Snow,
  MaterialId.Stone,
];

/**
 * Physical scale converting meters to voxel units (`20 voxels = 1 meter`, `1 voxel = 5 cm`).
 * Matches the full-size buggy envelope (`20 vx` = 1.0 m tire diameter, `50 vx` = 2.5 m wheelbase,
 * `70 vx` = 3.5 m length, `42 vx` = 2.1 m width, `~40 vx` = 2.0 m roll-cage height).
 */
export const VOXELS_PER_METER = 20;

/**
 * Default dimensions and chunk size for the extended Drive buggy course (`4480 × 256 × 512`).
 *
 * Sized around the full-size buggy planning envelope (`70` voxels long × `42` voxels wide,
 * ~20-voxel-diameter tires) with a centered playable jump flanked by wide flat return lanes,
 * uneven rough terrain, compactable loose snow, a flat Stone proving ground, an extended
 * 11-meter-high (`220+` voxels) multi-lane hill-climb mountain, and an extreme mixed-soil
 * hilltop proving ground across the summit:
 * - `width = 4480`: four flat proving sections across `0..2400` (Grass, Sand, Snow, Stone),
 *   a multi-lane hill-climb ascent and staging summit across `2440..3480`, and a `936`-voxel
 *   (`~47 m`) extreme hilltop section (`3480..4416`) blending all terrain soil types (`Grass`,
 *   `Earth`, `Clay`, `Sand`, `Stone`, `Snow`, `PackedSnow`, `Ice`) over deep bowls, cross-axle
 *   super-moguls, off-camber switchbacks, rhythm whoops, and glacial peaks.
 * - `height = 256`: eight vertical 32-voxel chunk layers (backed by sparse chunk storage so empty
 *   air and deep bedrock interiors allocate zero per-voxel arrays) supporting `surfaceY = 13` on
 *   the flat proving sections and a `> 11 m` (`220+` voxel) climb up to `y ≈ 250` with generous
 *   headroom above the summit.
 * - `depth = 512`: produces a 472-voxel (`23.6 m`) driving corridor flanked by 20-voxel gentle
 *   banks (>11.2× the 42-voxel envelope width), leaving >130-voxel-wide level bypass lanes on both
 *   sides of the centered jump and room for three distinct side-by-side hill-climb lines.
 * - `chunkSize = 32`: divides the course evenly into `140 × 8 × 16` chunks with O(1) skipping of
 *   empty air and buried uniform bedrock chunks.
 */
export const DEFAULT_DRIVING_COURSE_WIDTH = 4480;
export const DEFAULT_DRIVING_COURSE_HEIGHT = 256;
export const DEFAULT_DRIVING_COURSE_DEPTH = 512;
export const DEFAULT_DRIVING_COURSE_CHUNK_SIZE = 32;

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
/** Minimum world dimensions required to fit the >= 10 m (200+ voxel) hill-climb mountain extension. */
const MIN_HILL_COURSE_WIDTH = 3000;
const MIN_HILL_COURSE_HEIGHT = 224;
const MIN_HILL_CORRIDOR_WIDTH = 120;
const EXPANDED_COURSE_START_CELL_X = 64;
const DEFAULT_FLAT_BASE_COURSE_WIDTH = 2400;
const DEFAULT_OBSTACLE_SURFACE_HEIGHT = 14;
/** Smooth lateral embankment width (in voxels) tapering a centered jump into flat side return lanes (`|Δy| <= 1`). */
const JUMP_SIDE_TAPER_WIDTH = 24;
const MIN_CENTERED_JUMP_WIDTH = 96;
const MAX_CENTERED_JUMP_WIDTH = 180;
const MIN_JUMP_BYPASS_LANE_WIDTH = 56;

export interface DrivingCourseOptions {
  /** Target driving-surface height as a fraction of world height (default `0.44`). */
  baseHeightRatio?: number;
  /** Width of the level driving corridor along Z in voxels (default scales with world depth). */
  corridorWidth?: number;
  /** Depth of the mobile sand bed in voxels (default `6` on obstacle courses, `4` on compact flat worlds). */
  sandDepth?: number;
  /** Depth of the compactable loose snow bed in voxels (default `3`, below self-compaction overburden). */
  snowDepth?: number;
  /** Custom ordering of the surface regions along +X (default `[Grass, Sand, Snow, Stone]`). */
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
  /** Inclusive Z start of the full-height jump span. */
  readonly minZ: number;
  /** Exclusive Z end of the full-height jump span. */
  readonly maxZ: number;
  /** Width (in voxels) of the smooth lateral embankments outside `[minZ, maxZ)` before flat bypass lanes (`0` when full-corridor). */
  readonly sideTaper: number;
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

export interface DrivingCourseWall {
  /** Inclusive X index where the smashable masonry wall begins. */
  readonly minX: number;
  /** Exclusive X index where the smashable masonry wall ends. */
  readonly maxX: number;
  /** Inclusive Z start of the smashable wall. */
  readonly minZ: number;
  /** Exclusive Z end of the smashable wall. */
  readonly maxZ: number;
  /** Inclusive bottom voxel Y index of the wall (`corridor.surfaceY + 1`). */
  readonly baseY: number;
  /** Exclusive top voxel Y index of the wall. */
  readonly topY: number;
}

/** Minimum hill span required to append the extreme mixed-soil hilltop proving ground. */
const MIN_HILL_EXTREME_TOTAL_SPAN = 1400;

/** All soil and terrain surface materials blended across the extreme hilltop proving ground. */
export const HILL_EXTREME_SOIL_MATERIALS: readonly MaterialId[] = [
  MaterialId.Grass,
  MaterialId.Earth,
  MaterialId.Clay,
  MaterialId.Sand,
  MaterialId.Stone,
  MaterialId.Snow,
  MaterialId.PackedSnow,
  MaterialId.Ice,
];

export interface DrivingCourseHillExtreme {
  /** Inclusive X index where the extreme hilltop terrain begins. */
  readonly minX: number;
  /** Exclusive X index where the extreme hilltop terrain ends. */
  readonly maxX: number;
  /** Inclusive Z start of the extreme hilltop corridor. */
  readonly minZ: number;
  /** Exclusive Z end of the extreme hilltop corridor. */
  readonly maxZ: number;
  /** Lowest exposed voxel Y index reached across the extreme hilltop bowls/troughs. */
  readonly minSurfaceY: number;
  /** Highest exposed voxel Y index reached across the extreme hilltop crests/peaks. */
  readonly maxSurfaceY: number;
  /** Peak-to-trough vertical relief (`maxSurfaceY - minSurfaceY`) in voxels. */
  readonly reliefVoxels: number;
  /** Distinct terrain/soil materials blended across this hilltop proving ground. */
  readonly materials: readonly MaterialId[];
}

export interface DrivingCourseHill {
  /** Inclusive X index where the hill ascent begins rising from `corridor.surfaceY`. */
  readonly minX: number;
  /** Exclusive X index where the hill section ends. */
  readonly maxX: number;
  /** Inclusive X index where the broad summit plateau begins. */
  readonly summitStartX: number;
  /** Exclusive X index where the broad summit plateau ends. */
  readonly summitEndX: number;
  /** Inclusive Z start of the hill-climb corridor. */
  readonly minZ: number;
  /** Exclusive Z end of the hill-climb corridor. */
  readonly maxZ: number;
  /** Nominal level corridor surface Y at the foot of the hill. */
  readonly baseSurfaceY: number;
  /** Nominal plateau rise in voxels above `baseSurfaceY`. */
  readonly plateauRise: number;
  /** Peak exposed voxel Y index reached on the hill. */
  readonly peakSurfaceY: number;
  /** Vertical rise from `baseSurfaceY` to `peakSurfaceY` in voxels. */
  readonly heightVoxels: number;
  /** Vertical rise in meters (`heightVoxels / VOXELS_PER_METER`). */
  readonly heightMeters: number;
  /** Extreme mixed-soil hilltop proving ground beyond the summit staging bench, or `null`. */
  readonly extreme: DrivingCourseHillExtreme | null;
}

export interface DrivingCourseLayout {
  readonly seed: number;
  readonly start: CoursePose;
  readonly corridor: DrivingCourseCorridor;
  readonly sections: readonly [
    DrivingCourseSection,
    DrivingCourseSection,
    ...DrivingCourseSection[],
  ];
  readonly boundaries: readonly [DrivingCourseBoundary, ...DrivingCourseBoundary[]];
  /** Playable jump ramp and landing basin metadata, or `null` on compact/flat courses. */
  readonly jump: DrivingCourseJump | null;
  /** Separate uneven rough-terrain stretch metadata, or `null` on compact/flat courses. */
  readonly rough: DrivingCourseRoughSection | null;
  /** Freestanding smashable brick/earth wall metadata, or `null` on compact/flat courses. */
  readonly wall: DrivingCourseWall | null;
  /** Multi-lane >= 10 m hill-climb mountain metadata, or `null` on compact/low-ceiling courses. */
  readonly hill: DrivingCourseHill | null;
}

function validateSectionOrder(order: DrivingCourseOrder): void {
  if (order.length < 2) {
    throw new RangeError("Driving course sectionOrder must contain at least two materials");
  }
  const seen = new Set<MaterialId>();
  for (const material of order) {
    if (
      material !== MaterialId.Sand &&
      material !== MaterialId.Grass &&
      material !== MaterialId.Stone &&
      material !== MaterialId.Snow
    ) {
      throw new RangeError("Driving course sections must only use Sand, Grass, Snow, and Stone");
    }
    seen.add(material);
  }
  if (seen.size !== order.length) {
    throw new RangeError("Driving course sectionOrder must contain distinct materials");
  }
}

function canFitCourseObstacles(width: number, height: number, corridorWidth: number): boolean {
  return (
    width >= MIN_OBSTACLE_COURSE_WIDTH &&
    height >= MIN_OBSTACLE_COURSE_HEIGHT &&
    corridorWidth >= MIN_OBSTACLE_CORRIDOR_WIDTH
  );
}

function canFitCourseHill(width: number, height: number, corridorWidth: number): boolean {
  return (
    width >= MIN_HILL_COURSE_WIDTH &&
    height >= MIN_HILL_COURSE_HEIGHT &&
    corridorWidth >= MIN_HILL_CORRIDOR_WIDTH
  );
}

type HillExtremeBounds = Pick<DrivingCourseHillExtreme, "minX" | "maxX">;

function sampleHillExtremeFeatureOffset(
  x: number,
  z: number,
  extreme: HillExtremeBounds,
  centerZ: number,
): number {
  if (x < extreme.minX || x >= extreme.maxX) {
    return 0;
  }

  const spanX = Math.max(1, extreme.maxX - extreme.minX);
  const ex = x - extreme.minX;
  const u = clamp(ex / spanX, 0, 1);
  const lz = z - centerZ;
  const absLz = Math.abs(lz);

  const env = smoothstep(ex / 56) * smoothstep((extreme.maxX - 1 - x) / 64);
  if (env <= 0) {
    return 0;
  }

  // Macro sculpting: deep articulation basin & banked bowl walls -> twin-horned glacial summit peak.
  const basinDist = (u - 0.22) / 0.14;
  const basinGauss = Math.exp(-(basinDist * basinDist));
  const basinRim = smoothstep((absLz - 60) / 140);
  const basinMacro = basinGauss * (-11.0 + 7.5 * basinRim);

  const peakDist = (u - 0.78) / 0.16;
  const peakGauss = Math.exp(-(peakDist * peakDist));
  const craterDist = (u - 0.78) / 0.11;
  const craterGauss = Math.exp(-(craterDist * craterDist));
  const summitMacro = peakGauss * 14.0 - craterGauss * 5.5 * Math.cos(lz * ((2 * Math.PI) / 220));

  // Deep cross-axle super-moguls tuned to buggy wheelbase (50 vx) & track (33 vx),
  // phase-offset in Z so the centerline also rides full alternating left/right articulation.
  const superMoguls =
    Math.sin(ex * ((2 * Math.PI) / 72) + 0.5) * Math.sin(lz * ((2 * Math.PI) / 76) + 0.65) * 4.8;

  // Sweeping off-camber switchback S-ridges reversing lateral roll across the mid-arena,
  // using cosine in Z so the steepest lateral roll ramps slice directly through the center & wings.
  const camberEnv = smoothstep((u - 0.1) / 0.14) * (1 - smoothstep((u - 0.84) / 0.12));
  const offCamber =
    Math.sin(ex * ((2 * Math.PI) / 240)) *
    Math.sin(lz * ((2 * Math.PI) / 220) + 0.45) *
    6.4 *
    camberEnv;

  // Steep rhythm whoops and diagonal rock/clay washout ribs exercising full suspension travel & pitch.
  const whoops = Math.sin(ex * ((2 * Math.PI) / 80) + 1.4) * 3.0;
  const diagRibs = Math.cos(ex * ((2 * Math.PI) / 104) - lz * ((2 * Math.PI) / 104)) * 2.8;

  const raw = env * (basinMacro + summitMacro + superMoguls + offCamber + whoops + diagRibs);
  return clamp(raw, -18, 21);
}

function sampleHillOffset(
  x: number,
  z: number,
  hill: Pick<
    DrivingCourseHill,
    "minX" | "maxX" | "summitStartX" | "summitEndX" | "minZ" | "maxZ" | "plateauRise"
  > & { readonly extreme: HillExtremeBounds | null },
  centerZ: number,
): number {
  if (x < hill.minX || x >= hill.maxX) {
    return 0;
  }

  const ascentSpan = Math.max(1, hill.summitStartX - hill.minX);
  const lx = x - hill.minX;
  const lz = z - centerZ;

  // Monotonic S-curve climb with three smooth terraced pitches and staging benches.
  let baseHeight: number;
  if (x < hill.summitStartX) {
    const u = clamp(lx / ascentSpan, 0, 1);
    const sCurve = smoothstep(u);
    const terraceFade = smoothstep(u / 0.12) * smoothstep((1 - u) / 0.12);
    const terraced = sCurve - 0.02 * Math.sin(Math.PI * 6 * u) * terraceFade;
    baseHeight = hill.plateauRise * clamp(terraced, 0, 1);
  } else {
    baseHeight = hill.plateauRise;
  }

  // Terrain features along the climb (smoothly faded at foot & summit crest so |Δy| <= 1 everywhere).
  let featureOffset = 0;
  if (x < hill.summitStartX) {
    const climbEnv = smoothstep(lx / 48) * smoothstep((hill.summitStartX - x) / 48);
    if (climbEnv > 0) {
      const absLz = Math.abs(lz);
      const centerWeight = 1 - smoothstep((absLz - 40) / 48);
      const leftWeight = smoothstep((-lz - 52) / 44);
      const rightWeight = smoothstep((lz - 52) / 44);

      // Center technical spine: rhythm whoops + staggered rock bumps exercising pitch & wheel lift.
      const centerWhoops = Math.sin(lx * ((2 * Math.PI) / 48)) * 2.0;
      const centerStagger =
        Math.sin(lx * ((2 * Math.PI) / 64) + 0.8) * Math.sin(lz * ((2 * Math.PI) / 66)) * 1.6;
      const centerFeatures = centerWeight * (centerWhoops + centerStagger);

      // Left dirt/grass trail: deep cross-axle articulation moguls matching buggy wheelbase & track.
      const leftMoguls =
        Math.sin(lx * ((2 * Math.PI) / 64) + 0.6) * Math.sin(lz * ((2 * Math.PI) / 66)) * 3.8;
      const leftFeatures = leftWeight * leftMoguls;

      // Right rugged lane: diagonal washout ridges + off-camber cross-slope swells.
      const rightDiag = Math.cos(lx * ((2 * Math.PI) / 72) - lz * ((2 * Math.PI) / 68)) * 3.0;
      const rightCrossRamp = smoothstep((lz - 52) / 132) * (1 - smoothstep((lz - 188) / 44));
      const rightOffCamber = Math.sin(lx * ((2 * Math.PI) / 260)) * rightCrossRamp * 8.0;
      const rightFeatures = rightWeight * (rightDiag + rightOffCamber);

      featureOffset = climbEnv * (centerFeatures + leftFeatures + rightFeatures);
    }
  } else if (hill.extreme && x >= hill.extreme.minX) {
    if (x < hill.extreme.maxX) {
      featureOffset = sampleHillExtremeFeatureOffset(x, z, hill.extreme, centerZ);
    } else {
      // Smooth high-altitude overlook finish bench beyond the extreme proving ground.
      const runoutSpan = Math.max(1, hill.maxX - hill.extreme.maxX);
      const rx = x - hill.extreme.maxX;
      const runoutEnv = smoothstep(rx / 24) * smoothstep((hill.maxX - 1 - x) / 24);
      const runoutBell = Math.sin(clamp(rx / runoutSpan, 0, 1) * Math.PI);
      featureOffset = runoutEnv * runoutBell * 3.0;
    }
  } else {
    // Broad summit plateau with an overlook crown rising +6 voxels (~11.1 m peak) and gentle alpine knolls.
    const summitSpan = Math.max(1, hill.summitEndX - hill.summitStartX);
    const sx = x - hill.summitStartX;
    const crownEndX = hill.extreme ? hill.summitEndX : hill.maxX;
    const crownEnv = smoothstep(sx / 36) * smoothstep((crownEndX - 1 - x) / 44);
    const crownBell = Math.sin(clamp(sx / summitSpan, 0, 1) * Math.PI);
    const knolls = Math.sin(sx * ((2 * Math.PI) / 84)) * Math.cos(lz * ((2 * Math.PI) / 96)) * 1.6;
    featureOffset = crownEnv * (crownBell * 6.0 + knolls);
  }

  return Math.max(0, Math.round(baseHeight + featureOffset));
}

function sampleHillExtremeRawMaterial(
  x: number,
  z: number,
  surfaceY: number,
  plateauSurfaceY: number,
  extreme: DrivingCourseHillExtreme,
  seed: number,
): MaterialId {
  const spanX = Math.max(1, extreme.maxX - extreme.minX);
  const u = clamp((x - extreme.minX) / spanX, 0, 1);
  const relY = clamp((surfaceY - plateauSurfaceY) / 16, -1.2, 1.4);

  // Domain-warped biome fields produce organic ~30-75 voxel patches of every soil/terrain material.
  const warpX = fbm2D(x * 0.011, z * 0.011, seed ^ 0x6a09e667, 1, 2.0, 0.5) * 42;
  const warpZ = fbm2D(x * 0.011 + 17.3, z * 0.011 - 9.1, seed ^ 0xbb67ae85, 1, 2.0, 0.5) * 42;
  const wx = x + warpX;
  const wz = z + warpZ;

  const climate = fbm2D(wx * 0.016, wz * 0.016, seed ^ 0x3c6ef372, 2, 2.0, 0.5);
  const mineral = fbm2D(wx * 0.019 + 5.7, wz * 0.019 - 13.4, seed ^ 0xa54ff53a, 2, 2.0, 0.5);
  const ridge = fbm2D(x * 0.028, z * 0.028, seed ^ 0x510e527f, 1, 2.0, 0.5);

  const alpine = climate + relY * 0.34 + (u - 0.45) * 0.18;

  if (alpine > 0.16) {
    if (mineral > 0.22 || (alpine > 0.44 && ridge > 0.1)) {
      return MaterialId.Ice;
    }
    if (mineral < -0.14 || ridge < -0.16) {
      return MaterialId.Snow;
    }
    if (ridge > 0.34) {
      return MaterialId.Stone;
    }
    return MaterialId.PackedSnow;
  }

  if (ridge > 0.32) {
    return MaterialId.Stone;
  }
  if (mineral < -0.22 || (relY < -0.22 && mineral < 0.04)) {
    return MaterialId.Sand;
  }
  if (mineral > 0.18) {
    return MaterialId.Clay;
  }
  if (ridge < -0.1) {
    return MaterialId.Earth;
  }
  return MaterialId.Grass;
}

function isMobilePowderStableAtColumn(
  x: number,
  z: number,
  selfSurfaceY: number,
  layout: DrivingCourseLayout,
  worldWidth: number,
  worldHeight: number,
  worldDepth: number,
): boolean {
  for (let dz = -1; dz <= 1; dz += 1) {
    const nz = z + dz;
    if (nz < 0 || nz >= worldDepth) continue;
    for (let dx = -1; dx <= 1; dx += 1) {
      if (dx === 0 && dz === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= worldWidth) continue;
      const neighborY = sampleDrivingCourseSurfaceY(nx, nz, layout, worldHeight);
      if (neighborY < selfSurfaceY - 1) {
        return false;
      }
    }
  }
  return true;
}

function isMobilePowderStableInTile(
  tx: number,
  tz: number,
  selfSurfaceY: number,
  paddedTile: Int16Array,
  paddedStride: number,
  x: number,
  z: number,
  worldWidth: number,
  worldDepth: number,
): boolean {
  for (let dz = -1; dz <= 1; dz += 1) {
    const nz = z + dz;
    if (nz < 0 || nz >= worldDepth) continue;
    const row = (tz + 1 + dz) * paddedStride;
    for (let dx = -1; dx <= 1; dx += 1) {
      if (dx === 0 && dz === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= worldWidth) continue;
      const neighborY = paddedTile[row + tx + 1 + dx] ?? selfSurfaceY;
      if (neighborY < selfSurfaceY - 1) {
        return false;
      }
    }
  }
  return true;
}

function sampleHillSurfaceMaterial(
  x: number,
  z: number,
  surfaceY: number,
  layout: DrivingCourseLayout,
  worldWidth: number,
  worldHeight: number,
  worldDepth: number,
  isPowderStable?: boolean,
): MaterialId {
  const { corridor, hill, seed } = layout;
  if (!hill) {
    return MaterialId.Stone;
  }

  // Extreme hilltop proving ground: rich organic mixture of all 8 soil & alpine terrain types
  // spanning the entire corridor, with repose-safe solid fallbacks on steep diagonal faces so
  // mobile Sand and Snow never avalanche on settle.
  if (hill.extreme && x >= hill.extreme.minX) {
    const plateauSurfaceY = corridor.surfaceY + hill.plateauRise;
    const rawMaterial = sampleHillExtremeRawMaterial(
      x,
      z,
      surfaceY,
      plateauSurfaceY,
      hill.extreme,
      seed,
    );
    if (isMobileMaterial(rawMaterial)) {
      const stable =
        isPowderStable ??
        isMobilePowderStableAtColumn(x, z, surfaceY, layout, worldWidth, worldHeight, worldDepth);
      if (!stable) {
        return rawMaterial === MaterialId.Snow ? MaterialId.PackedSnow : MaterialId.Clay;
      }
    }
    return rawMaterial;
  }

  const lz = z - corridor.centerZ;
  const absLz = Math.abs(lz);

  // Keep the central spine solidly Stone so straight-line driving climbs high-grip rock ledges
  // while keeping section-material routing consistent along centerZ.
  if (absLz <= 42) {
    return MaterialId.Stone;
  }

  const edgeWarp = fbm2D(x * 0.018, z * 0.018, seed ^ 0x9e3779b9, 2, 2.0, 0.5) * 18;
  if (absLz + edgeWarp <= 58) {
    return MaterialId.Stone;
  }

  // Summit wings: alpine Grass meadow with rocky Stone outcrops.
  if (x >= hill.summitStartX) {
    const summitNoise = fbm2D(x * 0.025, z * 0.025, seed ^ 0x517cc1b7, 2, 2.0, 0.5);
    return summitNoise > 0.32 ? MaterialId.Stone : MaterialId.Grass;
  }

  // Left hillside: softer Grass & Earth trail where tires dig climbing ruts across deep moguls.
  if (lz < 0) {
    const trailNoise = fbm2D(x * 0.022, z * 0.022, seed ^ 0x27d4eb2f, 2, 2.0, 0.5);
    return trailNoise > 0.08 ? MaterialId.Earth : MaterialId.Grass;
  }

  // Right hillside: rugged Clay, Earth, and exposed Stone ridges on the off-camber challenge climb.
  const ridgeNoise = fbm2D(x * 0.024, z * 0.024, seed ^ 0xc2b2ae35, 2, 2.0, 0.5);
  if (ridgeNoise > 0.28) {
    return MaterialId.Stone;
  }
  return ridgeNoise > -0.15 ? MaterialId.Clay : MaterialId.Earth;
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

function sampleJumpProfileY(
  x: number,
  corridor: DrivingCourseCorridor,
  jump: DrivingCourseJump,
): number | null {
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
  return null;
}

function sampleCorridorSurfaceY(
  x: number,
  z: number,
  corridor: DrivingCourseCorridor,
  jump: DrivingCourseJump | null,
  rough: DrivingCourseRoughSection | null,
  hill: DrivingCourseHill | null,
  worldHeight: number,
  roughOffsets?: Int8Array | null,
): number {
  if (jump && x >= jump.rampStartX && x < jump.landingEndX) {
    if (z >= jump.minZ && z < jump.maxZ) {
      const jumpY = sampleJumpProfileY(x, corridor, jump);
      if (jumpY !== null) {
        return jumpY;
      }
    } else if (jump.sideTaper > 0) {
      const dist = z < jump.minZ ? jump.minZ - z : z - (jump.maxZ - 1);
      if (dist > 0 && dist < jump.sideTaper) {
        const jumpY = sampleJumpProfileY(x, corridor, jump);
        if (jumpY !== null) {
          const blend = smoothstep(dist / jump.sideTaper);
          return Math.round(jumpY + (corridor.surfaceY - jumpY) * blend);
        }
      }
    }
  }

  if (rough && x >= rough.minX && x < rough.maxX && z >= rough.minZ && z < rough.maxZ) {
    const offset = roughOffsets
      ? (roughOffsets[(z - rough.minZ) * (rough.maxX - rough.minX) + (x - rough.minX)] ?? 0)
      : sampleRoughOffset(x, z, rough, corridor.centerZ);
    if (offset !== 0) {
      return corridor.surfaceY + offset;
    }
  }

  if (hill && x >= hill.minX && x < hill.maxX) {
    const offset = sampleHillOffset(x, z, hill, corridor.centerZ);
    if (offset !== 0) {
      return clamp(corridor.surfaceY + offset, corridor.surfaceY, worldHeight - 4);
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
  const exitBuffer = Math.min(12, Math.max(6, Math.floor(span0 * 0.03)));
  const minRampStart = startCellX + 44;
  const maxRampStart = Math.max(minRampStart, section0.maxX - exitBuffer - 120);
  const rampStartX = clamp(
    Math.max(startCellX + 56, section0.minX + Math.floor(span0 * 0.44)),
    minRampStart,
    maxRampStart,
  );
  const availForJump = section0.maxX - exitBuffer - rampStartX;
  const rampLength = clamp(Math.round(availForJump * 0.54), 56, 116);
  const rampEndX = rampStartX + rampLength;

  const remaining = Math.max(40, availForJump - rampLength);
  const exitLength = clamp(Math.round(remaining * 0.42), 20, 40);
  const landingStartX = rampEndX;
  const landingFlatEndX = rampEndX + Math.max(20, remaining - exitLength);
  const landingEndX = Math.min(section0.maxX - exitBuffer, landingFlatEndX + exitLength);

  // Leave >= 3 empty voxels above crest so even Grass tire ridges fit strictly in bounds.
  const crestSurfaceY = Math.min(corridor.surfaceY + 15, worldHeight - 4);
  const troughSurfaceY = Math.max(6, corridor.surfaceY - 6);
  const lipDropSlope = isMobileMaterial(section0.material) ? 1 : 0;

  const corridorWidth = corridor.maxZ - corridor.minZ;
  const minWidthForBypass =
    MIN_CENTERED_JUMP_WIDTH + 2 * (JUMP_SIDE_TAPER_WIDTH + MIN_JUMP_BYPASS_LANE_WIDTH);
  let minZ = corridor.minZ;
  let maxZ = corridor.maxZ;
  let sideTaper = 0;
  if (corridorWidth >= minWidthForBypass) {
    const jumpWidth = clamp(
      Math.round(corridorWidth * 0.34),
      MIN_CENTERED_JUMP_WIDTH,
      MAX_CENTERED_JUMP_WIDTH,
    );
    minZ = Math.floor(corridor.centerZ - jumpWidth * 0.5);
    maxZ = minZ + jumpWidth;
    sideTaper = JUMP_SIDE_TAPER_WIDTH;
  }

  return {
    rampStartX,
    rampEndX,
    crestSurfaceY,
    landingStartX,
    landingFlatEndX,
    landingEndX,
    troughSurfaceY,
    lipDropSlope,
    minZ,
    maxZ,
    sideTaper,
  };
}

interface RoughLayoutWithCache {
  readonly rough: DrivingCourseRoughSection;
  readonly offsets: Int8Array | null;
}

function computeRoughLayout(
  section1: DrivingCourseSection,
  corridor: DrivingCourseCorridor,
  worldHeight: number,
  cacheOffsets = false,
): RoughLayoutWithCache {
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
  const spanX = Math.max(0, maxX - minX);
  const spanZ = Math.max(0, maxZ - minZ);
  const offsets = cacheOffsets && spanX > 0 && spanZ > 0 ? new Int8Array(spanX * spanZ) : null;

  let minOffset = 0;
  let maxOffset = 0;
  for (let z = minZ; z < maxZ; z += 1) {
    const rowOff = (z - minZ) * spanX;
    for (let x = minX; x < maxX; x += 1) {
      const offset = sampleRoughOffset(x, z, spec, corridor.centerZ);
      if (offsets) {
        offsets[rowOff + (x - minX)] = offset;
      }
      if (offset < minOffset) minOffset = offset;
      if (offset > maxOffset) maxOffset = offset;
    }
  }

  return {
    rough: {
      minX,
      maxX,
      minZ,
      maxZ,
      minSurfaceY: corridor.surfaceY + minOffset,
      maxSurfaceY: corridor.surfaceY + maxOffset,
      maxRise,
      maxDip,
    },
    offsets,
  };
}

function computeWallLayout(
  corridor: DrivingCourseCorridor,
  jump: DrivingCourseJump | null,
  startCellX: number,
  worldHeight: number,
): DrivingCourseWall | null {
  if (!jump || jump.sideTaper <= 0) {
    return null;
  }

  const rightBypassStartZ = jump.maxZ + jump.sideTaper;
  const rightLaneWidth = corridor.maxZ - rightBypassStartZ;
  const runupSpan = jump.rampStartX - startCellX;
  const baseY = corridor.surfaceY + 1;
  const availableHeight = worldHeight - 2 - baseY;
  if (rightLaneWidth < 72 || runupSpan < 140 || availableHeight < 10) {
    return null;
  }

  const thickness = 6;
  const minX = clamp(startCellX + 150, startCellX + 80, jump.rampStartX - 58);
  const maxX = minX + thickness;
  const wallWidth = clamp(Math.round(rightLaneWidth * 0.62), 52, 84);
  const minZ = rightBypassStartZ + Math.floor((rightLaneWidth - wallWidth) * 0.5);
  const maxZ = minZ + wallWidth;
  const topY = baseY + Math.min(16, availableHeight);

  return {
    minX,
    maxX,
    minZ,
    maxZ,
    baseY,
    topY,
  };
}

function computeHillLayout(
  flatEndX: number,
  worldWidth: number,
  corridor: DrivingCourseCorridor,
  worldHeight: number,
): DrivingCourseHill {
  const approachBuffer = 40;
  const minX = Math.min(worldWidth - 320, flatEndX + approachBuffer);
  const maxX = worldWidth;
  const totalSpan = Math.max(320, maxX - minX);

  const includeExtreme = totalSpan >= MIN_HILL_EXTREME_TOTAL_SPAN;
  let summitStartX: number;
  let summitEndX: number;
  let extremeBounds: HillExtremeBounds | null = null;

  if (includeExtreme) {
    const ascentSpan = 880;
    const summitSpan = 160;
    const rearRunout = 64;
    summitStartX = minX + ascentSpan;
    summitEndX = summitStartX + summitSpan;
    extremeBounds = {
      minX: summitEndX,
      maxX: Math.max(summitEndX + 160, maxX - rearRunout),
    };
  } else {
    const summitSpan = clamp(Math.round(totalSpan * 0.16), 120, 184);
    const rearSpan = clamp(Math.round(totalSpan * 0.07), 48, 84);
    summitStartX = Math.max(minX + 160, maxX - summitSpan - rearSpan);
    summitEndX = Math.min(maxX, summitStartX + summitSpan);
  }

  // Target >= 10.8 m plateau (+216 vx) with summit/extreme crests rising higher while leaving headroom.
  const maxAllowedRise = Math.max(200, worldHeight - 20 - corridor.surfaceY);
  const plateauRise = Math.min(216, maxAllowedRise);
  const spec = {
    minX,
    maxX,
    summitStartX,
    summitEndX,
    minZ: corridor.minZ,
    maxZ: corridor.maxZ,
    plateauRise,
    extreme: extremeBounds,
  };

  let peakOffset = plateauRise;
  let extremeMinY = Number.POSITIVE_INFINITY;
  let extremeMaxY = 0;
  for (let z = corridor.minZ; z < corridor.maxZ; z += 4) {
    for (let x = summitStartX; x < maxX; x += 4) {
      const off = sampleHillOffset(x, z, spec, corridor.centerZ);
      if (off > peakOffset) {
        peakOffset = off;
      }
      if (extremeBounds && x >= extremeBounds.minX && x < extremeBounds.maxX) {
        const sy = clamp(corridor.surfaceY + off, corridor.surfaceY, worldHeight - 4);
        if (sy < extremeMinY) extremeMinY = sy;
        if (sy > extremeMaxY) extremeMaxY = sy;
      }
    }
  }
  const peakSurfaceY = clamp(corridor.surfaceY + peakOffset, corridor.surfaceY, worldHeight - 4);
  const heightVoxels = peakSurfaceY - corridor.surfaceY;

  const extreme: DrivingCourseHillExtreme | null = extremeBounds
    ? {
        minX: extremeBounds.minX,
        maxX: extremeBounds.maxX,
        minZ: corridor.minZ,
        maxZ: corridor.maxZ,
        minSurfaceY: Number.isFinite(extremeMinY) ? extremeMinY : corridor.surfaceY + plateauRise,
        maxSurfaceY: extremeMaxY > 0 ? extremeMaxY : peakSurfaceY,
        reliefVoxels:
          Number.isFinite(extremeMinY) && extremeMaxY > 0 ? extremeMaxY - extremeMinY : 0,
        materials: HILL_EXTREME_SOIL_MATERIALS,
      }
    : null;

  return {
    minX,
    maxX,
    summitStartX,
    summitEndX,
    minZ: corridor.minZ,
    maxZ: corridor.maxZ,
    baseSurfaceY: corridor.surfaceY,
    plateauRise,
    peakSurfaceY,
    heightVoxels,
    heightMeters: heightVoxels / VOXELS_PER_METER,
    extreme,
  };
}

function seedDrivingCourseWall(world: TerrainWriteTarget, wall: DrivingCourseWall): void {
  const { minX, maxX, minZ, maxZ, baseY, topY } = wall;
  for (let y = baseY; y < topY; y += 1) {
    const relY = y - baseY;
    const isTopCap = y === topY - 1;
    const isHorizontalMortar = !isTopCap && relY % 4 === 3;
    const brickCourse = Math.floor(relY / 4);
    const jointShift = (brickCourse & 1) * 4;

    for (let z = minZ; z < maxZ; z += 1) {
      const relZ = z - minZ;
      const isVerticalMortar =
        !isTopCap && !isHorizontalMortar && relZ > 0 && (relZ + jointShift) % 8 === 0;

      for (let x = minX; x < maxX; x += 1) {
        const isFace = x === minX || x === maxX - 1;
        const material = isTopCap
          ? MaterialId.Clay
          : isFace
            ? isHorizontalMortar || isVerticalMortar
              ? MaterialId.Earth
              : MaterialId.Clay
            : MaterialId.Earth;
        world.set(x, y, z, material);
      }
    }
  }
}

interface DrivingCourseLayoutWithCache {
  readonly layout: DrivingCourseLayout;
  readonly roughOffsets: Int8Array | null;
}

function computeDrivingCourseLayoutInternal(
  width: number,
  height: number,
  depth: number,
  seed: number,
  options: DrivingCourseOptions = {},
  cacheRoughOffsets = false,
): DrivingCourseLayoutWithCache {
  const sectionOrder = options.sectionOrder ?? DEFAULT_COURSE_SECTION_ORDER;
  validateSectionOrder(sectionOrder);
  const sectionCount = sectionOrder.length;

  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    !Number.isInteger(depth) ||
    width < sectionCount ||
    height < 2 ||
    depth < 1
  ) {
    throw new RangeError(
      `Driving course requires integer dimensions with width >= ${sectionCount}, height >= 2, depth >= 1`,
    );
  }

  const defaultBankWidth =
    depth >= 6 ? Math.min(Math.floor(depth * 0.25), MAX_DEFAULT_BANK_WIDTH) : 0;
  const defaultCorridorWidth = depth >= 6 ? Math.max(4, depth - defaultBankWidth * 2) : depth;
  const corridorWidth = clamp(Math.floor(options.corridorWidth ?? defaultCorridorWidth), 1, depth);
  const minZ = Math.floor((depth - corridorWidth) / 2);
  const maxZ = minZ + corridorWidth;
  const centerZ = minZ + corridorWidth * 0.5;

  const includeObstacles =
    (options.obstacles ?? true) && canFitCourseObstacles(width, height, corridorWidth);
  const includeHill = includeObstacles && canFitCourseHill(width, height, corridorWidth);

  const baseHeightRatio = clamp(options.baseHeightRatio ?? 0.44, 0.15, 0.8);
  const minSurfaceHeight = height >= 6 ? 4 : 1;
  const maxSurfaceHeight = Math.max(minSurfaceHeight, height - 1);
  const rawSurfaceHeight =
    includeHill && options.baseHeightRatio === undefined
      ? DEFAULT_OBSTACLE_SURFACE_HEIGHT
      : Math.round(height * baseHeightRatio);
  const surfaceHeight = clamp(rawSurfaceHeight, minSurfaceHeight, maxSurfaceHeight);
  const surfaceY = surfaceHeight - 1;

  const corridor: DrivingCourseCorridor = {
    minX: 0,
    maxX: width,
    minZ,
    maxZ,
    centerZ,
    surfaceY,
  };

  // When the hill extension is active, keep the flat proving sections compactly proportioned
  // across `0..flatCourseWidth` (2400 on default 3584-wide course) and extend the final section
  // across the hill-climb mountain.
  const flatCourseWidth = includeHill
    ? Math.min(DEFAULT_FLAT_BASE_COURSE_WIDTH, Math.floor(width * 0.68))
    : width;

  const sections: DrivingCourseSection[] = [];
  const boundaries: DrivingCourseBoundary[] = [];
  for (let i = 0; i < sectionCount; i += 1) {
    const minX = Math.floor((flatCourseWidth * i) / sectionCount);
    const maxX =
      i === sectionCount - 1 ? width : Math.floor((flatCourseWidth * (i + 1)) / sectionCount);
    const material = sectionOrder[i] as DrivingCourseMaterial;
    sections.push({
      material,
      minX,
      maxX,
      minZ,
      maxZ,
      surfaceY,
    });
    if (i > 0) {
      boundaries.push({
        x: minX,
        fromMaterial: sectionOrder[i - 1] as DrivingCourseMaterial,
        toMaterial: material,
      });
    }
  }

  const section0 = sections[0] as DrivingCourseSection;
  const section1 = sections[1] as DrivingCourseSection;

  const firstSectionSpan = section0.maxX;
  const rawStartCellX = Math.floor(firstSectionSpan * 0.35);
  const maxObstacleStartX = Math.min(
    EXPANDED_COURSE_START_CELL_X,
    Math.max(24, firstSectionSpan - 175),
  );
  const startCellX = clamp(
    includeObstacles ? Math.min(rawStartCellX, maxObstacleStartX) : rawStartCellX,
    0,
    Math.max(0, firstSectionSpan - 1),
  );
  const heading = 0;

  const jump = includeObstacles ? computeJumpLayout(section0, corridor, startCellX, height) : null;
  const roughResult = includeObstacles
    ? computeRoughLayout(section1, corridor, height, cacheRoughOffsets)
    : null;
  const rough = roughResult?.rough ?? null;
  const wall = includeObstacles ? computeWallLayout(corridor, jump, startCellX, height) : null;
  const hill = includeHill ? computeHillLayout(flatCourseWidth, width, corridor, height) : null;

  return {
    layout: {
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
      sections: sections as [DrivingCourseSection, DrivingCourseSection, ...DrivingCourseSection[]],
      boundaries: boundaries as [DrivingCourseBoundary, ...DrivingCourseBoundary[]],
      jump,
      rough,
      wall,
      hill,
    },
    roughOffsets: roughResult?.offsets ?? null,
  };
}

/**
 * Compute deterministic layout metadata (sections, boundaries, corridor, obstacles, and start pose)
 * for a multi-surface voxel driving course without mutating any world state.
 */
export function computeDrivingCourseLayout(
  width: number,
  height: number,
  depth: number,
  seed: number,
  options: DrivingCourseOptions = {},
): DrivingCourseLayout {
  return computeDrivingCourseLayoutInternal(width, height, depth, seed, options, false).layout;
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
  roughOffsets?: Int8Array | null,
): number {
  const { corridor, jump, rough, hill, seed } = layout;
  if (z >= corridor.minZ && z < corridor.maxZ) {
    return sampleCorridorSurfaceY(x, z, corridor, jump, rough, hill, worldHeight, roughOffsets);
  }

  const clampedZ = z < corridor.minZ ? corridor.minZ : corridor.maxZ - 1;
  const edgeSurfaceY = sampleCorridorSurfaceY(
    x,
    clampedZ,
    corridor,
    jump,
    rough,
    hill,
    worldHeight,
    roughOffsets,
  );

  const dist = z < corridor.minZ ? corridor.minZ - z : z - (corridor.maxZ - 1);
  if (dist <= 1) {
    return edgeSurfaceY;
  }

  const baseSlope = (dist - 1) * 0.3;
  const bankNoise = (fbm2D(x * 0.05, z * 0.05, seed ^ 0x45d9f3b, 2, 2.0, 0.5) + 1) * 0.5;
  const noiseScale = Math.min(2.0, (dist - 1) * 0.25);

  // Along the hill-climb mountain, flanking banks rise smoothly relative to the hillside edge
  // so mountain shoulders cradle the climb with Lipschitz-bounded slopes (|Δy| <= 1).
  if (hill && x >= hill.minX && x < hill.maxX) {
    const hillBankMaxRise = clamp(worldHeight - 4 - edgeSurfaceY, 0, 6);
    const bankRise =
      hillBankMaxRise > 0
        ? clamp(Math.round(baseSlope + bankNoise * noiseScale), 0, hillBankMaxRise)
        : 0;
    return clamp(edgeSurfaceY + bankRise, 1, worldHeight - 4);
  }

  const maxRise = clamp(worldHeight - 2 - corridor.surfaceY, 0, 6);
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
  for (let i = 0; i < sections.length - 1; i += 1) {
    const section = sections[i];
    if (section && x < section.maxX) {
      return section.material;
    }
  }
  return (sections[sections.length - 1]?.material ?? MaterialId.Stone) as DrivingCourseMaterial;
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

/** Bounded hillside strata: thin topsoil/subsoil mantle over deep solid Stone mountain bedrock. */
const COURSE_HILL_LAYER_CONFIG: StratifiedLayerConfig = {
  surface: { ratio: 0.06, noiseRatio: 0.02, minNoiseAmplitude: 0.5, maxThickness: 3 },
  earth: { ratio: 0.14, noiseRatio: 0.03, minNoiseAmplitude: 1, maxThickness: 6 },
  clay: { ratio: 0.14, noiseRatio: 0.03, minNoiseAmplitude: 1, maxThickness: 6 },
};

/** Maximum topsoil/subsoil mantle thickness above Stone bedrock on the hill-climb mountain. */
const MAX_HILL_MANTLE_THICKNESS = 16;

type BulkSeedableTarget = TerrainWriteTarget & {
  beginBulkSeed?: () => void;
  endBulkSeed?: () => void;
};

function fillColumnRangeClamped(
  world: TerrainWriteTarget,
  x: number,
  z: number,
  uniformBaseY: number,
  yStart: number,
  yEnd: number,
  mat: MaterialId,
): void {
  const lo = Math.max(uniformBaseY, yStart);
  if (lo >= yEnd) {
    return;
  }
  if (world.fillColumnRange) {
    world.fillColumnRange(x, z, lo, yEnd, mat);
  } else {
    for (let y = lo; y < yEnd; y += 1) {
      world.set(x, y, z, mat);
    }
  }
}

function fillColumnFromUniformBase(
  world: TerrainWriteTarget,
  x: number,
  z: number,
  uniformBaseY: number,
  colHeight: number,
  surfaceMaterial: MaterialId,
  strataFreq: number,
  seed: number,
  layerConfig: StratifiedLayerConfig,
  profileScratch: MutableTerrainColumnProfile,
): void {
  if (surfaceMaterial === MaterialId.Stone) {
    if (uniformBaseY < colHeight) {
      if (world.fillColumnRange) {
        world.fillColumnRange(x, z, uniformBaseY, colHeight, MaterialId.Stone);
      } else {
        for (let y = uniformBaseY; y < colHeight; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }
    return;
  }

  const profile = computeStratifiedLayers(
    x,
    z,
    colHeight,
    strataFreq,
    seed,
    layerConfig,
    profileScratch,
  );
  if (uniformBaseY <= 0) {
    fillStratifiedColumn(world, x, z, profile, surfaceMaterial);
    return;
  }

  const { surfaceHeight, stoneTop, clayTop, earthTop } = profile;
  fillColumnRangeClamped(world, x, z, uniformBaseY, 0, stoneTop, MaterialId.Stone);
  fillColumnRangeClamped(world, x, z, uniformBaseY, stoneTop, clayTop, MaterialId.Clay);
  fillColumnRangeClamped(world, x, z, uniformBaseY, clayTop, earthTop, MaterialId.Earth);
  fillColumnRangeClamped(world, x, z, uniformBaseY, earthTop, surfaceHeight, surfaceMaterial);
}

/**
 * Populate a 3D voxel world with a deterministic connected driving course featuring
 * adjacent exposed Grass, Sand, Snow, and Stone sections over realistic geological strata,
 * plus a playable jump, rough-terrain stretch, smashable wall, and >= 10 m hill-climb mountain
 * on extended courses.
 *
 * Clears any previous world state, boulder, or debris and resets the world PRNG to
 * `world.initialSeed` so reseeding reproduces identical cells, shades, and start pose.
 */
export function seedDrivingCourse(
  world: TerrainWriteTarget,
  options: DrivingCourseOptions = {},
): DrivingCourseLayout {
  const { layout, roughOffsets } = computeDrivingCourseLayoutInternal(
    world.width,
    world.height,
    world.depth,
    world.initialSeed,
    options,
    true,
  );

  world.clear();
  world.resetRng(world.initialSeed);

  const seed = world.initialSeed;
  const strataFreq = computeStrataFrequency(world.width, world.depth);
  const defaultSandDepth = layout.rough !== null || layout.jump !== null ? 7 : 4;
  const requestedSandDepth = Math.max(1, Math.floor(options.sandDepth ?? defaultSandDepth));
  const sandLayerConfig: StratifiedLayerConfig = {
    surface: { fixedThickness: requestedSandDepth },
    earth: COURSE_SAND_EARTH_LAYER,
    clay: COURSE_SAND_CLAY_LAYER,
  };
  const requestedSnowDepth = Math.max(1, Math.floor(options.snowDepth ?? 3));
  const snowLayerConfig: StratifiedLayerConfig = {
    surface: { fixedThickness: requestedSnowDepth },
    earth: COURSE_SAND_EARTH_LAYER,
    clay: COURSE_SAND_CLAY_LAYER,
  };
  const { sections, corridor, hill } = layout;
  const profileScratch: MutableTerrainColumnProfile = {
    surfaceHeight: 0,
    stoneTop: 0,
    clayTop: 0,
    earthTop: 0,
  };

  // Seed the flat proving-ground span in standard `(z, x)` order first so cells, shades, wall,
  // and post-seed PRNG state stay bit-for-bit identical to the base 2400-wide course.
  const cs = world.chunkSize ?? 0;
  const flatEndX = hill ? Math.min(hill.minX, world.width) : world.width;
  const canUseUniformBedrock =
    hill !== null &&
    typeof world.fillUniformChunk === "function" &&
    cs > 0 &&
    world.chunksX !== undefined &&
    world.chunksZ !== undefined;

  const bulkWorld = world as BulkSeedableTarget;
  bulkWorld.beginBulkSeed?.();
  try {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < flatEndX; x += 1) {
        const surfaceMaterial = sectionMaterialAtX(x, sections);
        const colSurfaceY = sampleDrivingCourseSurfaceY(x, z, layout, world.height, roughOffsets);
        const colHeight = colSurfaceY + 1;
        const layerConfig =
          surfaceMaterial === MaterialId.Sand
            ? sandLayerConfig
            : surfaceMaterial === MaterialId.Snow
              ? snowLayerConfig
              : COURSE_GRASS_LAYER_CONFIG;

        fillColumnFromUniformBase(
          world,
          x,
          z,
          0,
          colHeight,
          surfaceMaterial,
          strataFreq,
          seed,
          layerConfig,
          profileScratch,
        );
      }
    }

    if (layout.wall) {
      seedDrivingCourseWall(world, layout.wall);
    }

    const hillSandLayerConfig: StratifiedLayerConfig = {
      surface: { fixedThickness: Math.min(requestedSandDepth, 6) },
      earth: COURSE_HILL_LAYER_CONFIG.earth,
      clay: COURSE_HILL_LAYER_CONFIG.clay,
    };
    const hillSnowLayerConfig: StratifiedLayerConfig = {
      surface: { fixedThickness: Math.min(requestedSnowDepth, 3) },
      earth: COURSE_HILL_LAYER_CONFIG.earth,
      clay: COURSE_HILL_LAYER_CONFIG.clay,
    };

    if (hill && flatEndX < world.width) {
      const postFlatRngState = world.getRngState?.();

      if (canUseUniformBedrock) {
        const chunksX = world.chunksX as number;
        const chunksZ = world.chunksZ as number;
        const hillMinCx = Math.floor(flatEndX / cs);
        const paddedStride = cs + 2;
        const paddedTileSurfaceY = new Int16Array(paddedStride * paddedStride);

        for (let cz = 0; cz < chunksZ; cz += 1) {
          const z0 = cz * cs;
          const z1 = Math.min(world.depth, z0 + cs);
          const spanZ = z1 - z0;
          for (let cx = hillMinCx; cx < chunksX; cx += 1) {
            const x0 = Math.max(flatEndX, cx * cs);
            const x1 = Math.min(world.width, (cx + 1) * cs);
            const spanX = x1 - x0;
            const isFullChunkX = x0 === cx * cs;
            const chunkHasExtreme = hill.extreme !== null && x1 > hill.extreme.minX;

            let minBedrockTop = Number.POSITIVE_INFINITY;
            const pzStart = chunkHasExtreme ? -1 : 0;
            const pzEnd = chunkHasExtreme ? spanZ + 1 : spanZ;
            const pxStart = chunkHasExtreme ? -1 : 0;
            const pxEnd = chunkHasExtreme ? spanX + 1 : spanX;

            for (let tz = pzStart; tz < pzEnd; tz += 1) {
              const z = z0 + tz;
              if (z < 0 || z >= world.depth) continue;
              const rowOff = (tz + 1) * paddedStride;
              for (let tx = pxStart; tx < pxEnd; tx += 1) {
                const x = x0 + tx;
                if (x < 0 || x >= world.width) continue;
                const sy = sampleDrivingCourseSurfaceY(x, z, layout, world.height, roughOffsets);
                paddedTileSurfaceY[rowOff + tx + 1] = sy;
                if (tx >= 0 && tx < spanX && tz >= 0 && tz < spanZ) {
                  const bedrockTop = Math.max(0, sy + 1 - MAX_HILL_MANTLE_THICKNESS);
                  if (bedrockTop < minBedrockTop) {
                    minBedrockTop = bedrockTop;
                  }
                }
              }
            }

            // Only mark whole chunks uniform when this chunk starts strictly inside the hill span.
            const uniformLayers = isFullChunkX ? Math.floor(minBedrockTop / cs) : 0;
            for (let cy = 0; cy < uniformLayers; cy += 1) {
              world.fillUniformChunk?.(cx, cy, cz, MaterialId.Stone);
            }

            const uniformBaseY = uniformLayers * cs;
            for (let tz = 0; tz < spanZ; tz += 1) {
              const z = z0 + tz;
              const rowOff = (tz + 1) * paddedStride;
              for (let tx = 0; tx < spanX; tx += 1) {
                const x = x0 + tx;
                const colSurfaceY = paddedTileSurfaceY[rowOff + tx + 1] ?? corridor.surfaceY;
                const powderStable = chunkHasExtreme
                  ? isMobilePowderStableInTile(
                      tx,
                      tz,
                      colSurfaceY,
                      paddedTileSurfaceY,
                      paddedStride,
                      x,
                      z,
                      world.width,
                      world.depth,
                    )
                  : undefined;
                const surfaceMaterial = sampleHillSurfaceMaterial(
                  x,
                  z,
                  colSurfaceY,
                  layout,
                  world.width,
                  world.height,
                  world.depth,
                  powderStable,
                );
                const layerConfig =
                  surfaceMaterial === MaterialId.Sand
                    ? hillSandLayerConfig
                    : surfaceMaterial === MaterialId.Snow
                      ? hillSnowLayerConfig
                      : COURSE_HILL_LAYER_CONFIG;
                fillColumnFromUniformBase(
                  world,
                  x,
                  z,
                  uniformBaseY,
                  colSurfaceY + 1,
                  surfaceMaterial,
                  strataFreq,
                  seed,
                  layerConfig,
                  profileScratch,
                );
              }
            }
          }
        }
      } else {
        for (let z = 0; z < world.depth; z += 1) {
          for (let x = flatEndX; x < world.width; x += 1) {
            const colSurfaceY = sampleDrivingCourseSurfaceY(
              x,
              z,
              layout,
              world.height,
              roughOffsets,
            );
            const surfaceMaterial = sampleHillSurfaceMaterial(
              x,
              z,
              colSurfaceY,
              layout,
              world.width,
              world.height,
              world.depth,
            );
            const layerConfig =
              surfaceMaterial === MaterialId.Sand
                ? hillSandLayerConfig
                : surfaceMaterial === MaterialId.Snow
                  ? hillSnowLayerConfig
                  : COURSE_HILL_LAYER_CONFIG;
            fillColumnFromUniformBase(
              world,
              x,
              z,
              0,
              colSurfaceY + 1,
              surfaceMaterial,
              strataFreq,
              seed,
              layerConfig,
              profileScratch,
            );
          }
        }
      }

      if (postFlatRngState !== undefined) {
        world.resetRng(postFlatRngState);
      }
    }
  } finally {
    bulkWorld.endBulkSeed?.();
  }

  return layout;
}
