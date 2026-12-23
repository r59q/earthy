import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import { fbm2D } from "./prng.ts";
import type { TerrainWriteTarget } from "./voxelTypes.ts";

export type { TerrainWriteTarget };

export interface TerrainSeedOptions {
  /** Target average terrain height as a fraction of world height (default `0.52`). */
  baseHeightRatio?: number;
  /** Maximum surface elevation variation in voxels (default scales with world height). */
  reliefAmplitude?: number;
  /** Horizontal inset margin from world edges in voxels (default `0`). */
  margin?: number;
}

export interface MutableTerrainColumnProfile {
  /** Number of solid voxels in the column (occupying `y = 0 .. surfaceHeight - 1`). */
  surfaceHeight: number;
  /** Exclusive upper Y bound of Stone bedrock (`0 <= y < stoneTop`). */
  stoneTop: number;
  /** Exclusive upper Y bound of Clay (`stoneTop <= y < clayTop`). */
  clayTop: number;
  /** Exclusive upper Y bound of Earth (`clayTop <= y < earthTop`). */
  earthTop: number;
}

export type TerrainColumnProfile = Readonly<MutableTerrainColumnProfile>;

export interface NoiseStrataLayerSpec {
  /** Target layer thickness as a fraction of total column height. */
  readonly ratio: number;
  /** Noise amplitude as a fraction of total column height. */
  readonly noiseRatio: number;
  /** Minimum noise amplitude in voxels. */
  readonly minNoiseAmplitude: number;
  /** Optional hard upper bound on layer thickness in voxels. */
  readonly maxThickness?: number;
}

export interface FixedStrataLayerSpec {
  /** Fixed target thickness in voxels (clamped to available column height). */
  readonly fixedThickness: number;
}

export type SurfaceLayerSpec = NoiseStrataLayerSpec | FixedStrataLayerSpec;

export interface StratifiedLayerConfig {
  /** Topmost surface layer specification (e.g., Grass or Sand). */
  readonly surface: SurfaceLayerSpec;
  /** Subsurface Earth layer specification. */
  readonly earth: NoiseStrataLayerSpec;
  /** Deep Clay layer specification above Stone bedrock. */
  readonly clay: NoiseStrataLayerSpec;
}

const SURFACE_STRATA_OFFSET_X = 11.3;
const SURFACE_STRATA_OFFSET_Z = -7.1;
const SURFACE_STRATA_SEED_SALT = 0x85ebca6b;

const EARTH_STRATA_OFFSET_X = -19.7;
const EARTH_STRATA_OFFSET_Z = 23.4;
const EARTH_STRATA_SEED_SALT = 0xc2b2ae35;

const CLAY_STRATA_OFFSET_X = 31.1;
const CLAY_STRATA_OFFSET_Z = 13.9;
const CLAY_STRATA_SEED_SALT = 0x27d4eb2f;

export const DEFAULT_TERRAIN_LAYER_CONFIG: StratifiedLayerConfig = {
  surface: { ratio: 0.11, noiseRatio: 0.04, minNoiseAmplitude: 0.6 },
  earth: { ratio: 0.26, noiseRatio: 0.075, minNoiseAmplitude: 1 },
  clay: { ratio: 0.28, noiseRatio: 0.075, minNoiseAmplitude: 1 },
};

function computeNoiseLayerThickness(
  surfaceHeight: number,
  noise: number,
  spec: NoiseStrataLayerSpec,
  maxAvailable: number,
): number {
  const upperBound =
    spec.maxThickness !== undefined ? Math.min(spec.maxThickness, maxAvailable) : maxAvailable;
  return clamp(
    Math.round(
      surfaceHeight * spec.ratio +
        noise * Math.max(spec.minNoiseAmplitude, surfaceHeight * spec.noiseRatio),
    ),
    1,
    upperBound,
  );
}

/**
 * Compute the spatial frequency used for geological strata thickness noise across a world span.
 */
export function computeStrataFrequency(width: number, depth: number): number {
  const horizontalSpan = Math.max(1, Math.min(width, depth));
  return 1 / Math.max(5, horizontalSpan * 0.28);
}

/**
 * Compute deterministic `Stone -> Clay -> Earth -> Surface` strata bounds for a single
 * `(x, z)` column of total solid height `surfaceHeight`.
 *
 * Columns shorter than 4 voxels fall back to Stone bedrock topped by a 1-voxel surface cap.
 */
export function computeStratifiedLayers(
  x: number,
  z: number,
  surfaceHeight: number,
  strataFreq: number,
  seed: number,
  config: StratifiedLayerConfig = DEFAULT_TERRAIN_LAYER_CONFIG,
  out?: MutableTerrainColumnProfile,
): TerrainColumnProfile {
  const target: MutableTerrainColumnProfile = out ?? {
    surfaceHeight: 0,
    stoneTop: 0,
    clayTop: 0,
    earthTop: 0,
  };
  if (surfaceHeight <= 0) {
    target.surfaceHeight = 0;
    target.stoneTop = 0;
    target.clayTop = 0;
    target.earthTop = 0;
    return target;
  }
  if (surfaceHeight < 4) {
    const stoneTop = surfaceHeight - 1;
    target.surfaceHeight = surfaceHeight;
    target.stoneTop = stoneTop;
    target.clayTop = stoneTop;
    target.earthTop = stoneTop;
    return target;
  }

  const maxSurface = Math.max(1, surfaceHeight - 3);
  let surfaceThickness: number;
  if ("fixedThickness" in config.surface) {
    surfaceThickness = clamp(config.surface.fixedThickness, 1, maxSurface);
  } else {
    const surfaceNoise = fbm2D(
      x * strataFreq + SURFACE_STRATA_OFFSET_X,
      z * strataFreq + SURFACE_STRATA_OFFSET_Z,
      seed ^ SURFACE_STRATA_SEED_SALT,
      2,
    );
    surfaceThickness = computeNoiseLayerThickness(
      surfaceHeight,
      surfaceNoise,
      config.surface,
      maxSurface,
    );
  }

  const remainingAfterSurface = surfaceHeight - surfaceThickness;
  const maxEarth = Math.max(1, remainingAfterSurface - 2);
  const earthNoise = fbm2D(
    x * strataFreq + EARTH_STRATA_OFFSET_X,
    z * strataFreq + EARTH_STRATA_OFFSET_Z,
    seed ^ EARTH_STRATA_SEED_SALT,
    2,
  );
  const earthThickness = computeNoiseLayerThickness(
    surfaceHeight,
    earthNoise,
    config.earth,
    maxEarth,
  );

  const remainingAfterEarth = remainingAfterSurface - earthThickness;
  const maxClay = Math.max(1, remainingAfterEarth - 1);
  const clayNoise = fbm2D(
    x * strataFreq + CLAY_STRATA_OFFSET_X,
    z * strataFreq + CLAY_STRATA_OFFSET_Z,
    seed ^ CLAY_STRATA_SEED_SALT,
    2,
  );
  const clayThickness = computeNoiseLayerThickness(surfaceHeight, clayNoise, config.clay, maxClay);

  const stoneTop = remainingAfterEarth - clayThickness;
  const clayTop = stoneTop + clayThickness;
  const earthTop = clayTop + earthThickness;

  target.surfaceHeight = surfaceHeight;
  target.stoneTop = stoneTop;
  target.clayTop = clayTop;
  target.earthTop = earthTop;
  return target;
}

/**
 * Fill a single vertical `(x, z)` column bottom-to-top using a computed
 * {@link TerrainColumnProfile}: Stone bedrock -> Clay -> Earth -> `surfaceMaterial`.
 */
export function fillStratifiedColumn(
  world: Pick<TerrainWriteTarget, "set" | "fillColumnRange">,
  x: number,
  z: number,
  profile: TerrainColumnProfile,
  surfaceMaterial: MaterialId = MaterialId.Grass,
): void {
  const { surfaceHeight, stoneTop, clayTop, earthTop } = profile;
  if (world.fillColumnRange) {
    world.fillColumnRange(x, z, 0, stoneTop, MaterialId.Stone);
    world.fillColumnRange(x, z, stoneTop, clayTop, MaterialId.Clay);
    world.fillColumnRange(x, z, clayTop, earthTop, MaterialId.Earth);
    world.fillColumnRange(x, z, earthTop, surfaceHeight, surfaceMaterial);
    return;
  }
  for (let y = 0; y < surfaceHeight; y += 1) {
    let material: MaterialId;
    if (y < stoneTop) {
      material = MaterialId.Stone;
    } else if (y < clayTop) {
      material = MaterialId.Clay;
    } else if (y < earthTop) {
      material = MaterialId.Earth;
    } else {
      material = surfaceMaterial;
    }
    world.set(x, y, z, material);
  }
}

/**
 * Compute the deterministic geological strata profile for a single `(x, z)` column.
 * Layers run bottom-to-top: Stone bedrock -> Clay -> Earth -> Grass.
 */
export function sampleTerrainColumn(
  x: number,
  z: number,
  width: number,
  height: number,
  depth: number,
  seed: number,
  options: TerrainSeedOptions = {},
): TerrainColumnProfile {
  const baseHeightRatio = clamp(options.baseHeightRatio ?? 0.52, 0.15, 0.85);
  const horizontalSpan = Math.max(1, Math.min(width, depth));
  const surfaceFreq = 1 / Math.max(6, horizontalSpan * 0.34);
  const strataFreq = computeStrataFrequency(width, depth);

  if (height < 4) {
    const surfaceHeight = clamp(Math.round(height * baseHeightRatio) || 1, 1, height);
    return {
      surfaceHeight,
      stoneTop: Math.min(surfaceHeight, 1),
      clayTop: Math.min(surfaceHeight, 2),
      earthTop: Math.min(surfaceHeight, 3),
    };
  }

  const minSurface = 4;
  const maxSurface = Math.max(minSurface, height - 1);
  const defaultRelief = Math.max(1, Math.round(height * 0.095));
  const reliefAmplitude = Math.max(0, options.reliefAmplitude ?? defaultRelief);
  const baseHeight = clamp(Math.round(height * baseHeightRatio), minSurface, maxSurface);

  // Broad rolling terrain relief + finer organic undulation.
  const reliefNoise = fbm2D(x * surfaceFreq, z * surfaceFreq, seed ^ 0x1b873593, 3, 2.1, 0.48);
  // Subtle gentle dome toward the center of the diorama block so edges frame the strata cleanly.
  const nx = width > 1 ? (x / (width - 1)) * 2 - 1 : 0;
  const nz = depth > 1 ? (z / (depth - 1)) * 2 - 1 : 0;
  const radial = Math.min(1, Math.hypot(nx, nz));
  const domeOffset = (0.35 - radial * 0.35) * Math.min(2, reliefAmplitude * 0.4);

  const surfaceHeight = clamp(
    Math.round(baseHeight + reliefNoise * reliefAmplitude + domeOffset),
    minSurface,
    maxSurface,
  );

  return computeStratifiedLayers(
    x,
    z,
    surfaceHeight,
    strataFreq,
    seed,
    DEFAULT_TERRAIN_LAYER_CONFIG,
  );
}

/**
 * Populate a 3D voxel world with a deterministic, naturally varied stratified
 * diorama block (bottom-to-top: Stone bedrock, Clay, Earth, Grass).
 */
export function seedStratifiedTerrain(
  world: TerrainWriteTarget,
  options: TerrainSeedOptions = {},
): void {
  world.clear();
  world.resetRng(world.initialSeed);

  const maxMarginX = Math.floor((world.width - 1) / 2);
  const maxMarginZ = Math.floor((world.depth - 1) / 2);
  const requestedMargin = Math.max(0, Math.floor(options.margin ?? 0));
  const marginX = Math.min(requestedMargin, maxMarginX);
  const marginZ = Math.min(requestedMargin, maxMarginZ);

  const minX = marginX;
  const maxX = world.width - marginX;
  const minZ = marginZ;
  const maxZ = world.depth - marginZ;
  const spanX = maxX - minX;
  const spanZ = maxZ - minZ;

  const height = world.height;
  const seed = world.initialSeed;
  const baseHeightRatio = clamp(options.baseHeightRatio ?? 0.52, 0.15, 0.85);
  const horizontalSpan = Math.max(1, Math.min(spanX, spanZ));
  const surfaceFreq = 1 / Math.max(6, horizontalSpan * 0.34);
  const strataFreq = computeStrataFrequency(spanX, spanZ);

  const profileScratch: MutableTerrainColumnProfile = {
    surfaceHeight: 0,
    stoneTop: 0,
    clayTop: 0,
    earthTop: 0,
  };

  if (height < 4) {
    const surfaceHeight = clamp(Math.round(height * baseHeightRatio) || 1, 1, height);
    profileScratch.surfaceHeight = surfaceHeight;
    profileScratch.stoneTop = Math.min(surfaceHeight, 1);
    profileScratch.clayTop = Math.min(surfaceHeight, 2);
    profileScratch.earthTop = Math.min(surfaceHeight, 3);
    for (let z = minZ; z < maxZ; z += 1) {
      for (let x = minX; x < maxX; x += 1) {
        fillStratifiedColumn(world, x, z, profileScratch, MaterialId.Grass);
      }
    }
    return;
  }

  const minSurface = 4;
  const maxSurface = Math.max(minSurface, height - 1);
  const defaultRelief = Math.max(1, Math.round(height * 0.095));
  const reliefAmplitude = Math.max(0, options.reliefAmplitude ?? defaultRelief);
  const baseHeight = clamp(Math.round(height * baseHeightRatio), minSurface, maxSurface);
  const domeScale = Math.min(2, reliefAmplitude * 0.4);
  const reliefSeed = seed ^ 0x1b873593;
  const spanXm1 = spanX - 1;
  const spanZm1 = spanZ - 1;

  for (let z = minZ; z < maxZ; z += 1) {
    const lz = z - minZ;
    const nz = spanZ > 1 ? (lz / spanZm1) * 2 - 1 : 0;
    const nzSq = nz * nz;
    const sz = lz * surfaceFreq;
    for (let x = minX; x < maxX; x += 1) {
      const lx = x - minX;
      const reliefNoise = fbm2D(lx * surfaceFreq, sz, reliefSeed, 3, 2.1, 0.48);
      const nx = spanX > 1 ? (lx / spanXm1) * 2 - 1 : 0;
      const radial = Math.min(1, Math.sqrt(nx * nx + nzSq));
      const domeOffset = (0.35 - radial * 0.35) * domeScale;

      const surfaceHeight = clamp(
        Math.round(baseHeight + reliefNoise * reliefAmplitude + domeOffset),
        minSurface,
        maxSurface,
      );

      computeStratifiedLayers(
        lx,
        lz,
        surfaceHeight,
        strataFreq,
        seed,
        DEFAULT_TERRAIN_LAYER_CONFIG,
        profileScratch,
      );
      fillStratifiedColumn(world, x, z, profileScratch, MaterialId.Grass);
    }
  }
}
