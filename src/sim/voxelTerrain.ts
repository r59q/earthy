import { MaterialId } from "./materials.ts";
import { fbm2D } from "./prng.ts";

export interface TerrainSeedOptions {
  /** Target average terrain height as a fraction of world height (default `0.52`). */
  baseHeightRatio?: number;
  /** Maximum surface elevation variation in voxels (default scales with world height). */
  reliefAmplitude?: number;
  /** Horizontal inset margin from world edges in voxels (default `0`). */
  margin?: number;
}

export interface TerrainColumnProfile {
  /** Number of solid voxels in the column (occupying `y = 0 .. surfaceHeight - 1`). */
  readonly surfaceHeight: number;
  /** Exclusive upper Y bound of Stone bedrock (`0 <= y < stoneTop`). */
  readonly stoneTop: number;
  /** Exclusive upper Y bound of Clay (`stoneTop <= y < clayTop`). */
  readonly clayTop: number;
  /** Exclusive upper Y bound of Earth (`clayTop <= y < earthTop`). */
  readonly earthTop: number;
}

export interface TerrainWriteTarget {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly initialSeed: number;
  clear(): void;
  resetRng(seed?: number): void;
  set(x: number, y: number, z: number, material: MaterialId): void;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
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
  const strataFreq = 1 / Math.max(5, horizontalSpan * 0.28);

  if (height < 4) {
    const surfaceHeight = Math.max(1, Math.min(height, Math.round(height * baseHeightRatio) || 1));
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

  // Decorrelated noise fields for undulating layer thicknesses.
  const grassNoise = fbm2D(x * strataFreq + 11.3, z * strataFreq - 7.1, seed ^ 0x85ebca6b, 2);
  const earthNoise = fbm2D(x * strataFreq - 19.7, z * strataFreq + 23.4, seed ^ 0xc2b2ae35, 2);
  const clayNoise = fbm2D(x * strataFreq + 31.1, z * strataFreq + 13.9, seed ^ 0x27d4eb2f, 2);

  const maxGrass = Math.max(1, surfaceHeight - 3);
  const grassThickness = clamp(
    Math.round(surfaceHeight * 0.11 + grassNoise * Math.max(0.6, surfaceHeight * 0.04)),
    1,
    maxGrass,
  );

  const remainingAfterGrass = surfaceHeight - grassThickness;
  const maxEarth = Math.max(1, remainingAfterGrass - 2);
  const earthThickness = clamp(
    Math.round(surfaceHeight * 0.26 + earthNoise * Math.max(1, surfaceHeight * 0.075)),
    1,
    maxEarth,
  );

  const remainingAfterEarth = remainingAfterGrass - earthThickness;
  const maxClay = Math.max(1, remainingAfterEarth - 1);
  const clayThickness = clamp(
    Math.round(surfaceHeight * 0.28 + clayNoise * Math.max(1, surfaceHeight * 0.075)),
    1,
    maxClay,
  );

  const stoneThickness = remainingAfterEarth - clayThickness;
  const stoneTop = stoneThickness;
  const clayTop = stoneTop + clayThickness;
  const earthTop = clayTop + earthThickness;

  return {
    surfaceHeight,
    stoneTop,
    clayTop,
    earthTop,
  };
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

  for (let z = minZ; z < maxZ; z += 1) {
    for (let x = minX; x < maxX; x += 1) {
      const profile = sampleTerrainColumn(
        x - minX,
        z - minZ,
        spanX,
        world.height,
        spanZ,
        world.initialSeed,
        options,
      );

      for (let y = 0; y < profile.surfaceHeight; y += 1) {
        let material: MaterialId;
        if (y < profile.stoneTop) {
          material = MaterialId.Stone;
        } else if (y < profile.clayTop) {
          material = MaterialId.Clay;
        } else if (y < profile.earthTop) {
          material = MaterialId.Earth;
        } else {
          material = MaterialId.Grass;
        }
        world.set(x, y, z, material);
      }
    }
  }
}
