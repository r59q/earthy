import { MATERIALS, type MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";

/**
 * Shared DOM-free structural world and voxel grid interfaces implemented by `VoxelWorld`.
 */

/** Read-only 3D world extents in voxels (`width` along X, `height` along Y, `depth` along Z). */
export interface WorldDimensions {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
}

/**
 * Read-only 3D voxel grid layout exposing dimensions, flat index strides (`strideZ`, `strideY`),
 * and zero-allocation per-voxel material lookup (`getCell`, returning `MaterialId.Empty` out of bounds).
 */
export interface VoxelGridLayout extends WorldDimensions {
  readonly strideZ: number;
  readonly strideY: number;
  getCell(x: number, y: number, z: number): MaterialId;
}

/**
 * Read-only 3D voxel grid surface with bounds checking, flat `indexOf` lookup,
 * and per-voxel material/shade reads.
 * Implemented by `VoxelWorld` and reused across boulder collisions, 3D raycasting,
 * cellular stepping, and debris simulation.
 */
export interface VoxelGridReadonly extends VoxelGridLayout {
  inBounds(x: number, y: number, z: number): boolean;
  indexOf(x: number, y: number, z: number): number;
  getShade(x: number, y: number, z: number): number;
}

/** Read-only terrain column and voxel lookup surface (e.g., vehicle wheel contact queries). */
export interface TerrainReadTarget {
  get(x: number, y: number, z: number): MaterialId;
  getSurfaceY(x: number, z: number): number;
}

/**
 * Return the highest non-empty, non-liquid supporting voxel Y at `(ix, iz)`, or `-1` when open air / out of bounds.
 * Skips unsupported airborne soft/powder voxels (materials below `UNYIELDING_HARDNESS` with empty air or liquid
 * directly underneath) so falling clods never launch wheels or rolling balls skyward mid-air.
 * Shared across vehicle wheel/chassis contact scans and rolling course-ball terrain queries.
 */
export function findSupportSurfaceY(terrain: TerrainReadTarget, ix: number, iz: number): number {
  let cellY = terrain.getSurfaceY(ix, iz);
  // A negative index means open air or out-of-bounds. Calling get there would return Stone.
  while (cellY >= 0) {
    const spec = MATERIALS[terrain.get(ix, cellY, iz)];
    if (spec.phase !== "empty" && spec.phase !== "liquid") {
      if (spec.hardness < UNYIELDING_HARDNESS && cellY > 0) {
        const belowPhase = MATERIALS[terrain.get(ix, cellY - 1, iz)].phase;
        if (belowPhase === "empty" || belowPhase === "liquid") {
          cellY -= 1;
          continue;
        }
      }
      return cellY;
    }
    cellY -= 1;
  }
  return -1;
}

/** Writable terrain target used by deterministic terrain and driving-course generators. */
export interface TerrainWriteTarget extends WorldDimensions {
  readonly initialSeed: number;
  readonly chunkSize?: number;
  readonly chunksX?: number;
  readonly chunksY?: number;
  readonly chunksZ?: number;
  clear(): void;
  resetRng(seed?: number): void;
  getRngState?(): number;
  set(x: number, y: number, z: number, material: MaterialId): void;
  /** Optional contiguous vertical column fill `[yStart, yEnd)` preserving exact per-voxel PRNG shade order. */
  fillColumnRange?(x: number, z: number, yStart: number, yEnd: number, material: MaterialId): void;
  /** Optional O(1) uniform solid chunk fill for deep interior bedrock chunks (0 bytes allocated). */
  fillUniformChunk?(cx: number, cy: number, cz: number, material: MaterialId): void;
}
