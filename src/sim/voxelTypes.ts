import type { MaterialId } from "./materials.ts";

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
 * Read-only 3D voxel grid layout exposing flat row/layer strides (`strideZ`, `strideY`)
 * and backing `cells` buffer for zero-allocation inner-loop scans (e.g., sphere queries).
 */
export interface VoxelGridLayout extends WorldDimensions {
  readonly strideZ: number;
  readonly strideY: number;
  readonly cells: Readonly<Uint8Array>;
}

/**
 * Read-only 3D voxel grid surface with bounds checking and flat `indexOf` lookup.
 * Implemented by `VoxelWorld` and reused across boulder collisions, 3D raycasting,
 * cellular stepping, and debris simulation.
 */
export interface VoxelGridReadonly extends VoxelGridLayout {
  inBounds(x: number, y: number, z: number): boolean;
  indexOf(x: number, y: number, z: number): number;
}

/** Read-only terrain column and voxel lookup surface (e.g., vehicle wheel contact queries). */
export interface TerrainReadTarget {
  get(x: number, y: number, z: number): MaterialId;
  getSurfaceY(x: number, z: number): number;
}

/** Writable terrain target used by deterministic terrain and driving-course generators. */
export interface TerrainWriteTarget extends WorldDimensions {
  readonly initialSeed: number;
  clear(): void;
  resetRng(seed?: number): void;
  set(x: number, y: number, z: number, material: MaterialId): void;
  /** Optional contiguous vertical column fill `[yStart, yEnd)` preserving exact per-voxel PRNG shade order. */
  fillColumnRange?(x: number, z: number, yStart: number, yEnd: number, material: MaterialId): void;
}
