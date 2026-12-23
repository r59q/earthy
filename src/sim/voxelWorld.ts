import type { Boulder3D, Boulder3DSpawn, Boulder3DTuning } from "./boulder3d.ts";
import { type CraterMapLayout, type CraterMapOptions, seedCraterMap } from "./craterMap.ts";
import {
  getCompactedMaterial,
  isLiquidMaterial,
  isMobileMaterial,
  MATERIALS,
  MaterialId,
} from "./materials.ts";
import { SeededRng } from "./prng.ts";
import { stepVoxelCellular, type VoxelCellularHost, WATER_DISPERSION } from "./voxelCellular.ts";
import { type ChunkBounds, VoxelChunkTracker } from "./voxelChunks.ts";
import {
  type DrivingCourseLayout,
  type DrivingCourseOptions,
  seedDrivingCourse,
} from "./voxelCourse.ts";
import {
  type DirectionalDebrisBatchConfig,
  type DirectionalDebrisFlushStats,
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
  type VoxelDebrisHost,
  VoxelDebrisSystem,
} from "./voxelDebris.ts";
import {
  enqueueRimOverhangs,
  type VoxelDemoOptions,
  VoxelImpactController,
  type VoxelImpactHost,
  type VoxelImpactRequest,
} from "./voxelImpact.ts";
import {
  CHUNK_DENSE,
  CHUNK_EMPTY,
  CHUNK_UNIFORM,
  VoxelChunkStorage,
  type VoxelWorldSnapshot,
} from "./voxelStorage.ts";
import { seedStratifiedTerrain, type TerrainSeedOptions } from "./voxelTerrain.ts";
import type {
  TerrainReadTarget,
  TerrainWriteTarget,
  VoxelGridLayout,
  VoxelGridReadonly,
  WorldDimensions,
} from "./voxelTypes.ts";

export type {
  ChunkBounds,
  DirectionalDebrisBatchConfig,
  DirectionalDebrisFlushStats,
  TerrainReadTarget,
  TerrainWriteTarget,
  VoxelDemoOptions,
  VoxelGridLayout,
  VoxelGridReadonly,
  VoxelImpactRequest,
  VoxelWorldSnapshot,
  WorldDimensions,
};

export const DEFAULT_VOXEL_WORLD_WIDTH = 80;
export const DEFAULT_VOXEL_WORLD_HEIGHT = 64;
export const DEFAULT_VOXEL_WORLD_DEPTH = 80;
export const DEFAULT_CHUNK_SIZE = 8;

const BUILTIN_MATERIAL_COUNT = Math.max(...Object.values(MaterialId)) + 1;
const BUILTIN_PALETTE_SIZES = new Uint8Array(BUILTIN_MATERIAL_COUNT);
for (const id of Object.values(MaterialId)) {
  BUILTIN_PALETTE_SIZES[id] = MATERIALS[id].palette.length;
}

function getPaletteSize(material: MaterialId): number {
  if (material < BUILTIN_PALETTE_SIZES.length) {
    return BUILTIN_PALETTE_SIZES[material] ?? 0;
  }
  return MATERIALS[material].palette.length;
}

/**
 * DOM-free, deterministic 3D voxel simulation world backed by flat typed arrays.
 *
 * Coordinate convention (right-handed Y-up):
 * - `x`: `0 .. width - 1` (left to right)
 * - `y`: `0 .. height - 1` (bottom to top; `y = 0` is the bedrock floor, gravity acts in `-Y`)
 * - `z`: `0 .. depth - 1` (back to front)
 *
 * Flat indexing: `indexOf(x, y, z) = y * (width * depth) + z * width + x`,
 * keeping horizontal `y`-slices contiguous in memory for cache-friendly sweeps.
 *
 * Boundary semantics:
 * - `get(x, y, z)` returns `MaterialId.Stone` out-of-bounds (solid containment for cellular rules).
 * - `inBounds(x, y, z)` and direct `cells` reads let collision systems treat out-of-bounds as open air.
 */
export class VoxelWorld implements VoxelDebrisHost, VoxelCellularHost, VoxelImpactHost {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly size: number;

  readonly chunkSize: number;
  readonly chunksX: number;
  readonly chunksY: number;
  readonly chunksZ: number;
  readonly chunkCount: number;

  readonly storage: VoxelChunkStorage;

  private readonly surfaceHeights: Int16Array;
  private readonly chunks: VoxelChunkTracker;
  private readonly rng: SeededRng;
  private readonly debris: VoxelDebrisSystem;
  private readonly impact = new VoxelImpactController();
  private solidBlocker: ((x: number, y: number, z: number) => boolean) | null = null;
  private currentTick = 0;
  private currentTickStamp = 0;
  private particleCount = 0;
  private liquidCount = 0;
  private _terrainRevision = 0;
  private bulkSeeding = false;

  constructor(
    width = DEFAULT_VOXEL_WORLD_WIDTH,
    height = DEFAULT_VOXEL_WORLD_HEIGHT,
    depth = DEFAULT_VOXEL_WORLD_DEPTH,
    seed = 0x517cc1b7,
    chunkSize = DEFAULT_CHUNK_SIZE,
  ) {
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      !Number.isInteger(depth) ||
      width <= 0 ||
      height <= 0 ||
      depth <= 0
    ) {
      throw new RangeError("VoxelWorld dimensions must be positive integers");
    }
    if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
      throw new RangeError("VoxelWorld chunkSize must be a positive integer");
    }

    this.width = width;
    this.height = height;
    this.depth = depth;
    this.strideZ = width;
    this.strideY = width * depth;
    this.size = width * height * depth;

    this.chunks = new VoxelChunkTracker(width, height, depth, chunkSize);
    this.chunkSize = this.chunks.chunkSize;
    this.chunksX = this.chunks.chunksX;
    this.chunksY = this.chunks.chunksY;
    this.chunksZ = this.chunks.chunksZ;
    this.chunkCount = this.chunks.chunkCount;

    this.storage = new VoxelChunkStorage(width, height, depth, chunkSize);
    this.surfaceHeights = new Int16Array(this.strideY);
    this.surfaceHeights.fill(-1);

    this.rng = new SeededRng(seed);
    this.debris = new VoxelDebrisSystem(this.size);
  }

  get initialSeed(): number {
    return this.rng.initialSeed;
  }

  get tick(): number {
    return this.currentTick;
  }

  /** Monotonically increasing revision bumped on voxel mutations and `clear()`. */
  get terrainRevision(): number {
    return this._terrainRevision;
  }

  /** Defer per-column dirty-chunk marking during whole-world map seeding. */
  beginBulkSeed(): void {
    this.bulkSeeding = true;
  }

  /** Finish bulk seeding by marking all chunks dirty once and bumping `terrainRevision`. */
  endBulkSeed(): void {
    if (!this.bulkSeeding) {
      return;
    }
    this.bulkSeeding = false;
    this.chunks.markAllChunksDirty();
    this._terrainRevision += 1;
  }

  /** Total conserved voxels currently in the grid plus airborne sprays and multi-voxel clods. */
  get activeParticles(): number {
    return this.particleCount + this.debris.airborneVoxelCount;
  }

  get gridParticles(): number {
    return this.particleCount;
  }

  /** True when at least one liquid voxel currently occupies the world grid. */
  get hasLiquidVoxels(): boolean {
    return this.liquidCount > 0;
  }

  private wakeHorizontalMarginFor(
    material: MaterialId,
    previous: MaterialId = MaterialId.Empty,
  ): number {
    return this.liquidCount > 0 || isLiquidMaterial(material) || isLiquidMaterial(previous)
      ? WATER_DISPERSION
      : 1;
  }

  private wakeVerticalBelowMarginFor(material: MaterialId): number {
    return material === MaterialId.Snow ? 6 : 1;
  }

  get airborneVoxelCount(): number {
    return this.debris.airborneVoxelCount;
  }

  get boulder(): Boulder3D | null {
    return this.impact.boulder;
  }

  /** Read-only render buffer view of active single-voxel 3D airborne sprays. */
  get ejecta(): ReadonlyVoxelEjectaView {
    return this.debris.ejectaView;
  }

  /** Read-only render buffer view of active tumbling multi-voxel 3D clods/fragments. */
  get clods(): ReadonlyVoxelClodView {
    return this.debris.clodView;
  }

  /** Read-only render buffer view of active short-lived fine dust/splash bursts. */
  get dust(): ReadonlyVoxelDustView {
    return this.debris.dustView;
  }

  get ejectaCount(): number {
    return this.debris.ejectaCount;
  }

  get clodCount(): number {
    return this.debris.clodCount;
  }

  get dustCount(): number {
    return this.debris.dustCount;
  }

  /** Total airborne debris voxels deposited back onto the grid since the last clear/reset. */
  get depositedDebrisVoxelCount(): number {
    return this.debris.depositedVoxelCount;
  }

  /** Total airborne debris voxels that exited world bounds or could not be deposited since the last clear/reset. */
  get exitedDebrisVoxelCount(): number {
    return this.debris.exitedVoxelCount;
  }

  /** Emit a short-lived visual dust/spray particle into the debris pool without mutating voxels. */
  spawnDust(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    material: MaterialId,
    shade: number,
    size: number,
    maxAge: number,
  ): void {
    this.debris.spawnDust(x, y, z, vx, vy, vz, material, shade, size, maxAge);
  }

  /** Begin a directional ballistic debris batch without mutating terrain voxels. */
  beginDirectionalDebrisBatch(config: DirectionalDebrisBatchConfig): void {
    this.debris.beginDirectionalBatch(config);
  }

  /**
   * Add one caller-excavated voxel into the active directional debris batch.
   * Returns `false` without mutating the terrain grid if the debris pools are full.
   */
  addDirectionalDebrisVoxel(
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    return this.debris.tryAddDirectionalVoxel(this, x, y, z, material, shade);
  }

  /** Finalize and launch all clods assembled during the active directional debris batch. */
  flushDirectionalDebrisBatch(out?: DirectionalDebrisFlushStats): DirectionalDebrisFlushStats {
    return this.debris.flushDirectionalBatch(this, out);
  }

  /** Register or clear an external rigid-body solid blocker (e.g., loader steel bucket shell). */
  setSolidBlocker(blocker: ((x: number, y: number, z: number) => boolean) | null): void {
    this.solidBlocker = blocker;
  }

  /** True when cell `(x, y, z)` is occupied by a registered external rigid-body solid. */
  isBlockedBySolid(x: number, y: number, z: number): boolean {
    return this.solidBlocker?.(x, y, z) ?? false;
  }

  /**
   * Queue any newly undercut, non-unyielding solid voxels in the clamped region to collapse
   * and slump under gravity.
   */
  collapseOverhangsInBounds(
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    minZ: number,
    maxZ: number,
  ): void {
    const x0 = Math.max(0, Math.floor(minX));
    const x1 = Math.min(this.width - 1, Math.floor(maxX));
    const y0 = Math.max(1, Math.floor(minY));
    const y1 = Math.min(this.height - 1, Math.floor(maxY));
    const z0 = Math.max(0, Math.floor(minZ));
    const z1 = Math.min(this.depth - 1, Math.floor(maxZ));
    if (x0 > x1 || y0 > y1 || z0 > z1) {
      return;
    }
    this.debris.bumpSettlingSteps(90);
    enqueueRimOverhangs(this, this.debris, x0, x1, y0, y1, z0, z1);
  }

  /** True while impact ejecta, clods, dust, rim slumping, or post-contact boulder settling is active. */
  get isSettling(): boolean {
    return this.debris.isActive || this.impact.isBoulderSettling;
  }

  get dirtyChunkCount(): number {
    return this.chunks.dirtyChunkCount;
  }

  get activeChunkCount(): number {
    return this.chunks.activeChunkCount;
  }

  /** Number of active chunks scanned during the most recent `step()` call. */
  get lastStepVisitedChunks(): number {
    return this.chunks.lastStepVisitedChunks;
  }

  resetRng(seed = this.rng.initialSeed): void {
    this.rng.reset(seed);
  }

  getRngState(): number {
    return this.rng.currentState;
  }

  nextBit(): number {
    return this.rng.nextBit();
  }

  nextInt(maxExclusive: number): number {
    return this.rng.nextInt(maxExclusive);
  }

  nextFloat(): number {
    return this.rng.nextFloat();
  }

  inBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth;
  }

  indexOf(x: number, y: number, z: number): number {
    return y * this.strideY + z * this.strideZ + x;
  }

  /**
   * Read the material at `(x, y, z)`, returning `MaterialId.Empty` when out of bounds.
   */
  getCell(x: number, y: number, z: number): MaterialId {
    if (!this.inBounds(x, y, z)) {
      return MaterialId.Empty;
    }
    return this.storage.getCellUnchecked(x, y, z);
  }

  /**
   * Read the material at `(x, y, z)`.
   * Out-of-bounds coordinates return `MaterialId.Stone` so cellular rules stay contained.
   */
  get(x: number, y: number, z: number): MaterialId {
    if (!this.inBounds(x, y, z)) {
      return MaterialId.Stone;
    }
    return this.storage.getCellUnchecked(x, y, z);
  }

  getShade(x: number, y: number, z: number): number {
    if (!this.inBounds(x, y, z)) {
      return 0;
    }
    return this.storage.getShadeUnchecked(x, y, z);
  }

  /** Override the palette shade for an occupied voxel at `(x, y, z)` and mark its chunk dirty. */
  setShade(x: number, y: number, z: number, shade: number): void {
    if (!this.inBounds(x, y, z)) {
      return;
    }
    const storage = this.storage;
    let cx: number;
    let cy: number;
    let cz: number;
    let localIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      localIdx = ((((y & m) << s) | (z & m)) << s) | (x & m);
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      localIdx = ((y - cy * cs) * cs + (z - cz * cs)) * cs + (x - cx * cs);
    }
    const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
    if ((storage.states[chunkIdx] ?? CHUNK_EMPTY) === CHUNK_EMPTY) {
      return;
    }
    storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
    const cells = storage.cells[chunkIdx] as Uint8Array;
    const shades = storage.shades[chunkIdx] as Uint8Array;
    if ((cells[localIdx] ?? MaterialId.Empty) === MaterialId.Empty) {
      return;
    }
    shades[localIdx] = shade;
    if (!this.bulkSeeding) {
      this.chunks.markDirtyForVoxel(x, y, z);
      this._terrainRevision += 1;
    }
  }

  /** Read the cellular tick stamp at `(x, y, z)`, or `0` when never stamped / out of bounds. */
  getUpdatedAt(x: number, y: number, z: number): number {
    if (!this.inBounds(x, y, z)) {
      return 0;
    }
    return this.storage.getUpdatedAtUnchecked(x, y, z);
  }

  /** True when chunk `(cx, cy, cz)` contains zero occupied voxels. */
  isChunkEmpty(cx: number, cy: number, cz: number): boolean {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return true;
    }
    return (
      (this.storage.states[this.storage.chunkIndexOf(cx, cy, cz)] ?? CHUNK_EMPTY) === CHUNK_EMPTY
    );
  }

  /** True when every in-bounds voxel in chunk `(cx, cy, cz)` is uniform and opaque according to `opaqueMask`. */
  isChunkUniformOpaque(cx: number, cy: number, cz: number, opaqueMask: Uint8Array): boolean {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return false;
    }
    const chunkIdx = this.storage.chunkIndexOf(cx, cy, cz);
    if ((this.storage.states[chunkIdx] ?? CHUNK_EMPTY) !== CHUNK_UNIFORM) {
      return false;
    }
    const mat = this.storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty;
    return (opaqueMask[mat] ?? 0) !== 0;
  }

  /** Count occurrences of `material` across all occupied chunks. */
  countMaterial(material: MaterialId): number {
    return this.storage.countMaterial(material);
  }

  /** Capture a compact deterministic snapshot of all non-empty chunks. */
  snapshot(): VoxelWorldSnapshot {
    return this.storage.snapshot(this.particleCount);
  }

  /** Return `true` when this world's voxels (and optionally shades) match `snapshot` identically. */
  matchesSnapshot(snapshot: VoxelWorldSnapshot, includeShades = true): boolean {
    return (
      this.particleCount === snapshot.gridParticles &&
      this.storage.matchesSnapshot(snapshot, includeShades)
    );
  }

  /** Return `true` when this world's voxels (and optionally shades) match `other` identically. */
  matchesWorld(other: VoxelWorld, includeShades = true): boolean {
    return (
      this.particleCount === other.particleCount &&
      this.storage.matchesStorage(other.storage, includeShades)
    );
  }

  /** Return the highest occupied `y` coordinate in column `(x, z)` in O(1), or `-1` if empty/out-of-bounds. */
  getSurfaceY(x: number, z: number): number {
    if (x < 0 || x >= this.width || z < 0 || z >= this.depth) {
      return -1;
    }
    return this.surfaceHeights[z * this.strideZ + x] ?? -1;
  }

  private recomputeColumnSurfaceBelow(
    x: number,
    z: number,
    colOffset: number,
    clearedY: number,
  ): void {
    const storage = this.storage;
    const cs = this.chunkSize;
    let cx: number;
    let cz: number;
    let lx: number;
    let lz: number;
    let startCy: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cz = z >> s;
      lx = x & m;
      lz = z & m;
      startCy = (clearedY - 1) >> s;
    } else {
      cx = Math.floor(x / cs);
      cz = Math.floor(z / cs);
      lx = x - cx * cs;
      lz = z - cz * cs;
      startCy = Math.floor((clearedY - 1) / cs);
    }
    const colLocal = lz * cs + lx;
    const chunkArea = storage.chunkArea;
    for (let cy = startCy; cy >= 0; cy -= 1) {
      const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
      const state = storage.states[chunkIdx] ?? CHUNK_EMPTY;
      if (state === CHUNK_EMPTY) {
        continue;
      }
      const topY = Math.min(clearedY - 1, (cy + 1) * cs - 1);
      if (state === CHUNK_UNIFORM) {
        this.surfaceHeights[colOffset] = topY;
        return;
      }
      const minY = cy * cs;
      const buf = storage.cells[chunkIdx] as Uint8Array;
      for (let y = topY; y >= minY; y -= 1) {
        if ((buf[(y - minY) * chunkArea + colLocal] ?? MaterialId.Empty) !== MaterialId.Empty) {
          this.surfaceHeights[colOffset] = y;
          return;
        }
      }
    }
    this.surfaceHeights[colOffset] = -1;
  }

  set(x: number, y: number, z: number, material: MaterialId): void {
    if (!this.inBounds(x, y, z)) {
      return;
    }
    const storage = this.storage;
    let cx: number;
    let cy: number;
    let cz: number;
    let localIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      localIdx = ((((y & m) << s) | (z & m)) << s) | (x & m);
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      localIdx = ((y - cy * cs) * cs + (z - cz * cs)) * cs + (x - cx * cs);
    }
    const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
    const state = storage.states[chunkIdx] ?? CHUNK_EMPTY;
    const previous =
      state === CHUNK_EMPTY
        ? MaterialId.Empty
        : state === CHUNK_UNIFORM
          ? ((storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty) as MaterialId)
          : ((storage.cells[chunkIdx]?.[localIdx] ?? MaterialId.Empty) as MaterialId);
    if (previous === material) {
      return;
    }

    const colOffset = z * this.strideZ + x;
    storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
    const cells = storage.cells[chunkIdx] as Uint8Array;
    const shades = storage.shades[chunkIdx] as Uint8Array;

    cells[localIdx] = material;
    const paletteSize = getPaletteSize(material);
    shades[localIdx] = paletteSize > 1 ? this.rng.nextInt(paletteSize) : 0;

    if (previous === MaterialId.Empty && material !== MaterialId.Empty) {
      this.particleCount += 1;
      storage.solidCounts[chunkIdx] = (storage.solidCounts[chunkIdx] ?? 0) + 1;
      if (y > (this.surfaceHeights[colOffset] ?? -1)) {
        this.surfaceHeights[colOffset] = y;
      }
    } else if (previous !== MaterialId.Empty && material === MaterialId.Empty) {
      this.particleCount -= 1;
      storage.solidCounts[chunkIdx] = Math.max(0, (storage.solidCounts[chunkIdx] ?? 0) - 1);
      storage.collapseIfEmpty(chunkIdx);
      if (y === (this.surfaceHeights[colOffset] ?? -1)) {
        this.recomputeColumnSurfaceBelow(x, z, colOffset, y);
      }
    }

    const prevLiquid = isLiquidMaterial(previous);
    const nextLiquid = isLiquidMaterial(material);
    if (prevLiquid !== nextLiquid) {
      this.liquidCount += nextLiquid ? 1 : -1;
    }

    const prevMobile = isMobileMaterial(previous);
    const nextMobile = isMobileMaterial(material);
    if (prevMobile !== nextMobile) {
      this.chunks.adjustMobileCellCountByIndex(chunkIdx, nextMobile ? 1 : -1);
    }

    if (!this.bulkSeeding) {
      this.chunks.markDirtyForVoxel(x, y, z);
      this._terrainRevision += 1;
    }
    if (nextMobile || material === MaterialId.Empty || prevMobile) {
      this.chunks.wakeCurrentForVoxel(
        x,
        y,
        z,
        this.wakeHorizontalMarginFor(material, previous),
        this.wakeVerticalBelowMarginFor(material),
      );
    }
  }

  /**
   * Fill an entire chunk `(cx, cy, cz)` with uniform immobile solid `material` in O(1)
   * without allocating per-voxel typed arrays (ideal for deep interior bedrock chunks).
   */
  fillUniformChunk(cx: number, cy: number, cz: number, material: MaterialId): void {
    if (
      !this.inChunkBounds(cx, cy, cz) ||
      material === MaterialId.Empty ||
      isMobileMaterial(material)
    ) {
      return;
    }
    const cs = this.chunkSize;
    const minX = cx * cs;
    const maxX = Math.min(this.width, minX + cs);
    const minY = cy * cs;
    const maxY = Math.min(this.height, minY + cs);
    const minZ = cz * cs;
    const maxZ = Math.min(this.depth, minZ + cs);
    const chunkIdx = this.storage.chunkIndexOf(cx, cy, cz);

    // Preserve mobile/liquid counts if overwriting an already populated chunk.
    const prevState = this.storage.states[chunkIdx] ?? CHUNK_EMPTY;
    if (prevState === CHUNK_DENSE) {
      const prevCells = this.storage.cells[chunkIdx] as Uint8Array;
      let prevMobile = 0;
      let prevLiquid = 0;
      for (let i = 0; i < prevCells.length; i += 1) {
        const mat = prevCells[i] as MaterialId;
        if (mat !== MaterialId.Empty) {
          if (isMobileMaterial(mat)) prevMobile += 1;
          if (isLiquidMaterial(mat)) prevLiquid += 1;
        }
      }
      if (prevMobile > 0) {
        this.chunks.adjustMobileCellCountByIndex(chunkIdx, -prevMobile);
      }
      if (prevLiquid > 0) {
        this.liquidCount -= prevLiquid;
      }
    }

    const solidDelta = this.storage.setUniformChunk(cx, cy, cz, material);
    this.particleCount += solidDelta;

    const topY = maxY - 1;
    const surfaceHeights = this.surfaceHeights;
    const strideZ = this.strideZ;
    for (let z = minZ; z < maxZ; z += 1) {
      const rowOff = z * strideZ;
      for (let x = minX; x < maxX; x += 1) {
        const colOffset = rowOff + x;
        if (topY > (surfaceHeights[colOffset] ?? -1)) {
          surfaceHeights[colOffset] = topY;
        }
      }
    }

    // Mark the chunk and its 6 face neighbors dirty unless bulk-seeding.
    if (!this.bulkSeeding) {
      this.chunks.markDirtyForVoxel(minX, minY, minZ);
      this.chunks.markDirtyForVoxel(maxX - 1, maxY - 1, maxZ - 1);
      this._terrainRevision += 1;
    }
  }

  /**
   * Fill a vertical voxel range `[yStart, yEnd)` at column `(x, z)` with `material`,
   * preserving exact per-voxel PRNG shade order while batching dirty/active chunk updates.
   */
  fillColumnRange(x: number, z: number, yStart: number, yEnd: number, material: MaterialId): void {
    if (x < 0 || x >= this.width || z < 0 || z >= this.depth) {
      return;
    }
    const minY = Math.max(yStart, 0);
    const maxY = Math.min(yEnd, this.height);
    if (minY >= maxY) {
      return;
    }
    if (material === MaterialId.Empty) {
      for (let y = minY; y < maxY; y += 1) {
        this.set(x, y, z, MaterialId.Empty);
      }
      return;
    }

    const paletteSize = getPaletteSize(material);
    const paletteIsPow2 = paletteSize > 1 && (paletteSize & (paletteSize - 1)) === 0;
    const paletteMask = paletteSize - 1;
    const mobile = isMobileMaterial(material);
    const liquid = isLiquidMaterial(material);
    const storage = this.storage;
    const colOffset = z * this.strideZ + x;
    const cs = this.chunkSize;
    const chunkArea = storage.chunkArea;
    let cx: number;
    let cz: number;
    let lx: number;
    let lz: number;
    let minCy: number;
    let maxCy: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cz = z >> s;
      lx = x & m;
      lz = z & m;
      minCy = minY >> s;
      maxCy = (maxY - 1) >> s;
    } else {
      cx = Math.floor(x / cs);
      cz = Math.floor(z / cs);
      lx = x - cx * cs;
      lz = z - cz * cs;
      minCy = Math.floor(minY / cs);
      maxCy = Math.floor((maxY - 1) / cs);
    }
    const colLocal = lz * cs + lx;
    const rng = this.rng;

    let firstChangedY = -1;
    let lastChangedY = -1;

    for (let cy = minCy; cy <= maxCy; cy += 1) {
      const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
      const cyMinY = cy * cs;
      const yFrom = Math.max(minY, cyMinY);
      const cyMaxY = cyMinY + cs;
      const yTo = Math.min(maxY, cyMaxY);

      // Skip entirely if this chunk is already uniform with the target material.
      if (
        (storage.states[chunkIdx] ?? CHUNK_EMPTY) === CHUNK_UNIFORM &&
        storage.uniformMaterials[chunkIdx] === material
      ) {
        continue;
      }

      storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
      const cells = storage.cells[chunkIdx] as Uint8Array;
      const shades = storage.shades[chunkIdx] as Uint8Array;
      let chunkMobileDelta = 0;
      let chunkSolidDelta = 0;
      let chunkLiquidDelta = 0;
      let localIdx = (yFrom - cyMinY) * chunkArea + colLocal;

      if (paletteIsPow2) {
        for (let y = yFrom; y < yTo; y += 1, localIdx += chunkArea) {
          const previous = (cells[localIdx] ?? MaterialId.Empty) as MaterialId;
          if (previous === material) {
            continue;
          }
          if (firstChangedY < 0) {
            firstChangedY = y;
          }
          lastChangedY = y;

          cells[localIdx] = material;
          shades[localIdx] = rng.nextUint32() & paletteMask;

          if (previous === MaterialId.Empty) {
            chunkSolidDelta += 1;
          } else {
            const prevLiquid = isLiquidMaterial(previous);
            if (prevLiquid !== liquid) {
              chunkLiquidDelta += liquid ? 1 : -1;
            }
            const prevMobile = isMobileMaterial(previous);
            if (prevMobile !== mobile) {
              chunkMobileDelta += mobile ? 1 : -1;
            }
            if (prevMobile && !mobile) {
              this.chunks.wakeCurrentForVoxel(
                x,
                y,
                z,
                this.wakeHorizontalMarginFor(material, previous),
              );
            }
          }
        }
      } else {
        for (let y = yFrom; y < yTo; y += 1, localIdx += chunkArea) {
          const previous = (cells[localIdx] ?? MaterialId.Empty) as MaterialId;
          if (previous === material) {
            continue;
          }
          if (firstChangedY < 0) {
            firstChangedY = y;
          }
          lastChangedY = y;

          cells[localIdx] = material;
          shades[localIdx] = paletteSize > 1 ? rng.nextInt(paletteSize) : 0;

          if (previous === MaterialId.Empty) {
            chunkSolidDelta += 1;
          } else {
            const prevLiquid = isLiquidMaterial(previous);
            if (prevLiquid !== liquid) {
              chunkLiquidDelta += liquid ? 1 : -1;
            }
            const prevMobile = isMobileMaterial(previous);
            if (prevMobile !== mobile) {
              chunkMobileDelta += mobile ? 1 : -1;
            }
            if (prevMobile && !mobile) {
              this.chunks.wakeCurrentForVoxel(
                x,
                y,
                z,
                this.wakeHorizontalMarginFor(material, previous),
              );
            }
          }
        }
      }

      if (chunkSolidDelta !== 0) {
        this.particleCount += chunkSolidDelta;
        storage.solidCounts[chunkIdx] = (storage.solidCounts[chunkIdx] ?? 0) + chunkSolidDelta;
        if (liquid) {
          chunkLiquidDelta += chunkSolidDelta;
        }
        if (mobile) {
          chunkMobileDelta += chunkSolidDelta;
        }
      }
      if (chunkLiquidDelta !== 0) {
        this.liquidCount += chunkLiquidDelta;
      }
      if (chunkMobileDelta !== 0) {
        this.chunks.adjustMobileCellCountByIndex(chunkIdx, chunkMobileDelta);
      }
    }

    if (firstChangedY >= 0) {
      if (lastChangedY > (this.surfaceHeights[colOffset] ?? -1)) {
        this.surfaceHeights[colOffset] = lastChangedY;
      }
      if (!this.bulkSeeding) {
        this.chunks.markDirtyForColumnSpan(x, firstChangedY, lastChangedY, z);
        this._terrainRevision += 1;
      }
      if (mobile) {
        this.chunks.wakeCurrentForColumnSpan(
          x,
          firstChangedY,
          lastChangedY,
          z,
          this.wakeHorizontalMarginFor(material),
          this.wakeVerticalBelowMarginFor(material),
        );
      }
    }
  }

  /**
   * Paint or erase a 3D sphere centered at `(cx, cy, cz)`.
   * Matches 2D edit semantics: `MaterialId.Empty` erases occupied voxels, while
   * non-empty materials paint only into empty voxels.
   */
  paintSphere(cx: number, cy: number, cz: number, radius: number, material: MaterialId): void {
    const r = Math.max(0, Math.floor(radius));
    const maxDistSq = r * r;
    const minX = Math.max(0, cx - r);
    const maxX = Math.min(this.width - 1, cx + r);
    const minY = Math.max(0, cy - r);
    const maxY = Math.min(this.height - 1, cy + r);
    const minZ = Math.max(0, cz - r);
    const maxZ = Math.min(this.depth - 1, cz + r);

    for (let y = minY; y <= maxY; y += 1) {
      const dy = y - cy;
      const dySq = dy * dy;
      for (let z = minZ; z <= maxZ; z += 1) {
        const dz = z - cz;
        const dyzSq = dySq + dz * dz;
        if (dyzSq > maxDistSq) {
          continue;
        }
        for (let x = minX; x <= maxX; x += 1) {
          const dx = x - cx;
          if (dx * dx + dyzSq > maxDistSq) {
            continue;
          }
          if (
            material === MaterialId.Empty ||
            this.storage.getCellUnchecked(x, y, z) === MaterialId.Empty
          ) {
            this.set(x, y, z, material);
          }
        }
      }
    }
  }

  /** Paint a continuous 3D spherical brush stroke from `(x0, y0, z0)` to `(x1, y1, z1)`. */
  paintStroke(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    radius: number,
    material: MaterialId,
  ): void {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const distance = Math.hypot(dx, dy, dz);
    const steps = Math.max(1, Math.ceil(distance));
    let lastX = Number.NaN;
    let lastY = Number.NaN;
    let lastZ = Number.NaN;

    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      const px = Math.round(x0 + dx * t);
      const py = Math.round(y0 + dy * t);
      const pz = Math.round(z0 + dz * t);
      if (px === lastX && py === lastY && pz === lastZ) {
        continue;
      }
      lastX = px;
      lastY = py;
      lastZ = pz;
      this.paintSphere(px, py, pz, radius, material);
    }
  }

  clear(): void {
    const hadParticles = this.particleCount > 0;
    const hadTicks = this.currentTick > 0 || this.currentTickStamp > 0;
    this.impact.clear();
    this.resetImpact();
    if (hadParticles || hadTicks) {
      this.storage.clear();
    }
    if (hadParticles) {
      this.surfaceHeights.fill(-1);
    }
    this.chunks.resetActivity();
    this.chunks.resetMobileCells();
    this.currentTick = 0;
    this.currentTickStamp = 0;
    this.particleCount = 0;
    this.liquidCount = 0;
    this.bulkSeeding = false;
    this._terrainRevision += 1;

    if (hadParticles) {
      this.chunks.markAllChunksDirty();
    }
  }

  /** Cancel airborne sprays, clods, dust, and pending rim slumping without altering the voxel grid. */
  resetImpact(): void {
    this.debris.reset();
  }

  /** Spawn or replace the active 3D boulder rigid body in this world. */
  spawnBoulder(spawn: Boulder3DSpawn, tuning: Partial<Boulder3DTuning> = {}): Boulder3D {
    return this.impact.spawnBoulder(this, spawn, tuning);
  }

  /** Seed a deterministic, naturally varied 3D stratified terrain block. */
  seedTerrain(options: TerrainSeedOptions = {}): void {
    seedStratifiedTerrain(this, options);
  }

  /**
   * Seed a deterministic 3D driving course with adjacent exposed Grass, Sand, Snow, and Stone
   * stretches, clearing any previous boulder, debris, or edits.
   */
  seedDrivingCourse(options: DrivingCourseOptions = {}): DrivingCourseLayout {
    return seedDrivingCourse(this, options);
  }

  /**
   * Seed the deterministic large Crater Escape map: an enclosing diggable earthen crater
   * surrounded by forested highlands, a sweeping paved highland road, and a roadside
   * Collection Point turnout pad.
   */
  seedCraterMap(options: CraterMapOptions = {}): CraterMapLayout {
    return seedCraterMap(this, options);
  }

  /**
   * Seed the deterministic 3D stratified diorama terrain and spawn a tumbling 3D boulder
   * above the center surface ready to plow through Grass and Earth into Clay.
   */
  seedDemoScene(options: VoxelDemoOptions = {}): void {
    this.impact.seedDemoScene(this, options);
  }

  /**
   * Directly excavate an irregular 3D bowl-shaped crater at a solid surface voxel.
   * Launches displaced voxels across 360° as multi-voxel clods, single-voxel sprays,
   * and fine dust bursts bounded horizontally to `2 * radius`, then slumps rim mounds in 3D.
   */
  applyImpact(request: VoxelImpactRequest): void {
    this.impact.applyImpact(this, this.debris, request);
  }

  inChunkBounds(cx: number, cy: number, cz: number): boolean {
    return this.chunks.inChunkBounds(cx, cy, cz);
  }

  chunkIndexOf(cx: number, cy: number, cz: number): number {
    return this.chunks.chunkIndexOf(cx, cy, cz);
  }

  getChunkBounds(cx: number, cy: number, cz: number): ChunkBounds {
    return this.chunks.getChunkBounds(cx, cy, cz);
  }

  isChunkDirty(cx: number, cy: number, cz: number): boolean {
    return this.chunks.isChunkDirty(cx, cy, cz);
  }

  isChunkActive(cx: number, cy: number, cz: number): boolean {
    return this.chunks.isChunkActive(cx, cy, cz);
  }

  markAllChunksDirty(): void {
    this.chunks.markAllChunksDirty();
  }

  clearDirtyChunks(): void {
    this.chunks.clearDirtyChunks();
  }

  /**
   * Visit and clear every currently dirty chunk in one pass (zero-allocation).
   * Returns the number of dirty chunks consumed.
   */
  consumeDirtyChunks(
    callback: (
      cx: number,
      cy: number,
      cz: number,
      chunkIndex: number,
      diagonalMask: number,
    ) => void,
  ): number {
    return this.chunks.consumeDirtyChunks(callback);
  }

  /** Advance the 3D cellular, debris, and boulder simulation by one fixed step (zero heap allocations). */
  step(dtSeconds = 1 / 60): void {
    this.currentTick += 1;
    this.currentTickStamp += 1;
    if (this.currentTickStamp > 65535) {
      this.storage.clearUpdatedAt();
      this.currentTickStamp = 1;
    }
    this.chunks.beginStep();

    if (this.debris.isActive) {
      this.debris.step(this, dtSeconds);
    }

    if (this.chunks.activeChunkCount > 0) {
      stepVoxelCellular(this, this.chunks, this.currentTickStamp, this.currentTick);
    }

    this.impact.stepBoulder(this, this.debris, dtSeconds);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  placeDebrisVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): boolean {
    if (!this.inBounds(x, y, z)) {
      return false;
    }
    const storage = this.storage;
    let cx: number;
    let cy: number;
    let cz: number;
    let localIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      localIdx = ((((y & m) << s) | (z & m)) << s) | (x & m);
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      localIdx = ((y - cy * cs) * cs + (z - cz * cs)) * cs + (x - cx * cs);
    }
    const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
    const state = storage.states[chunkIdx] ?? CHUNK_EMPTY;
    if (state === CHUNK_UNIFORM) {
      if ((storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty) !== MaterialId.Empty) {
        return false;
      }
    } else if (state === CHUNK_DENSE) {
      if ((storage.cells[chunkIdx]?.[localIdx] ?? MaterialId.Empty) !== MaterialId.Empty) {
        return false;
      }
    }

    storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
    const cells = storage.cells[chunkIdx] as Uint8Array;
    const shades = storage.shades[chunkIdx] as Uint8Array;

    cells[localIdx] = material;
    shades[localIdx] = shade;
    storage.ensureUpdatedAtChunk(chunkIdx)[localIdx] = this.currentTickStamp;
    this.particleCount += 1;
    storage.solidCounts[chunkIdx] = (storage.solidCounts[chunkIdx] ?? 0) + 1;
    if (isLiquidMaterial(material)) {
      this.liquidCount += 1;
    }

    const colOffset = z * this.strideZ + x;
    if (y > (this.surfaceHeights[colOffset] ?? -1)) {
      this.surfaceHeights[colOffset] = y;
    }
    this.chunks.markDirtyForVoxel(x, y, z);
    this._terrainRevision += 1;
    if (isMobileMaterial(material)) {
      this.chunks.adjustMobileCellCountByIndex(chunkIdx, 1);
      this.chunks.wakeCurrentForVoxel(
        x,
        y,
        z,
        this.wakeHorizontalMarginFor(material),
        this.wakeVerticalBelowMarginFor(material),
      );
    }
    return true;
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  moveDebrisVoxel(sx: number, sy: number, sz: number, tx: number, ty: number, tz: number): void {
    this.swapVoxels(sx, sy, sz, tx, ty, tz, this.currentTickStamp);
    if (this.chunks.mobileCellCount > 0) {
      const margin = this.liquidCount > 0 ? WATER_DISPERSION : 1;
      this.chunks.wakeCurrentForBox(
        Math.min(sx, tx),
        Math.max(sx, tx),
        Math.min(sy, ty),
        Math.max(sy, ty),
        Math.min(sz, tz),
        Math.max(sz, tz),
        margin,
      );
    }
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  clearDebrisVoxel(x: number, y: number, z: number): void {
    this.excavateCellRaw(x, y, z);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  wasUpdatedThisTick(x: number, y: number, z: number): boolean {
    return this.storage.getUpdatedAtUnchecked(x, y, z) === this.currentTickStamp;
  }

  /**
   * Compact the voxel at `(x, y, z)` one stage into its denser material (`compactsTo`)
   * while conserving total particle count and updating chunk activity/mesh dirty flags.
   * Returns `true` if the voxel compacted.
   */
  compactVoxel(x: number, y: number, z: number): boolean {
    if (!this.inBounds(x, y, z)) {
      return false;
    }
    const previous = this.storage.getCellUnchecked(x, y, z);
    const next = getCompactedMaterial(previous);
    if (next === null) {
      return false;
    }
    return this.applyCompaction(x, y, z, previous, next, this.currentTickStamp, false);
  }

  /** @internal Host callback for {@link stepVoxelCellular}. */
  compactCell(x: number, y: number, z: number, nextMaterial: MaterialId, stamp: number): void {
    const previous = this.storage.getCellUnchecked(x, y, z);
    if (previous === nextMaterial || previous === MaterialId.Empty) {
      return;
    }
    this.applyCompaction(x, y, z, previous, nextMaterial, stamp, true);
  }

  private applyCompaction(
    x: number,
    y: number,
    z: number,
    previous: MaterialId,
    nextMaterial: MaterialId,
    stamp: number,
    wakeNext: boolean,
  ): boolean {
    const storage = this.storage;
    let cx: number;
    let cy: number;
    let cz: number;
    let localIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      localIdx = ((((y & m) << s) | (z & m)) << s) | (x & m);
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      localIdx = ((y - cy * cs) * cs + (z - cz * cs)) * cs + (x - cx * cs);
    }
    const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
    storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
    const cells = storage.cells[chunkIdx] as Uint8Array;
    const shades = storage.shades[chunkIdx] as Uint8Array;

    cells[localIdx] = nextMaterial;
    const paletteSize = getPaletteSize(nextMaterial);
    const currentShade = shades[localIdx] ?? 0;
    shades[localIdx] = paletteSize > 1 ? currentShade % paletteSize : 0;
    storage.ensureUpdatedAtChunk(chunkIdx)[localIdx] = stamp;

    const prevLiquid = isLiquidMaterial(previous);
    const nextLiquid = isLiquidMaterial(nextMaterial);
    if (prevLiquid !== nextLiquid) {
      this.liquidCount += nextLiquid ? 1 : -1;
    }

    const prevMobile = isMobileMaterial(previous);
    const nextMobile = isMobileMaterial(nextMaterial);
    if (prevMobile !== nextMobile) {
      this.chunks.adjustMobileCellCountByIndex(chunkIdx, nextMobile ? 1 : -1);
    }
    this.chunks.markDirtyForVoxel(x, y, z);
    this._terrainRevision += 1;
    const margin = this.wakeHorizontalMarginFor(nextMaterial, previous);
    if (wakeNext) {
      this.chunks.wakeNextForVoxel(x, y, z, margin);
    } else if (prevMobile || nextMobile) {
      this.chunks.wakeCurrentForVoxel(x, y, z, margin);
    }
    return true;
  }

  /** @internal Host callback for {@link stepVoxelCellular}. */
  swapVoxels(
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    stamp: number,
  ): void {
    const storage = this.storage;
    let aCx: number;
    let aCy: number;
    let aCz: number;
    let aLocalIdx: number;
    let bCx: number;
    let bCy: number;
    let bCz: number;
    let bLocalIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      aCx = ax >> s;
      aCy = ay >> s;
      aCz = az >> s;
      aLocalIdx = ((((ay & m) << s) | (az & m)) << s) | (ax & m);
      bCx = bx >> s;
      bCy = by >> s;
      bCz = bz >> s;
      bLocalIdx = ((((by & m) << s) | (bz & m)) << s) | (bx & m);
    } else {
      const cs = this.chunkSize;
      aCx = Math.floor(ax / cs);
      aCy = Math.floor(ay / cs);
      aCz = Math.floor(az / cs);
      aLocalIdx = ((ay - aCy * cs) * cs + (az - aCz * cs)) * cs + (ax - aCx * cs);
      bCx = Math.floor(bx / cs);
      bCy = Math.floor(by / cs);
      bCz = Math.floor(bz / cs);
      bLocalIdx = ((by - bCy * cs) * cs + (bz - bCz * cs)) * cs + (bx - bCx * cs);
    }
    const aChunkIdx = storage.chunkIndexOf(aCx, aCy, aCz);
    const bChunkIdx =
      aCx === bCx && aCy === bCy && aCz === bCz ? aChunkIdx : storage.chunkIndexOf(bCx, bCy, bCz);

    storage.ensureDenseChunk(aCx, aCy, aCz, aChunkIdx);
    const sameChunk = aChunkIdx === bChunkIdx;
    if (!sameChunk) {
      storage.ensureDenseChunk(bCx, bCy, bCz, bChunkIdx);
    }
    const aCells = storage.cells[aChunkIdx] as Uint8Array;
    const aShades = storage.shades[aChunkIdx] as Uint8Array;
    const bCells = sameChunk ? aCells : (storage.cells[bChunkIdx] as Uint8Array);
    const bShades = sameChunk ? aShades : (storage.shades[bChunkIdx] as Uint8Array);

    const matA = (aCells[aLocalIdx] ?? MaterialId.Empty) as MaterialId;
    const matB = (bCells[bLocalIdx] ?? MaterialId.Empty) as MaterialId;
    aCells[aLocalIdx] = matB;
    bCells[bLocalIdx] = matA;

    const shadeA = aShades[aLocalIdx] ?? 0;
    const shadeB = bShades[bLocalIdx] ?? 0;
    aShades[aLocalIdx] = shadeB;
    bShades[bLocalIdx] = shadeA;

    const aUpd = storage.ensureUpdatedAtChunk(aChunkIdx);
    aUpd[aLocalIdx] = stamp;
    const bUpd = sameChunk ? aUpd : storage.ensureUpdatedAtChunk(bChunkIdx);
    bUpd[bLocalIdx] = stamp;

    if (!sameChunk) {
      const aOccupied = matA !== MaterialId.Empty;
      const bOccupied = matB !== MaterialId.Empty;
      if (aOccupied !== bOccupied) {
        const deltaA = bOccupied ? 1 : -1;
        storage.solidCounts[aChunkIdx] = Math.max(
          0,
          (storage.solidCounts[aChunkIdx] ?? 0) + deltaA,
        );
        storage.solidCounts[bChunkIdx] = Math.max(
          0,
          (storage.solidCounts[bChunkIdx] ?? 0) - deltaA,
        );
        if (deltaA < 0) {
          storage.collapseIfEmpty(aChunkIdx);
        } else {
          storage.collapseIfEmpty(bChunkIdx);
        }
      }
      const aMobile = isMobileMaterial(matA);
      const bMobile = isMobileMaterial(matB);
      if (aMobile !== bMobile) {
        const deltaA = bMobile ? 1 : -1;
        this.chunks.adjustMobileCellCountByIndex(aChunkIdx, deltaA);
        this.chunks.adjustMobileCellCountByIndex(bChunkIdx, -deltaA);
      }
    }

    // Update O(1) surface heightmap (fast-path vertical 1-voxel fall in same column).
    const colA = az * this.strideZ + ax;
    if (ax === bx && az === bz) {
      if (
        by === ay - 1 &&
        matA !== MaterialId.Empty &&
        matB === MaterialId.Empty &&
        ay === (this.surfaceHeights[colA] ?? -1)
      ) {
        this.surfaceHeights[colA] = by;
      } else {
        if (matB !== MaterialId.Empty && ay > (this.surfaceHeights[colA] ?? -1)) {
          this.surfaceHeights[colA] = ay;
        }
        if (matA !== MaterialId.Empty && by > (this.surfaceHeights[colA] ?? -1)) {
          this.surfaceHeights[colA] = by;
        }
        if (matB === MaterialId.Empty && ay === (this.surfaceHeights[colA] ?? -1)) {
          this.recomputeColumnSurfaceBelow(ax, az, colA, ay);
        }
        if (matA === MaterialId.Empty && by === (this.surfaceHeights[colA] ?? -1)) {
          this.recomputeColumnSurfaceBelow(bx, bz, colA, by);
        }
      }
    } else {
      const colB = bz * this.strideZ + bx;
      if (matB !== MaterialId.Empty && ay > (this.surfaceHeights[colA] ?? -1)) {
        this.surfaceHeights[colA] = ay;
      }
      if (matA !== MaterialId.Empty && by > (this.surfaceHeights[colB] ?? -1)) {
        this.surfaceHeights[colB] = by;
      }
      if (matB === MaterialId.Empty && ay === (this.surfaceHeights[colA] ?? -1)) {
        this.recomputeColumnSurfaceBelow(ax, az, colA, ay);
      }
      if (matA === MaterialId.Empty && by === (this.surfaceHeights[colB] ?? -1)) {
        this.recomputeColumnSurfaceBelow(bx, bz, colB, by);
      }
    }

    this.chunks.markDirtyForVoxel(ax, ay, az);
    this.chunks.markDirtyForVoxel(bx, by, bz);
    this._terrainRevision += 1;

    if (this.chunks.mobileCellCount > 0 || isMobileMaterial(matA) || isMobileMaterial(matB)) {
      const wakeMargin = this.wakeHorizontalMarginFor(matA, matB);
      const vBelowA = this.wakeVerticalBelowMarginFor(matB);
      const vBelowB = this.wakeVerticalBelowMarginFor(matA);
      this.chunks.wakeNextForBox(
        Math.min(ax, bx),
        Math.max(ax, bx),
        Math.min(ay, by),
        Math.max(ay, by),
        Math.min(az, bz),
        Math.max(az, bz),
        wakeMargin,
        Math.max(vBelowA, vBelowB),
      );
    }
  }

  /** @internal Host callback for {@link VoxelImpactController}. */
  excavateCellRaw(x: number, y: number, z: number): void {
    const storage = this.storage;
    let cx: number;
    let cy: number;
    let cz: number;
    let localIdx: number;
    if (storage.isPow2) {
      const s = storage.csShift;
      const m = storage.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      localIdx = ((((y & m) << s) | (z & m)) << s) | (x & m);
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      localIdx = ((y - cy * cs) * cs + (z - cz * cs)) * cs + (x - cx * cs);
    }
    const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
    const state = storage.states[chunkIdx] ?? CHUNK_EMPTY;
    if (state === CHUNK_EMPTY) {
      return;
    }
    const previous =
      state === CHUNK_UNIFORM
        ? ((storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty) as MaterialId)
        : ((storage.cells[chunkIdx]?.[localIdx] ?? MaterialId.Empty) as MaterialId);
    if (previous === MaterialId.Empty) {
      return;
    }

    storage.ensureDenseChunk(cx, cy, cz, chunkIdx);
    const cells = storage.cells[chunkIdx] as Uint8Array;
    const shades = storage.shades[chunkIdx] as Uint8Array;

    cells[localIdx] = MaterialId.Empty;
    shades[localIdx] = 0;
    this.particleCount -= 1;
    storage.solidCounts[chunkIdx] = Math.max(0, (storage.solidCounts[chunkIdx] ?? 0) - 1);
    storage.collapseIfEmpty(chunkIdx);

    if (isLiquidMaterial(previous)) {
      this.liquidCount -= 1;
    }
    const colOffset = z * this.strideZ + x;
    if (y === (this.surfaceHeights[colOffset] ?? -1)) {
      this.recomputeColumnSurfaceBelow(x, z, colOffset, y);
    }
    if (isMobileMaterial(previous)) {
      this.chunks.adjustMobileCellCountByIndex(chunkIdx, -1);
    }
    this.chunks.markDirtyForVoxel(x, y, z);
    this._terrainRevision += 1;
    this.chunks.wakeCurrentForVoxel(
      x,
      y,
      z,
      this.wakeHorizontalMarginFor(MaterialId.Empty, previous),
    );
  }
}
