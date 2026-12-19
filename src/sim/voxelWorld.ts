import type { Boulder3D, Boulder3DSpawn, Boulder3DTuning } from "./boulder3d.ts";
import { isMobileMaterial, MATERIALS, MaterialId } from "./materials.ts";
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
  type VoxelDemoOptions,
  VoxelImpactController,
  type VoxelImpactHost,
  type VoxelImpactRequest,
} from "./voxelImpact.ts";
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
  WorldDimensions,
};

export const DEFAULT_VOXEL_WORLD_WIDTH = 80;
export const DEFAULT_VOXEL_WORLD_HEIGHT = 64;
export const DEFAULT_VOXEL_WORLD_DEPTH = 80;
export const DEFAULT_CHUNK_SIZE = 8;

const BUILTIN_PALETTE_SIZES = new Uint8Array(8);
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

  readonly cells: Uint8Array;
  readonly shades: Uint8Array;
  readonly updatedAt: Uint32Array;

  private readonly chunks: VoxelChunkTracker;
  private readonly rng: SeededRng;
  private readonly debris: VoxelDebrisSystem;
  private readonly impact = new VoxelImpactController();
  private currentTick = 0;
  private particleCount = 0;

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

    this.cells = new Uint8Array(this.size);
    this.shades = new Uint8Array(this.size);
    this.updatedAt = new Uint32Array(this.size);

    this.rng = new SeededRng(seed);
    this.debris = new VoxelDebrisSystem(this.size);
  }

  get initialSeed(): number {
    return this.rng.initialSeed;
  }

  get tick(): number {
    return this.currentTick;
  }

  /** Total conserved voxels currently in the grid plus airborne sprays and multi-voxel clods. */
  get activeParticles(): number {
    return this.particleCount + this.debris.airborneVoxelCount;
  }

  get gridParticles(): number {
    return this.particleCount;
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

  nextUint32(): number {
    return this.rng.nextUint32();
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

  nextRange(min: number, max: number): number {
    return this.rng.nextRange(min, max);
  }

  inBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth;
  }

  indexOf(x: number, y: number, z: number): number {
    return y * this.strideY + z * this.strideZ + x;
  }

  /**
   * Read the material at `(x, y, z)`.
   * Out-of-bounds coordinates return `MaterialId.Stone` so cellular rules stay contained.
   */
  get(x: number, y: number, z: number): MaterialId {
    if (!this.inBounds(x, y, z)) {
      return MaterialId.Stone;
    }
    return (this.cells[this.indexOf(x, y, z)] ?? MaterialId.Empty) as MaterialId;
  }

  getShade(x: number, y: number, z: number): number {
    if (!this.inBounds(x, y, z)) {
      return 0;
    }
    return this.shades[this.indexOf(x, y, z)] ?? 0;
  }

  /** Return the highest occupied `y` coordinate in column `(x, z)`, or `-1` if empty/out-of-bounds. */
  getSurfaceY(x: number, z: number): number {
    if (x < 0 || x >= this.width || z < 0 || z >= this.depth) {
      return -1;
    }
    const colOffset = z * this.strideZ + x;
    for (let y = this.height - 1; y >= 0; y -= 1) {
      if (this.cells[y * this.strideY + colOffset] !== MaterialId.Empty) {
        return y;
      }
    }
    return -1;
  }

  set(x: number, y: number, z: number, material: MaterialId): void {
    if (!this.inBounds(x, y, z)) {
      return;
    }
    const idx = this.indexOf(x, y, z);
    const previous = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
    if (previous === material) {
      return;
    }

    if (previous === MaterialId.Empty && material !== MaterialId.Empty) {
      this.particleCount += 1;
    } else if (previous !== MaterialId.Empty && material === MaterialId.Empty) {
      this.particleCount -= 1;
    }

    this.cells[idx] = material;
    const paletteSize = getPaletteSize(material);
    this.shades[idx] = paletteSize > 1 ? this.rng.nextInt(paletteSize) : 0;

    const prevMobile = isMobileMaterial(previous);
    const nextMobile = isMobileMaterial(material);
    if (prevMobile !== nextMobile) {
      this.chunks.adjustMobileCellCountForVoxel(x, y, z, nextMobile ? 1 : -1);
    }

    this.chunks.markDirtyForVoxel(x, y, z);
    if (nextMobile || material === MaterialId.Empty || prevMobile) {
      this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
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
    const minY = Math.max(0, yStart);
    const maxY = Math.min(this.height, yEnd);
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
    const mobile = isMobileMaterial(material);
    const cells = this.cells;
    const shades = this.shades;
    const strideY = this.strideY;
    const colOffset = z * this.strideZ + x;
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cz = Math.floor(z / cs);
    const rng = this.rng;

    let idx = minY * strideY + colOffset;
    let firstChangedY = -1;
    let lastChangedY = -1;

    for (let y = minY; y < maxY; y += 1, idx += strideY) {
      const previous = (cells[idx] ?? MaterialId.Empty) as MaterialId;
      if (previous === material) {
        continue;
      }
      if (firstChangedY < 0) {
        firstChangedY = y;
      }
      lastChangedY = y;

      if (previous === MaterialId.Empty) {
        this.particleCount += 1;
      }
      cells[idx] = material;
      shades[idx] = paletteSize > 1 ? rng.nextInt(paletteSize) : 0;

      const prevMobile = isMobileMaterial(previous);
      if (prevMobile !== mobile) {
        const cy = Math.floor(y / cs);
        this.chunks.adjustMobileCellCountByIndex(
          this.chunks.chunkIndexOf(cx, cy, cz),
          mobile ? 1 : -1,
        );
      }
      if (prevMobile && !mobile) {
        this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
      }
    }

    if (firstChangedY >= 0) {
      this.chunks.markDirtyForColumnSpan(x, firstChangedY, lastChangedY, z);
      if (mobile) {
        this.chunks.wakeCurrentForColumnSpan(x, firstChangedY, lastChangedY, z, WATER_DISPERSION);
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
        const rowOffset = y * this.strideY + z * this.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const dx = x - cx;
          if (dx * dx + dyzSq > maxDistSq) {
            continue;
          }
          if (material === MaterialId.Empty || this.cells[rowOffset + x] === MaterialId.Empty) {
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
    this.impact.clear();
    this.resetImpact();
    this.cells.fill(MaterialId.Empty);
    this.shades.fill(0);
    this.updatedAt.fill(0);
    this.chunks.resetActivity();
    this.chunks.resetMobileCells();
    this.currentTick = 0;
    this.particleCount = 0;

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
   * Seed a deterministic 3D driving course with adjacent exposed Grass, Sand, and Stone
   * stretches, clearing any previous boulder, debris, or edits.
   */
  seedDrivingCourse(options: DrivingCourseOptions = {}): DrivingCourseLayout {
    return seedDrivingCourse(this, options);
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

  markChunkDirty(cx: number, cy: number, cz: number): void {
    this.chunks.markChunkDirty(cx, cy, cz);
  }

  markAllChunksDirty(): void {
    this.chunks.markAllChunksDirty();
  }

  clearDirtyChunk(cx: number, cy: number, cz: number): void {
    this.chunks.clearDirtyChunk(cx, cy, cz);
  }

  clearDirtyChunks(): void {
    this.chunks.clearDirtyChunks();
  }

  /** Visit every currently dirty chunk without allocating intermediate arrays. */
  forEachDirtyChunk(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): void {
    this.chunks.forEachDirtyChunk(callback);
  }

  /**
   * Visit and clear every currently dirty chunk in one pass (zero-allocation).
   * Returns the number of dirty chunks consumed.
   */
  consumeDirtyChunks(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): number {
    return this.chunks.consumeDirtyChunks(callback);
  }

  /** Advance the 3D cellular, debris, and boulder simulation by one fixed step (zero heap allocations). */
  step(dtSeconds = 1 / 60): void {
    this.currentTick += 1;
    this.chunks.beginStep();

    if (this.debris.isActive) {
      this.debris.step(this, dtSeconds);
    }

    if (this.chunks.activeChunkCount > 0) {
      stepVoxelCellular(this, this.chunks, this.currentTick);
    }

    this.impact.stepBoulder(this, this.debris, dtSeconds);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  placeDebrisVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): boolean {
    if (!this.inBounds(x, y, z)) {
      return false;
    }
    const idx = this.indexOf(x, y, z);
    if (this.cells[idx] !== MaterialId.Empty) {
      return false;
    }
    this.cells[idx] = material;
    this.shades[idx] = shade;
    this.updatedAt[idx] = this.currentTick;
    this.particleCount += 1;
    this.chunks.markDirtyForVoxel(x, y, z);
    if (isMobileMaterial(material)) {
      this.chunks.adjustMobileCellCountForVoxel(x, y, z, 1);
      this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
    }
    return true;
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  moveDebrisVoxel(
    sx: number,
    sy: number,
    sz: number,
    sourceIdx: number,
    tx: number,
    ty: number,
    tz: number,
    targetIdx: number,
  ): void {
    this.swapVoxels(sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx, this.currentTick);
    this.chunks.wakeCurrentForVoxel(sx, sy, sz, WATER_DISPERSION);
    this.chunks.wakeCurrentForVoxel(tx, ty, tz, WATER_DISPERSION);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  clearDebrisVoxel(x: number, y: number, z: number, idx: number): void {
    this.excavateCellRaw(x, y, z, idx);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  wasUpdatedThisTick(idx: number): boolean {
    return this.updatedAt[idx] === this.currentTick;
  }

  /** @internal Host callback for {@link stepVoxelCellular}. */
  swapVoxels(
    ax: number,
    ay: number,
    az: number,
    aIdx: number,
    bx: number,
    by: number,
    bz: number,
    bIdx: number,
    stamp: number,
  ): void {
    const matA = this.cells[aIdx] ?? MaterialId.Empty;
    const matB = this.cells[bIdx] ?? MaterialId.Empty;
    this.cells[aIdx] = matB;
    this.cells[bIdx] = matA;

    const shadeA = this.shades[aIdx] ?? 0;
    const shadeB = this.shades[bIdx] ?? 0;
    this.shades[aIdx] = shadeB;
    this.shades[bIdx] = shadeA;

    this.updatedAt[aIdx] = stamp;
    this.updatedAt[bIdx] = stamp;

    const aMobile = isMobileMaterial(matA as MaterialId);
    const bMobile = isMobileMaterial(matB as MaterialId);
    if (aMobile !== bMobile) {
      const cs = this.chunkSize;
      const aChunk = this.chunks.chunkIndexOf(
        Math.floor(ax / cs),
        Math.floor(ay / cs),
        Math.floor(az / cs),
      );
      const bChunk = this.chunks.chunkIndexOf(
        Math.floor(bx / cs),
        Math.floor(by / cs),
        Math.floor(bz / cs),
      );
      if (aChunk !== bChunk) {
        const deltaA = bMobile ? 1 : -1;
        this.chunks.adjustMobileCellCountByIndex(aChunk, deltaA);
        this.chunks.adjustMobileCellCountByIndex(bChunk, -deltaA);
      }
    }

    this.chunks.markDirtyForVoxel(ax, ay, az);
    this.chunks.markDirtyForVoxel(bx, by, bz);
    this.chunks.wakeNextForVoxel(ax, ay, az, WATER_DISPERSION);
    this.chunks.wakeNextForVoxel(bx, by, bz, WATER_DISPERSION);
  }

  /** @internal Host callback for {@link VoxelImpactController}. */
  excavateCellRaw(x: number, y: number, z: number, idx: number): void {
    const previous = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
    if (previous === MaterialId.Empty) {
      return;
    }
    this.cells[idx] = MaterialId.Empty;
    this.shades[idx] = 0;
    this.particleCount -= 1;
    if (isMobileMaterial(previous)) {
      this.chunks.adjustMobileCellCountForVoxel(x, y, z, -1);
    }
    this.chunks.markDirtyForVoxel(x, y, z);
    this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
  }
}
