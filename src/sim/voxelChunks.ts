export interface ChunkBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly minZ: number;
  readonly maxZ: number;
}

/** Exact edge/corner diagonal neighbor dirty bitflags stored per chunk for zero-false-positive AO invalidation. */
export const DIAG_NEG_X_NEG_Y = 1 << 0;
export const DIAG_POS_X_NEG_Y = 1 << 1;
export const DIAG_NEG_X_POS_Y = 1 << 2;
export const DIAG_POS_X_POS_Y = 1 << 3;
export const DIAG_NEG_X_NEG_Z = 1 << 4;
export const DIAG_POS_X_NEG_Z = 1 << 5;
export const DIAG_NEG_X_POS_Z = 1 << 6;
export const DIAG_POS_X_POS_Z = 1 << 7;
export const DIAG_NEG_Y_NEG_Z = 1 << 8;
export const DIAG_POS_Y_NEG_Z = 1 << 9;
export const DIAG_NEG_Y_POS_Z = 1 << 10;
export const DIAG_POS_Y_POS_Z = 1 << 11;
export const DIAG_NEG_X_NEG_Y_NEG_Z = 1 << 12;
export const DIAG_POS_X_NEG_Y_NEG_Z = 1 << 13;
export const DIAG_NEG_X_POS_Y_NEG_Z = 1 << 14;
export const DIAG_POS_X_POS_Y_NEG_Z = 1 << 15;
export const DIAG_NEG_X_NEG_Y_POS_Z = 1 << 16;
export const DIAG_POS_X_NEG_Y_POS_Z = 1 << 17;
export const DIAG_NEG_X_POS_Y_POS_Z = 1 << 18;
export const DIAG_POS_X_POS_Y_POS_Z = 1 << 19;

interface ChunkActivityBuffer {
  readonly chunks: Uint8Array;
  readonly layerCounts: Uint16Array;
  readonly activeList: Int32Array;
  readonly subMasksLo: Uint32Array;
  readonly subMasksHi: Uint32Array;
  total: number;
}

function createActivityBuffer(chunkCount: number, chunksY: number): ChunkActivityBuffer {
  return {
    chunks: new Uint8Array(chunkCount),
    layerCounts: new Uint16Array(chunksY),
    activeList: new Int32Array(chunkCount),
    subMasksLo: new Uint32Array(chunkCount),
    subMasksHi: new Uint32Array(chunkCount),
    total: 0,
  };
}

function clearActivityBuffer(buffer: ChunkActivityBuffer): void {
  const total = buffer.total;
  if (total === 0) {
    return;
  }
  const chunks = buffer.chunks;
  const list = buffer.activeList;
  const lo = buffer.subMasksLo;
  const hi = buffer.subMasksHi;
  for (let i = 0; i < total; i += 1) {
    const idx = list[i] ?? 0;
    chunks[idx] = 0;
    lo[idx] = 0;
    hi[idx] = 0;
  }
  buffer.layerCounts.fill(0);
  buffer.total = 0;
}

/**
 * Tracks dirty (render-mesh rebuild) and double-buffered active (cellular simulation)
 * 3D chunks for a {@link VoxelWorld} using flat typed arrays with zero hot-loop allocations.
 */
export class VoxelChunkTracker {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly chunkSize: number;
  readonly chunksX: number;
  readonly chunksY: number;
  readonly chunksZ: number;
  readonly chunkCount: number;
  /** Sub-chunk grid divisions per chunk axis (`4` for chunkSize >= 8 and divisible by 4, else `1`). */
  readonly subDiv: number;
  /** Voxel width of each cellular sub-chunk along each axis. */
  readonly subSize: number;
  readonly isPow2: boolean;
  readonly csShift: number;
  readonly csMask: number;
  readonly subIsPow2: boolean;
  readonly subShift: number;

  private readonly dirtyChunks: Uint8Array;
  private readonly dirtyDiagonalMasks: Uint32Array;
  private readonly dirtyList: Int32Array;
  private dirtyAllFlag = false;
  private dirtyChunkTotal = 0;

  private readonly mobileCellCounts: Uint32Array;
  private mobileCellTotal = 0;

  private currentActivity: ChunkActivityBuffer;
  private nextActivity: ChunkActivityBuffer;
  private lastStepVisitedChunkCount = 0;

  constructor(width: number, height: number, depth: number, chunkSize: number) {
    this.width = width;
    this.height = height;
    this.depth = depth;
    this.chunkSize = chunkSize;
    this.chunksX = Math.ceil(width / chunkSize);
    this.chunksY = Math.ceil(height / chunkSize);
    this.chunksZ = Math.ceil(depth / chunkSize);
    this.chunkCount = this.chunksX * this.chunksY * this.chunksZ;
    this.subDiv = chunkSize >= 8 && (chunkSize & 3) === 0 ? 4 : 1;
    this.subSize = this.subDiv === 4 ? chunkSize >> 2 : chunkSize;
    this.isPow2 = (chunkSize & (chunkSize - 1)) === 0;
    this.csShift = this.isPow2 ? Math.clz32(chunkSize) ^ 31 : 0;
    this.csMask = chunkSize - 1;
    this.subIsPow2 = (this.subSize & (this.subSize - 1)) === 0;
    this.subShift = this.subIsPow2 ? Math.clz32(this.subSize) ^ 31 : 0;

    this.dirtyChunks = new Uint8Array(this.chunkCount);
    this.dirtyDiagonalMasks = new Uint32Array(this.chunkCount);
    this.dirtyList = new Int32Array(this.chunkCount);
    this.mobileCellCounts = new Uint32Array(this.chunkCount);
    this.currentActivity = createActivityBuffer(this.chunkCount, this.chunksY);
    this.nextActivity = createActivityBuffer(this.chunkCount, this.chunksY);
  }

  get dirtyChunkCount(): number {
    return this.dirtyChunkTotal;
  }

  get activeChunkCount(): number {
    return this.currentActivity.total;
  }

  get lastStepVisitedChunks(): number {
    return this.lastStepVisitedChunkCount;
  }

  /** Total number of mobile (powder/liquid) voxels currently tracked across all chunks. */
  get mobileCellCount(): number {
    return this.mobileCellTotal;
  }

  /** Read-only view of per-chunk mobile voxel counts (used to skip immobile-only chunks). */
  get chunkMobileCellCounts(): Uint32Array {
    return this.mobileCellCounts;
  }

  /** Read-only view of the current tick's active chunk bitmap (used by cellular sweeps). */
  get currentActiveChunks(): Uint8Array {
    return this.currentActivity.chunks;
  }

  /** Read-only view of the current tick's active chunk count per `cy` layer. */
  get currentActiveLayerCounts(): Uint16Array {
    return this.currentActivity.layerCounts;
  }

  /** Compact list of currently active chunk indices (first `activeChunkCount` entries are valid). */
  get currentActiveList(): Int32Array {
    return this.currentActivity.activeList;
  }

  /** Lower 32 bits (`subY` 0..1) of the 4x4x4 active sub-chunk mask per chunk. */
  get currentActiveSubMasksLo(): Uint32Array {
    return this.currentActivity.subMasksLo;
  }

  /** Upper 32 bits (`subY` 2..3) of the 4x4x4 active sub-chunk mask per chunk. */
  get currentActiveSubMasksHi(): Uint32Array {
    return this.currentActivity.subMasksHi;
  }

  inChunkBounds(cx: number, cy: number, cz: number): boolean {
    return (
      cx >= 0 && cx < this.chunksX && cy >= 0 && cy < this.chunksY && cz >= 0 && cz < this.chunksZ
    );
  }

  chunkIndexOf(cx: number, cy: number, cz: number): number {
    return (cy * this.chunksZ + cz) * this.chunksX + cx;
  }

  getChunkBounds(cx: number, cy: number, cz: number): ChunkBounds {
    const minX = cx * this.chunkSize;
    const minY = cy * this.chunkSize;
    const minZ = cz * this.chunkSize;
    return {
      minX,
      maxX: Math.min(this.width, minX + this.chunkSize),
      minY,
      maxY: Math.min(this.height, minY + this.chunkSize),
      minZ,
      maxZ: Math.min(this.depth, minZ + this.chunkSize),
    };
  }

  isChunkDirty(cx: number, cy: number, cz: number): boolean {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return false;
    }
    return this.dirtyChunks[this.chunkIndexOf(cx, cy, cz)] !== 0;
  }

  isChunkActive(cx: number, cy: number, cz: number): boolean {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return false;
    }
    return this.currentActivity.chunks[this.chunkIndexOf(cx, cy, cz)] !== 0;
  }

  markAllChunksDirty(): void {
    this.dirtyChunks.fill(1);
    this.dirtyDiagonalMasks.fill(0);
    this.dirtyAllFlag = true;
    this.dirtyChunkTotal = this.chunkCount;
  }

  clearDirtyChunks(): void {
    if (this.dirtyChunkTotal === 0) {
      return;
    }
    if (this.dirtyAllFlag) {
      this.dirtyChunks.fill(0);
      this.dirtyDiagonalMasks.fill(0);
      this.dirtyAllFlag = false;
    } else {
      const dirty = this.dirtyChunks;
      const diag = this.dirtyDiagonalMasks;
      const list = this.dirtyList;
      for (let i = 0; i < this.dirtyChunkTotal; i += 1) {
        const idx = list[i] ?? 0;
        dirty[idx] = 0;
        diag[idx] = 0;
      }
    }
    this.dirtyChunkTotal = 0;
  }

  /**
   * Visit and clear every currently dirty chunk in O(dirtyChunkCount) with zero allocations.
   * Passes the chunk's exact diagonal edge/corner mask as the 5th argument.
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
    const total = this.dirtyChunkTotal;
    if (total === 0) {
      return 0;
    }
    const dirty = this.dirtyChunks;
    const diag = this.dirtyDiagonalMasks;
    if (this.dirtyAllFlag) {
      this.dirtyAllFlag = false;
      this.dirtyChunkTotal = 0;
      let idx = 0;
      for (let cy = 0; cy < this.chunksY; cy += 1) {
        for (let cz = 0; cz < this.chunksZ; cz += 1) {
          for (let cx = 0; cx < this.chunksX; cx += 1) {
            dirty[idx] = 0;
            const dMask = diag[idx] ?? 0;
            diag[idx] = 0;
            callback(cx, cy, cz, idx, dMask);
            idx += 1;
          }
        }
      }
      return total;
    }

    const list = this.dirtyList;
    const cxCount = this.chunksX;
    const layerStride = cxCount * this.chunksZ;
    this.dirtyChunkTotal = 0;
    for (let i = 0; i < total; i += 1) {
      const idx = list[i] ?? 0;
      dirty[idx] = 0;
      const dMask = diag[idx] ?? 0;
      diag[idx] = 0;
      const cy = Math.floor(idx / layerStride);
      const rem = idx - cy * layerStride;
      const cz = Math.floor(rem / cxCount);
      const cx = rem - cz * cxCount;
      callback(cx, cy, cz, idx, dMask);
    }
    return total;
  }

  /** Adjust the tracked mobile voxel count for the chunk containing `(x, y, z)`. */
  adjustMobileCellCountForVoxel(x: number, y: number, z: number, delta: number): void {
    let cx: number;
    let cy: number;
    let cz: number;
    if (this.isPow2) {
      const s = this.csShift;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
    } else {
      const cs = this.chunkSize;
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
    }
    this.adjustMobileCellCountByIndex(this.chunkIndexOf(cx, cy, cz), delta);
  }

  /** Adjust the tracked mobile voxel count for a precomputed chunk index. */
  adjustMobileCellCountByIndex(chunkIndex: number, delta: number): void {
    this.mobileCellCounts[chunkIndex] = (this.mobileCellCounts[chunkIndex] ?? 0) + delta;
    this.mobileCellTotal += delta;
  }

  /** Clear all per-chunk mobile voxel counts (called on world clear). */
  resetMobileCells(): void {
    if (this.mobileCellTotal === 0) {
      return;
    }
    this.mobileCellCounts.fill(0);
    this.mobileCellTotal = 0;
  }

  /** Mark the chunk containing `(x, y, z)` and any adjacent face-sharing neighbor chunks dirty. */
  markDirtyForVoxel(x: number, y: number, z: number): void {
    if (this.dirtyAllFlag) {
      return;
    }
    const cs = this.chunkSize;
    let cx: number;
    let cy: number;
    let cz: number;
    let lx: number;
    let ly: number;
    let lz: number;
    if (this.isPow2) {
      const s = this.csShift;
      const m = this.csMask;
      cx = x >> s;
      cy = y >> s;
      cz = z >> s;
      lx = x & m;
      ly = y & m;
      lz = z & m;
    } else {
      cx = Math.floor(x / cs);
      cy = Math.floor(y / cs);
      cz = Math.floor(z / cs);
      lx = x - cx * cs;
      ly = y - cy * cs;
      lz = z - cz * cs;
    }
    const maxInterior = cs - 3;
    if (
      lx >= 2 &&
      lx <= maxInterior &&
      ly >= 2 &&
      ly <= maxInterior &&
      lz >= 2 &&
      lz <= maxInterior
    ) {
      this.markChunkDirtyByIndex((cy * this.chunksZ + cz) * this.chunksX + cx);
      return;
    }
    this.markDirtyForColumnSpan(x, y, y, z);
  }

  /**
   * Mark chunks touched by the vertical voxel span `(x, yMin..yMax, z)` dirty.
   *
   * Uses a 2-voxel boundary halo (`<= 1` / `>= chunkSize - 2`) so both blocky face/AO
   * meshing and smooth Surface Nets (`PAD = 2` sharp-crease probes and `4x4x4` Gaussian
   * normal/AO stencils) always invalidate every neighbor whose shared seam vertex position,
   * normal, or AO can change.
   */
  markDirtyForColumnSpan(x: number, yMin: number, yMax: number, z: number): void {
    if (this.dirtyAllFlag) {
      return;
    }
    const cs = this.chunkSize;
    let cx: number;
    let cz: number;
    let lx: number;
    let lz: number;
    let minCy: number;
    let maxCy: number;
    let lyMin: number;
    let lyMax: number;
    if (this.isPow2) {
      const s = this.csShift;
      const m = this.csMask;
      cx = x >> s;
      cz = z >> s;
      lx = x & m;
      lz = z & m;
      minCy = yMin >> s;
      maxCy = yMax >> s;
      lyMin = yMin & m;
      lyMax = yMax & m;
    } else {
      cx = Math.floor(x / cs);
      cz = Math.floor(z / cs);
      lx = x - cx * cs;
      lz = z - cz * cs;
      minCy = Math.floor(yMin / cs);
      maxCy = Math.floor(yMax / cs);
      lyMin = yMin - minCy * cs;
      lyMax = yMax - maxCy * cs;
    }

    const touchLeft = lx <= 1 && cx > 0;
    const touchRight = lx >= cs - 2 && cx + 1 < this.chunksX;
    const touchBack = lz <= 1 && cz > 0;
    const touchFront = lz >= cs - 2 && cz + 1 < this.chunksZ;
    const spanTouchBottom = lyMin <= 1 && minCy > 0;
    const spanTouchTop = lyMax >= cs - 2 && maxCy + 1 < this.chunksY;

    let xzDiagMask = 0;
    if (touchLeft && touchBack) xzDiagMask |= DIAG_NEG_X_NEG_Z;
    if (touchRight && touchBack) xzDiagMask |= DIAG_POS_X_NEG_Z;
    if (touchLeft && touchFront) xzDiagMask |= DIAG_NEG_X_POS_Z;
    if (touchRight && touchFront) xzDiagMask |= DIAG_POS_X_POS_Z;

    for (let cy = minCy; cy <= maxCy; cy += 1) {
      const idx = this.chunkIndexOf(cx, cy, cz);
      this.markChunkDirtyByIndex(idx);
      if (touchLeft) {
        this.markChunkDirtyUnchecked(cx - 1, cy, cz);
      }
      if (touchRight) {
        this.markChunkDirtyUnchecked(cx + 1, cy, cz);
      }
      if (touchBack) {
        this.markChunkDirtyUnchecked(cx, cy, cz - 1);
      }
      if (touchFront) {
        this.markChunkDirtyUnchecked(cx, cy, cz + 1);
      }

      let diagMask = xzDiagMask;
      const touchBottom = cy === minCy ? spanTouchBottom : cy > 0;
      const touchTop = cy === maxCy ? spanTouchTop : cy + 1 < this.chunksY;
      if (touchBottom) {
        if (touchLeft) diagMask |= DIAG_NEG_X_NEG_Y;
        if (touchRight) diagMask |= DIAG_POS_X_NEG_Y;
        if (touchBack) diagMask |= DIAG_NEG_Y_NEG_Z;
        if (touchFront) diagMask |= DIAG_NEG_Y_POS_Z;
        if (touchLeft && touchBack) diagMask |= DIAG_NEG_X_NEG_Y_NEG_Z;
        if (touchRight && touchBack) diagMask |= DIAG_POS_X_NEG_Y_NEG_Z;
        if (touchLeft && touchFront) diagMask |= DIAG_NEG_X_NEG_Y_POS_Z;
        if (touchRight && touchFront) diagMask |= DIAG_POS_X_NEG_Y_POS_Z;
      }
      if (touchTop) {
        if (touchLeft) diagMask |= DIAG_NEG_X_POS_Y;
        if (touchRight) diagMask |= DIAG_POS_X_POS_Y;
        if (touchBack) diagMask |= DIAG_POS_Y_NEG_Z;
        if (touchFront) diagMask |= DIAG_POS_Y_POS_Z;
        if (touchLeft && touchBack) diagMask |= DIAG_NEG_X_POS_Y_NEG_Z;
        if (touchRight && touchBack) diagMask |= DIAG_POS_X_POS_Y_NEG_Z;
        if (touchLeft && touchFront) diagMask |= DIAG_NEG_X_POS_Y_POS_Z;
        if (touchRight && touchFront) diagMask |= DIAG_POS_X_POS_Y_POS_Z;
      }
      if (diagMask !== 0) {
        this.dirtyDiagonalMasks[idx] = (this.dirtyDiagonalMasks[idx] ?? 0) | diagMask;
      }
    }

    if (spanTouchBottom) {
      this.markChunkDirtyUnchecked(cx, minCy - 1, cz);
    }
    if (spanTouchTop) {
      this.markChunkDirtyUnchecked(cx, maxCy + 1, cz);
    }
  }

  /** Wake chunks in the current-tick active set around the vertical span `(x, yMin..yMax, z)`. */
  wakeCurrentForColumnSpan(
    x: number,
    yMin: number,
    yMax: number,
    z: number,
    horizontalMargin: number,
    verticalBelowMargin = 1,
  ): void {
    this.wakeBufferForBox(
      this.currentActivity,
      x,
      x,
      yMin,
      yMax,
      z,
      z,
      horizontalMargin,
      verticalBelowMargin,
    );
  }

  /** Wake chunks in the current-tick active set around `(x, y, z)`. */
  wakeCurrentForVoxel(
    x: number,
    y: number,
    z: number,
    horizontalMargin: number,
    verticalBelowMargin = 1,
  ): void {
    this.wakeBufferForBox(
      this.currentActivity,
      x,
      x,
      y,
      y,
      z,
      z,
      horizontalMargin,
      verticalBelowMargin,
    );
  }

  /** Wake chunks in the current-tick active set around an axis-aligned voxel box in one pass. */
  wakeCurrentForBox(
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    minZ: number,
    maxZ: number,
    horizontalMargin: number,
    verticalBelowMargin = 1,
  ): void {
    this.wakeBufferForBox(
      this.currentActivity,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
      horizontalMargin,
      verticalBelowMargin,
    );
  }

  /** Wake chunks in the next-tick active set around `(x, y, z)`. */
  wakeNextForVoxel(
    x: number,
    y: number,
    z: number,
    horizontalMargin: number,
    verticalBelowMargin = 1,
  ): void {
    this.wakeBufferForBox(
      this.nextActivity,
      x,
      x,
      y,
      y,
      z,
      z,
      horizontalMargin,
      verticalBelowMargin,
    );
  }

  /** Wake chunks in the next-tick active set around an axis-aligned voxel box in one pass. */
  wakeNextForBox(
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    minZ: number,
    maxZ: number,
    horizontalMargin: number,
    verticalBelowMargin = 1,
  ): void {
    this.wakeBufferForBox(
      this.nextActivity,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
      horizontalMargin,
      verticalBelowMargin,
    );
  }

  /** Reset visited count at the start of a simulation step. */
  beginStep(): void {
    this.lastStepVisitedChunkCount = 0;
  }

  /** Record how many active chunks were visited and swap double-buffered active sets. */
  finishCellularStep(): void {
    this.lastStepVisitedChunkCount = this.currentActivity.total;

    const previous = this.currentActivity;
    this.currentActivity = this.nextActivity;
    this.nextActivity = previous;
    clearActivityBuffer(this.nextActivity);
  }

  /** Clear all active chunk tracking state (called on world clear). */
  resetActivity(): void {
    clearActivityBuffer(this.currentActivity);
    clearActivityBuffer(this.nextActivity);
    this.lastStepVisitedChunkCount = 0;
  }

  private wakeBufferForBox(
    buffer: ChunkActivityBuffer,
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    minZ: number,
    maxZ: number,
    horizontalMargin: number,
    verticalBelowMargin: number,
  ): void {
    const cs = this.chunkSize;
    const hMargin = Math.min(horizontalMargin, cs);
    const vBelow = Math.max(verticalBelowMargin, 1);

    const vx0 = minX > hMargin ? minX - hMargin : 0;
    const vx1 = maxX + hMargin < this.width ? maxX + hMargin : this.width - 1;
    const vy0 = minY > vBelow ? minY - vBelow : 0;
    const vy1 = maxY + 1 < this.height ? maxY + 1 : this.height - 1;
    const vz0 = minZ > hMargin ? minZ - hMargin : 0;
    const vz1 = maxZ + hMargin < this.depth ? maxZ + hMargin : this.depth - 1;

    let minCx: number;
    let maxCx: number;
    let minCy: number;
    let maxCy: number;
    let minCz: number;
    let maxCz: number;
    if (this.isPow2) {
      const s = this.csShift;
      minCx = vx0 >> s;
      maxCx = vx1 >> s;
      minCy = vy0 >> s;
      maxCy = vy1 >> s;
      minCz = vz0 >> s;
      maxCz = vz1 >> s;
    } else {
      minCx = Math.floor(vx0 / cs);
      maxCx = Math.floor(vx1 / cs);
      minCy = Math.floor(vy0 / cs);
      maxCy = Math.floor(vy1 / cs);
      minCz = Math.floor(vz0 / cs);
      maxCz = Math.floor(vz1 / cs);
    }

    const { chunks, layerCounts, activeList, subMasksLo, subMasksHi } = buffer;
    const useSub = this.subDiv === 4;
    const subSize = this.subSize;
    const subIsPow2 = this.subIsPow2;
    const subShift = this.subShift;

    for (let ny = minCy; ny <= maxCy; ny += 1) {
      let sy0 = 0;
      let sy1 = 0;
      if (useSub) {
        const cyMinY = ny * cs;
        const ly0 = vy0 > cyMinY ? vy0 - cyMinY : 0;
        const ly1 = vy1 < cyMinY + cs ? vy1 - cyMinY : cs - 1;
        sy0 = subIsPow2 ? ly0 >> subShift : Math.floor(ly0 / subSize);
        sy1 = subIsPow2 ? ly1 >> subShift : Math.floor(ly1 / subSize);
      }

      for (let nz = minCz; nz <= maxCz; nz += 1) {
        let sz0 = 0;
        let sz1 = 0;
        if (useSub) {
          const czMinZ = nz * cs;
          const lz0 = vz0 > czMinZ ? vz0 - czMinZ : 0;
          const lz1 = vz1 < czMinZ + cs ? vz1 - czMinZ : cs - 1;
          sz0 = subIsPow2 ? lz0 >> subShift : Math.floor(lz0 / subSize);
          sz1 = subIsPow2 ? lz1 >> subShift : Math.floor(lz1 / subSize);
        }

        const rowBase = (ny * this.chunksZ + nz) * this.chunksX;
        for (let nx = minCx; nx <= maxCx; nx += 1) {
          const idx = rowBase + nx;
          if (chunks[idx] === 0) {
            chunks[idx] = 1;
            layerCounts[ny] = (layerCounts[ny] ?? 0) + 1;
            activeList[buffer.total] = idx;
            buffer.total += 1;
          }

          if (useSub) {
            const cxMinX = nx * cs;
            const lx0 = vx0 > cxMinX ? vx0 - cxMinX : 0;
            const lx1 = vx1 < cxMinX + cs ? vx1 - cxMinX : cs - 1;
            const sx0 = subIsPow2 ? lx0 >> subShift : Math.floor(lx0 / subSize);
            const sx1 = subIsPow2 ? lx1 >> subShift : Math.floor(lx1 / subSize);
            const xBits = ((2 << sx1) - (1 << sx0)) & 0xf;
            let xzBits = 0;
            for (let sz = sz0; sz <= sz1; sz += 1) {
              xzBits |= xBits << (sz << 2);
            }
            let lo = subMasksLo[idx] ?? 0;
            let hi = subMasksHi[idx] ?? 0;
            if (sy0 === 0) lo |= xzBits;
            if (sy0 <= 1 && sy1 >= 1) lo |= xzBits << 16;
            if (sy0 <= 2 && sy1 >= 2) hi |= xzBits;
            if (sy1 === 3) hi |= xzBits << 16;
            subMasksLo[idx] = lo;
            subMasksHi[idx] = hi;
          }
        }
      }
    }
  }

  private markChunkDirtyUnchecked(cx: number, cy: number, cz: number): void {
    this.markChunkDirtyByIndex(this.chunkIndexOf(cx, cy, cz));
  }

  private markChunkDirtyByIndex(idx: number): void {
    if (this.dirtyChunks[idx] === 0) {
      this.dirtyChunks[idx] = 1;
      this.dirtyList[this.dirtyChunkTotal] = idx;
      this.dirtyChunkTotal += 1;
    }
  }
}
