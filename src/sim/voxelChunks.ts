export interface ChunkBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly minZ: number;
  readonly maxZ: number;
}

interface ChunkActivityBuffer {
  readonly chunks: Uint8Array;
  readonly layerCounts: Uint16Array;
  total: number;
}

function createActivityBuffer(chunkCount: number, chunksY: number): ChunkActivityBuffer {
  return {
    chunks: new Uint8Array(chunkCount),
    layerCounts: new Uint16Array(chunksY),
    total: 0,
  };
}

function clearActivityBuffer(buffer: ChunkActivityBuffer): void {
  if (buffer.total === 0) {
    return;
  }
  buffer.chunks.fill(0);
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

  private readonly dirtyChunks: Uint8Array;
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

    this.dirtyChunks = new Uint8Array(this.chunkCount);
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

  markChunkDirty(cx: number, cy: number, cz: number): void {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return;
    }
    const idx = this.chunkIndexOf(cx, cy, cz);
    if (this.dirtyChunks[idx] === 0) {
      this.dirtyChunks[idx] = 1;
      this.dirtyChunkTotal += 1;
    }
  }

  markAllChunksDirty(): void {
    this.dirtyChunks.fill(1);
    this.dirtyChunkTotal = this.chunkCount;
  }

  clearDirtyChunk(cx: number, cy: number, cz: number): void {
    if (!this.inChunkBounds(cx, cy, cz)) {
      return;
    }
    const idx = this.chunkIndexOf(cx, cy, cz);
    if (this.dirtyChunks[idx] !== 0) {
      this.dirtyChunks[idx] = 0;
      this.dirtyChunkTotal -= 1;
    }
  }

  clearDirtyChunks(): void {
    if (this.dirtyChunkTotal === 0) {
      return;
    }
    this.dirtyChunks.fill(0);
    this.dirtyChunkTotal = 0;
  }

  /** Visit every currently dirty chunk without allocating intermediate arrays. */
  forEachDirtyChunk(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): void {
    if (this.dirtyChunkTotal === 0) {
      return;
    }
    let idx = 0;
    for (let cy = 0; cy < this.chunksY; cy += 1) {
      for (let cz = 0; cz < this.chunksZ; cz += 1) {
        for (let cx = 0; cx < this.chunksX; cx += 1) {
          if (this.dirtyChunks[idx] !== 0) {
            callback(cx, cy, cz, idx);
          }
          idx += 1;
        }
      }
    }
  }

  /**
   * Visit and clear every currently dirty chunk in one pass (zero-allocation).
   * Returns the number of dirty chunks consumed.
   */
  consumeDirtyChunks(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): number {
    if (this.dirtyChunkTotal === 0) {
      return 0;
    }
    let consumed = 0;
    let idx = 0;
    for (let cy = 0; cy < this.chunksY; cy += 1) {
      for (let cz = 0; cz < this.chunksZ; cz += 1) {
        for (let cx = 0; cx < this.chunksX; cx += 1) {
          if (this.dirtyChunks[idx] !== 0) {
            this.dirtyChunks[idx] = 0;
            consumed += 1;
            callback(cx, cy, cz, idx);
          }
          idx += 1;
        }
      }
    }
    this.dirtyChunkTotal = 0;
    return consumed;
  }

  /** Adjust the tracked mobile voxel count for the chunk containing `(x, y, z)`. */
  adjustMobileCellCountForVoxel(x: number, y: number, z: number, delta: number): void {
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cy = Math.floor(y / cs);
    const cz = Math.floor(z / cs);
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
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cy = Math.floor(y / cs);
    const cz = Math.floor(z / cs);
    const lx = x - cx * cs;
    const ly = y - cy * cs;
    const lz = z - cz * cs;

    this.markChunkDirtyUnchecked(cx, cy, cz);

    if (lx === 0 && cx > 0) {
      this.markChunkDirtyUnchecked(cx - 1, cy, cz);
    }
    if (lx === cs - 1 && cx + 1 < this.chunksX) {
      this.markChunkDirtyUnchecked(cx + 1, cy, cz);
    }

    if (ly === 0 && cy > 0) {
      this.markChunkDirtyUnchecked(cx, cy - 1, cz);
    }
    if (ly === cs - 1 && cy + 1 < this.chunksY) {
      this.markChunkDirtyUnchecked(cx, cy + 1, cz);
    }

    if (lz === 0 && cz > 0) {
      this.markChunkDirtyUnchecked(cx, cy, cz - 1);
    }
    if (lz === cs - 1 && cz + 1 < this.chunksZ) {
      this.markChunkDirtyUnchecked(cx, cy, cz + 1);
    }
  }

  /** Mark chunks touched by the vertical voxel span `(x, yMin..yMax, z)` dirty. */
  markDirtyForColumnSpan(x: number, yMin: number, yMax: number, z: number): void {
    if (this.dirtyChunkTotal === this.chunkCount) {
      return;
    }
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cz = Math.floor(z / cs);
    const lx = x - cx * cs;
    const lz = z - cz * cs;
    const minCy = Math.floor(yMin / cs);
    const maxCy = Math.floor(yMax / cs);

    const touchLeft = lx === 0 && cx > 0;
    const touchRight = lx === cs - 1 && cx + 1 < this.chunksX;
    const touchBack = lz === 0 && cz > 0;
    const touchFront = lz === cs - 1 && cz + 1 < this.chunksZ;

    for (let cy = minCy; cy <= maxCy; cy += 1) {
      this.markChunkDirtyUnchecked(cx, cy, cz);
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
    }

    if (yMin - minCy * cs === 0 && minCy > 0) {
      this.markChunkDirtyUnchecked(cx, minCy - 1, cz);
    }
    if (yMax - maxCy * cs === cs - 1 && maxCy + 1 < this.chunksY) {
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
  ): void {
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cz = Math.floor(z / cs);
    const lx = x - cx * cs;
    const lz = z - cz * cs;
    const hMargin = Math.min(horizontalMargin, cs);

    const minCx = lx < hMargin && cx > 0 ? cx - 1 : cx;
    const maxCx = lx >= cs - hMargin && cx + 1 < this.chunksX ? cx + 1 : cx;
    const minCz = lz < hMargin && cz > 0 ? cz - 1 : cz;
    const maxCz = lz >= cs - hMargin && cz + 1 < this.chunksZ ? cz + 1 : cz;

    const cyStart = Math.floor(yMin / cs);
    const cyEnd = Math.floor(yMax / cs);
    const minCy = yMin - cyStart * cs === 0 && cyStart > 0 ? cyStart - 1 : cyStart;
    const maxCy = yMax - cyEnd * cs === cs - 1 && cyEnd + 1 < this.chunksY ? cyEnd + 1 : cyEnd;

    const buffer = this.currentActivity;
    const { chunks, layerCounts } = buffer;
    for (let ny = minCy; ny <= maxCy; ny += 1) {
      for (let nz = minCz; nz <= maxCz; nz += 1) {
        const rowBase = (ny * this.chunksZ + nz) * this.chunksX;
        for (let nx = minCx; nx <= maxCx; nx += 1) {
          const idx = rowBase + nx;
          if (chunks[idx] === 0) {
            chunks[idx] = 1;
            layerCounts[ny] = (layerCounts[ny] ?? 0) + 1;
            buffer.total += 1;
          }
        }
      }
    }
  }

  /** Wake chunks in the current-tick active set around `(x, y, z)`. */
  wakeCurrentForVoxel(x: number, y: number, z: number, horizontalMargin: number): void {
    this.wakeBufferForVoxel(this.currentActivity, x, y, z, horizontalMargin);
  }

  /** Wake chunks in the next-tick active set around `(x, y, z)`. */
  wakeNextForVoxel(x: number, y: number, z: number, horizontalMargin: number): void {
    this.wakeBufferForVoxel(this.nextActivity, x, y, z, horizontalMargin);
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

  private wakeBufferForVoxel(
    buffer: ChunkActivityBuffer,
    x: number,
    y: number,
    z: number,
    horizontalMargin: number,
  ): void {
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cy = Math.floor(y / cs);
    const cz = Math.floor(z / cs);
    const lx = x - cx * cs;
    const ly = y - cy * cs;
    const lz = z - cz * cs;
    const hMargin = Math.min(horizontalMargin, cs);

    const minCx = lx < hMargin && cx > 0 ? cx - 1 : cx;
    const maxCx = lx >= cs - hMargin && cx + 1 < this.chunksX ? cx + 1 : cx;
    const minCy = ly === 0 && cy > 0 ? cy - 1 : cy;
    const maxCy = ly === cs - 1 && cy + 1 < this.chunksY ? cy + 1 : cy;
    const minCz = lz < hMargin && cz > 0 ? cz - 1 : cz;
    const maxCz = lz >= cs - hMargin && cz + 1 < this.chunksZ ? cz + 1 : cz;

    const { chunks, layerCounts } = buffer;
    for (let ny = minCy; ny <= maxCy; ny += 1) {
      for (let nz = minCz; nz <= maxCz; nz += 1) {
        const rowBase = (ny * this.chunksZ + nz) * this.chunksX;
        for (let nx = minCx; nx <= maxCx; nx += 1) {
          const idx = rowBase + nx;
          if (chunks[idx] === 0) {
            chunks[idx] = 1;
            layerCounts[ny] = (layerCounts[ny] ?? 0) + 1;
            buffer.total += 1;
          }
        }
      }
    }
  }

  private markChunkDirtyUnchecked(cx: number, cy: number, cz: number): void {
    const idx = this.chunkIndexOf(cx, cy, cz);
    if (this.dirtyChunks[idx] === 0) {
      this.dirtyChunks[idx] = 1;
      this.dirtyChunkTotal += 1;
    }
  }
}
