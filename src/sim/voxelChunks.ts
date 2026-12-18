export interface ChunkBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
  readonly minZ: number;
  readonly maxZ: number;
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

  private activeChunks: Uint8Array;
  private nextActiveChunks: Uint8Array;
  private activeLayerCounts: Uint16Array;
  private nextActiveLayerCounts: Uint16Array;
  private activeChunkTotal = 0;
  private nextActiveChunkTotal = 0;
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
    this.activeChunks = new Uint8Array(this.chunkCount);
    this.nextActiveChunks = new Uint8Array(this.chunkCount);
    this.activeLayerCounts = new Uint16Array(this.chunksY);
    this.nextActiveLayerCounts = new Uint16Array(this.chunksY);
  }

  get dirtyChunkCount(): number {
    return this.dirtyChunkTotal;
  }

  get activeChunkCount(): number {
    return this.activeChunkTotal;
  }

  get lastStepVisitedChunks(): number {
    return this.lastStepVisitedChunkCount;
  }

  /** Read-only view of the current tick's active chunk bitmap (used by cellular sweeps). */
  get currentActiveChunks(): Uint8Array {
    return this.activeChunks;
  }

  /** Read-only view of the current tick's active chunk count per `cy` layer. */
  get currentActiveLayerCounts(): Uint16Array {
    return this.activeLayerCounts;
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
    return this.activeChunks[this.chunkIndexOf(cx, cy, cz)] !== 0;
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

  /** Wake chunks in the current-tick active set around `(x, y, z)`. */
  wakeCurrentForVoxel(x: number, y: number, z: number, horizontalMargin: number): void {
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

    for (let ny = minCy; ny <= maxCy; ny += 1) {
      for (let nz = minCz; nz <= maxCz; nz += 1) {
        const rowBase = (ny * this.chunksZ + nz) * this.chunksX;
        for (let nx = minCx; nx <= maxCx; nx += 1) {
          const idx = rowBase + nx;
          if (this.activeChunks[idx] === 0) {
            this.activeChunks[idx] = 1;
            this.activeLayerCounts[ny] = (this.activeLayerCounts[ny] ?? 0) + 1;
            this.activeChunkTotal += 1;
          }
        }
      }
    }
  }

  /** Wake chunks in the next-tick active set around `(x, y, z)`. */
  wakeNextForVoxel(x: number, y: number, z: number, horizontalMargin: number): void {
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

    for (let ny = minCy; ny <= maxCy; ny += 1) {
      for (let nz = minCz; nz <= maxCz; nz += 1) {
        const rowBase = (ny * this.chunksZ + nz) * this.chunksX;
        for (let nx = minCx; nx <= maxCx; nx += 1) {
          const idx = rowBase + nx;
          if (this.nextActiveChunks[idx] === 0) {
            this.nextActiveChunks[idx] = 1;
            this.nextActiveLayerCounts[ny] = (this.nextActiveLayerCounts[ny] ?? 0) + 1;
            this.nextActiveChunkTotal += 1;
          }
        }
      }
    }
  }

  /** Reset visited count at the start of a simulation step. */
  beginStep(): void {
    this.lastStepVisitedChunkCount = 0;
  }

  /** Record how many active chunks were visited and swap double-buffered active sets. */
  finishCellularStep(): void {
    this.lastStepVisitedChunkCount = this.activeChunkTotal;

    const prevActive = this.activeChunks;
    this.activeChunks = this.nextActiveChunks;
    this.nextActiveChunks = prevActive;
    this.nextActiveChunks.fill(0);

    const prevLayers = this.activeLayerCounts;
    this.activeLayerCounts = this.nextActiveLayerCounts;
    this.nextActiveLayerCounts = prevLayers;
    this.nextActiveLayerCounts.fill(0);

    this.activeChunkTotal = this.nextActiveChunkTotal;
    this.nextActiveChunkTotal = 0;
  }

  /** Clear all active chunk tracking state (called on world clear). */
  resetActivity(): void {
    this.activeChunks.fill(0);
    this.nextActiveChunks.fill(0);
    this.activeLayerCounts.fill(0);
    this.nextActiveLayerCounts.fill(0);
    this.activeChunkTotal = 0;
    this.nextActiveChunkTotal = 0;
    this.lastStepVisitedChunkCount = 0;
  }

  private markChunkDirtyUnchecked(cx: number, cy: number, cz: number): void {
    const idx = this.chunkIndexOf(cx, cy, cz);
    if (this.dirtyChunks[idx] === 0) {
      this.dirtyChunks[idx] = 1;
      this.dirtyChunkTotal += 1;
    }
  }
}
