import {
  DIAG_NEG_X_NEG_Y,
  DIAG_NEG_X_NEG_Y_NEG_Z,
  DIAG_NEG_X_NEG_Y_POS_Z,
  DIAG_NEG_X_NEG_Z,
  DIAG_NEG_X_POS_Y,
  DIAG_NEG_X_POS_Y_NEG_Z,
  DIAG_NEG_X_POS_Y_POS_Z,
  DIAG_NEG_X_POS_Z,
  DIAG_NEG_Y_NEG_Z,
  DIAG_NEG_Y_POS_Z,
  DIAG_POS_X_NEG_Y,
  DIAG_POS_X_NEG_Y_NEG_Z,
  DIAG_POS_X_NEG_Y_POS_Z,
  DIAG_POS_X_NEG_Z,
  DIAG_POS_X_POS_Y,
  DIAG_POS_X_POS_Y_NEG_Z,
  DIAG_POS_X_POS_Y_POS_Z,
  DIAG_POS_X_POS_Z,
  DIAG_POS_Y_NEG_Z,
  DIAG_POS_Y_POS_Z,
} from "../sim/voxelChunks.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";

export interface ChunkRebuildSyncOptions {
  /** Maximum dirty chunks to rebuild in this sync call (omit or `<= 0` for unbounded). */
  readonly maxRebuilds?: number;
  /** Optional world-space focus X coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusX?: number;
  /** Optional world-space focus Y coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusY?: number;
  /** Optional world-space focus Z coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusZ?: number;
}

/**
 * Tracks dirty chunks between frames, expands exact edge/corner diagonal AO neighbors recorded
 * by {@link VoxelChunkTracker} (with zero false-positive diagonal rebuilds), optionally budgets
 * per-frame rebuilds prioritized by distance to a focus point, and invokes a caller-supplied
 * rebuild callback with zero steady-state heap allocations.
 */
export class ChunkRebuildQueue {
  private trackedWorld: VoxelWorld | null = null;
  private chunksX = 0;
  private chunksY = 0;
  private chunksZ = 0;
  private chunkCount = 0;

  private pendingMask: Uint8Array = new Uint8Array(0);
  private pendingList: Int32Array = new Int32Array(0);
  private pendingDistSq: Float32Array = new Float32Array(0);
  private pendingCount = 0;
  private lastRebuilt = 0;
  private totalRebuilt = 0;

  private readonly collectDirtyChunk = (
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
    diagonalMask: number,
  ): void => {
    this.enqueueIndex(chunkIndex);
    if (diagonalMask === 0) {
      return;
    }

    // XY edge diagonals
    if ((diagonalMask & DIAG_NEG_X_NEG_Y) !== 0) this.enqueueCoord(cx - 1, cy - 1, cz);
    if ((diagonalMask & DIAG_POS_X_NEG_Y) !== 0) this.enqueueCoord(cx + 1, cy - 1, cz);
    if ((diagonalMask & DIAG_NEG_X_POS_Y) !== 0) this.enqueueCoord(cx - 1, cy + 1, cz);
    if ((diagonalMask & DIAG_POS_X_POS_Y) !== 0) this.enqueueCoord(cx + 1, cy + 1, cz);

    // XZ edge diagonals
    if ((diagonalMask & DIAG_NEG_X_NEG_Z) !== 0) this.enqueueCoord(cx - 1, cy, cz - 1);
    if ((diagonalMask & DIAG_POS_X_NEG_Z) !== 0) this.enqueueCoord(cx + 1, cy, cz - 1);
    if ((diagonalMask & DIAG_NEG_X_POS_Z) !== 0) this.enqueueCoord(cx - 1, cy, cz + 1);
    if ((diagonalMask & DIAG_POS_X_POS_Z) !== 0) this.enqueueCoord(cx + 1, cy, cz + 1);

    // YZ edge diagonals
    if ((diagonalMask & DIAG_NEG_Y_NEG_Z) !== 0) this.enqueueCoord(cx, cy - 1, cz - 1);
    if ((diagonalMask & DIAG_POS_Y_NEG_Z) !== 0) this.enqueueCoord(cx, cy + 1, cz - 1);
    if ((diagonalMask & DIAG_NEG_Y_POS_Z) !== 0) this.enqueueCoord(cx, cy - 1, cz + 1);
    if ((diagonalMask & DIAG_POS_Y_POS_Z) !== 0) this.enqueueCoord(cx, cy + 1, cz + 1);

    // XYZ 3D corner diagonals
    if ((diagonalMask & DIAG_NEG_X_NEG_Y_NEG_Z) !== 0) this.enqueueCoord(cx - 1, cy - 1, cz - 1);
    if ((diagonalMask & DIAG_POS_X_NEG_Y_NEG_Z) !== 0) this.enqueueCoord(cx + 1, cy - 1, cz - 1);
    if ((diagonalMask & DIAG_NEG_X_POS_Y_NEG_Z) !== 0) this.enqueueCoord(cx - 1, cy + 1, cz - 1);
    if ((diagonalMask & DIAG_POS_X_POS_Y_NEG_Z) !== 0) this.enqueueCoord(cx + 1, cy + 1, cz - 1);
    if ((diagonalMask & DIAG_NEG_X_NEG_Y_POS_Z) !== 0) this.enqueueCoord(cx - 1, cy - 1, cz + 1);
    if ((diagonalMask & DIAG_POS_X_NEG_Y_POS_Z) !== 0) this.enqueueCoord(cx + 1, cy - 1, cz + 1);
    if ((diagonalMask & DIAG_NEG_X_POS_Y_POS_Z) !== 0) this.enqueueCoord(cx - 1, cy + 1, cz + 1);
    if ((diagonalMask & DIAG_POS_X_POS_Y_POS_Z) !== 0) this.enqueueCoord(cx + 1, cy + 1, cz + 1);
  };

  private enqueueIndex(chunkIndex: number): void {
    if (this.pendingMask[chunkIndex] === 0) {
      this.pendingMask[chunkIndex] = 1;
      this.pendingList[this.pendingCount] = chunkIndex;
      this.pendingCount += 1;
    }
  }

  private enqueueCoord(nx: number, ny: number, nz: number): void {
    const nIdx = (ny * this.chunksZ + nz) * this.chunksX + nx;
    this.enqueueIndex(nIdx);
  }

  get lastRebuiltCount(): number {
    return this.lastRebuilt;
  }

  get totalRebuiltCount(): number {
    return this.totalRebuilt;
  }

  /** Number of dirty chunks still queued for subsequent budgeted sync calls. */
  get pendingChunkCount(): number {
    return this.pendingCount;
  }

  reset(): void {
    this.trackedWorld = null;
    this.pendingCount = 0;
    this.lastRebuilt = 0;
  }

  /**
   * Collect dirty chunks and invoke `onRebuild` for up to `options.maxRebuilds` chunks
   * (or all dirty chunks when `maxRebuilds` is omitted). Returns the number of chunks rebuilt
   * with zero steady-state heap allocations.
   */
  sync(
    world: VoxelWorld,
    onRebuild: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
    options?: ChunkRebuildSyncOptions,
  ): number {
    const needsFullBuild =
      this.trackedWorld !== world ||
      this.chunksX !== world.chunksX ||
      this.chunksY !== world.chunksY ||
      this.chunksZ !== world.chunksZ;

    if (needsFullBuild) {
      this.trackedWorld = world;
      this.chunksX = world.chunksX;
      this.chunksY = world.chunksY;
      this.chunksZ = world.chunksZ;
      this.chunkCount = world.chunkCount;
      this.pendingCount = 0;

      if (this.pendingMask.length < this.chunkCount) {
        this.pendingMask = new Uint8Array(this.chunkCount);
        this.pendingList = new Int32Array(this.chunkCount);
        this.pendingDistSq = new Float32Array(this.chunkCount);
      } else {
        this.pendingMask.fill(0, 0, this.chunkCount);
      }

      world.clearDirtyChunks();

      let idx = 0;
      for (let cy = 0; cy < this.chunksY; cy += 1) {
        for (let cz = 0; cz < this.chunksZ; cz += 1) {
          for (let cx = 0; cx < this.chunksX; cx += 1) {
            onRebuild(cx, cy, cz, idx);
            idx += 1;
          }
        }
      }

      this.lastRebuilt = this.chunkCount;
      this.totalRebuilt += this.chunkCount;
      return this.chunkCount;
    }

    if (world.dirtyChunkCount > 0) {
      world.consumeDirtyChunks(this.collectDirtyChunk);
    }

    const totalPending = this.pendingCount;
    if (totalPending === 0) {
      this.lastRebuilt = 0;
      return 0;
    }

    const maxRebuilds = options?.maxRebuilds ?? 0;
    const limit = maxRebuilds > 0 && maxRebuilds < totalPending ? maxRebuilds : totalPending;

    const cxCount = this.chunksX;
    const layerStride = cxCount * this.chunksZ;
    const pendingMask = this.pendingMask;
    const pendingList = this.pendingList;

    if (limit < totalPending && options?.focusX !== undefined) {
      const fx = options.focusX;
      const fy = options.focusY ?? 0;
      const fz = options.focusZ ?? 0;
      const cs = world.chunkSize;
      const half = cs * 0.5;
      const distSq = this.pendingDistSq;

      for (let i = 0; i < totalPending; i += 1) {
        const idx = pendingList[i] ?? 0;
        const cy = Math.floor(idx / layerStride);
        const rem = idx - cy * layerStride;
        const cz = Math.floor(rem / cxCount);
        const cx = rem - cz * cxCount;
        const dx = cx * cs + half - fx;
        const dy = cy * cs + half - fy;
        const dz = cz * cs + half - fz;
        distSq[i] = dx * dx + dy * dy + dz * dz;
      }

      // Partial selection of the `limit` closest chunks to the focus point (zero allocation).
      for (let i = 0; i < limit; i += 1) {
        let best = i;
        let bestD = distSq[i] ?? Number.POSITIVE_INFINITY;
        for (let j = i + 1; j < totalPending; j += 1) {
          const d = distSq[j] ?? Number.POSITIVE_INFINITY;
          if (d < bestD) {
            bestD = d;
            best = j;
          }
        }
        if (best !== i) {
          const tmpIdx = pendingList[i] ?? 0;
          pendingList[i] = pendingList[best] ?? 0;
          pendingList[best] = tmpIdx;
          distSq[best] = distSq[i] ?? 0;
          distSq[i] = bestD;
        }
      }
    }

    for (let i = 0; i < limit; i += 1) {
      const idx = pendingList[i] ?? 0;
      pendingMask[idx] = 0;
      const cy = Math.floor(idx / layerStride);
      const rem = idx - cy * layerStride;
      const cz = Math.floor(rem / cxCount);
      const cx = rem - cz * cxCount;
      onRebuild(cx, cy, cz, idx);
    }

    if (limit < totalPending) {
      pendingList.copyWithin(0, limit, totalPending);
      this.pendingCount = totalPending - limit;
    } else {
      this.pendingCount = 0;
    }

    this.lastRebuilt = limit;
    this.totalRebuilt += limit;
    return limit;
  }
}
