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
  /**
   * Optional wall-clock CPU budget in milliseconds for rebuilding dirty chunks this frame
   * (omit or `<= 0` for unbounded). Always rebuilds at least one chunk when pending > 0.
   */
  readonly maxTimeMs?: number;
  /** Optional world-space focus X coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusX?: number;
  /** Optional world-space focus Y coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusY?: number;
  /** Optional world-space focus Z coordinate used to prioritize nearest chunks when budgeted. */
  readonly focusZ?: number;
  /**
   * Optional world-space radius around `(focusX, focusY, focusZ)` within which dirty chunks
   * bypass `maxTimeMs` (up to `maxRebuilds`) so visible neighboring chunks always update
   * together in the same frame with zero seam cracks.
   */
  readonly focusSyncRadius?: number;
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
  private pendingRawDistSq: Float32Array = new Float32Array(0);
  private pendingAge: Uint16Array = new Uint16Array(0);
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
      this.pendingAge[chunkIndex] = 0;
      this.pendingList[this.pendingCount] = chunkIndex;
      this.pendingCount += 1;
    }
  }

  private enqueueCoord(nx: number, ny: number, nz: number): void {
    const nIdx = (ny * this.chunksZ + nz) * this.chunksX + nx;
    this.enqueueIndex(nIdx);
  }

  /** Restore dispatched work after a worker failure, merging any more recent edits. */
  retry(indices: readonly number[]): void {
    for (const index of indices) this.enqueueIndex(index);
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
        this.pendingRawDistSq = new Float32Array(this.chunkCount);
        this.pendingAge = new Uint16Array(this.chunkCount);
      } else {
        this.pendingMask.fill(0, 0, this.chunkCount);
        this.pendingAge.fill(0, 0, this.chunkCount);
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
    const maxTimeMs = options?.maxTimeMs ?? 0;
    const countLimit = maxRebuilds > 0 && maxRebuilds < totalPending ? maxRebuilds : totalPending;
    const hasTimeBudget = maxTimeMs > 0 && typeof performance !== "undefined";
    const isBudgeted = countLimit < totalPending || hasTimeBudget;

    const cxCount = this.chunksX;
    const layerStride = cxCount * this.chunksZ;
    const pendingMask = this.pendingMask;
    const pendingList = this.pendingList;
    const pendingAge = this.pendingAge;
    const distSq = this.pendingDistSq;
    const rawDistSq = this.pendingRawDistSq;
    const useFocusPriority = isBudgeted && options?.focusX !== undefined;
    const focusSyncRadius = options?.focusSyncRadius ?? 0;
    const focusSyncRadiusSq =
      useFocusPriority && focusSyncRadius > 0 ? focusSyncRadius * focusSyncRadius : 0;

    if (useFocusPriority) {
      const fx = options.focusX ?? 0;
      const fy = options.focusY ?? 0;
      const fz = options.focusZ ?? 0;
      const cs = world.chunkSize;
      const half = cs * 0.5;

      for (let i = 0; i < totalPending; i += 1) {
        const idx = pendingList[i] ?? 0;
        const cy = Math.floor(idx / layerStride);
        const rem = idx - cy * layerStride;
        const cz = Math.floor(rem / cxCount);
        const cx = rem - cz * cxCount;
        const dx = cx * cs + half - fx;
        const dy = cy * cs + half - fy;
        const dz = cz * cs + half - fz;
        const d2 = dx * dx + dy * dy + dz * dz;
        rawDistSq[i] = d2;
        const age = pendingAge[idx] ?? 0;
        // Boost chunks deferred for 2+ frames so visible neighbors cannot starve behind
        // continuously re-dirtied chunks under a moving vehicle.
        if (age >= 2) {
          const wait = age - 1;
          // A continuously changing chunk exactly at the focus has distance zero.
          // After six deferrals, let older work outrank even that chunk.
          const boosted = age >= 6 ? -age : d2 / (1 + wait * wait * 4);
          distSq[i] =
            focusSyncRadiusSq > 0 && d2 > focusSyncRadiusSq
              ? Math.max(focusSyncRadiusSq + 1, boosted)
              : boosted;
        } else {
          distSq[i] = d2;
        }
      }
    }

    const startMs = hasTimeBudget ? performance.now() : 0;
    let rebuilt = 0;

    if (useFocusPriority && totalPending > 128) {
      // Floyd O(N) in-place binary min-heapify on (pendingList, distSq, rawDistSq) followed by
      // O(K log N) pops so large dirty bursts never degrade to O(K * N) selection scans.
      let heapSize = totalPending;
      for (let start = (heapSize >>> 1) - 1; start >= 0; start -= 1) {
        siftDownPendingHeap(pendingList, distSq, rawDistSq, start, heapSize);
      }

      for (let i = 0; i < countLimit; i += 1) {
        if (hasTimeBudget && rebuilt > 0 && performance.now() - startMs >= maxTimeMs) {
          const withinSyncZone =
            focusSyncRadiusSq > 0 && (rawDistSq[0] ?? Infinity) <= focusSyncRadiusSq;
          if (!withinSyncZone) {
            break;
          }
        }

        const idx = pendingList[0] ?? 0;
        heapSize -= 1;
        if (heapSize > 0) {
          pendingList[0] = pendingList[heapSize] ?? 0;
          distSq[0] = distSq[heapSize] ?? 0;
          rawDistSq[0] = rawDistSq[heapSize] ?? 0;
          siftDownPendingHeap(pendingList, distSq, rawDistSq, 0, heapSize);
        }

        pendingMask[idx] = 0;
        pendingAge[idx] = 0;
        const cy = Math.floor(idx / layerStride);
        const rem = idx - cy * layerStride;
        const cz = Math.floor(rem / cxCount);
        const cx = rem - cz * cxCount;
        onRebuild(cx, cy, cz, idx);
        rebuilt += 1;
      }

      if (heapSize > 0) {
        for (let i = 0; i < heapSize; i += 1) {
          const idx = pendingList[i] ?? 0;
          const prevAge = pendingAge[idx] ?? 0;
          if (prevAge < 65535) {
            pendingAge[idx] = prevAge + 1;
          }
        }
        this.pendingCount = heapSize;
      } else {
        this.pendingCount = 0;
      }

      this.lastRebuilt = rebuilt;
      this.totalRebuilt += rebuilt;
      return rebuilt;
    }

    for (let i = 0; i < countLimit; i += 1) {
      if (useFocusPriority) {
        // Incremental selection of the highest-priority remaining chunk (zero allocation).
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
          const tmpRaw = rawDistSq[i] ?? 0;
          rawDistSq[i] = rawDistSq[best] ?? 0;
          rawDistSq[best] = tmpRaw;
        }
      }

      if (hasTimeBudget && rebuilt > 0 && performance.now() - startMs >= maxTimeMs) {
        const withinSyncZone =
          focusSyncRadiusSq > 0 && (rawDistSq[i] ?? Infinity) <= focusSyncRadiusSq;
        if (!withinSyncZone) {
          break;
        }
      }

      const idx = pendingList[i] ?? 0;
      pendingMask[idx] = 0;
      pendingAge[idx] = 0;
      const cy = Math.floor(idx / layerStride);
      const rem = idx - cy * layerStride;
      const cz = Math.floor(rem / cxCount);
      const cx = rem - cz * cxCount;
      onRebuild(cx, cy, cz, idx);
      rebuilt += 1;
    }

    if (rebuilt < totalPending) {
      for (let i = rebuilt; i < totalPending; i += 1) {
        const idx = pendingList[i] ?? 0;
        const prevAge = pendingAge[idx] ?? 0;
        if (prevAge < 65535) {
          pendingAge[idx] = prevAge + 1;
        }
      }
      pendingList.copyWithin(0, rebuilt, totalPending);
      this.pendingCount = totalPending - rebuilt;
    } else {
      this.pendingCount = 0;
    }

    this.lastRebuilt = rebuilt;
    this.totalRebuilt += rebuilt;
    return rebuilt;
  }
}

function siftDownPendingHeap(
  pendingList: Int32Array,
  distSq: Float32Array,
  rawDistSq: Float32Array,
  root: number,
  heapSize: number,
): void {
  const rootIdx = pendingList[root] ?? 0;
  const rootD = distSq[root] ?? Number.POSITIVE_INFINITY;
  const rootRaw = rawDistSq[root] ?? Number.POSITIVE_INFINITY;
  let pos = root;
  const half = heapSize >>> 1;
  while (pos < half) {
    let child = (pos << 1) + 1;
    let childD = distSq[child] ?? Number.POSITIVE_INFINITY;
    const right = child + 1;
    if (right < heapSize) {
      const rightD = distSq[right] ?? Number.POSITIVE_INFINITY;
      if (rightD < childD) {
        child = right;
        childD = rightD;
      }
    }
    if (rootD <= childD) {
      break;
    }
    pendingList[pos] = pendingList[child] ?? 0;
    distSq[pos] = childD;
    rawDistSq[pos] = rawDistSq[child] ?? 0;
    pos = child;
  }
  pendingList[pos] = rootIdx;
  distSq[pos] = rootD;
  rawDistSq[pos] = rootRaw;
}
