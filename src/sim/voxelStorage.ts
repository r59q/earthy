import { MaterialId } from "./materials.ts";

export const CHUNK_EMPTY = 0;
export const CHUNK_UNIFORM = 1;
export const CHUNK_DENSE = 2;

export interface VoxelChunkSnapshotEntry {
  readonly chunkIndex: number;
  readonly state: number;
  readonly uniformMaterial: MaterialId;
  readonly cells: Uint8Array | null;
  readonly shades: Uint8Array | null;
}

export interface VoxelWorldSnapshot {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly chunkSize: number;
  readonly gridParticles: number;
  readonly entries: readonly VoxelChunkSnapshotEntry[];
}

/**
 * Sparse 3D chunk-backed voxel storage supporting empty chunks (0 bytes),
 * uniform solid chunks (0 bytes, e.g. deep bedrock interiors), dense per-chunk
 * flat `Uint8Array` buffers, and lazy per-chunk `updatedAt` tick-stamp buffers.
 *
 * Uses power-of-2 bitshift addressing when `chunkSize` is a power of 2 (8, 16, 32)
 * with an exact integer-division fallback for arbitrary chunk sizes.
 */
export class VoxelChunkStorage {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly chunkSize: number;
  readonly chunksX: number;
  readonly chunksY: number;
  readonly chunksZ: number;
  readonly chunkCount: number;
  readonly chunkArea: number;
  readonly chunkVolume: number;

  readonly isPow2: boolean;
  readonly csShift: number;
  readonly csMask: number;

  readonly states: Uint8Array;
  readonly uniformMaterials: Uint8Array;
  readonly solidCounts: Uint32Array;
  readonly cells: (Uint8Array | null)[];
  readonly shades: (Uint8Array | null)[];
  readonly updatedAt: (Uint16Array | null)[];

  private readonly allocatedUpdatedAt: number[] = [];
  private readonly freeBufferPool: Uint8Array[] = [];
  private static readonly MAX_POOLED_BUFFERS = 64;

  constructor(width: number, height: number, depth: number, chunkSize: number) {
    this.width = width;
    this.height = height;
    this.depth = depth;
    this.chunkSize = chunkSize;
    this.chunksX = Math.ceil(width / chunkSize);
    this.chunksY = Math.ceil(height / chunkSize);
    this.chunksZ = Math.ceil(depth / chunkSize);
    this.chunkCount = this.chunksX * this.chunksY * this.chunksZ;
    this.chunkArea = chunkSize * chunkSize;
    this.chunkVolume = this.chunkArea * chunkSize;

    this.isPow2 = (chunkSize & (chunkSize - 1)) === 0;
    this.csShift = this.isPow2 ? Math.clz32(chunkSize) ^ 31 : 0;
    this.csMask = chunkSize - 1;

    this.states = new Uint8Array(this.chunkCount);
    this.uniformMaterials = new Uint8Array(this.chunkCount);
    this.solidCounts = new Uint32Array(this.chunkCount);
    this.cells = new Array<Uint8Array | null>(this.chunkCount).fill(null);
    this.shades = new Array<Uint8Array | null>(this.chunkCount).fill(null);
    this.updatedAt = new Array<Uint16Array | null>(this.chunkCount).fill(null);
  }

  chunkIndexOf(cx: number, cy: number, cz: number): number {
    return (cy * this.chunksZ + cz) * this.chunksX + cx;
  }

  chunkIndexForVoxel(x: number, y: number, z: number): number {
    if (this.isPow2) {
      const s = this.csShift;
      return (((y >> s) * this.chunksZ + (z >> s)) * this.chunksX + (x >> s)) | 0;
    }
    const cs = this.chunkSize;
    const cx = Math.floor(x / cs);
    const cy = Math.floor(y / cs);
    const cz = Math.floor(z / cs);
    return (cy * this.chunksZ + cz) * this.chunksX + cx;
  }

  localIndexForVoxel(x: number, y: number, z: number): number {
    if (this.isPow2) {
      const m = this.csMask;
      const s = this.csShift;
      return ((((y & m) << s) | (z & m)) << s) | (x & m);
    }
    const cs = this.chunkSize;
    const lx = x % cs;
    const ly = y % cs;
    const lz = z % cs;
    return (ly * cs + lz) * cs + lx;
  }

  /** Number of in-bounds voxels contained inside chunk `(cx, cy, cz)`. */
  getInBoundsChunkVolume(cx: number, cy: number, cz: number): number {
    const cs = this.chunkSize;
    const dx = Math.min(this.width, (cx + 1) * cs) - cx * cs;
    const dy = Math.min(this.height, (cy + 1) * cs) - cy * cs;
    const dz = Math.min(this.depth, (cz + 1) * cs) - cz * cs;
    return Math.max(0, dx) * Math.max(0, dy) * Math.max(0, dz);
  }

  /** Fast unchecked read for in-bounds `(x, y, z)`. */
  getCellUnchecked(x: number, y: number, z: number): MaterialId {
    const chunkIdx = this.chunkIndexForVoxel(x, y, z);
    const state = this.states[chunkIdx] ?? CHUNK_EMPTY;
    if (state === CHUNK_EMPTY) {
      return MaterialId.Empty;
    }
    if (state === CHUNK_UNIFORM) {
      return (this.uniformMaterials[chunkIdx] ?? MaterialId.Empty) as MaterialId;
    }
    const buf = this.cells[chunkIdx];
    return (
      buf ? (buf[this.localIndexForVoxel(x, y, z)] ?? MaterialId.Empty) : MaterialId.Empty
    ) as MaterialId;
  }

  /** Fast unchecked shade read for in-bounds `(x, y, z)`. */
  getShadeUnchecked(x: number, y: number, z: number): number {
    const chunkIdx = this.chunkIndexForVoxel(x, y, z);
    if ((this.states[chunkIdx] ?? CHUNK_EMPTY) !== CHUNK_DENSE) {
      return 0;
    }
    const buf = this.shades[chunkIdx];
    return buf ? (buf[this.localIndexForVoxel(x, y, z)] ?? 0) : 0;
  }

  /** Fast unchecked tick-stamp read for in-bounds `(x, y, z)`. */
  getUpdatedAtUnchecked(x: number, y: number, z: number): number {
    const chunkIdx = this.chunkIndexForVoxel(x, y, z);
    const buf = this.updatedAt[chunkIdx];
    return buf ? (buf[this.localIndexForVoxel(x, y, z)] ?? 0) : 0;
  }

  /** Lazily allocate and return the `updatedAt` buffer for `chunkIdx`. */
  ensureUpdatedAtChunk(chunkIdx: number): Uint16Array {
    let buf = this.updatedAt[chunkIdx];
    if (!buf) {
      buf = new Uint16Array(this.chunkVolume);
      this.updatedAt[chunkIdx] = buf;
      this.allocatedUpdatedAt.push(chunkIdx);
    }
    return buf;
  }

  /** Stamp `(x, y, z)` in its chunk's lazy `updatedAt` buffer. */
  setUpdatedAtUnchecked(x: number, y: number, z: number, stamp: number): void {
    const chunkIdx = this.chunkIndexForVoxel(x, y, z);
    const buf = this.ensureUpdatedAtChunk(chunkIdx);
    buf[this.localIndexForVoxel(x, y, z)] = stamp;
  }

  private acquireBuffer(zeroFill: boolean): Uint8Array {
    const pooled = this.freeBufferPool.pop();
    if (pooled) {
      if (zeroFill) {
        pooled.fill(0);
      }
      return pooled;
    }
    return new Uint8Array(this.chunkVolume);
  }

  private releaseChunkBuffers(chunkIdx: number): void {
    const cellsBuf = this.cells[chunkIdx];
    if (cellsBuf) {
      this.cells[chunkIdx] = null;
      if (this.freeBufferPool.length < VoxelChunkStorage.MAX_POOLED_BUFFERS) {
        this.freeBufferPool.push(cellsBuf);
      }
    }
    const shadesBuf = this.shades[chunkIdx];
    if (shadesBuf) {
      this.shades[chunkIdx] = null;
      if (this.freeBufferPool.length < VoxelChunkStorage.MAX_POOLED_BUFFERS) {
        this.freeBufferPool.push(shadesBuf);
      }
    }
  }

  /** Ensure chunk `(cx, cy, cz)` is in `CHUNK_DENSE` state (reusing pooled buffers when available). */
  ensureDenseChunk(cx: number, cy: number, cz: number, chunkIdx: number): void {
    const state = this.states[chunkIdx] ?? CHUNK_EMPTY;
    if (state === CHUNK_DENSE) {
      return;
    }

    let cellsBuf: Uint8Array;
    const shadesBuf = this.acquireBuffer(true);

    if (state === CHUNK_UNIFORM) {
      const mat = (this.uniformMaterials[chunkIdx] ?? MaterialId.Empty) as MaterialId;
      const cs = this.chunkSize;
      const minX = cx * cs;
      const minY = cy * cs;
      const minZ = cz * cs;
      const spanX = Math.min(this.width, minX + cs) - minX;
      const spanY = Math.min(this.height, minY + cs) - minY;
      const spanZ = Math.min(this.depth, minZ + cs) - minZ;

      if (spanX === cs && spanY === cs && spanZ === cs) {
        cellsBuf = this.acquireBuffer(false);
        cellsBuf.fill(mat);
      } else {
        cellsBuf = this.acquireBuffer(true);
        for (let ly = 0; ly < spanY; ly += 1) {
          const yOff = ly * this.chunkArea;
          for (let lz = 0; lz < spanZ; lz += 1) {
            const rowOff = yOff + lz * cs;
            cellsBuf.fill(mat, rowOff, rowOff + spanX);
          }
        }
      }
      this.uniformMaterials[chunkIdx] = MaterialId.Empty;
    } else {
      cellsBuf = this.acquireBuffer(true);
    }

    this.cells[chunkIdx] = cellsBuf;
    this.shades[chunkIdx] = shadesBuf;
    this.states[chunkIdx] = CHUNK_DENSE;
  }

  /**
   * Release dense buffers for a chunk whose `solidCounts[chunkIdx]` has reached zero,
   * returning buffers to the bounded free-list pool.
   */
  collapseIfEmpty(chunkIdx: number): void {
    if ((this.solidCounts[chunkIdx] ?? 0) === 0 && this.states[chunkIdx] !== CHUNK_EMPTY) {
      this.states[chunkIdx] = CHUNK_EMPTY;
      this.uniformMaterials[chunkIdx] = MaterialId.Empty;
      this.releaseChunkBuffers(chunkIdx);
    }
  }

  /**
   * Mark an entire chunk `(cx, cy, cz)` as uniform solid `material` in O(1),
   * releasing any previously allocated dense buffers for that chunk.
   * Returns the net change in solid (non-empty) voxel count.
   */
  setUniformChunk(cx: number, cy: number, cz: number, material: MaterialId): number {
    const chunkIdx = this.chunkIndexOf(cx, cy, cz);
    const prevSolid = this.solidCounts[chunkIdx] ?? 0;
    if (material === MaterialId.Empty) {
      this.states[chunkIdx] = CHUNK_EMPTY;
      this.uniformMaterials[chunkIdx] = MaterialId.Empty;
      this.solidCounts[chunkIdx] = 0;
      this.releaseChunkBuffers(chunkIdx);
      return -prevSolid;
    }

    const vol = this.getInBoundsChunkVolume(cx, cy, cz);
    this.states[chunkIdx] = CHUNK_UNIFORM;
    this.uniformMaterials[chunkIdx] = material;
    this.solidCounts[chunkIdx] = vol;
    this.releaseChunkBuffers(chunkIdx);
    return vol - prevSolid;
  }

  /** Zero all allocated `updatedAt` buffers (called on 16-bit tick-stamp wraparound). */
  clearUpdatedAt(): void {
    for (let i = 0; i < this.allocatedUpdatedAt.length; i += 1) {
      const idx = this.allocatedUpdatedAt[i];
      if (idx !== undefined) {
        this.updatedAt[idx]?.fill(0);
      }
    }
  }

  /** Reset all chunk data and release all allocated buffers in O(chunks). */
  clear(): void {
    this.states.fill(CHUNK_EMPTY);
    this.uniformMaterials.fill(MaterialId.Empty);
    this.solidCounts.fill(0);
    this.cells.fill(null);
    this.shades.fill(null);
    for (let i = 0; i < this.allocatedUpdatedAt.length; i += 1) {
      const idx = this.allocatedUpdatedAt[i];
      if (idx !== undefined) {
        this.updatedAt[idx] = null;
      }
    }
    this.allocatedUpdatedAt.length = 0;
    this.freeBufferPool.length = 0;
  }

  /** Count occurrences of `material` across all chunks in O(allocated chunks). */
  countMaterial(material: MaterialId): number {
    if (material === MaterialId.Empty) {
      let solid = 0;
      for (let i = 0; i < this.chunkCount; i += 1) {
        solid += this.solidCounts[i] ?? 0;
      }
      return this.width * this.height * this.depth - solid;
    }

    let count = 0;
    for (let c = 0; c < this.chunkCount; c += 1) {
      const state = this.states[c] ?? CHUNK_EMPTY;
      if (state === CHUNK_EMPTY) {
        continue;
      }
      if (state === CHUNK_UNIFORM) {
        if (this.uniformMaterials[c] === material) {
          count += this.solidCounts[c] ?? 0;
        }
        continue;
      }
      const buf = this.cells[c];
      if (!buf) continue;
      for (let i = 0; i < buf.length; i += 1) {
        if (buf[i] === material) {
          count += 1;
        }
      }
    }
    return count;
  }

  /** Capture a compact deterministic snapshot of all non-empty chunks. */
  snapshot(gridParticles: number): VoxelWorldSnapshot {
    const entries: VoxelChunkSnapshotEntry[] = [];
    for (let c = 0; c < this.chunkCount; c += 1) {
      const state = this.states[c] ?? CHUNK_EMPTY;
      if (state === CHUNK_EMPTY) {
        continue;
      }
      if (state === CHUNK_UNIFORM) {
        entries.push({
          chunkIndex: c,
          state,
          uniformMaterial: (this.uniformMaterials[c] ?? MaterialId.Empty) as MaterialId,
          cells: null,
          shades: null,
        });
      } else {
        entries.push({
          chunkIndex: c,
          state,
          uniformMaterial: MaterialId.Empty,
          cells: (this.cells[c] as Uint8Array).slice(),
          shades: (this.shades[c] as Uint8Array).slice(),
        });
      }
    }
    return {
      width: this.width,
      height: this.height,
      depth: this.depth,
      chunkSize: this.chunkSize,
      gridParticles,
      entries,
    };
  }

  /** Compare this storage against a previously captured snapshot (optionally checking shades). */
  matchesSnapshot(snapshot: VoxelWorldSnapshot, includeShades = true): boolean {
    if (
      this.width !== snapshot.width ||
      this.height !== snapshot.height ||
      this.depth !== snapshot.depth ||
      this.chunkSize !== snapshot.chunkSize
    ) {
      return false;
    }

    let entryIdx = 0;
    const entries = snapshot.entries;
    for (let c = 0; c < this.chunkCount; c += 1) {
      const state = this.states[c] ?? CHUNK_EMPTY;
      const entry = entryIdx < entries.length ? entries[entryIdx] : undefined;
      if (entry && entry.chunkIndex === c) {
        entryIdx += 1;
        if (!this.chunkMatchesEntry(c, state, entry, includeShades)) {
          return false;
        }
      } else if (state !== CHUNK_EMPTY) {
        return false;
      }
    }
    return entryIdx === entries.length;
  }

  /** Compare this storage voxel-for-voxel against another `VoxelChunkStorage` of identical dimensions. */
  matchesStorage(other: VoxelChunkStorage, includeShades = true): boolean {
    if (
      this.width !== other.width ||
      this.height !== other.height ||
      this.depth !== other.depth ||
      this.chunkSize !== other.chunkSize
    ) {
      return false;
    }

    for (let c = 0; c < this.chunkCount; c += 1) {
      const sA = this.states[c] ?? CHUNK_EMPTY;
      const sB = other.states[c] ?? CHUNK_EMPTY;
      if (sA === CHUNK_EMPTY && sB === CHUNK_EMPTY) {
        continue;
      }
      if (sA === CHUNK_EMPTY || sB === CHUNK_EMPTY) {
        return false;
      }
      if (sA === CHUNK_UNIFORM && sB === CHUNK_UNIFORM) {
        if (this.uniformMaterials[c] !== other.uniformMaterials[c]) {
          return false;
        }
        continue;
      }
      if (sA === CHUNK_DENSE && sB === CHUNK_DENSE) {
        if (!bytesEqual(this.cells[c] as Uint8Array, other.cells[c] as Uint8Array)) {
          return false;
        }
        if (
          includeShades &&
          !bytesEqual(this.shades[c] as Uint8Array, other.shades[c] as Uint8Array)
        ) {
          return false;
        }
        continue;
      }
      // One uniform, one dense: compare against uniform value across in-bounds voxels.
      const uniformMat = (
        sA === CHUNK_UNIFORM ? this.uniformMaterials[c] : other.uniformMaterials[c]
      ) as MaterialId;
      const denseCells = (sA === CHUNK_DENSE ? this.cells[c] : other.cells[c]) as Uint8Array;
      const denseShades = (sA === CHUNK_DENSE ? this.shades[c] : other.shades[c]) as Uint8Array;
      if (!this.denseMatchesUniform(c, denseCells, denseShades, uniformMat, includeShades)) {
        return false;
      }
    }
    return true;
  }

  private chunkMatchesEntry(
    chunkIdx: number,
    state: number,
    entry: VoxelChunkSnapshotEntry,
    includeShades: boolean,
  ): boolean {
    if (state === CHUNK_EMPTY) {
      return false;
    }
    if (state === CHUNK_UNIFORM && entry.state === CHUNK_UNIFORM) {
      return this.uniformMaterials[chunkIdx] === entry.uniformMaterial;
    }
    if (state === CHUNK_DENSE && entry.state === CHUNK_DENSE) {
      if (!bytesEqual(this.cells[chunkIdx] as Uint8Array, entry.cells as Uint8Array)) {
        return false;
      }
      if (
        includeShades &&
        !bytesEqual(this.shades[chunkIdx] as Uint8Array, entry.shades as Uint8Array)
      ) {
        return false;
      }
      return true;
    }
    const uniformMat =
      state === CHUNK_UNIFORM
        ? ((this.uniformMaterials[chunkIdx] ?? MaterialId.Empty) as MaterialId)
        : entry.uniformMaterial;
    const denseCells = (state === CHUNK_DENSE ? this.cells[chunkIdx] : entry.cells) as Uint8Array;
    const denseShades = (
      state === CHUNK_DENSE ? this.shades[chunkIdx] : entry.shades
    ) as Uint8Array;
    return this.denseMatchesUniform(chunkIdx, denseCells, denseShades, uniformMat, includeShades);
  }

  private denseMatchesUniform(
    chunkIdx: number,
    denseCells: Uint8Array,
    denseShades: Uint8Array,
    uniformMat: MaterialId,
    includeShades: boolean,
  ): boolean {
    const layerStride = this.chunksX * this.chunksZ;
    const cy = Math.floor(chunkIdx / layerStride);
    const rem = chunkIdx - cy * layerStride;
    const cz = Math.floor(rem / this.chunksX);
    const cx = rem - cz * this.chunksX;
    const cs = this.chunkSize;
    const spanX = Math.min(this.width, (cx + 1) * cs) - cx * cs;
    const spanY = Math.min(this.height, (cy + 1) * cs) - cy * cs;
    const spanZ = Math.min(this.depth, (cz + 1) * cs) - cz * cs;

    for (let ly = 0; ly < spanY; ly += 1) {
      const yOff = ly * this.chunkArea;
      for (let lz = 0; lz < spanZ; lz += 1) {
        const rowOff = yOff + lz * cs;
        for (let lx = 0; lx < spanX; lx += 1) {
          const i = rowOff + lx;
          if (denseCells[i] !== uniformMat) {
            return false;
          }
          if (includeShades && denseShades[i] !== 0) {
            return false;
          }
        }
      }
    }
    return true;
  }
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}
