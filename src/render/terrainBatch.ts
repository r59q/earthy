import { MaterialId } from "../sim/materials.ts";
import { CHUNK_DENSE, CHUNK_EMPTY, CHUNK_UNIFORM, VoxelChunkStorage } from "../sim/voxelStorage.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import type { TerrainStyle } from "./voxelChunkGpuStore.ts";
import { ChunkMeshScratch, type LayerMeshBuffer } from "./voxelMeshBuffers.ts";
import { type MeshWorld, meshVoxelChunk } from "./voxelMesher.ts";

export type MeshLayer = Pick<
  LayerMeshBuffer,
  | "positions"
  | "normals"
  | "colors"
  | "roughness"
  | "terrainMeta"
  | "uvs"
  | "indices"
  | "vertexCount"
  | "indexCount"
>;

export interface TerrainBatch {
  width: number;
  height: number;
  depth: number;
  chunkSize: number;
  hasLiquidVoxels: boolean;
  style: TerrainStyle;
  chunks: number[];
  /** A packed snapshot of the requested chunks and their shared sampling halo. */
  data: Uint8Array<ArrayBuffer>;
  length: number;
  recycled: ArrayBuffer[];
}

export interface TerrainResult {
  data: Uint8Array<ArrayBuffer>;
  layers: (MeshLayer | null)[];
}

// Full/empty/uniform records: [chunkIndex:u32, state:u8, uniformMaterial:u8] (+ dense cells & shades).
const HEADER = 6;
// Halo slab records for neighbor-only dense chunks: [chunkIndex:u32, state=3:u8, 0:u8, x0..z1:6*u8] (+ slab cells & shades).
const CHUNK_HALO = 3;
const HALO_HEADER = 12;
const HALO_PAD = 2;
const LIQUID_DEPTH_PAD_NEG_Y = 5;
const LIQUID_DEPTH_PAD_POS_Y = 4;
const MAX_POOLED_BUFFERS = 32;

function packSubBox(
  src: Uint8Array,
  dst: Uint8Array,
  offset: number,
  cs: number,
  chunkArea: number,
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
): number {
  const sx = x1 - x0;
  const sz = z1 - z0;
  if (sx === cs && sz === cs) {
    const start = y0 * chunkArea;
    const len = (y1 - y0) * chunkArea;
    dst.set(src.subarray(start, start + len), offset);
    return offset + len;
  }
  if (sx === cs) {
    const rowBytes = sz * cs;
    for (let y = y0; y < y1; y += 1) {
      const start = y * chunkArea + z0 * cs;
      dst.set(src.subarray(start, start + rowBytes), offset);
      offset += rowBytes;
    }
    return offset;
  }
  if (sx === 2) {
    for (let y = y0; y < y1; y += 1) {
      const yOff = y * chunkArea;
      for (let z = z0; z < z1; z += 1) {
        const s = yOff + z * cs + x0;
        dst[offset] = src[s] ?? 0;
        dst[offset + 1] = src[s + 1] ?? 0;
        offset += 2;
      }
    }
    return offset;
  }
  for (let y = y0; y < y1; y += 1) {
    const yOff = y * chunkArea;
    for (let z = z0; z < z1; z += 1) {
      const s = yOff + z * cs + x0;
      for (let x = 0; x < sx; x += 1) {
        dst[offset + x] = src[s + x] ?? 0;
      }
      offset += sx;
    }
  }
  return offset;
}

function unpackSubBox(
  src: Uint8Array,
  offset: number,
  dst: Uint8Array,
  cs: number,
  chunkArea: number,
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
): number {
  const sx = x1 - x0;
  const sz = z1 - z0;
  if (sx === cs && sz === cs) {
    const start = y0 * chunkArea;
    const len = (y1 - y0) * chunkArea;
    dst.set(src.subarray(offset, offset + len), start);
    return offset + len;
  }
  if (sx === cs) {
    const rowBytes = sz * cs;
    for (let y = y0; y < y1; y += 1) {
      const start = y * chunkArea + z0 * cs;
      dst.set(src.subarray(offset, offset + rowBytes), start);
      offset += rowBytes;
    }
    return offset;
  }
  if (sx === 2) {
    for (let y = y0; y < y1; y += 1) {
      const yOff = y * chunkArea;
      for (let z = z0; z < z1; z += 1) {
        const d = yOff + z * cs + x0;
        dst[d] = src[offset] ?? 0;
        dst[d + 1] = src[offset + 1] ?? 0;
        offset += 2;
      }
    }
    return offset;
  }
  for (let y = y0; y < y1; y += 1) {
    const yOff = y * chunkArea;
    for (let z = z0; z < z1; z += 1) {
      const d = yOff + z * cs + x0;
      for (let x = 0; x < sx; x += 1) {
        dst[d + x] = src[offset + x] ?? 0;
      }
      offset += sx;
    }
  }
  return offset;
}

/**
 * Copy each requested chunk once and pack only the minimal touching halo slabs of
 * dense neighbor-only chunks, shrinking single-chunk snapshots by >15x.
 */
export class TerrainSnapshot {
  private readonly role: Uint8Array;
  private readonly haloHead: Int32Array;
  private readonly haloVolSum: Int32Array;
  private readonly fullIndices: number[] = [];
  private readonly haloChunks: number[] = [];
  private boxNext = new Int32Array(256);
  private boxX0 = new Uint8Array(256);
  private boxY0 = new Uint8Array(256);
  private boxZ0 = new Uint8Array(256);
  private boxX1 = new Uint8Array(256);
  private boxY1 = new Uint8Array(256);
  private boxZ1 = new Uint8Array(256);
  private boxCount = 0;
  private data = new Uint8Array(0);

  constructor(world: VoxelWorld) {
    this.role = new Uint8Array(world.chunkCount);
    this.haloHead = new Int32Array(world.chunkCount).fill(-1);
    this.haloVolSum = new Int32Array(world.chunkCount);
  }

  private ensureBoxCapacity(needed: number): void {
    if (needed <= this.boxNext.length) {
      return;
    }
    let nextCap = this.boxNext.length;
    while (nextCap < needed) {
      nextCap *= 2;
    }
    const growI32 = (src: Int32Array) => {
      const dst = new Int32Array(nextCap);
      dst.set(src);
      return dst;
    };
    const growU8 = (src: Uint8Array) => {
      const dst = new Uint8Array(nextCap);
      dst.set(src);
      return dst;
    };
    this.boxNext = growI32(this.boxNext);
    this.boxX0 = growU8(this.boxX0);
    this.boxY0 = growU8(this.boxY0);
    this.boxZ0 = growU8(this.boxZ0);
    this.boxX1 = growU8(this.boxX1);
    this.boxY1 = growU8(this.boxY1);
    this.boxZ1 = growU8(this.boxZ1);
  }

  capture(
    world: VoxelWorld,
    chunks: number[],
    style: TerrainStyle,
    recycled: ArrayBuffer[],
  ): TerrainBatch {
    const { width, height, depth, chunkSize, chunksX, chunksY, chunksZ, storage, hasLiquidVoxels } =
      world;
    const stride = chunksX * chunksZ;
    const role = this.role;
    const haloHead = this.haloHead;
    const haloVolSum = this.haloVolSum;
    const fullIndices = this.fullIndices;
    const haloChunks = this.haloChunks;
    fullIndices.length = 0;
    haloChunks.length = 0;
    this.boxCount = 0;

    const states = storage.states;
    const cellsArr = storage.cells;
    const shadesArr = storage.shades;
    const uniformMaterials = storage.uniformMaterials;
    const chunkVolume = storage.chunkVolume;
    const chunkArea = storage.chunkArea;
    const halfVolume = chunkVolume >>> 1;
    const canUseHalo = chunkSize > HALO_PAD * 2 && chunkSize <= 255;
    const padXZ = Math.min(chunkSize, HALO_PAD);
    const padYNeg = hasLiquidVoxels
      ? Math.min(chunkSize, LIQUID_DEPTH_PAD_NEG_Y)
      : Math.min(chunkSize, HALO_PAD);
    const padYPos = hasLiquidVoxels
      ? Math.min(chunkSize, LIQUID_DEPTH_PAD_POS_Y)
      : Math.min(chunkSize, HALO_PAD);

    // 1. Requested chunks are always captured in full.
    for (const index of chunks) {
      if (role[index] !== 2) {
        role[index] = 2;
        fullIndices.push(index);
      }
    }

    // 2. Collect 3x3x3 neighbors: empty/uniform as 6-byte headers, dense neighbor-only as tight halo slabs.
    for (const index of chunks) {
      const cy = Math.floor(index / stride);
      const cz = Math.floor(index / chunksX) % chunksZ;
      const cx = index % chunksX;
      const yMin = Math.max(0, cy - 1);
      const yMax = Math.min(chunksY - 1, cy + 1);
      const zMin = Math.max(0, cz - 1);
      const zMax = Math.min(chunksZ - 1, cz + 1);
      const xMin = Math.max(0, cx - 1);
      const xMax = Math.min(chunksX - 1, cx + 1);

      for (let ny = yMin; ny <= yMax; ny += 1) {
        const dy = ny - cy;
        const spanY = Math.min(height, (ny + 1) * chunkSize) - ny * chunkSize;
        const y0 = dy < 0 ? Math.max(0, chunkSize - padYNeg) : 0;
        const y1 = dy > 0 ? Math.min(spanY, padYPos) : spanY;

        for (let nz = zMin; nz <= zMax; nz += 1) {
          const dz = nz - cz;
          const spanZ = Math.min(depth, (nz + 1) * chunkSize) - nz * chunkSize;
          const z0 = dz < 0 ? Math.max(0, chunkSize - padXZ) : 0;
          const z1 = dz > 0 ? Math.min(spanZ, padXZ) : spanZ;

          for (let nx = xMin; nx <= xMax; nx += 1) {
            const i = storage.chunkIndexOf(nx, ny, nz);
            if (role[i] === 2) continue;
            const st = states[i] ?? CHUNK_EMPTY;
            if (st !== CHUNK_DENSE || !canUseHalo || !cellsArr[i]) {
              if (role[i] === 0) {
                role[i] = 2;
                fullIndices.push(i);
              }
              continue;
            }

            const dx = nx - cx;
            const spanX = Math.min(width, (nx + 1) * chunkSize) - nx * chunkSize;
            const x0 = dx < 0 ? Math.max(0, chunkSize - padXZ) : 0;
            const x1 = dx > 0 ? Math.min(spanX, padXZ) : spanX;
            if (x0 >= x1 || y0 >= y1 || z0 >= z1) continue;

            // Deduplicate or subsume against already queued halo boxes for chunk `i`.
            let covered = false;
            let replaced = false;
            for (let b = haloHead[i] ?? -1; b >= 0; b = this.boxNext[b] ?? -1) {
              const bx0 = this.boxX0[b] ?? 0;
              const by0 = this.boxY0[b] ?? 0;
              const bz0 = this.boxZ0[b] ?? 0;
              const bx1 = this.boxX1[b] ?? 0;
              const by1 = this.boxY1[b] ?? 0;
              const bz1 = this.boxZ1[b] ?? 0;
              if (bx0 <= x0 && bx1 >= x1 && by0 <= y0 && by1 >= y1 && bz0 <= z0 && bz1 >= z1) {
                covered = true;
                break;
              }
              if (x0 <= bx0 && x1 >= bx1 && y0 <= by0 && y1 >= by1 && z0 <= bz0 && z1 >= bz1) {
                const oldVol = (bx1 - bx0) * (by1 - by0) * (bz1 - bz0);
                const newVol = (x1 - x0) * (y1 - y0) * (z1 - z0);
                this.boxX0[b] = x0;
                this.boxY0[b] = y0;
                this.boxZ0[b] = z0;
                this.boxX1[b] = x1;
                this.boxY1[b] = y1;
                this.boxZ1[b] = z1;
                haloVolSum[i] = (haloVolSum[i] ?? 0) - oldVol + newVol;
                replaced = true;
                break;
              }
            }
            if (covered) continue;

            if (!replaced) {
              const bIdx = this.boxCount;
              this.boxCount = bIdx + 1;
              this.ensureBoxCapacity(this.boxCount);
              this.boxX0[bIdx] = x0;
              this.boxY0[bIdx] = y0;
              this.boxZ0[bIdx] = z0;
              this.boxX1[bIdx] = x1;
              this.boxY1[bIdx] = y1;
              this.boxZ1[bIdx] = z1;
              this.boxNext[bIdx] = haloHead[i] ?? -1;
              haloHead[i] = bIdx;
              haloVolSum[i] = (haloVolSum[i] ?? 0) + (x1 - x0) * (y1 - y0) * (z1 - z0);
              if (role[i] === 0) {
                role[i] = 1;
                haloChunks.push(i);
              }
            }

            if ((haloVolSum[i] ?? 0) >= halfVolume) {
              // Promote heavily sampled neighbor chunks to a single full chunk copy.
              role[i] = 2;
              haloHead[i] = -1;
              haloVolSum[i] = 0;
              fullIndices.push(i);
            }
          }
        }
      }
    }

    // 3. Compute exact packed byte length.
    let length = 0;
    for (let k = 0; k < fullIndices.length; k += 1) {
      const i = fullIndices[k] ?? 0;
      length += HEADER + (states[i] === CHUNK_DENSE && cellsArr[i] ? chunkVolume * 2 : 0);
    }
    for (let k = 0; k < haloChunks.length; k += 1) {
      const i = haloChunks[k] ?? 0;
      for (let b = haloHead[i] ?? -1; b >= 0; b = this.boxNext[b] ?? -1) {
        const vol =
          ((this.boxX1[b] ?? 0) - (this.boxX0[b] ?? 0)) *
          ((this.boxY1[b] ?? 0) - (this.boxY0[b] ?? 0)) *
          ((this.boxZ1[b] ?? 0) - (this.boxZ0[b] ?? 0));
        length += HALO_HEADER + vol * 2;
      }
    }

    if (this.data.byteLength < length) {
      this.data = new Uint8Array(2 ** Math.ceil(Math.log2(Math.max(length, 64))));
    }

    const data = this.data;
    const header = new DataView(data.buffer);
    let offset = 0;

    // 4. Write full/empty/uniform records.
    for (let k = 0; k < fullIndices.length; k += 1) {
      const i = fullIndices[k] ?? 0;
      role[i] = 0;
      const st = states[i] ?? CHUNK_EMPTY;
      header.setUint32(offset, i, true);
      data[offset + 4] = st;
      data[offset + 5] = uniformMaterials[i] ?? MaterialId.Empty;
      offset += HEADER;
      if (st === CHUNK_DENSE) {
        const cells = cellsArr[i];
        const shades = shadesArr[i];
        if (cells && shades) {
          data.set(cells, offset);
          offset += cells.length;
          data.set(shades, offset);
          offset += shades.length;
        }
      }
    }

    // 5. Write compact halo slab records for neighbor-only dense chunks.
    for (let k = 0; k < haloChunks.length; k += 1) {
      const i = haloChunks[k] ?? 0;
      const head = haloHead[i] ?? -1;
      haloHead[i] = -1;
      haloVolSum[i] = 0;
      role[i] = 0;
      if (head < 0) continue;
      const cells = cellsArr[i];
      const shades = shadesArr[i];
      if (!cells || !shades) continue;
      for (let b = head; b >= 0; b = this.boxNext[b] ?? -1) {
        const x0 = this.boxX0[b] ?? 0;
        const y0 = this.boxY0[b] ?? 0;
        const z0 = this.boxZ0[b] ?? 0;
        const x1 = this.boxX1[b] ?? 0;
        const y1 = this.boxY1[b] ?? 0;
        const z1 = this.boxZ1[b] ?? 0;
        header.setUint32(offset, i, true);
        data[offset + 4] = CHUNK_HALO;
        data[offset + 5] = 0;
        data[offset + 6] = x0;
        data[offset + 7] = y0;
        data[offset + 8] = z0;
        data[offset + 9] = x1;
        data[offset + 10] = y1;
        data[offset + 11] = z1;
        offset += HALO_HEADER;
        offset = packSubBox(cells, data, offset, chunkSize, chunkArea, x0, y0, z0, x1, y1, z1);
        offset = packSubBox(shades, data, offset, chunkSize, chunkArea, x0, y0, z0, x1, y1, z1);
      }
    }

    return {
      width,
      height,
      depth,
      chunkSize,
      hasLiquidVoxels,
      style,
      chunks,
      data,
      length,
      recycled,
    };
  }

  recycle(data: Uint8Array<ArrayBuffer>): void {
    this.data = data;
  }
}

interface HaloBufferSlot {
  readonly cells: Uint8Array;
  readonly shades: Uint8Array;
}

/** Sparse read-only view over a single batch. No simulation, PRNG or particle pools in the worker. */
class TerrainView extends VoxelChunkStorage implements MeshWorld {
  readonly storage = this;
  hasLiquidVoxels = false;
  private readonly haloPool: HaloBufferSlot[] = [];
  private readonly activeHaloSlot: Int32Array;
  private readonly touchedHaloChunks: number[] = [];
  private haloUsed = 0;

  constructor(width: number, height: number, depth: number, chunkSize: number) {
    super(width, height, depth, chunkSize);
    this.activeHaloSlot = new Int32Array(this.chunkCount).fill(-1);
  }

  inChunkBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && x < this.chunksX && y >= 0 && y < this.chunksY && z >= 0 && z < this.chunksZ;
  }

  isChunkEmpty(x: number, y: number, z: number): boolean {
    return !this.inChunkBounds(x, y, z) || this.states[this.chunkIndexOf(x, y, z)] === CHUNK_EMPTY;
  }

  isChunkUniformOpaque(x: number, y: number, z: number, mask: Uint8Array): boolean {
    const i = this.chunkIndexOf(x, y, z);
    return (
      this.inChunkBounds(x, y, z) &&
      this.states[i] === CHUNK_UNIFORM &&
      (mask[this.uniformMaterials[i] ?? 0] ?? 0) !== 0
    );
  }

  getCell(x: number, y: number, z: number): MaterialId {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth
      ? this.getCellUnchecked(x, y, z)
      : MaterialId.Empty;
  }

  getShade(x: number, y: number, z: number): number {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth
      ? this.getShadeUnchecked(x, y, z)
      : 0;
  }

  load(batch: TerrainBatch): void {
    this.hasLiquidVoxels = batch.hasLiquidVoxels;
    for (let k = 0; k < this.touchedHaloChunks.length; k += 1) {
      const idx = this.touchedHaloChunks[k] ?? 0;
      this.activeHaloSlot[idx] = -1;
    }
    this.touchedHaloChunks.length = 0;
    this.haloUsed = 0;

    const data = batch.data;
    const header = new DataView(data.buffer);
    const cs = this.chunkSize;
    const chunkArea = this.chunkArea;
    let offset = 0;
    while (offset < batch.length) {
      const i = header.getUint32(offset, true);
      const state = data[offset + 4] ?? CHUNK_EMPTY;
      if (state === CHUNK_HALO) {
        const x0 = data[offset + 6] ?? 0;
        const y0 = data[offset + 7] ?? 0;
        const z0 = data[offset + 8] ?? 0;
        const x1 = data[offset + 9] ?? 0;
        const y1 = data[offset + 10] ?? 0;
        const z1 = data[offset + 11] ?? 0;
        offset += HALO_HEADER;

        let slotIdx = this.activeHaloSlot[i] ?? -1;
        let slot: HaloBufferSlot;
        if (slotIdx < 0) {
          slotIdx = this.haloUsed;
          this.haloUsed += 1;
          let existing = this.haloPool[slotIdx];
          if (!existing) {
            existing = {
              cells: new Uint8Array(this.chunkVolume),
              shades: new Uint8Array(this.chunkVolume),
            };
            this.haloPool.push(existing);
          }
          slot = existing;
          this.activeHaloSlot[i] = slotIdx;
          this.touchedHaloChunks.push(i);
          this.states[i] = CHUNK_DENSE;
          this.uniformMaterials[i] = 0;
          this.cells[i] = slot.cells;
          this.shades[i] = slot.shades;
        } else {
          slot = this.haloPool[slotIdx] as HaloBufferSlot;
        }
        offset = unpackSubBox(data, offset, slot.cells, cs, chunkArea, x0, y0, z0, x1, y1, z1);
        offset = unpackSubBox(data, offset, slot.shades, cs, chunkArea, x0, y0, z0, x1, y1, z1);
        continue;
      }

      this.states[i] = state;
      this.uniformMaterials[i] = data[offset + 5] ?? 0;
      offset += HEADER;
      if (state === CHUNK_EMPTY || state === CHUNK_UNIFORM) {
        this.cells[i] = null;
        this.shades[i] = null;
      } else {
        this.cells[i] = data.subarray(offset, offset + this.chunkVolume);
        offset += this.chunkVolume;
        this.shades[i] = data.subarray(offset, offset + this.chunkVolume);
        offset += this.chunkVolume;
      }
    }
  }
}

/** Pick the smallest pooled buffer `>= size` without pinning oversized buffers on tiny layers. */
function acquirePooledBuffer(pool: ArrayBuffer[], size: number): ArrayBuffer {
  let bestIdx = -1;
  let bestLen = Number.POSITIVE_INFINITY;
  const maxWasteLen = Math.max(size * 4, 32768);
  for (let k = 0; k < pool.length; k += 1) {
    const buf = pool[k];
    if (!buf) continue;
    const len = buf.byteLength;
    if (len >= size && len <= maxWasteLen && len < bestLen) {
      bestLen = len;
      bestIdx = k;
      if (len === size) break;
    }
  }
  if (bestIdx >= 0) {
    const chosen = pool[bestIdx] as ArrayBuffer;
    const last = pool.pop();
    if (bestIdx < pool.length && last !== undefined) {
      pool[bestIdx] = last;
    }
    return chosen;
  }
  return new ArrayBuffer(2 ** Math.ceil(Math.log2(Math.max(size, 1024))));
}

/** All attributes of one layer share a transferable, recyclable allocation. */
function pack(layer: LayerMeshBuffer, pool: ArrayBuffer[]): MeshLayer | null {
  const { vertexCount: v, indexCount: i } = layer;
  if (i === 0) return null;
  const size = 4 * ((layer.uvs ? 11 : 14) * v + i);
  const buffer = acquirePooledBuffer(pool, size);
  const positions = new Float32Array(buffer, 0, 3 * v);
  const normals = new Float32Array(buffer, 12 * v, 3 * v);
  const colors = new Float32Array(buffer, 24 * v, 3 * v);
  const roughness = layer.roughness ? new Float32Array(buffer, 36 * v, v) : null;
  const terrainMeta = layer.terrainMeta ? new Float32Array(buffer, 40 * v, 4 * v) : null;
  const uvs = layer.uvs ? new Float32Array(buffer, 36 * v, 2 * v) : null;
  const indices = new Uint32Array(buffer, size - 4 * i, i);
  positions.set(layer.positions.subarray(0, 3 * v));
  normals.set(layer.normals.subarray(0, 3 * v));
  colors.set(layer.colors.subarray(0, 3 * v));
  if (roughness && layer.roughness) roughness.set(layer.roughness.subarray(0, v));
  if (terrainMeta && layer.terrainMeta) terrainMeta.set(layer.terrainMeta.subarray(0, 4 * v));
  if (uvs && layer.uvs) uvs.set(layer.uvs.subarray(0, 2 * v));
  indices.set(layer.indices.subarray(0, i));
  return {
    vertexCount: v,
    indexCount: i,
    positions,
    normals,
    colors,
    roughness,
    terrainMeta,
    uvs,
    indices,
  };
}

const OPTIONS = { cullBottomBoundary: true, greedy: true };

export class TerrainBatchMesher {
  private readonly world: TerrainView;
  private readonly scratch: ChunkMeshScratch;
  private readonly pool: ArrayBuffer[] = [];

  constructor({ width, height, depth, chunkSize }: TerrainBatch) {
    this.world = new TerrainView(width, height, depth, chunkSize);
    this.scratch = new ChunkMeshScratch(chunkSize);
  }

  matchesBatch(batch: TerrainBatch): boolean {
    return (
      this.world.width === batch.width &&
      this.world.height === batch.height &&
      this.world.depth === batch.depth &&
      this.world.chunkSize === batch.chunkSize
    );
  }

  private absorbRecycled(incoming: ArrayBuffer[]): void {
    const pool = this.pool;
    for (let k = 0; k < incoming.length; k += 1) {
      const buf = incoming[k];
      if (!buf || buf.byteLength === 0) continue;
      if (pool.length < MAX_POOLED_BUFFERS) {
        pool.push(buf);
      } else {
        let minIdx = 0;
        let minLen = pool[0]?.byteLength ?? Number.POSITIVE_INFINITY;
        for (let p = 1; p < pool.length; p += 1) {
          const pLen = pool[p]?.byteLength ?? Number.POSITIVE_INFINITY;
          if (pLen < minLen) {
            minLen = pLen;
            minIdx = p;
          }
        }
        if (buf.byteLength > minLen) {
          pool[minIdx] = buf;
        }
      }
    }
    incoming.length = 0;
  }

  mesh(batch: TerrainBatch): TerrainResult {
    const { world, scratch, pool } = this;
    this.absorbRecycled(batch.recycled);
    world.load(batch);
    const layers: (MeshLayer | null)[] = [];
    const mesh = batch.style === "smooth" ? meshSmoothVoxelChunk : meshVoxelChunk;
    for (const i of batch.chunks) {
      const cx = i % world.chunksX;
      const cz = Math.floor(i / world.chunksX) % world.chunksZ;
      const cy = Math.floor(i / (world.chunksX * world.chunksZ));
      mesh(world, cx, cy, cz, scratch, undefined, OPTIONS);
      layers.push(pack(scratch.opaque, pool), pack(scratch.water, pool));
    }
    return { data: batch.data, layers };
  }
}
