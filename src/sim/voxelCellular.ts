import { CARDINAL_PERMS, DIAGONAL_PERMS, PERM_INDICES } from "./directions.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import type { VoxelChunkTracker } from "./voxelChunks.ts";
import { CHUNK_DENSE, type VoxelChunkStorage } from "./voxelStorage.ts";
import type { VoxelGridReadonly } from "./voxelTypes.ts";

export const WATER_DISPERSION = 4;

const EMPTY = MaterialId.Empty;
const PHASE_NONE = 0;
const PHASE_POWDER = 1;
const PHASE_LIQUID = 2;
const MAX_OVERBURDEN_SCAN = 16;

// Reusable dynamically-grown per-layer bucketing scratch (zero allocs in steady state).
let bucketCap = 256;
let bucketChunkIdx = new Int32Array(bucketCap);
let bucketCx = new Int32Array(bucketCap);
let bucketCz = new Int32Array(bucketCap);
let bucketKey = new Int32Array(bucketCap);

let layerScratchCap = 32;
let layerOffsets = new Int32Array(layerScratchCap);
let layerWritePos = new Int32Array(layerScratchCap);

// Fixed stack for zero-allocation iterative quicksort of large active layers.
const qsortStackLo = new Int32Array(64);
const qsortStackHi = new Int32Array(64);

function ensureBucketCapacity(needed: number): void {
  if (needed <= bucketCap) {
    return;
  }
  while (bucketCap < needed) {
    bucketCap <<= 1;
  }
  bucketChunkIdx = new Int32Array(bucketCap);
  bucketCx = new Int32Array(bucketCap);
  bucketCz = new Int32Array(bucketCap);
  bucketKey = new Int32Array(bucketCap);
}

function ensureLayerScratchCapacity(chunksY: number): void {
  if (chunksY <= layerScratchCap) {
    return;
  }
  while (layerScratchCap < chunksY) {
    layerScratchCap <<= 1;
  }
  layerOffsets = new Int32Array(layerScratchCap);
  layerWritePos = new Int32Array(layerScratchCap);
}

function insertionSortBuckets(start: number, end: number): void {
  for (let i = start + 1; i < end; i += 1) {
    const key = bucketKey[i] as number;
    const idx = bucketChunkIdx[i] as number;
    const cx = bucketCx[i] as number;
    const cz = bucketCz[i] as number;
    let pos = i;
    while (pos > start && (bucketKey[pos - 1] as number) > key) {
      bucketKey[pos] = bucketKey[pos - 1] as number;
      bucketChunkIdx[pos] = bucketChunkIdx[pos - 1] as number;
      bucketCx[pos] = bucketCx[pos - 1] as number;
      bucketCz[pos] = bucketCz[pos - 1] as number;
      pos -= 1;
    }
    bucketKey[pos] = key;
    bucketChunkIdx[pos] = idx;
    bucketCx[pos] = cx;
    bucketCz[pos] = cz;
  }
}

function swapBucketEntries(a: number, b: number): void {
  const tk = bucketKey[a] as number;
  bucketKey[a] = bucketKey[b] as number;
  bucketKey[b] = tk;
  const ti = bucketChunkIdx[a] as number;
  bucketChunkIdx[a] = bucketChunkIdx[b] as number;
  bucketChunkIdx[b] = ti;
  const tx = bucketCx[a] as number;
  bucketCx[a] = bucketCx[b] as number;
  bucketCx[b] = tx;
  const tz = bucketCz[a] as number;
  bucketCz[a] = bucketCz[b] as number;
  bucketCz[b] = tz;
}

function sortBucketRange(start: number, end: number): void {
  const len = end - start;
  if (len <= 1) {
    return;
  }
  if (len <= 24) {
    insertionSortBuckets(start, end);
    return;
  }
  let top = 0;
  qsortStackLo[top] = start;
  qsortStackHi[top] = end - 1;
  top += 1;

  while (top > 0) {
    top -= 1;
    const lo = qsortStackLo[top] as number;
    const hi = qsortStackHi[top] as number;
    if (hi - lo < 24) {
      insertionSortBuckets(lo, hi + 1);
      continue;
    }

    const mid = (lo + hi) >>> 1;
    if ((bucketKey[mid] as number) < (bucketKey[lo] as number)) swapBucketEntries(lo, mid);
    if ((bucketKey[hi] as number) < (bucketKey[lo] as number)) swapBucketEntries(lo, hi);
    if ((bucketKey[mid] as number) < (bucketKey[hi] as number)) swapBucketEntries(mid, hi);
    const pivot = bucketKey[hi] as number;

    let i = lo - 1;
    for (let j = lo; j < hi; j += 1) {
      if ((bucketKey[j] as number) <= pivot) {
        i += 1;
        if (i !== j) {
          swapBucketEntries(i, j);
        }
      }
    }
    const p = i + 1;
    if (p !== hi) {
      swapBucketEntries(p, hi);
    }

    // Push larger partition first so stack depth stays O(log N).
    const leftLen = p - 1 - lo;
    const rightLen = hi - (p + 1);
    if (leftLen > rightLen) {
      if (lo < p - 1) {
        qsortStackLo[top] = lo;
        qsortStackHi[top] = p - 1;
        top += 1;
      }
      if (p + 1 < hi) {
        qsortStackLo[top] = p + 1;
        qsortStackHi[top] = hi;
        top += 1;
      }
    } else {
      if (p + 1 < hi) {
        qsortStackLo[top] = p + 1;
        qsortStackHi[top] = hi;
        top += 1;
      }
      if (lo < p - 1) {
        qsortStackLo[top] = lo;
        qsortStackHi[top] = p - 1;
        top += 1;
      }
    }
  }
}

// Flat permutation direction-index table matching CARDINAL_PERMS / DIAGONAL_PERMS ordering.
const PERM_DIR_IDX = new Uint8Array(PERM_INDICES.length * 4);
{
  let cursor = 0;
  for (const perm of PERM_INDICES) {
    PERM_DIR_IDX[cursor++] = perm[0];
    PERM_DIR_IDX[cursor++] = perm[1];
    PERM_DIR_IDX[cursor++] = perm[2];
    PERM_DIR_IDX[cursor++] = perm[3];
  }
}
const CARDINAL_DX = new Int8Array([1, -1, 0, 0]);
const CARDINAL_DZ = new Int8Array([0, 0, 1, -1]);
const DIAG_DX = new Int8Array([1, -1, 1, -1]);
const DIAG_DZ = new Int8Array([1, 1, -1, -1]);

const BUILTIN_MATERIAL_COUNT = Math.max(...Object.values(MaterialId)) + 1;
const BUILTIN_PHASE = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const BUILTIN_DENSITY = new Float32Array(BUILTIN_MATERIAL_COUNT);
const BUILTIN_COMPACTS_TO = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const BUILTIN_OVERBURDEN_DEPTH = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const BUILTIN_CONTRIBUTES_WEIGHT = new Uint8Array(BUILTIN_MATERIAL_COUNT);
for (const id of Object.values(MaterialId)) {
  const spec = MATERIALS[id];
  BUILTIN_PHASE[id] =
    spec.phase === "powder" ? PHASE_POWDER : spec.phase === "liquid" ? PHASE_LIQUID : PHASE_NONE;
  BUILTIN_DENSITY[id] = spec.density;
  BUILTIN_COMPACTS_TO[id] = spec.compactsTo ?? EMPTY;
  BUILTIN_OVERBURDEN_DEPTH[id] = spec.overburdenDepth ?? 0;
  BUILTIN_CONTRIBUTES_WEIGHT[id] = spec.phase === "solid" || spec.phase === "powder" ? 1 : 0;
}

function getPhaseCode(material: number): number {
  if (material < BUILTIN_PHASE.length) {
    return BUILTIN_PHASE[material] ?? PHASE_NONE;
  }
  const spec = MATERIALS[material as MaterialId];
  if (spec === undefined) {
    return PHASE_NONE;
  }
  return spec.phase === "powder"
    ? PHASE_POWDER
    : spec.phase === "liquid"
      ? PHASE_LIQUID
      : PHASE_NONE;
}

function getDensity(material: number): number {
  if (material < BUILTIN_DENSITY.length) {
    return BUILTIN_DENSITY[material] ?? 0;
  }
  return MATERIALS[material as MaterialId]?.density ?? 0;
}

function getCompactsTo(material: number): number {
  if (material < BUILTIN_COMPACTS_TO.length) {
    return BUILTIN_COMPACTS_TO[material] ?? EMPTY;
  }
  return MATERIALS[material as MaterialId]?.compactsTo ?? EMPTY;
}

function getOverburdenDepth(material: number): number {
  if (material < BUILTIN_OVERBURDEN_DEPTH.length) {
    return BUILTIN_OVERBURDEN_DEPTH[material] ?? 0;
  }
  return MATERIALS[material as MaterialId]?.overburdenDepth ?? 0;
}

function contributesWeight(material: number): boolean {
  if (material < BUILTIN_CONTRIBUTES_WEIGHT.length) {
    return (BUILTIN_CONTRIBUTES_WEIGHT[material] ?? 0) !== 0;
  }
  const phase = MATERIALS[material as MaterialId]?.phase;
  return phase === "solid" || phase === "powder";
}

/** Minimal grid contract required by the 3D cellular automata stepper (DOM-free). */
export interface VoxelCellularHost extends VoxelGridReadonly {
  readonly storage?: VoxelChunkStorage;
  readonly hasLiquidVoxels?: boolean;
  getUpdatedAt(x: number, y: number, z: number): number;
  nextInt(maxExclusive: number): number;
  compactCell?(x: number, y: number, z: number, nextMaterial: MaterialId, stamp: number): void;
  swapVoxels(
    ax: number,
    ay: number,
    az: number,
    bx: number,
    by: number,
    bz: number,
    stamp: number,
  ): void;
}

/**
 * Step a single horizontal rectangle `[xMin..xMax) x [zMin..zMax)` at slice `y` inside `chunkIdx`
 * using direct chunk-buffer reads when `storage` is available.
 */
function stepSliceRect(
  host: VoxelCellularHost,
  storage: VoxelChunkStorage | undefined,
  chunkIdx: number,
  chunkXMin: number,
  chunkYMin: number,
  chunkZMin: number,
  xMin: number,
  xMax: number,
  zMin: number,
  zMax: number,
  y: number,
  xForward: boolean,
  zForward: boolean,
  hasLiquid: boolean,
  stamp: number,
): void {
  const zStart = zForward ? zMin : zMax - 1;
  const zEnd = zForward ? zMax : zMin - 1;
  const zStep = zForward ? 1 : -1;

  const xStart = xForward ? xMin : xMax - 1;
  const xEnd = xForward ? xMax : xMin - 1;
  const xStep = xForward ? 1 : -1;

  if (!storage) {
    for (let z = zStart; z !== zEnd; z += zStep) {
      for (let x = xStart; x !== xEnd; x += xStep) {
        const material = host.getCell(x, y, z);
        if (material === EMPTY) {
          continue;
        }
        const phase =
          material < BUILTIN_MATERIAL_COUNT
            ? (BUILTIN_PHASE[material] as number)
            : getPhaseCode(material);
        if (phase === PHASE_NONE) {
          continue;
        }
        if (host.getUpdatedAt(x, y, z) === stamp) {
          continue;
        }
        if (phase === PHASE_POWDER) {
          stepPowder(host, x, y, z, material, stamp, hasLiquid);
        } else {
          stepLiquid(host, x, y, z, material, stamp);
        }
      }
    }
    return;
  }

  if ((storage.states[chunkIdx] ?? 0) !== CHUNK_DENSE) {
    return;
  }
  let chunkCells = storage.cells[chunkIdx];
  if (!chunkCells) {
    return;
  }
  let chunkUpd = storage.updatedAt[chunkIdx];
  const cs = storage.chunkSize;
  const chunkArea = storage.chunkArea;
  const ly = y - chunkYMin;
  const yLocalBase = ly * chunkArea;
  const maxInteriorLx = Math.min(cs - 1, host.width - 1 - chunkXMin);
  const maxInteriorLz = Math.min(cs - 1, host.depth - 1 - chunkZMin);
  const maxLiquidInteriorLx = maxInteriorLx - WATER_DISPERSION;
  const maxLiquidInteriorLz = maxInteriorLz - WATER_DISPERSION;

  for (let z = zStart; z !== zEnd; z += zStep) {
    const lz = z - chunkZMin;
    const rowLocalBase = yLocalBase + lz * cs;
    const interiorZ = lz > 0 && lz < maxInteriorLz;
    const liquidInteriorZ = lz >= WATER_DISPERSION && lz <= maxLiquidInteriorLz;

    for (let x = xStart; x !== xEnd; x += xStep) {
      const lx = x - chunkXMin;
      const localIdx = rowLocalBase + lx;
      const material = (chunkCells[localIdx] ?? EMPTY) as MaterialId;
      if (material === EMPTY) {
        continue;
      }
      const phase =
        material < BUILTIN_MATERIAL_COUNT
          ? (BUILTIN_PHASE[material] as number)
          : getPhaseCode(material);
      if (phase === PHASE_NONE) {
        continue;
      }
      if (chunkUpd && chunkUpd[localIdx] === stamp) {
        continue;
      }

      if (phase === PHASE_POWDER) {
        // Ultra-fast direct-buffer path for interior powder in a liquid-free world.
        // All swaps here are strictly same-chunk so `chunkCells` cannot become null.
        if (!hasLiquid && ly > 0 && interiorZ && lx > 0 && lx < maxInteriorLx) {
          const belowIdx = localIdx - chunkArea;
          const belowMat = (chunkCells[belowIdx] ?? EMPTY) as MaterialId;
          if (belowMat === EMPTY) {
            host.swapVoxels(x, y, z, x, y - 1, z, stamp);
            if (!chunkUpd) chunkUpd = storage.updatedAt[chunkIdx];
            continue;
          }

          let cardMask = 0;
          if (chunkCells[belowIdx + 1] === EMPTY) cardMask |= 1;
          if (chunkCells[belowIdx - 1] === EMPTY) cardMask |= 2;
          if (chunkCells[belowIdx + cs] === EMPTY) cardMask |= 4;
          if (chunkCells[belowIdx - cs] === EMPTY) cardMask |= 8;
          if (cardMask !== 0) {
            const permBase = host.nextInt(PERM_INDICES.length) * 4;
            for (let k = 0; k < 4; k += 1) {
              const dir = PERM_DIR_IDX[permBase + k] as number;
              if ((cardMask & (1 << dir)) !== 0) {
                host.swapVoxels(
                  x,
                  y,
                  z,
                  x + (CARDINAL_DX[dir] as number),
                  y - 1,
                  z + (CARDINAL_DZ[dir] as number),
                  stamp,
                );
                if (!chunkUpd) chunkUpd = storage.updatedAt[chunkIdx];
                break;
              }
            }
            continue;
          }

          let diagMask = 0;
          if (chunkCells[belowIdx + cs + 1] === EMPTY) diagMask |= 1;
          if (chunkCells[belowIdx + cs - 1] === EMPTY) diagMask |= 2;
          if (chunkCells[belowIdx - cs + 1] === EMPTY) diagMask |= 4;
          if (chunkCells[belowIdx - cs - 1] === EMPTY) diagMask |= 8;
          if (diagMask !== 0) {
            const permBase = host.nextInt(PERM_INDICES.length) * 4;
            let moved = false;
            for (let k = 0; k < 4; k += 1) {
              const dir = PERM_DIR_IDX[permBase + k] as number;
              if ((diagMask & (1 << dir)) === 0) {
                continue;
              }
              const dx = DIAG_DX[dir] as number;
              const dz = DIAG_DZ[dir] as number;
              if (chunkCells[localIdx + dx] !== EMPTY && chunkCells[localIdx + dz * cs] !== EMPTY) {
                continue;
              }
              host.swapVoxels(x, y, z, x + dx, y - 1, z + dz, stamp);
              if (!chunkUpd) chunkUpd = storage.updatedAt[chunkIdx];
              moved = true;
              break;
            }
            if (moved) {
              continue;
            }
          }

          // Fast reject overburden compaction for materials that neither compact nor sit on compactable solids.
          if (
            material < BUILTIN_MATERIAL_COUNT &&
            (BUILTIN_OVERBURDEN_DEPTH[material] as number) === 0 &&
            belowMat < BUILTIN_MATERIAL_COUNT &&
            ((BUILTIN_OVERBURDEN_DEPTH[belowMat] as number) === 0 ||
              (BUILTIN_PHASE[belowMat] as number) !== PHASE_NONE)
          ) {
            continue;
          }

          tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
          if (!chunkUpd) chunkUpd = storage.updatedAt[chunkIdx];
          continue;
        }

        stepPowder(host, x, y, z, material, stamp, hasLiquid);
        chunkCells = storage.cells[chunkIdx];
        if (!chunkCells) return;
        chunkUpd = storage.updatedAt[chunkIdx];
      } else {
        // Direct-buffer interior fast path for liquid strictly inside a dense chunk by WATER_DISPERSION.
        if (ly > 0 && liquidInteriorZ && lx >= WATER_DISPERSION && lx <= maxLiquidInteriorLx) {
          stepLiquidInterior(host, chunkCells, cs, chunkArea, localIdx, x, y, z, material, stamp);
          if (!chunkUpd) chunkUpd = storage.updatedAt[chunkIdx];
          continue;
        }
        stepLiquid(host, x, y, z, material, stamp);
        chunkCells = storage.cells[chunkIdx];
        if (!chunkCells) return;
        chunkUpd = storage.updatedAt[chunkIdx];
      }
    }
  }
}

function stepLiquidInterior(
  host: VoxelCellularHost,
  chunkCells: Uint8Array,
  cs: number,
  chunkArea: number,
  localIdx: number,
  x: number,
  y: number,
  z: number,
  material: MaterialId,
  stamp: number,
): void {
  const sourceDensity = getDensity(material);
  const belowIdx = localIdx - chunkArea;
  const belowY = y - 1;

  if (canDisplaceCell(chunkCells[belowIdx] as number, sourceDensity)) {
    host.swapVoxels(x, y, z, x, belowY, z, stamp);
    return;
  }

  let cardDownMask = 0;
  if (canDisplaceCell(chunkCells[belowIdx + 1] as number, sourceDensity)) cardDownMask |= 1;
  if (canDisplaceCell(chunkCells[belowIdx - 1] as number, sourceDensity)) cardDownMask |= 2;
  if (canDisplaceCell(chunkCells[belowIdx + cs] as number, sourceDensity)) cardDownMask |= 4;
  if (canDisplaceCell(chunkCells[belowIdx - cs] as number, sourceDensity)) cardDownMask |= 8;
  if (cardDownMask !== 0) {
    const permBase = host.nextInt(PERM_INDICES.length) * 4;
    for (let k = 0; k < 4; k += 1) {
      const dir = PERM_DIR_IDX[permBase + k] as number;
      if ((cardDownMask & (1 << dir)) !== 0) {
        host.swapVoxels(
          x,
          y,
          z,
          x + (CARDINAL_DX[dir] as number),
          belowY,
          z + (CARDINAL_DZ[dir] as number),
          stamp,
        );
        return;
      }
    }
  }

  let diagDownMask = 0;
  if (canDisplaceCell(chunkCells[belowIdx + cs + 1] as number, sourceDensity)) diagDownMask |= 1;
  if (canDisplaceCell(chunkCells[belowIdx + cs - 1] as number, sourceDensity)) diagDownMask |= 2;
  if (canDisplaceCell(chunkCells[belowIdx - cs + 1] as number, sourceDensity)) diagDownMask |= 4;
  if (canDisplaceCell(chunkCells[belowIdx - cs - 1] as number, sourceDensity)) diagDownMask |= 8;
  if (diagDownMask !== 0) {
    const permBase = host.nextInt(PERM_INDICES.length) * 4;
    for (let k = 0; k < 4; k += 1) {
      const dir = PERM_DIR_IDX[permBase + k] as number;
      if ((diagDownMask & (1 << dir)) === 0) {
        continue;
      }
      const dx = DIAG_DX[dir] as number;
      const dz = DIAG_DZ[dir] as number;
      if (
        !canDisplaceCell(chunkCells[localIdx + dx] as number, sourceDensity) &&
        !canDisplaceCell(chunkCells[localIdx + dz * cs] as number, sourceDensity)
      ) {
        continue;
      }
      host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
      return;
    }
  }

  let latMask = 0;
  if (chunkCells[localIdx + 1] === EMPTY) latMask |= 1;
  if (chunkCells[localIdx - 1] === EMPTY) latMask |= 2;
  if (chunkCells[localIdx + cs] === EMPTY) latMask |= 4;
  if (chunkCells[localIdx - cs] === EMPTY) latMask |= 8;
  if (latMask === 0) {
    return;
  }

  const permBase = host.nextInt(PERM_INDICES.length) * 4;
  for (let k = 0; k < 4; k += 1) {
    const dir = PERM_DIR_IDX[permBase + k] as number;
    if ((latMask & (1 << dir)) === 0) {
      continue;
    }
    const dx = CARDINAL_DX[dir] as number;
    const dz = CARDINAL_DZ[dir] as number;
    const stepLocal = dz * cs + dx;
    let bestDist = 1;
    if (chunkCells[belowIdx + stepLocal] !== EMPTY) {
      for (let dist = 2; dist <= WATER_DISPERSION; dist += 1) {
        const off = stepLocal * dist;
        if (chunkCells[localIdx + off] !== EMPTY) {
          break;
        }
        bestDist = dist;
        if (chunkCells[belowIdx + off] === EMPTY) {
          break;
        }
      }
    }
    host.swapVoxels(x, y, z, x + dx * bestDist, y, z + dz * bestDist, stamp);
    return;
  }
}

/** Step one active chunk at slice `y`, restricting scans to active 4x4x4 sub-chunks when enabled. */
function stepChunkAtSlice(
  host: VoxelCellularHost,
  storage: VoxelChunkStorage | undefined,
  chunks: VoxelChunkTracker,
  chunkIdx: number,
  cx: number,
  cy: number,
  cz: number,
  y: number,
  xForward: boolean,
  zForward: boolean,
  hasLiquid: boolean,
  stamp: number,
): void {
  const chunkSize = chunks.chunkSize;
  const xMin = cx * chunkSize;
  const yMin = cy * chunkSize;
  const zMin = cz * chunkSize;

  if (chunks.subDiv !== 4) {
    const xMax = Math.min(host.width, xMin + chunkSize);
    const zMax = Math.min(host.depth, zMin + chunkSize);
    stepSliceRect(
      host,
      storage,
      chunkIdx,
      xMin,
      yMin,
      zMin,
      xMin,
      xMax,
      zMin,
      zMax,
      y,
      xForward,
      zForward,
      hasLiquid,
      stamp,
    );
    return;
  }

  const subSize = chunks.subSize;
  const subY = chunks.subIsPow2 ? (y - yMin) >> chunks.subShift : Math.floor((y - yMin) / subSize);
  const xzMask =
    subY < 2
      ? ((chunks.currentActiveSubMasksLo[chunkIdx] ?? 0) >>> (subY << 4)) & 0xffff
      : ((chunks.currentActiveSubMasksHi[chunkIdx] ?? 0) >>> ((subY - 2) << 4)) & 0xffff;
  if (xzMask === 0) {
    return;
  }

  if (xzMask === 0xffff) {
    const xMax = Math.min(host.width, xMin + chunkSize);
    const zMax = Math.min(host.depth, zMin + chunkSize);
    stepSliceRect(
      host,
      storage,
      chunkIdx,
      xMin,
      yMin,
      zMin,
      xMin,
      xMax,
      zMin,
      zMax,
      y,
      xForward,
      zForward,
      hasLiquid,
      stamp,
    );
    return;
  }

  const szStart = zForward ? 0 : 3;
  const szEnd = zForward ? 4 : -1;
  const szStep = zForward ? 1 : -1;
  const sxStart = xForward ? 0 : 3;
  const sxEnd = xForward ? 4 : -1;
  const sxStep = xForward ? 1 : -1;

  for (let sz = szStart; sz !== szEnd; sz += szStep) {
    const rowMask = (xzMask >>> (sz << 2)) & 0xf;
    if (rowMask === 0) {
      continue;
    }
    const rectZMin = zMin + sz * subSize;
    if (rectZMin >= host.depth) {
      continue;
    }
    const rectZMax = Math.min(host.depth, rectZMin + subSize);

    for (let sx = sxStart; sx !== sxEnd; sx += sxStep) {
      if (((rowMask >>> sx) & 1) === 0) {
        continue;
      }
      const rectXMin = xMin + sx * subSize;
      if (rectXMin >= host.width) {
        continue;
      }
      const rectXMax = Math.min(host.width, rectXMin + subSize);

      stepSliceRect(
        host,
        storage,
        chunkIdx,
        xMin,
        yMin,
        zMin,
        rectXMin,
        rectXMax,
        rectZMin,
        rectZMax,
        y,
        xForward,
        zForward,
        hasLiquid,
        stamp,
      );
    }
  }
}

/**
 * Advance all active 3D cellular automata chunks (powder piling and liquid dispersion)
 * for one deterministic simulation tick with zero heap allocations.
 */
export function stepVoxelCellular(
  host: VoxelCellularHost,
  chunks: VoxelChunkTracker,
  stamp: number,
  sweepTick = stamp,
): void {
  if (chunks.activeChunkCount === 0) {
    return;
  }
  if (chunks.mobileCellCount === 0) {
    chunks.finishCellularStep();
    return;
  }

  // Cycle across all 4 horizontal sweep directions over 4 ticks to eliminate bias.
  const xForward = (sweepTick & 1) === 1;
  const zForward = ((sweepTick >> 1) & 1) === 1;
  const chunkSize = chunks.chunkSize;
  const chunksX = chunks.chunksX;
  const chunksY = chunks.chunksY;
  const chunksZ = chunks.chunksZ;
  const layerStride = chunksX * chunksZ;
  const activeLayerCounts = chunks.currentActiveLayerCounts;
  const activeList = chunks.currentActiveList;
  const activeTotal = chunks.activeChunkCount;
  const mobileCellCounts = chunks.chunkMobileCellCounts;
  const storage = host.storage;
  const hasLiquid = host.hasLiquidVoxels ?? true;

  // Single-pass O(activeTotal) bucketing of active mobile chunks by `cy` layer.
  ensureLayerScratchCapacity(chunksY);
  ensureBucketCapacity(activeTotal);
  let prefix = 0;
  for (let cy = 0; cy < chunksY; cy += 1) {
    layerOffsets[cy] = prefix;
    layerWritePos[cy] = prefix;
    prefix += activeLayerCounts[cy] ?? 0;
  }

  for (let i = 0; i < activeTotal; i += 1) {
    const idx = activeList[i] ?? 0;
    if ((mobileCellCounts[idx] ?? 0) === 0) {
      continue;
    }
    const cy = Math.floor(idx / layerStride);
    const rem = idx - cy * layerStride;
    const cz = Math.floor(rem / chunksX);
    const cx = rem - cz * chunksX;
    const oz = zForward ? cz : chunksZ - 1 - cz;
    const ox = xForward ? cx : chunksX - 1 - cx;
    const pos = layerWritePos[cy] as number;
    layerWritePos[cy] = pos + 1;
    bucketChunkIdx[pos] = idx;
    bucketCx[pos] = cx;
    bucketCz[pos] = cz;
    bucketKey[pos] = oz * chunksX + ox;
  }

  for (let cy = 0; cy < chunksY; cy += 1) {
    const start = layerOffsets[cy] as number;
    const end = layerWritePos[cy] as number;
    if (start >= end) {
      continue;
    }

    sortBucketRange(start, end);

    const yMin = cy * chunkSize;
    const yMax = Math.min(host.height, yMin + chunkSize);

    for (let y = yMin; y < yMax; y += 1) {
      for (let i = start; i < end; i += 1) {
        const chunkIdx = bucketChunkIdx[i] as number;
        if ((mobileCellCounts[chunkIdx] ?? 0) === 0) {
          continue;
        }
        stepChunkAtSlice(
          host,
          storage,
          chunks,
          chunkIdx,
          bucketCx[i] as number,
          cy,
          bucketCz[i] as number,
          y,
          xForward,
          zForward,
          hasLiquid,
          stamp,
        );
      }
    }
  }

  chunks.finishCellularStep();
}

function canDisplaceCell(targetMaterial: number, sourceDensity: number): boolean {
  if (targetMaterial === EMPTY) {
    return true;
  }
  const phase =
    targetMaterial < BUILTIN_MATERIAL_COUNT
      ? (BUILTIN_PHASE[targetMaterial] as number)
      : getPhaseCode(targetMaterial);
  return phase === PHASE_LIQUID && sourceDensity > getDensity(targetMaterial);
}

function tryOverburdenCompaction(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  material: MaterialId,
  belowMat: number,
  stamp: number,
): void {
  if (!host.compactCell) {
    return;
  }
  const selfReq = getOverburdenDepth(material);
  const belowSolidCompactable =
    y > 0 &&
    belowMat !== EMPTY &&
    getPhaseCode(belowMat) === PHASE_NONE &&
    getOverburdenDepth(belowMat) > 0;

  if (selfReq === 0 && !belowSolidCompactable) {
    return;
  }

  const maxScan = belowSolidCompactable ? MAX_OVERBURDEN_SCAN : selfReq;
  let overburden = 0;
  const maxScanY = Math.min(host.height - 1, y + maxScan);
  for (let ay = y + 1; ay <= maxScanY; ay += 1) {
    const aboveMat = host.getCell(x, ay, z);
    if (!contributesWeight(aboveMat)) {
      break;
    }
    overburden += 1;
  }

  if (selfReq > 0 && overburden >= selfReq) {
    const target = getCompactsTo(material);
    if (target !== EMPTY) {
      host.compactCell(x, y, z, target as MaterialId, stamp);
    }
  }

  if (belowSolidCompactable) {
    for (let by = y - 1; by >= 0; by -= 1) {
      const mat = host.getCell(x, by, z);
      if (getPhaseCode(mat) !== PHASE_NONE) {
        break;
      }
      const req = getOverburdenDepth(mat);
      if (req === 0) {
        break;
      }
      const depthAbove = overburden + (y - by);
      if (depthAbove >= req && host.getUpdatedAt(x, by, z) !== stamp) {
        const target = getCompactsTo(mat);
        if (target !== EMPTY) {
          host.compactCell(x, by, z, target as MaterialId, stamp);
        }
      }
    }
  }
}

function stepPowder(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  material: MaterialId,
  stamp: number,
  hasLiquid: boolean,
): void {
  if (y === 0) {
    tryOverburdenCompaction(host, x, y, z, material, EMPTY, stamp);
    return;
  }
  const belowY = y - 1;
  const belowMat = host.getCell(x, belowY, z);

  if (!hasLiquid) {
    // Liquid-free fast path: only EMPTY cells can be displaced.
    if (belowMat === EMPTY) {
      host.swapVoxels(x, y, z, x, belowY, z, stamp);
      return;
    }

    if (x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1) {
      let cardMask = 0;
      if (host.getCell(x + 1, belowY, z) === EMPTY) cardMask |= 1;
      if (host.getCell(x - 1, belowY, z) === EMPTY) cardMask |= 2;
      if (host.getCell(x, belowY, z + 1) === EMPTY) cardMask |= 4;
      if (host.getCell(x, belowY, z - 1) === EMPTY) cardMask |= 8;
      if (cardMask !== 0) {
        const permBase = host.nextInt(PERM_INDICES.length) * 4;
        for (let k = 0; k < 4; k += 1) {
          const dir = PERM_DIR_IDX[permBase + k] as number;
          if ((cardMask & (1 << dir)) !== 0) {
            host.swapVoxels(
              x,
              y,
              z,
              x + (CARDINAL_DX[dir] as number),
              belowY,
              z + (CARDINAL_DZ[dir] as number),
              stamp,
            );
            return;
          }
        }
      }

      let diagMask = 0;
      if (host.getCell(x + 1, belowY, z + 1) === EMPTY) diagMask |= 1;
      if (host.getCell(x - 1, belowY, z + 1) === EMPTY) diagMask |= 2;
      if (host.getCell(x + 1, belowY, z - 1) === EMPTY) diagMask |= 4;
      if (host.getCell(x - 1, belowY, z - 1) === EMPTY) diagMask |= 8;
      if (diagMask !== 0) {
        const permBase = host.nextInt(PERM_INDICES.length) * 4;
        for (let k = 0; k < 4; k += 1) {
          const dir = PERM_DIR_IDX[permBase + k] as number;
          if ((diagMask & (1 << dir)) === 0) {
            continue;
          }
          const dx = DIAG_DX[dir] as number;
          const dz = DIAG_DZ[dir] as number;
          if (host.getCell(x + dx, y, z) !== EMPTY && host.getCell(x, y, z + dz) !== EMPTY) {
            continue;
          }
          host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
          return;
        }
      }

      tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
      return;
    }
  }

  const sourceDensity = getDensity(material);

  // 1. Fall straight down into air or sink through lighter liquids.
  if (canDisplaceCell(belowMat, sourceDensity)) {
    host.swapVoxels(x, y, z, x, belowY, z, stamp);
    return;
  }

  // Interior fast path: cache 4-bit masks so permutation loops never re-query `getCell`.
  if (x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1) {
    let cardMask = 0;
    if (canDisplaceCell(host.getCell(x + 1, belowY, z), sourceDensity)) cardMask |= 1;
    if (canDisplaceCell(host.getCell(x - 1, belowY, z), sourceDensity)) cardMask |= 2;
    if (canDisplaceCell(host.getCell(x, belowY, z + 1), sourceDensity)) cardMask |= 4;
    if (canDisplaceCell(host.getCell(x, belowY, z - 1), sourceDensity)) cardMask |= 8;

    if (cardMask !== 0) {
      const permBase = host.nextInt(PERM_INDICES.length) * 4;
      for (let k = 0; k < 4; k += 1) {
        const dir = PERM_DIR_IDX[permBase + k] as number;
        if ((cardMask & (1 << dir)) !== 0) {
          host.swapVoxels(
            x,
            y,
            z,
            x + (CARDINAL_DX[dir] as number),
            belowY,
            z + (CARDINAL_DZ[dir] as number),
            stamp,
          );
          return;
        }
      }
    }

    let diagMask = 0;
    if (canDisplaceCell(host.getCell(x + 1, belowY, z + 1), sourceDensity)) diagMask |= 1;
    if (canDisplaceCell(host.getCell(x - 1, belowY, z + 1), sourceDensity)) diagMask |= 2;
    if (canDisplaceCell(host.getCell(x + 1, belowY, z - 1), sourceDensity)) diagMask |= 4;
    if (canDisplaceCell(host.getCell(x - 1, belowY, z - 1), sourceDensity)) diagMask |= 8;

    if (diagMask === 0) {
      tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
      return;
    }

    const permBase = host.nextInt(PERM_INDICES.length) * 4;
    for (let k = 0; k < 4; k += 1) {
      const dir = PERM_DIR_IDX[permBase + k] as number;
      if ((diagMask & (1 << dir)) === 0) {
        continue;
      }
      const dx = DIAG_DX[dir] as number;
      const dz = DIAG_DZ[dir] as number;
      if (
        !canDisplaceCell(host.getCell(x + dx, y, z), sourceDensity) &&
        !canDisplaceCell(host.getCell(x, y, z + dz), sourceDensity)
      ) {
        continue;
      }
      host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
      return;
    }
    tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
    return;
  }

  // 2. Slide down cardinal slopes (±X, ±Z) in uniformly random order.
  const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
  for (let k = 0; k < 8; k += 2) {
    const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
    const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
    if (tryDisplace(host, x, y, z, x + dx, belowY, z + dz, material, stamp)) {
      return;
    }
  }

  // 3. Slide down corner diagonals (±X, ±Z) for natural 3D conical piling.
  const diagBase = host.nextInt(PERM_INDICES.length) * 8;
  for (let k = 0; k < 8; k += 2) {
    const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
    const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
    const tx = x + dx;
    const tz = z + dz;
    // Avoid squeezing through a sealed diagonal solid corner.
    if (
      !isPassableByDensity(host, tx, y, z, material) &&
      !isPassableByDensity(host, x, y, tz, material)
    ) {
      continue;
    }
    if (tryDisplace(host, x, y, z, tx, belowY, tz, material, stamp)) {
      return;
    }
  }
  tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
}

function stepLiquid(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  material: MaterialId,
  stamp: number,
): void {
  const sourceDensity = getDensity(material);
  let latMask = -1;

  if (y > 0) {
    const belowY = y - 1;
    if (canDisplaceCell(host.getCell(x, belowY, z), sourceDensity)) {
      host.swapVoxels(x, y, z, x, belowY, z, stamp);
      return;
    }

    const isInterior = x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1;
    if (isInterior) {
      let cardDownMask = 0;
      if (canDisplaceCell(host.getCell(x + 1, belowY, z), sourceDensity)) cardDownMask |= 1;
      if (canDisplaceCell(host.getCell(x - 1, belowY, z), sourceDensity)) cardDownMask |= 2;
      if (canDisplaceCell(host.getCell(x, belowY, z + 1), sourceDensity)) cardDownMask |= 4;
      if (canDisplaceCell(host.getCell(x, belowY, z - 1), sourceDensity)) cardDownMask |= 8;
      if (cardDownMask !== 0) {
        const permBase = host.nextInt(PERM_INDICES.length) * 4;
        for (let k = 0; k < 4; k += 1) {
          const dir = PERM_DIR_IDX[permBase + k] as number;
          if ((cardDownMask & (1 << dir)) !== 0) {
            host.swapVoxels(
              x,
              y,
              z,
              x + (CARDINAL_DX[dir] as number),
              belowY,
              z + (CARDINAL_DZ[dir] as number),
              stamp,
            );
            return;
          }
        }
      }

      let diagDownMask = 0;
      if (canDisplaceCell(host.getCell(x + 1, belowY, z + 1), sourceDensity)) diagDownMask |= 1;
      if (canDisplaceCell(host.getCell(x - 1, belowY, z + 1), sourceDensity)) diagDownMask |= 2;
      if (canDisplaceCell(host.getCell(x + 1, belowY, z - 1), sourceDensity)) diagDownMask |= 4;
      if (canDisplaceCell(host.getCell(x - 1, belowY, z - 1), sourceDensity)) diagDownMask |= 8;
      if (diagDownMask !== 0) {
        const permBase = host.nextInt(PERM_INDICES.length) * 4;
        for (let k = 0; k < 4; k += 1) {
          const dir = PERM_DIR_IDX[permBase + k] as number;
          if ((diagDownMask & (1 << dir)) === 0) {
            continue;
          }
          const dx = DIAG_DX[dir] as number;
          const dz = DIAG_DZ[dir] as number;
          if (
            !canDisplaceCell(host.getCell(x + dx, y, z), sourceDensity) &&
            !canDisplaceCell(host.getCell(x, y, z + dz), sourceDensity)
          ) {
            continue;
          }
          host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
          return;
        }
      }

      // Cache lateral 4-bit mask to skip PRNG when all 4 neighbors are blocked and skip blocked dirs.
      latMask = 0;
      if (host.getCell(x + 1, y, z) === EMPTY) latMask |= 1;
      if (host.getCell(x - 1, y, z) === EMPTY) latMask |= 2;
      if (host.getCell(x, y, z + 1) === EMPTY) latMask |= 4;
      if (host.getCell(x, y, z - 1) === EMPTY) latMask |= 8;
      if (latMask === 0) {
        return;
      }
    } else {
      const cardinalDownBase = host.nextInt(PERM_INDICES.length) * 8;
      for (let k = 0; k < 8; k += 2) {
        const dx = CARDINAL_PERMS[cardinalDownBase + k] ?? 0;
        const dz = CARDINAL_PERMS[cardinalDownBase + k + 1] ?? 0;
        if (tryDisplace(host, x, y, z, x + dx, belowY, z + dz, material, stamp)) {
          return;
        }
      }

      const diagDownBase = host.nextInt(PERM_INDICES.length) * 8;
      for (let k = 0; k < 8; k += 2) {
        const dx = DIAGONAL_PERMS[diagDownBase + k] ?? 0;
        const dz = DIAGONAL_PERMS[diagDownBase + k + 1] ?? 0;
        const tx = x + dx;
        const tz = z + dz;
        if (
          !isPassableByDensity(host, tx, y, z, material) &&
          !isPassableByDensity(host, x, y, tz, material)
        ) {
          continue;
        }
        if (tryDisplace(host, x, y, z, tx, belowY, tz, material, stamp)) {
          return;
        }
      }
    }
  } else if (x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1) {
    latMask = 0;
    if (host.getCell(x + 1, y, z) === EMPTY) latMask |= 1;
    if (host.getCell(x - 1, y, z) === EMPTY) latMask |= 2;
    if (host.getCell(x, y, z + 1) === EMPTY) latMask |= 4;
    if (host.getCell(x, y, z - 1) === EMPTY) latMask |= 8;
    if (latMask === 0) {
      return;
    }
  }

  // Flow laterally across both X and Z axes in uniformly random order.
  if (latMask >= 0) {
    const permBase = host.nextInt(PERM_INDICES.length) * 4;
    for (let k = 0; k < 4; k += 1) {
      const dir = PERM_DIR_IDX[permBase + k] as number;
      if ((latMask & (1 << dir)) === 0) {
        continue;
      }
      if (
        tryFlowHorizontally(
          host,
          x,
          y,
          z,
          CARDINAL_DX[dir] as number,
          CARDINAL_DZ[dir] as number,
          stamp,
        )
      ) {
        return;
      }
    }
    return;
  }

  const flowBase = host.nextInt(PERM_INDICES.length) * 8;
  for (let k = 0; k < 8; k += 2) {
    const dx = CARDINAL_PERMS[flowBase + k] ?? 0;
    const dz = CARDINAL_PERMS[flowBase + k + 1] ?? 0;
    if (tryFlowHorizontally(host, x, y, z, dx, dz, stamp)) {
      return;
    }
  }
}

function tryFlowHorizontally(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  dx: number,
  dz: number,
  stamp: number,
): boolean {
  let targetX = x;
  let targetZ = z;

  for (let dist = 1; dist <= WATER_DISPERSION; dist += 1) {
    const nx = x + dx * dist;
    const nz = z + dz * dist;
    if (!host.inBounds(nx, y, nz)) {
      break;
    }
    if (host.getCell(nx, y, nz) !== MaterialId.Empty) {
      break;
    }
    targetX = nx;
    targetZ = nz;

    // Stop at the edge of a drop-off so water pours into depressions naturally.
    if (y > 0 && host.getCell(nx, y - 1, nz) === MaterialId.Empty) {
      break;
    }
  }

  if (targetX === x && targetZ === z) {
    return false;
  }

  host.swapVoxels(x, y, z, targetX, y, targetZ, stamp);
  return true;
}

function isPassableByDensity(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  sourceMaterial: MaterialId,
): boolean {
  if (!host.inBounds(x, y, z)) {
    return false;
  }
  const mat = host.getCell(x, y, z);
  if (mat === EMPTY) {
    return true;
  }
  const phase = mat < BUILTIN_MATERIAL_COUNT ? (BUILTIN_PHASE[mat] as number) : getPhaseCode(mat);
  return phase === PHASE_LIQUID && getDensity(sourceMaterial) > getDensity(mat);
}

function tryDisplace(
  host: VoxelCellularHost,
  sx: number,
  sy: number,
  sz: number,
  tx: number,
  ty: number,
  tz: number,
  sourceMaterial: MaterialId,
  stamp: number,
): boolean {
  if (!host.inBounds(tx, ty, tz)) {
    return false;
  }
  const targetMaterial = host.getCell(tx, ty, tz);
  if (targetMaterial === EMPTY) {
    host.swapVoxels(sx, sy, sz, tx, ty, tz, stamp);
    return true;
  }

  const targetPhase =
    targetMaterial < BUILTIN_MATERIAL_COUNT
      ? (BUILTIN_PHASE[targetMaterial] as number)
      : getPhaseCode(targetMaterial);
  if (targetPhase === PHASE_LIQUID && getDensity(sourceMaterial) > getDensity(targetMaterial)) {
    host.swapVoxels(sx, sy, sz, tx, ty, tz, stamp);
    return true;
  }

  return false;
}
