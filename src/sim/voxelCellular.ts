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

const LAYER_CHUNK_SCRATCH_CAP = 64;
const layerChunkScratch = new Int32Array(LAYER_CHUNK_SCRATCH_CAP);
const layerKeyScratch = new Int32Array(LAYER_CHUNK_SCRATCH_CAP);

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

  for (let z = zStart; z !== zEnd; z += zStep) {
    const lz = z - chunkZMin;
    const rowLocalBase = yLocalBase + lz * cs;
    const interiorZ = lz > 0 && lz < maxInteriorLz;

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
        if (!hasLiquid && ly > 0 && interiorZ && lx > 0 && lx < maxInteriorLx) {
          const belowIdx = localIdx - chunkArea;
          const belowMat = (chunkCells[belowIdx] ?? EMPTY) as MaterialId;
          if (belowMat === EMPTY) {
            host.swapVoxels(x, y, z, x, y - 1, z, stamp);
            chunkCells = storage.cells[chunkIdx];
            if (!chunkCells) return;
            chunkUpd = storage.updatedAt[chunkIdx];
            continue;
          }

          if (
            chunkCells[belowIdx - 1] === EMPTY ||
            chunkCells[belowIdx + 1] === EMPTY ||
            chunkCells[belowIdx - cs] === EMPTY ||
            chunkCells[belowIdx + cs] === EMPTY
          ) {
            const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
            for (let k = 0; k < 8; k += 2) {
              const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
              const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
              if (chunkCells[belowIdx + dz * cs + dx] === EMPTY) {
                host.swapVoxels(x, y, z, x + dx, y - 1, z + dz, stamp);
                chunkCells = storage.cells[chunkIdx];
                if (!chunkCells) return;
                chunkUpd = storage.updatedAt[chunkIdx];
                break;
              }
            }
            continue;
          }

          if (
            chunkCells[belowIdx - cs - 1] === EMPTY ||
            chunkCells[belowIdx - cs + 1] === EMPTY ||
            chunkCells[belowIdx + cs - 1] === EMPTY ||
            chunkCells[belowIdx + cs + 1] === EMPTY
          ) {
            const diagBase = host.nextInt(PERM_INDICES.length) * 8;
            let moved = false;
            for (let k = 0; k < 8; k += 2) {
              const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
              const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
              if (chunkCells[localIdx + dx] !== EMPTY && chunkCells[localIdx + dz * cs] !== EMPTY) {
                continue;
              }
              if (chunkCells[belowIdx + dz * cs + dx] === EMPTY) {
                host.swapVoxels(x, y, z, x + dx, y - 1, z + dz, stamp);
                chunkCells = storage.cells[chunkIdx];
                if (!chunkCells) return;
                chunkUpd = storage.updatedAt[chunkIdx];
                moved = true;
                break;
              }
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
          chunkCells = storage.cells[chunkIdx];
          if (!chunkCells) return;
          chunkUpd = storage.updatedAt[chunkIdx];
          continue;
        }

        stepPowder(host, x, y, z, material, stamp, hasLiquid);
        chunkCells = storage.cells[chunkIdx];
        if (!chunkCells) return;
        chunkUpd = storage.updatedAt[chunkIdx];
      } else {
        stepLiquid(host, x, y, z, material, stamp);
        chunkCells = storage.cells[chunkIdx];
        if (!chunkCells) return;
        chunkUpd = storage.updatedAt[chunkIdx];
      }
    }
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
  const subY = Math.floor((y - yMin) / subSize);
  const xzMask =
    subY < 2
      ? ((chunks.currentActiveSubMasksLo[chunkIdx] ?? 0) >>> (subY << 4)) & 0xffff
      : ((chunks.currentActiveSubMasksHi[chunkIdx] ?? 0) >>> ((subY - 2) << 4)) & 0xffff;
  if (xzMask === 0) {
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
  const chunksZ = chunks.chunksZ;
  const layerStride = chunksX * chunksZ;
  const activeChunks = chunks.currentActiveChunks;
  const activeLayerCounts = chunks.currentActiveLayerCounts;
  const activeList = chunks.currentActiveList;
  const activeTotal = chunks.activeChunkCount;
  const mobileCellCounts = chunks.chunkMobileCellCounts;
  const storage = host.storage;
  const hasLiquid = host.hasLiquidVoxels ?? true;

  const czStart = zForward ? 0 : chunksZ - 1;
  const czEnd = zForward ? chunksZ : -1;
  const czStep = zForward ? 1 : -1;

  const cxStart = xForward ? 0 : chunksX - 1;
  const cxEnd = xForward ? chunksX : -1;
  const cxStep = xForward ? 1 : -1;

  for (let cy = 0; cy < chunks.chunksY; cy += 1) {
    const layerActiveCount = activeLayerCounts[cy] ?? 0;
    if (layerActiveCount === 0) {
      continue;
    }

    const yMin = cy * chunkSize;
    const yMax = Math.min(host.height, yMin + chunkSize);
    const layerStartIdx = cy * layerStride;
    const layerEndIdx = layerStartIdx + layerStride;

    // Sparse path: when few chunks are active in this Y layer, gather and insertion-sort them
    // into exact (cz, cx) sweep order once per layer instead of scanning every (cz, cx) 32 times.
    if (layerActiveCount <= LAYER_CHUNK_SCRATCH_CAP) {
      let count = 0;
      for (let i = 0; i < activeTotal; i += 1) {
        const idx = activeList[i] ?? 0;
        if (idx < layerStartIdx || idx >= layerEndIdx) {
          continue;
        }
        if ((mobileCellCounts[idx] ?? 0) === 0) {
          continue;
        }
        const rem = idx - layerStartIdx;
        const cz = Math.floor(rem / chunksX);
        const cx = rem - cz * chunksX;
        const oz = zForward ? cz : chunksZ - 1 - cz;
        const ox = xForward ? cx : chunksX - 1 - cx;
        const key = oz * chunksX + ox;

        let pos = count;
        while (pos > 0 && (layerKeyScratch[pos - 1] ?? 0) > key) {
          layerKeyScratch[pos] = layerKeyScratch[pos - 1] ?? 0;
          layerChunkScratch[pos] = layerChunkScratch[pos - 1] ?? 0;
          pos -= 1;
        }
        layerKeyScratch[pos] = key;
        layerChunkScratch[pos] = idx;
        count += 1;
      }

      if (count === 0) {
        continue;
      }

      for (let y = yMin; y < yMax; y += 1) {
        for (let i = 0; i < count; i += 1) {
          const chunkIdx = layerChunkScratch[i] ?? 0;
          if ((mobileCellCounts[chunkIdx] ?? 0) === 0) {
            continue;
          }
          const rem = chunkIdx - layerStartIdx;
          const cz = Math.floor(rem / chunksX);
          const cx = rem - cz * chunksX;
          stepChunkAtSlice(
            host,
            storage,
            chunks,
            chunkIdx,
            cx,
            cy,
            cz,
            y,
            xForward,
            zForward,
            hasLiquid,
            stamp,
          );
        }
      }
      continue;
    }

    // Dense fallback: many active chunks in this Y layer.
    const chunkLayerBase = cy * chunksZ;
    for (let y = yMin; y < yMax; y += 1) {
      for (let cz = czStart; cz !== czEnd; cz += czStep) {
        const chunkRowBase = (chunkLayerBase + cz) * chunksX;
        for (let cx = cxStart; cx !== cxEnd; cx += cxStep) {
          const chunkIdx = chunkRowBase + cx;
          if (activeChunks[chunkIdx] === 0 || (mobileCellCounts[chunkIdx] ?? 0) === 0) {
            continue;
          }
          stepChunkAtSlice(
            host,
            storage,
            chunks,
            chunkIdx,
            cx,
            cy,
            cz,
            y,
            xForward,
            zForward,
            hasLiquid,
            stamp,
          );
        }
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

  let overburden = 0;
  const maxScanY = Math.min(host.height - 1, y + MAX_OVERBURDEN_SCAN);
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
      if (
        host.getCell(x - 1, belowY, z) === EMPTY ||
        host.getCell(x + 1, belowY, z) === EMPTY ||
        host.getCell(x, belowY, z - 1) === EMPTY ||
        host.getCell(x, belowY, z + 1) === EMPTY
      ) {
        const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
        for (let k = 0; k < 8; k += 2) {
          const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
          const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
          if (host.getCell(x + dx, belowY, z + dz) === EMPTY) {
            host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
            return;
          }
        }
      }

      if (
        host.getCell(x - 1, belowY, z - 1) === EMPTY ||
        host.getCell(x + 1, belowY, z - 1) === EMPTY ||
        host.getCell(x - 1, belowY, z + 1) === EMPTY ||
        host.getCell(x + 1, belowY, z + 1) === EMPTY
      ) {
        const diagBase = host.nextInt(PERM_INDICES.length) * 8;
        for (let k = 0; k < 8; k += 2) {
          const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
          const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
          if (host.getCell(x + dx, y, z) !== EMPTY && host.getCell(x, y, z + dz) !== EMPTY) {
            continue;
          }
          if (host.getCell(x + dx, belowY, z + dz) === EMPTY) {
            host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
            return;
          }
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

  // Interior fast path: skip PRNG and permutation loops when all 8 slope neighbors are blocked.
  if (x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1) {
    const canCardinal =
      canDisplaceCell(host.getCell(x - 1, belowY, z), sourceDensity) ||
      canDisplaceCell(host.getCell(x + 1, belowY, z), sourceDensity) ||
      canDisplaceCell(host.getCell(x, belowY, z - 1), sourceDensity) ||
      canDisplaceCell(host.getCell(x, belowY, z + 1), sourceDensity);

    if (canCardinal) {
      const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
      for (let k = 0; k < 8; k += 2) {
        const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
        const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
        if (canDisplaceCell(host.getCell(x + dx, belowY, z + dz), sourceDensity)) {
          host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
          return;
        }
      }
    }

    const canDiag =
      canDisplaceCell(host.getCell(x - 1, belowY, z - 1), sourceDensity) ||
      canDisplaceCell(host.getCell(x + 1, belowY, z - 1), sourceDensity) ||
      canDisplaceCell(host.getCell(x - 1, belowY, z + 1), sourceDensity) ||
      canDisplaceCell(host.getCell(x + 1, belowY, z + 1), sourceDensity);

    if (!canDiag) {
      tryOverburdenCompaction(host, x, y, z, material, belowMat, stamp);
      return;
    }

    const diagBase = host.nextInt(PERM_INDICES.length) * 8;
    for (let k = 0; k < 8; k += 2) {
      const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
      const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
      if (
        !canDisplaceCell(host.getCell(x + dx, y, z), sourceDensity) &&
        !canDisplaceCell(host.getCell(x, y, z + dz), sourceDensity)
      ) {
        continue;
      }
      if (canDisplaceCell(host.getCell(x + dx, belowY, z + dz), sourceDensity)) {
        host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
        return;
      }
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

  if (y > 0) {
    const belowY = y - 1;
    if (canDisplaceCell(host.getCell(x, belowY, z), sourceDensity)) {
      host.swapVoxels(x, y, z, x, belowY, z, stamp);
      return;
    }

    const isInterior = x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1;
    if (isInterior) {
      const canCardinalDown =
        canDisplaceCell(host.getCell(x - 1, belowY, z), sourceDensity) ||
        canDisplaceCell(host.getCell(x + 1, belowY, z), sourceDensity) ||
        canDisplaceCell(host.getCell(x, belowY, z - 1), sourceDensity) ||
        canDisplaceCell(host.getCell(x, belowY, z + 1), sourceDensity);
      if (canCardinalDown) {
        const cardinalDownBase = host.nextInt(PERM_INDICES.length) * 8;
        for (let k = 0; k < 8; k += 2) {
          const dx = CARDINAL_PERMS[cardinalDownBase + k] ?? 0;
          const dz = CARDINAL_PERMS[cardinalDownBase + k + 1] ?? 0;
          if (canDisplaceCell(host.getCell(x + dx, belowY, z + dz), sourceDensity)) {
            host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
            return;
          }
        }
      }

      const canDiagDown =
        canDisplaceCell(host.getCell(x - 1, belowY, z - 1), sourceDensity) ||
        canDisplaceCell(host.getCell(x + 1, belowY, z - 1), sourceDensity) ||
        canDisplaceCell(host.getCell(x - 1, belowY, z + 1), sourceDensity) ||
        canDisplaceCell(host.getCell(x + 1, belowY, z + 1), sourceDensity);
      if (canDiagDown) {
        const diagDownBase = host.nextInt(PERM_INDICES.length) * 8;
        for (let k = 0; k < 8; k += 2) {
          const dx = DIAGONAL_PERMS[diagDownBase + k] ?? 0;
          const dz = DIAGONAL_PERMS[diagDownBase + k + 1] ?? 0;
          if (
            !canDisplaceCell(host.getCell(x + dx, y, z), sourceDensity) &&
            !canDisplaceCell(host.getCell(x, y, z + dz), sourceDensity)
          ) {
            continue;
          }
          if (canDisplaceCell(host.getCell(x + dx, belowY, z + dz), sourceDensity)) {
            host.swapVoxels(x, y, z, x + dx, belowY, z + dz, stamp);
            return;
          }
        }
      }

      // Skip lateral PRNG when all 4 cardinal horizontal neighbors are blocked.
      if (
        host.getCell(x - 1, y, z) !== EMPTY &&
        host.getCell(x + 1, y, z) !== EMPTY &&
        host.getCell(x, y, z - 1) !== EMPTY &&
        host.getCell(x, y, z + 1) !== EMPTY
      ) {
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
  } else if (
    x > 0 &&
    x < host.width - 1 &&
    z > 0 &&
    z < host.depth - 1 &&
    host.getCell(x - 1, y, z) !== EMPTY &&
    host.getCell(x + 1, y, z) !== EMPTY &&
    host.getCell(x, y, z - 1) !== EMPTY &&
    host.getCell(x, y, z + 1) !== EMPTY
  ) {
    return;
  }

  // Flow laterally across both X and Z axes in uniformly random order.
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
