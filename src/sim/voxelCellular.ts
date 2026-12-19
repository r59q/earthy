import { CARDINAL_PERMS, DIAGONAL_PERMS, PERM_INDICES } from "./directions.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import type { VoxelChunkTracker } from "./voxelChunks.ts";
import type { VoxelGridReadonly } from "./voxelTypes.ts";

export const WATER_DISPERSION = 4;

const EMPTY = MaterialId.Empty;
const PHASE_NONE = 0;
const PHASE_POWDER = 1;
const PHASE_LIQUID = 2;

const BUILTIN_PHASE = new Uint8Array(8);
const BUILTIN_DENSITY = new Float32Array(8);
for (const id of Object.values(MaterialId)) {
  const spec = MATERIALS[id];
  BUILTIN_PHASE[id] =
    spec.phase === "powder" ? PHASE_POWDER : spec.phase === "liquid" ? PHASE_LIQUID : PHASE_NONE;
  BUILTIN_DENSITY[id] = spec.density;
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

/** Minimal grid contract required by the 3D cellular automata stepper (DOM-free). */
export interface VoxelCellularHost extends VoxelGridReadonly {
  readonly updatedAt: Uint32Array;
  nextInt(maxExclusive: number): number;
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
  ): void;
}

/**
 * Advance all active 3D cellular automata chunks (powder piling and liquid dispersion)
 * for one deterministic simulation tick with zero heap allocations.
 */
export function stepVoxelCellular(
  host: VoxelCellularHost,
  chunks: VoxelChunkTracker,
  stamp: number,
): void {
  if (chunks.activeChunkCount === 0) {
    return;
  }
  if (chunks.mobileCellCount === 0) {
    chunks.finishCellularStep();
    return;
  }

  // Cycle across all 4 horizontal sweep directions over 4 ticks to eliminate bias.
  const xForward = (stamp & 1) === 1;
  const zForward = ((stamp >> 1) & 1) === 1;
  const chunkSize = chunks.chunkSize;
  const activeChunks = chunks.currentActiveChunks;
  const activeLayerCounts = chunks.currentActiveLayerCounts;
  const mobileCellCounts = chunks.chunkMobileCellCounts;

  const czStart = zForward ? 0 : chunks.chunksZ - 1;
  const czEnd = zForward ? chunks.chunksZ : -1;
  const czStep = zForward ? 1 : -1;

  const cxStart = xForward ? 0 : chunks.chunksX - 1;
  const cxEnd = xForward ? chunks.chunksX : -1;
  const cxStep = xForward ? 1 : -1;

  for (let cy = 0; cy < chunks.chunksY; cy += 1) {
    if ((activeLayerCounts[cy] ?? 0) === 0) {
      continue;
    }

    const yMin = cy * chunkSize;
    const yMax = Math.min(host.height, yMin + chunkSize);
    const chunkLayerBase = cy * chunks.chunksZ;

    for (let y = yMin; y < yMax; y += 1) {
      const yOffset = y * host.strideY;

      for (let cz = czStart; cz !== czEnd; cz += czStep) {
        const zMin = cz * chunkSize;
        const zMax = Math.min(host.depth, zMin + chunkSize);
        const chunkRowBase = (chunkLayerBase + cz) * chunks.chunksX;

        for (let cx = cxStart; cx !== cxEnd; cx += cxStep) {
          const chunkIdx = chunkRowBase + cx;
          if (activeChunks[chunkIdx] === 0 || (mobileCellCounts[chunkIdx] ?? 0) === 0) {
            continue;
          }

          const xMin = cx * chunkSize;
          const xMax = Math.min(host.width, xMin + chunkSize);

          const zStart = zForward ? zMin : zMax - 1;
          const zEnd = zForward ? zMax : zMin - 1;
          const zStep = zForward ? 1 : -1;

          const xStart = xForward ? xMin : xMax - 1;
          const xEnd = xForward ? xMax : xMin - 1;
          const xStep = xForward ? 1 : -1;

          const cells = host.cells;
          const updatedAt = host.updatedAt;
          for (let z = zStart; z !== zEnd; z += zStep) {
            const rowOffset = yOffset + z * host.strideZ;
            for (let x = xStart; x !== xEnd; x += xStep) {
              const idx = rowOffset + x;
              const material = cells[idx] as MaterialId;
              if (material === EMPTY) {
                continue;
              }
              const phase =
                material < 8 ? (BUILTIN_PHASE[material] as number) : getPhaseCode(material);
              if (phase === PHASE_NONE) {
                continue;
              }
              if (updatedAt[idx] === stamp) {
                continue;
              }
              if (phase === PHASE_POWDER) {
                stepPowder(host, x, y, z, idx, material, stamp);
              } else {
                stepLiquid(host, x, y, z, idx, material, stamp);
              }
            }
          }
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
    targetMaterial < 8 ? (BUILTIN_PHASE[targetMaterial] as number) : getPhaseCode(targetMaterial);
  return phase === PHASE_LIQUID && sourceDensity > getDensity(targetMaterial);
}

function stepPowder(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  idx: number,
  material: MaterialId,
  stamp: number,
): void {
  if (y === 0) {
    return;
  }
  const belowY = y - 1;
  const cells = host.cells;
  const strideZ = host.strideZ;
  const belowIdx = idx - host.strideY;
  const sourceDensity = getDensity(material);

  // 1. Fall straight down into air or sink through lighter liquids.
  if (canDisplaceCell(cells[belowIdx] as number, sourceDensity)) {
    host.swapVoxels(x, y, z, idx, x, belowY, z, belowIdx, stamp);
    return;
  }

  // Interior fast path: skip PRNG and permutation loops when all 8 slope neighbors are blocked.
  if (x > 0 && x < host.width - 1 && z > 0 && z < host.depth - 1) {
    const canCardinal =
      canDisplaceCell(cells[belowIdx - 1] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx + 1] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx - strideZ] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx + strideZ] as number, sourceDensity);

    if (canCardinal) {
      const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
      for (let k = 0; k < 8; k += 2) {
        const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
        const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
        const targetIdx = belowIdx + dz * strideZ + dx;
        if (canDisplaceCell(cells[targetIdx] as number, sourceDensity)) {
          host.swapVoxels(x, y, z, idx, x + dx, belowY, z + dz, targetIdx, stamp);
          return;
        }
      }
    }

    const canDiag =
      canDisplaceCell(cells[belowIdx - 1 - strideZ] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx + 1 - strideZ] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx - 1 + strideZ] as number, sourceDensity) ||
      canDisplaceCell(cells[belowIdx + 1 + strideZ] as number, sourceDensity);

    if (!canDiag) {
      return;
    }

    const diagBase = host.nextInt(PERM_INDICES.length) * 8;
    for (let k = 0; k < 8; k += 2) {
      const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
      const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
      if (
        !canDisplaceCell(cells[idx + dx] as number, sourceDensity) &&
        !canDisplaceCell(cells[idx + dz * strideZ] as number, sourceDensity)
      ) {
        continue;
      }
      const targetIdx = belowIdx + dz * strideZ + dx;
      if (canDisplaceCell(cells[targetIdx] as number, sourceDensity)) {
        host.swapVoxels(x, y, z, idx, x + dx, belowY, z + dz, targetIdx, stamp);
        return;
      }
    }
    return;
  }

  // 2. Slide down cardinal slopes (±X, ±Z) in uniformly random order.
  const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
  for (let k = 0; k < 8; k += 2) {
    const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
    const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
    if (tryDisplace(host, x, y, z, idx, x + dx, belowY, z + dz, material, stamp)) {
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
    if (tryDisplace(host, x, y, z, idx, tx, belowY, tz, material, stamp)) {
      return;
    }
  }
}

function stepLiquid(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  idx: number,
  material: MaterialId,
  stamp: number,
): void {
  if (y > 0) {
    const belowY = y - 1;
    if (tryDisplace(host, x, y, z, idx, x, belowY, z, material, stamp)) {
      return;
    }

    const cardinalDownBase = host.nextInt(PERM_INDICES.length) * 8;
    for (let k = 0; k < 8; k += 2) {
      const dx = CARDINAL_PERMS[cardinalDownBase + k] ?? 0;
      const dz = CARDINAL_PERMS[cardinalDownBase + k + 1] ?? 0;
      if (tryDisplace(host, x, y, z, idx, x + dx, belowY, z + dz, material, stamp)) {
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
      if (tryDisplace(host, x, y, z, idx, tx, belowY, tz, material, stamp)) {
        return;
      }
    }
  }

  // Flow laterally across both X and Z axes in uniformly random order.
  const flowBase = host.nextInt(PERM_INDICES.length) * 8;
  for (let k = 0; k < 8; k += 2) {
    const dx = CARDINAL_PERMS[flowBase + k] ?? 0;
    const dz = CARDINAL_PERMS[flowBase + k + 1] ?? 0;
    if (tryFlowHorizontally(host, x, y, z, idx, dx, dz, stamp)) {
      return;
    }
  }
}

function tryFlowHorizontally(
  host: VoxelCellularHost,
  x: number,
  y: number,
  z: number,
  sourceIdx: number,
  dx: number,
  dz: number,
  stamp: number,
): boolean {
  let targetX = x;
  let targetZ = z;
  let targetIdx = sourceIdx;

  for (let dist = 1; dist <= WATER_DISPERSION; dist += 1) {
    const nx = x + dx * dist;
    const nz = z + dz * dist;
    if (!host.inBounds(nx, y, nz)) {
      break;
    }
    const nextIdx = host.indexOf(nx, y, nz);
    if (host.cells[nextIdx] !== MaterialId.Empty) {
      break;
    }
    targetX = nx;
    targetZ = nz;
    targetIdx = nextIdx;

    // Stop at the edge of a drop-off so water pours into depressions naturally.
    if (y > 0 && host.cells[nextIdx - host.strideY] === MaterialId.Empty) {
      break;
    }
  }

  if (targetIdx === sourceIdx) {
    return false;
  }

  host.swapVoxels(x, y, z, sourceIdx, targetX, y, targetZ, targetIdx, stamp);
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
  const mat = (host.cells[host.indexOf(x, y, z)] ?? MaterialId.Empty) as MaterialId;
  if (mat === MaterialId.Empty) {
    return true;
  }
  const spec = MATERIALS[mat];
  return spec.phase === "liquid" && MATERIALS[sourceMaterial].density > spec.density;
}

function tryDisplace(
  host: VoxelCellularHost,
  sx: number,
  sy: number,
  sz: number,
  sourceIdx: number,
  tx: number,
  ty: number,
  tz: number,
  sourceMaterial: MaterialId,
  stamp: number,
): boolean {
  if (!host.inBounds(tx, ty, tz)) {
    return false;
  }
  const targetIdx = host.indexOf(tx, ty, tz);
  const targetMaterial = (host.cells[targetIdx] ?? MaterialId.Empty) as MaterialId;
  if (targetMaterial === MaterialId.Empty) {
    host.swapVoxels(sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx, stamp);
    return true;
  }

  const sourceSpec = MATERIALS[sourceMaterial];
  const targetSpec = MATERIALS[targetMaterial];
  if (targetSpec.phase === "liquid" && sourceSpec.density > targetSpec.density) {
    host.swapVoxels(sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx, stamp);
    return true;
  }

  return false;
}
