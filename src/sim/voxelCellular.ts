import { MATERIALS, MaterialId } from "./materials.ts";
import type { VoxelChunkTracker } from "./voxelChunks.ts";

export const WATER_DISPERSION = 4;

const PERM_INDICES: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 1, 3, 2],
  [0, 2, 1, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [0, 3, 2, 1],
  [1, 0, 2, 3],
  [1, 0, 3, 2],
  [1, 2, 0, 3],
  [1, 2, 3, 0],
  [1, 3, 0, 2],
  [1, 3, 2, 0],
  [2, 0, 1, 3],
  [2, 0, 3, 1],
  [2, 1, 0, 3],
  [2, 1, 3, 0],
  [2, 3, 0, 1],
  [2, 3, 1, 0],
  [3, 0, 1, 2],
  [3, 0, 2, 1],
  [3, 1, 0, 2],
  [3, 1, 2, 0],
  [3, 2, 0, 1],
  [3, 2, 1, 0],
];

function buildOffsetPermutations(
  offsets: readonly (readonly [dx: number, dz: number])[],
): Int8Array {
  const table = new Int8Array(PERM_INDICES.length * 8);
  let cursor = 0;
  for (const perm of PERM_INDICES) {
    for (const dirIndex of perm) {
      const offset = offsets[dirIndex];
      table[cursor++] = offset?.[0] ?? 0;
      table[cursor++] = offset?.[1] ?? 0;
    }
  }
  return table;
}

const CARDINAL_PERMS = buildOffsetPermutations([
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
]);

const DIAGONAL_PERMS = buildOffsetPermutations([
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
]);

/** Minimal grid contract required by the 3D cellular automata stepper (DOM-free). */
export interface VoxelCellularHost {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly cells: Uint8Array;
  readonly updatedAt: Uint32Array;
  inBounds(x: number, y: number, z: number): boolean;
  indexOf(x: number, y: number, z: number): number;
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

  // Cycle across all 4 horizontal sweep directions over 4 ticks to eliminate bias.
  const xForward = (stamp & 1) === 1;
  const zForward = ((stamp >> 1) & 1) === 1;
  const chunkSize = chunks.chunkSize;
  const activeChunks = chunks.currentActiveChunks;
  const activeLayerCounts = chunks.currentActiveLayerCounts;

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
          if (activeChunks[chunkRowBase + cx] === 0) {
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

          for (let z = zStart; z !== zEnd; z += zStep) {
            const rowOffset = yOffset + z * host.strideZ;
            for (let x = xStart; x !== xEnd; x += xStep) {
              const idx = rowOffset + x;
              if (host.updatedAt[idx] === stamp) {
                continue;
              }
              const material = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
              if (material === MaterialId.Empty) {
                continue;
              }
              const phase = MATERIALS[material].phase;
              if (phase === "powder") {
                stepPowder(host, x, y, z, idx, material, stamp);
              } else if (phase === "liquid") {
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

  // 1. Fall straight down into air or sink through lighter liquids.
  if (tryDisplace(host, x, y, z, idx, x, belowY, z, material, stamp)) {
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
