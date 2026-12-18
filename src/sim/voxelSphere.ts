import { MaterialId } from "./materials.ts";

/** Minimal read-only 3D voxel grid layout required for sphere-overlap scans. */
export interface VoxelSphereGrid {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly cells: Uint8Array;
}

/** Mutable unit-normal scratch target `(normalX, normalY, normalZ)`. */
export interface MutableNormal3 {
  normalX: number;
  normalY: number;
  normalZ: number;
}

/**
 * Visitor invoked for each occupied voxel whose center `(x + 0.5, y + 0.5, z + 0.5)`
 * lies inside a scanned sphere. Return `true` to stop scanning early, or `false` to continue.
 */
export type SphereVoxelVisitor<TContext> = (
  x: number,
  y: number,
  z: number,
  ox: number,
  oy: number,
  oz: number,
  material: MaterialId,
  context: TContext,
) => boolean;

const NORMAL_EPSILON = 1e-6;

function stopOnFirstOccupied(): boolean {
  return true;
}

/**
 * Visit every in-bounds occupied voxel whose center `(x + 0.5, y + 0.5, z + 0.5)` lies
 * within `radius` of `(cx, cy, cz)` in deterministic `(y, z, x)` order.
 *
 * Pass a module-level or pre-bound visitor function alongside a reusable scratch `context`
 * so hot simulation paths allocate neither closures nor heap objects.
 *
 * Returns `true` when `visit` stops the scan early, and `false` otherwise.
 */
export function scanOccupiedSphereVoxels<TContext>(
  grid: VoxelSphereGrid,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
  visit: SphereVoxelVisitor<TContext>,
  context: TContext,
): boolean {
  if (!(radius >= 0)) {
    return false;
  }

  const rSq = radius * radius;
  const minX = Math.max(0, Math.floor(cx - radius));
  const maxX = Math.min(grid.width - 1, Math.floor(cx + radius));
  const minY = Math.max(0, Math.floor(cy - radius));
  const maxY = Math.min(grid.height - 1, Math.floor(cy + radius));
  const minZ = Math.max(0, Math.floor(cz - radius));
  const maxZ = Math.min(grid.depth - 1, Math.floor(cz + radius));

  if (minX > maxX || minY > maxY || minZ > maxZ) {
    return false;
  }

  const cells = grid.cells;
  const strideY = grid.strideY;
  const strideZ = grid.strideZ;

  for (let y = minY; y <= maxY; y += 1) {
    const oy = y + 0.5 - cy;
    const oySq = oy * oy;
    const yOffset = y * strideY;
    for (let z = minZ; z <= maxZ; z += 1) {
      const oz = z + 0.5 - cz;
      const oyzSq = oySq + oz * oz;
      if (oyzSq > rSq) {
        continue;
      }
      const rowOffset = yOffset + z * strideZ;
      for (let x = minX; x <= maxX; x += 1) {
        const ox = x + 0.5 - cx;
        if (ox * ox + oyzSq > rSq) {
          continue;
        }
        const material = (cells[rowOffset + x] ?? MaterialId.Empty) as MaterialId;
        if (material !== MaterialId.Empty && visit(x, y, z, ox, oy, oz, material, context)) {
          return true;
        }
      }
    }
  }

  return false;
}

/**
 * True when any in-bounds occupied voxel center lies within `radius` of `(cx, cy, cz)`.
 * Out-of-bounds space is treated as open air.
 */
export function hasSphereVoxelOverlap(
  grid: VoxelSphereGrid,
  cx: number,
  cy: number,
  cz: number,
  radius: number,
): boolean {
  return scanOccupiedSphereVoxels(grid, cx, cy, cz, radius, stopOnFirstOccupied, undefined);
}

/**
 * Normalize an accumulated outward contact normal into `out`, falling back to `+Y`
 * when the vector is degenerate.
 */
export function normalizeOutwardNormal<T extends MutableNormal3>(
  nx: number,
  ny: number,
  nz: number,
  out: T,
): T {
  const len = Math.hypot(nx, ny, nz);
  if (len > NORMAL_EPSILON) {
    const inv = 1 / len;
    out.normalX = nx * inv;
    out.normalY = ny * inv;
    out.normalZ = nz * inv;
  } else {
    out.normalX = 0;
    out.normalY = 1;
    out.normalZ = 0;
  }
  return out;
}
