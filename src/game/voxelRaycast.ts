import type { Ray3D } from "../render/voxelRenderer.ts";
import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";

export interface VoxelCoord {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface VoxelRaycastHit {
  /** Hit voxel coordinates (the occupied voxel struck, or target-plane voxel on fallback). */
  readonly voxel: VoxelCoord;
  /** Outward cardinal normal of the struck voxel face (or `+Y` on fallback plane hits). */
  readonly normal: VoxelCoord;
  /** Adjacent voxel on the entry face (clamped into world bounds) for additive surface painting. */
  readonly adjacent: VoxelCoord;
  /** Ray parameter `t` from `ray.origin` to the hit surface. */
  readonly distance: number;
  /** Whether the ray hit an occupied voxel or fell back to the horizontal target plane. */
  readonly kind: "voxel" | "plane";
}

export interface VoxelRaycastOptions {
  /** Horizontal Y plane used when the ray misses all occupied voxels (default `0`). */
  fallbackPlaneY?: number;
  /** Whether to fall back to the horizontal target plane on voxel miss (default `true`). */
  allowPlaneFallback?: boolean;
}

const EPSILON = 1e-6;
const ENTRY_NUDGE = 1e-4;

function clampInt(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, Math.floor(value)));
}

/**
 * Intersect a 3D ray with the horizontal plane `y = planeY` bounded to the world's XZ footprint.
 * Used when the ray misses occupied voxels (such as painting onto an empty cleared world).
 */
export function intersectHorizontalPlane(
  world: Pick<VoxelWorld, "width" | "height" | "depth">,
  ray: Ray3D,
  planeY = 0,
): VoxelRaycastHit | null {
  const dy = ray.direction.y;
  if (Math.abs(dy) < EPSILON) {
    return null;
  }

  const t = (planeY - ray.origin.y) / dy;
  if (!Number.isFinite(t) || t < 0) {
    return null;
  }

  const hx = ray.origin.x + ray.direction.x * t;
  const hz = ray.origin.z + ray.direction.z * t;
  if (hx < 0 || hx > world.width || hz < 0 || hz > world.depth) {
    return null;
  }

  const vx = clampInt(hx, 0, world.width - 1);
  const vy = clampInt(planeY, 0, world.height - 1);
  const vz = clampInt(hz, 0, world.depth - 1);
  const coord: VoxelCoord = { x: vx, y: vy, z: vz };

  return {
    voxel: coord,
    normal: { x: 0, y: 1, z: 0 },
    adjacent: coord,
    distance: t,
    kind: "plane",
  };
}

interface SlabIntersection {
  tMin: number;
  tMax: number;
  normalAxis: -1 | 0 | 1 | 2;
  normalSign: number;
}

function clipRayToSlab(
  slab: SlabIntersection,
  origin: number,
  direction: number,
  maxBound: number,
  axis: 0 | 1 | 2,
): boolean {
  if (Math.abs(direction) < EPSILON) {
    return origin >= 0 && origin <= maxBound;
  }

  const invDir = 1 / direction;
  let t1 = (0 - origin) * invDir;
  let t2 = (maxBound - origin) * invDir;
  let normalSign = -1;
  if (t1 > t2) {
    const tmp = t1;
    t1 = t2;
    t2 = tmp;
    normalSign = 1;
  }

  if (t1 > slab.tMin) {
    slab.tMin = t1;
    slab.normalAxis = axis;
    slab.normalSign = normalSign;
  }
  if (t2 < slab.tMax) {
    slab.tMax = t2;
  }
  return slab.tMin <= slab.tMax;
}

function raycastOccupiedVoxel(
  world: Pick<VoxelWorld, "width" | "height" | "depth" | "cells" | "inBounds" | "indexOf">,
  ray: Ray3D,
): VoxelRaycastHit | null {
  const { origin, direction } = ray;
  const dx = direction.x;
  const dy = direction.y;
  const dz = direction.z;

  // Slab intersection against world AABB [0, width] x [0, height] x [0, depth].
  const slab: SlabIntersection = {
    tMin: 0,
    tMax: Number.POSITIVE_INFINITY,
    normalAxis: -1,
    normalSign: 0,
  };
  if (
    !clipRayToSlab(slab, origin.x, dx, world.width, 0) ||
    !clipRayToSlab(slab, origin.y, dy, world.height, 1) ||
    !clipRayToSlab(slab, origin.z, dz, world.depth, 2) ||
    slab.tMax < 0
  ) {
    return null;
  }

  // Nudge entry point slightly inside the volume to resolve boundary ties cleanly.
  const tStart = slab.tMin > 0 ? slab.tMin + ENTRY_NUDGE : 0;
  const startX = Math.max(0, Math.min(world.width - EPSILON, origin.x + dx * tStart));
  const startY = Math.max(0, Math.min(world.height - EPSILON, origin.y + dy * tStart));
  const startZ = Math.max(0, Math.min(world.depth - EPSILON, origin.z + dz * tStart));

  let x = Math.floor(startX);
  let y = Math.floor(startY);
  let z = Math.floor(startZ);

  const stepX = dx > EPSILON ? 1 : dx < -EPSILON ? -1 : 0;
  const stepY = dy > EPSILON ? 1 : dy < -EPSILON ? -1 : 0;
  const stepZ = dz > EPSILON ? 1 : dz < -EPSILON ? -1 : 0;

  const tDeltaX = stepX !== 0 ? Math.abs(1 / dx) : Number.POSITIVE_INFINITY;
  const tDeltaY = stepY !== 0 ? Math.abs(1 / dy) : Number.POSITIVE_INFINITY;
  const tDeltaZ = stepZ !== 0 ? Math.abs(1 / dz) : Number.POSITIVE_INFINITY;

  let tMaxX =
    stepX > 0 ? (x + 1 - startX) / dx : stepX < 0 ? (startX - x) / -dx : Number.POSITIVE_INFINITY;
  let tMaxY =
    stepY > 0 ? (y + 1 - startY) / dy : stepY < 0 ? (startY - y) / -dy : Number.POSITIVE_INFINITY;
  let tMaxZ =
    stepZ > 0 ? (z + 1 - startZ) / dz : stepZ < 0 ? (startZ - z) / -dz : Number.POSITIVE_INFINITY;

  let nx = slab.normalAxis === 0 ? slab.normalSign : 0;
  let ny = slab.normalAxis === 1 ? slab.normalSign : 0;
  let nz = slab.normalAxis === 2 ? slab.normalSign : 0;
  let tTravel = 0;

  const maxSteps = world.width + world.height + world.depth + 4;
  for (let step = 0; step < maxSteps; step += 1) {
    if (!world.inBounds(x, y, z)) {
      break;
    }

    const cell = world.cells[world.indexOf(x, y, z)] ?? MaterialId.Empty;
    if (cell !== MaterialId.Empty) {
      const adjX = Math.max(0, Math.min(world.width - 1, x + nx));
      const adjY = Math.max(0, Math.min(world.height - 1, y + ny));
      const adjZ = Math.max(0, Math.min(world.depth - 1, z + nz));
      return {
        voxel: { x, y, z },
        normal: { x: nx, y: ny, z: nz },
        adjacent: { x: adjX, y: adjY, z: adjZ },
        distance: tStart + tTravel,
        kind: "voxel",
      };
    }

    if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
      tTravel = tMaxX;
      x += stepX;
      tMaxX += tDeltaX;
      nx = -stepX;
      ny = 0;
      nz = 0;
    } else if (tMaxY <= tMaxZ) {
      tTravel = tMaxY;
      y += stepY;
      tMaxY += tDeltaY;
      nx = 0;
      ny = -stepY;
      nz = 0;
    } else {
      tTravel = tMaxZ;
      z += stepZ;
      tMaxZ += tDeltaZ;
      nx = 0;
      ny = 0;
      nz = -stepZ;
    }
  }

  return null;
}

/**
 * Traverse a 3D ray through `world` using Amanatides & Woo 3D DDA to find the first occupied voxel
 * and its outward entry face normal. If no occupied voxel is struck and `allowPlaneFallback` is
 * enabled, falls back to intersecting the horizontal target plane within the world's XZ bounds.
 */
export function raycastVoxelWorld(
  world: Pick<VoxelWorld, "width" | "height" | "depth" | "cells" | "inBounds" | "indexOf">,
  ray: Ray3D,
  options: VoxelRaycastOptions = {},
): VoxelRaycastHit | null {
  const { direction } = ray;
  if (!(Math.hypot(direction.x, direction.y, direction.z) > EPSILON)) {
    return null;
  }

  const voxelHit = raycastOccupiedVoxel(world, ray);
  if (voxelHit) {
    return voxelHit;
  }

  if (!(options.allowPlaneFallback ?? true)) {
    return null;
  }
  return intersectHorizontalPlane(world, ray, options.fallbackPlaneY ?? 0);
}

/**
 * Resolve the target voxel coordinate for a brush application:
 * - Erasing (`MaterialId.Empty`) carves directly at the struck occupied voxel.
 * - Painting (`Sand`, `Water`, `Stone`, etc.) places onto the adjacent empty voxel on the entry face.
 */
export function resolveBrushTarget(hit: VoxelRaycastHit, material: MaterialId): VoxelCoord {
  if (material === MaterialId.Empty || hit.kind === "plane") {
    return hit.voxel;
  }
  return hit.adjacent;
}
