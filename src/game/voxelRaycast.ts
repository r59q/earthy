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
  const allowPlaneFallback = options.allowPlaneFallback ?? true;
  const fallbackPlaneY = options.fallbackPlaneY ?? 0;

  const { origin, direction } = ray;
  const dx = direction.x;
  const dy = direction.y;
  const dz = direction.z;

  const dirLen = Math.hypot(dx, dy, dz);
  if (!(dirLen > EPSILON)) {
    return null;
  }

  // Slab intersection against world AABB [0, width] x [0, height] x [0, depth].
  let tMin = 0;
  let tMax = Number.POSITIVE_INFINITY;
  let entryNx = 0;
  let entryNy = 0;
  let entryNz = 0;

  // X slab
  if (Math.abs(dx) < EPSILON) {
    if (origin.x < 0 || origin.x > world.width) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  } else {
    const invDx = 1 / dx;
    let tx1 = (0 - origin.x) * invDx;
    let tx2 = (world.width - origin.x) * invDx;
    let nx = -1;
    if (tx1 > tx2) {
      const tmp = tx1;
      tx1 = tx2;
      tx2 = tmp;
      nx = 1;
    }
    if (tx1 > tMin) {
      tMin = tx1;
      entryNx = nx;
      entryNy = 0;
      entryNz = 0;
    }
    if (tx2 < tMax) {
      tMax = tx2;
    }
    if (tMin > tMax) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  }

  // Y slab
  if (Math.abs(dy) < EPSILON) {
    if (origin.y < 0 || origin.y > world.height) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  } else {
    const invDy = 1 / dy;
    let ty1 = (0 - origin.y) * invDy;
    let ty2 = (world.height - origin.y) * invDy;
    let ny = -1;
    if (ty1 > ty2) {
      const tmp = ty1;
      ty1 = ty2;
      ty2 = tmp;
      ny = 1;
    }
    if (ty1 > tMin) {
      tMin = ty1;
      entryNx = 0;
      entryNy = ny;
      entryNz = 0;
    }
    if (ty2 < tMax) {
      tMax = ty2;
    }
    if (tMin > tMax) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  }

  // Z slab
  if (Math.abs(dz) < EPSILON) {
    if (origin.z < 0 || origin.z > world.depth) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  } else {
    const invDz = 1 / dz;
    let tz1 = (0 - origin.z) * invDz;
    let tz2 = (world.depth - origin.z) * invDz;
    let nz = -1;
    if (tz1 > tz2) {
      const tmp = tz1;
      tz1 = tz2;
      tz2 = tmp;
      nz = 1;
    }
    if (tz1 > tMin) {
      tMin = tz1;
      entryNx = 0;
      entryNy = 0;
      entryNz = nz;
    }
    if (tz2 < tMax) {
      tMax = tz2;
    }
    if (tMin > tMax) {
      return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
    }
  }

  if (tMax < 0) {
    return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
  }

  // Nudge entry point slightly inside the volume to resolve boundary ties cleanly.
  const tStart = tMin > 0 ? tMin + ENTRY_NUDGE : 0;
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

  let nx = entryNx;
  let ny = entryNy;
  let nz = entryNz;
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

  return allowPlaneFallback ? intersectHorizontalPlane(world, ray, fallbackPlaneY) : null;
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
