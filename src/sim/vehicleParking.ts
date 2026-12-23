import type { Buggy, BuggyStart } from "./buggy.ts";
import { clamp } from "./math.ts";
import { type DrivingCourseLayout, sampleDrivingCourseSurfaceY } from "./voxelCourse.ts";
import { findSupportSurfaceY, type TerrainReadTarget, type WorldDimensions } from "./voxelTypes.ts";

export type DriveVehicleId = "buggy" | "skidsteer" | "excavator";

export const DRIVE_VEHICLE_IDS: readonly DriveVehicleId[] = ["buggy", "skidsteer", "excavator"];

export const VEHICLE_LABELS: Readonly<Record<DriveVehicleId, string>> = {
  buggy: "Buggy",
  skidsteer: "Skid-steer",
  excavator: "Excavator",
};

/** Physical horizontal footprint, vertical envelope, and relative mass for a vehicle type. */
export interface VehicleEnvelope {
  readonly halfLength: number;
  readonly halfWidth: number;
  /** Precomputed horizontal bounding radius `hypot(halfLength, halfWidth)` in voxels. */
  readonly boundingRadius: number;
  /** Approximate roof top height above chassis center Y in voxels. */
  readonly roofAboveChassis: number;
  /** Approximate wheel/track bottom depth below chassis center Y in voxels. */
  readonly bottomBelowChassis: number;
  /** Extra reach outside the vehicle hull where the player can board, in voxels. */
  readonly interactPadding: number;
  /** Lateral offset (left/right of chassis center) when exiting the vehicle, in voxels. */
  readonly exitSideOffset: number;
  /** Relative mass used for vehicle-to-vehicle collision impulse distribution. */
  readonly mass: number;
}

export const VEHICLE_ENVELOPES: Readonly<Record<DriveVehicleId, VehicleEnvelope>> = {
  buggy: {
    halfLength: 35,
    halfWidth: 21,
    boundingRadius: Math.hypot(35, 21),
    roofAboveChassis: 24,
    bottomBelowChassis: 20,
    interactPadding: 26,
    exitSideOffset: 28,
    mass: 1.0,
  },
  skidsteer: {
    halfLength: 24,
    halfWidth: 18,
    boundingRadius: Math.hypot(24, 18),
    roofAboveChassis: 33,
    bottomBelowChassis: 13,
    interactPadding: 26,
    exitSideOffset: 26,
    mass: 2.2,
  },
  excavator: {
    halfLength: 32,
    halfWidth: 23,
    boundingRadius: Math.hypot(32, 23),
    roofAboveChassis: 36,
    bottomBelowChassis: 14,
    interactPadding: 30,
    exitSideOffset: 31,
    mass: 4.5,
  },
};

export interface PlayerStartPose {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
}

export interface VehicleParkingLayout {
  readonly buggy: BuggyStart;
  readonly skidsteer: BuggyStart;
  readonly excavator: BuggyStart;
  readonly player: PlayerStartPose;
}

type ParkingTerrain = TerrainReadTarget & WorldDimensions;

function sampleGroundTop(
  x: number,
  z: number,
  layout: DrivingCourseLayout,
  worldHeight: number,
  terrain?: ParkingTerrain,
): number {
  const maxX = terrain ? terrain.width - 1 : layout.corridor.maxX - 1;
  const maxZ = terrain ? terrain.depth - 1 : layout.corridor.maxZ - 1;
  const ix = clamp(Math.floor(x), 0, Math.max(0, maxX));
  const iz = clamp(Math.floor(z), 0, Math.max(0, maxZ));
  if (terrain) {
    const sy = findSupportSurfaceY(terrain, ix, iz);
    if (sy >= 0) {
      return sy + 1;
    }
  }
  return sampleDrivingCourseSurfaceY(ix, iz, layout, worldHeight) + 1;
}

/**
 * Deterministically compute parked staging poses for all three vehicles (Buggy, Skid-steer,
 * Excavator) and the initial on-foot player spawn on a driving course.
 *
 * On wide courses (like the default 4480×256×512 proving ground), the Buggy sits centered on
 * `layout.start` with the Skid-steer parked to its left (`-Z`) and the Excavator parked to its
 * right (`+Z`), while the player starts on foot beside the lineup with all three vehicles in view.
 * On narrow custom worlds (used in compact tests), parking positions adapt cleanly inside the
 * corridor so no vehicle spawns off the edge or overlapping another vehicle.
 */
export function computeVehicleParkingLayout(
  layout: DrivingCourseLayout,
  worldHeight: number,
  terrain?: ParkingTerrain,
): VehicleParkingLayout {
  const { start, corridor } = layout;
  const corridorWidth = corridor.maxZ - corridor.minZ;
  const cz = corridor.centerZ;

  // Keep the Buggy right on the canonical course start pose so straight-line driving aligns with the course.
  const buggyX = start.x;
  const buggyZ = start.z;
  const buggyY = sampleGroundTop(buggyX, buggyZ, layout, worldHeight, terrain);

  const maxWorldZ = terrain ? terrain.depth : corridor.maxZ + (corridor.minZ - 0);
  const safeMinX = corridor.minX + 34;
  const safeMaxX = Math.max(safeMinX, corridor.maxX - 42);
  const safeMinZ = corridor.minZ + 28;
  const safeMaxZ = Math.max(safeMinZ, corridor.maxZ - 28);

  let skidX: number;
  let skidZ: number;
  let skidHeading: number;
  let exX: number;
  let exZ: number;
  let exHeading: number;
  let playerX: number;
  let playerZ: number;
  let playerHeading: number;

  if (corridorWidth >= 220) {
    // Wide proving ground: spacious side-by-side motor pool around the starting pad.
    skidX = clamp(start.x + 8, safeMinX, safeMaxX);
    skidZ = clamp(cz - 72, safeMinZ, cz - 56);
    skidHeading = 0.12;

    exX = clamp(start.x - 6, safeMinX, safeMaxX);
    exZ = clamp(cz + 88, cz + 68, safeMaxZ);
    exHeading = -0.14;

    playerX = clamp(start.x - 16, corridor.minX + 12, safeMaxX);
    playerZ = clamp(cz - 34, safeMinZ, cz - 26);
    playerHeading = 0.22;
  } else if (maxWorldZ >= 152) {
    // Medium custom world: park Skid-steer and Excavator cleanly outside the Buggy's straight center lane.
    skidX = clamp(start.x + 4, safeMinX, safeMaxX);
    skidZ = clamp(cz - 46, 19, cz - 42);
    skidHeading = 0.06;

    exX = clamp(start.x - 2, safeMinX, safeMaxX);
    exZ = clamp(cz + 50, cz + 46, Math.max(cz + 46, maxWorldZ - 24));
    exHeading = -0.06;

    playerX = clamp(start.x - 10, corridor.minX + 10, safeMaxX);
    playerZ = clamp(cz - 26, 16, cz - 24);
    playerHeading = 0.14;
  } else {
    // Ultra-narrow custom world (e.g. depth <= 120): keep the entire center driving lane unobstructed.
    skidX = clamp(start.x + 6, safeMinX, safeMaxX);
    skidZ = clamp(cz - 41, 18, Math.max(18, cz - 40));
    skidHeading = 0;

    exX = clamp(
      corridor.maxX - 36,
      Math.min(safeMaxX, start.x + 48),
      Math.max(safeMinX, corridor.maxX - 32),
    );
    exZ = clamp(cz + 36, Math.min(maxWorldZ - 24, cz + 24), Math.max(18, maxWorldZ - 24));
    exHeading = 0;

    playerX = clamp(start.x - 10, Math.min(corridor.minX + 10, start.x), safeMaxX);
    playerZ = clamp(cz - 24, 12, Math.max(12, cz - 20));
    playerHeading = 0;
  }

  return {
    buggy: {
      x: buggyX,
      y: buggyY,
      z: buggyZ,
      heading: start.heading,
    },
    skidsteer: {
      x: skidX,
      y: sampleGroundTop(skidX, skidZ, layout, worldHeight, terrain),
      z: skidZ,
      heading: skidHeading,
    },
    excavator: {
      x: exX,
      y: sampleGroundTop(exX, exZ, layout, worldHeight, terrain),
      z: exZ,
      heading: exHeading,
    },
    player: {
      x: playerX,
      y: sampleGroundTop(playerX, playerZ, layout, worldHeight, terrain),
      z: playerZ,
      heading: playerHeading,
    },
  };
}

/**
 * Resolve horizontal 2D SAT collision between two vehicles so active driving bumps/pushes
 * parked vehicles realistically without overlapping hulls.
 */
export function resolveVehiclePairCollision(
  a: Buggy,
  envA: VehicleEnvelope,
  b: Buggy,
  envB: VehicleEnvelope,
): boolean {
  const ca = a.chassis;
  const cb = b.chassis;

  // Vertical overlap check so jumping cleanly over another vehicle does not trigger horizontal push.
  const aMinY = ca.y - envA.bottomBelowChassis;
  const aMaxY = ca.y + envA.roofAboveChassis;
  const bMinY = cb.y - envB.bottomBelowChassis;
  const bMaxY = cb.y + envB.roofAboveChassis;
  if (aMaxY <= bMinY || bMaxY <= aMinY) {
    return false;
  }

  const dx = cb.x - ca.x;
  const dz = cb.z - ca.z;
  const broad = envA.boundingRadius + envB.boundingRadius + 2;
  if (dx * dx + dz * dz > broad * broad) {
    return false;
  }

  const cosA = Math.cos(ca.heading);
  const sinA = Math.sin(ca.heading);
  const rightAX = -sinA;
  const rightAZ = cosA;

  const cosB = Math.cos(cb.heading);
  const sinB = Math.sin(cb.heading);
  const rightBX = -sinB;
  const rightBZ = cosB;

  let minPen = Number.POSITIVE_INFINITY;
  let bestNx = 1;
  let bestNz = 0;

  // Test all 4 separating axes (local forward & right of A and B).
  for (let axis = 0; axis < 4; axis += 1) {
    let ax: number;
    let az: number;
    if (axis === 0) {
      ax = cosA;
      az = sinA;
    } else if (axis === 1) {
      ax = rightAX;
      az = rightAZ;
    } else if (axis === 2) {
      ax = cosB;
      az = sinB;
    } else {
      ax = rightBX;
      az = rightBZ;
    }

    const projA =
      Math.abs(ax * cosA + az * sinA) * envA.halfLength +
      Math.abs(ax * rightAX + az * rightAZ) * envA.halfWidth;
    const projB =
      Math.abs(ax * cosB + az * sinB) * envB.halfLength +
      Math.abs(ax * rightBX + az * rightBZ) * envB.halfWidth;
    const centerDist = dx * ax + dz * az;
    const pen = projA + projB - Math.abs(centerDist);
    if (pen <= 0) {
      return false;
    }
    if (pen < minPen) {
      minPen = pen;
      const sign = centerDist >= 0 ? 1 : -1;
      bestNx = ax * sign;
      bestNz = az * sign;
    }
  }

  if (!Number.isFinite(minPen) || minPen <= 0) {
    return false;
  }

  const invA = 1 / Math.max(0.1, envA.mass);
  const invB = 1 / Math.max(0.1, envB.mass);
  const invSum = invA + invB;
  const shareA = invA / invSum;
  const shareB = invB / invSum;

  // Push A along -normal, B along +normal.
  const pushAX = -bestNx * minPen * shareA;
  const pushAZ = -bestNz * minPen * shareA;
  const pushBX = bestNx * minPen * shareB;
  const pushBZ = bestNz * minPen * shareB;

  ca.x += pushAX;
  ca.z += pushAZ;
  for (const w of a.wheels) {
    w.x += pushAX;
    w.z += pushAZ;
  }

  cb.x += pushBX;
  cb.z += pushBZ;
  for (const w of b.wheels) {
    w.x += pushBX;
    w.z += pushBZ;
  }

  // Relative velocity along separation normal (from A toward B).
  const rvx = b.suspension.vx - a.suspension.vx;
  const rvz = b.suspension.vz - a.suspension.vz;
  const vn = rvx * bestNx + rvz * bestNz;
  if (vn < 0) {
    const restitution = 0.14;
    const j = (-(1 + restitution) * vn) / invSum;
    a.suspension.vx -= bestNx * j * invA;
    a.suspension.vz -= bestNz * j * invA;
    b.suspension.vx += bestNx * j * invB;
    b.suspension.vz += bestNz * j * invB;

    a.speed = a.suspension.vx * cosA + a.suspension.vz * sinA;
    b.speed = b.suspension.vx * cosB + b.suspension.vz * sinB;
  }

  return true;
}
