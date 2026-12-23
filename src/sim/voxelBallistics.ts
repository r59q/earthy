import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { BallisticBuffers } from "./voxelDebrisPools.ts";
import type { WorldDimensions } from "./voxelTypes.ts";

/** Minimal PRNG contract used by shared ballistic helpers. */
export interface BallisticRng {
  nextFloat(): number;
  nextInt(maxExclusive: number): number;
}

/** Minimal voxel grid contract used by substep ballistic sweeps. */
export interface BallisticSweepGrid extends WorldDimensions {
  getCell(x: number, y: number, z: number): MaterialId;
}

/** Mutable scratch target for {@link computeRadialDirection}. */
export interface RadialDirectionResult {
  x: number;
  z: number;
  horizDist: number;
}

/** Shared excavation batch parameters captured at `beginExcavationBatch`. */
export interface ExcavationBatchContext {
  originX: number;
  originY: number;
  originZ: number;
  surfaceY: number;
  craterRadius: number;
  speed: number;
  boulderRadius: number;
  maxRange: number;
  minY: number;
}

/** Tuning profile differentiating heavy tumbling clods from lighter single-voxel sprays at launch. */
export interface BallisticLaunchProfile {
  readonly shoulderLatThreshold: number;
  readonly shoulderPushBase: number;
  readonly shoulderPushJitter: number;
  readonly shoulderLiftBase: number;
  readonly shoulderLiftJitter: number;
  readonly boundedRimOffsetScale: number;
  readonly boundedMaxRangeMargin: number;
  readonly boundedMinTargetDist: number;
  readonly boundedHorizDistWeight: number;
  readonly boundedTargetJitterScale: number;
  readonly boundedMinFlightTime: number;
  readonly boundedMaxFlightTime: number;
  readonly boundedFlightTimeBase: number;
  readonly boundedFlightTimeRadiusScale: number;
  readonly boundedVyBase: number;
  readonly boundedVyJitter: number;
  readonly crashHorizBase: number;
  readonly crashHorizLatScale: number;
  readonly crashHorizJitter: number;
  readonly crashVyBase: number;
  readonly crashVyLatCap: number;
  readonly crashVyLatScale: number;
  readonly crashVyLatWeight: number;
  readonly crashVyJitter: number;
}

export const CLOD_LAUNCH_PROFILE: BallisticLaunchProfile = {
  shoulderLatThreshold: 0.75,
  shoulderPushBase: 0.78,
  shoulderPushJitter: 0.36,
  shoulderLiftBase: 0.15,
  shoulderLiftJitter: 0.45,
  boundedRimOffsetScale: 0.48,
  boundedMaxRangeMargin: 0.75,
  boundedMinTargetDist: 1.4,
  boundedHorizDistWeight: 0.35,
  boundedTargetJitterScale: 0.65,
  boundedMinFlightTime: 0.2,
  boundedMaxFlightTime: 0.46,
  boundedFlightTimeBase: 0.18,
  boundedFlightTimeRadiusScale: 0.022,
  boundedVyBase: 8,
  boundedVyJitter: 24,
  crashHorizBase: 16,
  crashHorizLatScale: 14,
  crashHorizJitter: 18,
  crashVyBase: 36,
  crashVyLatCap: 0.6,
  crashVyLatScale: 0.35,
  crashVyLatWeight: 18,
  crashVyJitter: 24,
};

export const SPRAY_LAUNCH_PROFILE: BallisticLaunchProfile = {
  shoulderLatThreshold: 0.7,
  shoulderPushBase: 0.72,
  shoulderPushJitter: 0.4,
  shoulderLiftBase: 0.1,
  shoulderLiftJitter: 0.5,
  boundedRimOffsetScale: 0.45,
  boundedMaxRangeMargin: 0.5,
  boundedMinTargetDist: 1.3,
  boundedHorizDistWeight: 0.4,
  boundedTargetJitterScale: 0.78,
  boundedMinFlightTime: 0.18,
  boundedMaxFlightTime: 0.45,
  boundedFlightTimeBase: 0.16,
  boundedFlightTimeRadiusScale: 0.024,
  boundedVyBase: 10,
  boundedVyJitter: 30,
  crashHorizBase: 20,
  crashHorizLatScale: 18,
  crashHorizJitter: 24,
  crashVyBase: 42,
  crashVyLatCap: 0.65,
  crashVyLatScale: 0.4,
  crashVyLatWeight: 24,
  crashVyJitter: 30,
};

/** Mutable scratch target for {@link computeBallisticLaunch}. */
export interface BallisticLaunchResult {
  spawnX: number;
  spawnY: number;
  spawnZ: number;
  vx: number;
  vy: number;
  vz: number;
  dirX: number;
  dirZ: number;
}

/** Tuning profile for axis-aligned voxel impact bounce reflection. */
export interface BallisticBounceProfile {
  readonly restitutionBase: number;
  readonly restitutionJitter: number;
  readonly floorLift: number;
  readonly floorTangentialDamping: number;
  readonly floorTangentialScatter: number;
  readonly wallVerticalDamping: number;
  readonly wallMinUpwardSpeed: number;
  readonly wallTangentialDamping: number;
  readonly wallTangentialScatter: number;
}

export const SPRAY_BOUNCE_PROFILE: BallisticBounceProfile = {
  restitutionBase: 0.22,
  restitutionJitter: 0.12,
  floorLift: 5,
  floorTangentialDamping: 0.58,
  floorTangentialScatter: 18,
  wallVerticalDamping: 0.5,
  wallMinUpwardSpeed: 6,
  wallTangentialDamping: 0.7,
  wallTangentialScatter: 12,
};

export const CLOD_BOUNCE_PROFILE: BallisticBounceProfile = {
  restitutionBase: 0.2,
  restitutionJitter: 0.1,
  floorLift: 4,
  floorTangentialDamping: 0.52,
  floorTangentialScatter: 14,
  wallVerticalDamping: 0.45,
  wallMinUpwardSpeed: 5,
  wallTangentialDamping: 0.65,
  wallTangentialScatter: 10,
};

export type BallisticSweepOutcome = "airborne" | "out_of_bounds" | "hit_floor" | "hit_solid";

/** Mutable scratch target for {@link sweepBallisticParticle} and {@link reflectBallisticBounce}. */
export interface BallisticSweepResult {
  outcome: BallisticSweepOutcome;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  hitCellX: number;
  hitCellY: number;
  hitCellZ: number;
}

/**
 * Compute a deterministic outward 360° horizontal launch direction from an excavation
 * origin, biasing inward when striking immediately against a world boundary.
 */
export function computeRadialDirection(
  rng: Pick<BallisticRng, "nextFloat">,
  originX: number,
  originZ: number,
  worldWidth: number,
  worldDepth: number,
  cx: number,
  cz: number,
  out: RadialDirectionResult,
): RadialDirectionResult {
  const ox = cx - originX;
  const oz = cz - originZ;
  const horizDist = Math.hypot(ox, oz);

  let angle: number;
  if (horizDist > 0.15) {
    angle = Math.atan2(oz, ox) + (rng.nextFloat() - 0.5) * 0.45;
  } else {
    // Near the center axis: spread evenly across 360°, biasing inward if right against a world edge.
    let biasX = 0;
    let biasZ = 0;
    if (originX < 1.5) biasX = 1;
    else if (originX > worldWidth - 1.5) biasX = -1;
    if (originZ < 1.5) biasZ = 1;
    else if (originZ > worldDepth - 1.5) biasZ = -1;

    if (biasX !== 0 || biasZ !== 0) {
      angle = Math.atan2(biasZ, biasX) + (rng.nextFloat() - 0.5) * 1.1;
    } else {
      angle = rng.nextFloat() * Math.PI * 2;
    }
  }

  out.x = Math.cos(angle);
  out.z = Math.sin(angle);
  out.horizDist = horizDist;
  return out;
}

/**
 * Compute deterministic spawn position (with boulder-shoulder pushout and world-bounds clamping)
 * and initial 3D launch velocity (bounded direct impact arc vs. boulder crash arc) into `out`.
 */
export function computeBallisticLaunch(
  rng: BallisticRng,
  worldWidth: number,
  worldHeight: number,
  worldDepth: number,
  batch: ExcavationBatchContext,
  cx: number,
  cy: number,
  cz: number,
  mobility: number,
  allowSoftBurst: boolean,
  gravity: number,
  profile: BallisticLaunchProfile,
  radialScratch: RadialDirectionResult,
  out: BallisticLaunchResult,
): BallisticLaunchResult {
  computeRadialDirection(
    rng,
    batch.originX,
    batch.originZ,
    worldWidth,
    worldDepth,
    cx,
    cz,
    radialScratch,
  );
  const dirX = radialScratch.x;
  const dirZ = radialScratch.z;
  const horizDist = radialScratch.horizDist;

  // Squeeze deeply buried core debris outward past the boulder's shoulder so it visibly erupts.
  let spawnX = cx;
  let spawnY = cy;
  let spawnZ = cz;
  const br = batch.boulderRadius;
  if (br > 0) {
    const lat = horizDist / Math.max(1, br);
    if (lat < profile.shoulderLatThreshold) {
      const push = br * (profile.shoulderPushBase + rng.nextFloat() * profile.shoulderPushJitter);
      spawnX = batch.originX + dirX * push;
      spawnZ = batch.originZ + dirZ * push;
    }
    spawnY = Math.max(
      cy,
      batch.originY +
        br * (profile.shoulderLiftBase + rng.nextFloat() * profile.shoulderLiftJitter),
    );
  }

  let vx: number;
  let vy: number;
  let vz: number;

  if (batch.maxRange > 0) {
    // Bounded direct impact: craft 360° arcs that clear the rim and land within `maxRange`.
    const rimOffset = Math.max(1.2, batch.craterRadius * profile.boundedRimOffsetScale);
    const targetDist = Math.min(
      batch.maxRange - profile.boundedMaxRangeMargin,
      Math.max(
        profile.boundedMinTargetDist,
        rimOffset +
          horizDist * profile.boundedHorizDistWeight +
          rng.nextFloat() * batch.craterRadius * profile.boundedTargetJitterScale,
      ),
    );
    const flightTime = clamp(
      profile.boundedFlightTimeBase +
        batch.craterRadius * profile.boundedFlightTimeRadiusScale +
        rng.nextFloat() * 0.1,
      profile.boundedMinFlightTime,
      profile.boundedMaxFlightTime,
    );
    const horizSpeed = targetDist / flightTime;
    vx = dirX * horizSpeed;
    vz = dirZ * horizSpeed;
    vy =
      0.5 * gravity * flightTime +
      profile.boundedVyBase +
      rng.nextFloat() * profile.boundedVyJitter;
  } else {
    // Boulder crash: arc outward across 360° onto the surrounding rim mounds.
    const speedScale = clamp(batch.speed / 65, 0.75, 1.25);
    const burst = allowSoftBurst && rng.nextInt(6) === 0 ? 1.22 : 1.0;
    const latRatio = Math.min(1.5, horizDist / Math.max(1, batch.craterRadius));
    const depthBoost = Math.max(0, (batch.surfaceY - batch.originY) * 1.15);

    const horizSpeed =
      (profile.crashHorizBase +
        latRatio * profile.crashHorizLatScale +
        rng.nextFloat() * profile.crashHorizJitter) *
      speedScale *
      mobility *
      burst;
    vx = dirX * horizSpeed;
    vz = dirZ * horizSpeed;
    vy =
      (profile.crashVyBase +
        depthBoost +
        (1 - Math.min(profile.crashVyLatCap, latRatio * profile.crashVyLatScale)) *
          profile.crashVyLatWeight +
        rng.nextFloat() * profile.crashVyJitter) *
      speedScale *
      mobility *
      burst;
  }

  // Clamp spawn inside world bounds so edge impacts stay valid.
  out.spawnX = clamp(spawnX, 0.5, worldWidth - 0.5);
  out.spawnY = clamp(spawnY, 0.5, worldHeight - 0.5);
  out.spawnZ = clamp(spawnZ, 0.5, worldDepth - 0.5);
  out.vx = vx;
  out.vy = vy;
  out.vz = vz;
  out.dirX = dirX;
  out.dirZ = dirZ;
  return out;
}

/**
 * Integrate one ballistic particle across up to 16 anti-tunneling substeps with air drag,
 * gravity, `maxRange` clamping, horizontal bounds, floor checks, crater-escape clearance,
 * and solid voxel collision detection. Writes the resulting state into `out`.
 */
export function sweepBallisticParticle(
  grid: BallisticSweepGrid,
  buffers: BallisticBuffers,
  index: number,
  dt: number,
  drag: number,
  gravity: number,
  craterEscapeHeightMargin: number,
  out: BallisticSweepResult,
): BallisticSweepOutcome {
  const x = buffers.x[index] ?? 0;
  const y = buffers.y[index] ?? 0;
  const z = buffers.z[index] ?? 0;
  let vx = (buffers.vx[index] ?? 0) * drag;
  const vy = (buffers.vy[index] ?? 0) - gravity * dt;
  let vz = (buffers.vz[index] ?? 0) * drag;
  const craterX = buffers.craterX[index] ?? 0;
  const craterZ = buffers.craterZ[index] ?? 0;
  const craterRadius = buffers.craterRadius[index] ?? 0;
  const surfaceY = buffers.surfaceY[index] ?? 0;
  const maxRange = buffers.maxRange[index] ?? 0;
  const minY = buffers.minY[index] ?? 0;

  const dx = vx * dt;
  const dy = vy * dt;
  const dz = vz * dt;
  const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
  const substeps = clamp(Math.ceil(dist / 0.75), 1, 16);
  const stepX = dx / substeps;
  const stepY = dy / substeps;
  const stepZ = dz / substeps;

  const hasMaxRange = maxRange > 0;
  const maxRangeSq = maxRange * maxRange;
  const escapeMaxY = surfaceY + craterEscapeHeightMargin;
  const escapeRadius = craterRadius + 6;
  const escapeRadiusSq = escapeRadius * escapeRadius;

  let prevX = x;
  let prevY = y;
  let prevZ = z;
  let lastCellX = -1;
  let lastCellY = -1;
  let lastCellZ = -1;

  for (let s = 1; s <= substeps; s += 1) {
    let nx = x + stepX * s;
    const ny = y + stepY * s;
    let nz = z + stepZ * s;

    if (hasMaxRange) {
      const rx = nx - craterX;
      const rz = nz - craterZ;
      const rDistSq = rx * rx + rz * rz;
      if (rDistSq > maxRangeSq) {
        const k = maxRange / Math.sqrt(rDistSq);
        nx = craterX + rx * k;
        nz = craterZ + rz * k;
        vx = 0;
        vz = 0;
      }
    }

    if (nx < 0 || nx >= grid.width || nz < 0 || nz >= grid.depth) {
      out.outcome = "out_of_bounds";
      return "out_of_bounds";
    }

    if (ny < 0) {
      out.outcome = "hit_floor";
      out.x = prevX;
      out.y = prevY;
      out.z = prevZ;
      out.vx = vx;
      out.vy = vy;
      out.vz = vz;
      return "hit_floor";
    }

    const cellX = Math.floor(nx);
    const cellY = Math.floor(ny);
    const cellZ = Math.floor(nz);

    let escapingCrater = false;
    if (vy > 0 && ny <= escapeMaxY) {
      const ex = nx - craterX;
      const ez = nz - craterZ;
      escapingCrater = ex * ex + ez * ez <= escapeRadiusSq;
    }

    if (cellY < grid.height && !escapingCrater) {
      if (hasMaxRange && cellY < minY) {
        // Bounded direct impact over a void: drops cleanly out of local simulation.
        out.outcome = "out_of_bounds";
        return "out_of_bounds";
      }

      if (cellX !== lastCellX || cellY !== lastCellY || cellZ !== lastCellZ) {
        lastCellX = cellX;
        lastCellY = cellY;
        lastCellZ = cellZ;
        if (grid.getCell(cellX, cellY, cellZ) !== MaterialId.Empty) {
          out.outcome = "hit_solid";
          out.x = prevX;
          out.y = prevY;
          out.z = prevZ;
          out.vx = vx;
          out.vy = vy;
          out.vz = vz;
          out.hitCellX = cellX;
          out.hitCellY = cellY;
          out.hitCellZ = cellZ;
          return "hit_solid";
        }
      }
    }

    prevX = nx;
    prevY = ny;
    prevZ = nz;
  }

  out.outcome = "airborne";
  out.x = prevX;
  out.y = prevY;
  out.z = prevZ;
  out.vx = vx;
  out.vy = vy;
  out.vz = vz;
  return "airborne";
}

/**
 * Reflect a ballistic particle's velocity off the axis-aligned face separating its previous
 * voxel cell from the struck solid cell, updating `sweep.vx/vy/vz` in place.
 */
export function reflectBallisticBounce(
  rng: Pick<BallisticRng, "nextFloat">,
  sweep: BallisticSweepResult,
  profile: BallisticBounceProfile,
): void {
  const prevCellX = Math.floor(sweep.x);
  const prevCellY = Math.floor(sweep.y);
  const prevCellZ = Math.floor(sweep.z);
  const restitution = profile.restitutionBase + rng.nextFloat() * profile.restitutionJitter;

  if (sweep.hitCellY !== prevCellY) {
    sweep.vy = Math.abs(sweep.vy) * restitution + profile.floorLift;
    sweep.vx =
      sweep.vx * profile.floorTangentialDamping +
      (rng.nextFloat() - 0.5) * profile.floorTangentialScatter;
    sweep.vz =
      sweep.vz * profile.floorTangentialDamping +
      (rng.nextFloat() - 0.5) * profile.floorTangentialScatter;
  } else if (sweep.hitCellX !== prevCellX) {
    sweep.vx = -sweep.vx * restitution;
    sweep.vy = Math.max(sweep.vy * profile.wallVerticalDamping, profile.wallMinUpwardSpeed);
    sweep.vz =
      sweep.vz * profile.wallTangentialDamping +
      (rng.nextFloat() - 0.5) * profile.wallTangentialScatter;
  } else if (sweep.hitCellZ !== prevCellZ) {
    sweep.vz = -sweep.vz * restitution;
    sweep.vy = Math.max(sweep.vy * profile.wallVerticalDamping, profile.wallMinUpwardSpeed);
    sweep.vx =
      sweep.vx * profile.wallTangentialDamping +
      (rng.nextFloat() - 0.5) * profile.wallTangentialScatter;
  } else {
    sweep.vy = Math.abs(sweep.vy) * restitution + profile.floorLift;
  }
}

/** Write surviving post-sweep ballistic kinematics back into the shared SoA buffers. */
export function commitBallisticStep(
  buffers: BallisticBuffers,
  index: number,
  sweep: BallisticSweepResult,
  bounces: number,
  age: number,
): void {
  buffers.x[index] = sweep.x;
  buffers.y[index] = sweep.y;
  buffers.z[index] = sweep.z;
  buffers.vx[index] = sweep.vx;
  buffers.vy[index] = sweep.vy;
  buffers.vz[index] = sweep.vz;
  buffers.bounces[index] = bounces;
  buffers.age[index] = age;
}
