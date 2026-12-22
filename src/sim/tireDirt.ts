import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import type { DirectionalDebrisFlushStats } from "./voxelDebris.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

/** Maximum displaced soil voxels launched in a single wheel call to keep per-tick work bounded. */
export const MAX_TIRE_DIRT_VOXELS_PER_CALL = 64;

/** Maximum accompanying cosmetic dust puffs emitted in a single wheel launch call. */
export const MAX_TIRE_DIRT_DUST_PER_CALL = 8;

const IDLE_SPEED_THRESHOLD = 0.35;
const IDLE_THROTTLE_THRESHOLD = 0.05;
const TARGET_TIRE_DIAMETER_VOXELS = 20;

const batchConfigScratch = {
  contactX: 0,
  contactY: 0,
  contactZ: 0,
  dirX: 1,
  dirZ: 0,
  backSpeedMin: 0,
  backSpeedMax: 0,
  liftSpeedMin: 0,
  liftSpeedMax: 0,
  lateralSpread: 0,
  rearOffsetMin: 0,
  rearOffsetMax: 0,
  liftOffsetMin: 0,
  liftOffsetMax: 0,
  escapeRadius: 1,
  dustSizeMin: 0.2,
  dustSizeMax: 0.4,
  dustAgeMin: 14,
  dustAgeMax: 22,
  maxDustCount: 1,
  clodBounceChance: 0.15,
  ejectaBounceChance: 0.1,
};

const flushStatsScratch: DirectionalDebrisFlushStats = {
  launchedClods: 0,
  launchedClodVoxels: 0,
  launchedEjecta: 0,
  dustEmitted: 0,
};

/** Minimal structural world contract required by {@link launchTireDirt}. Implemented by {@link VoxelWorld}. */
export type TireDirtTarget = Pick<
  VoxelWorld,
  | "width"
  | "height"
  | "depth"
  | "inBounds"
  | "nextFloat"
  | "beginDirectionalDebrisBatch"
  | "addDirectionalDebrisVoxel"
  | "flushDirectionalDebrisBatch"
>;

/** A single terrain voxel already excavated by wheel track-digging and passed for ballistic launch. */
export interface DisplacedSoilVoxel {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly material: MaterialId;
  readonly shade: number;
}

/** Contact, orientation, scale, and motion snapshot for one wheel at launch time. */
export interface TireDirtWheelState {
  /** World-space tire-ground contact position in voxel units. */
  readonly contactX: number;
  readonly contactY: number;
  readonly contactZ: number;
  /** Supporting material under the tire (`MaterialId.Empty` when off the ground). */
  readonly contactMaterial: MaterialId;
  /** Explicit ground-contact override (defaults to solid/powder `contactMaterial`). */
  readonly grounded?: boolean;
  /** Tire radius in voxels (~10 for target 20-voxel-diameter tires). */
  readonly wheelRadius: number;
  /** World-space steered wheel heading in radians (`0` = `+X`, `pi/2` = `+Z`). */
  readonly wheelHeading: number;
  /** Signed longitudinal wheel speed in voxels/s along `wheelHeading` (negative in reverse). */
  readonly speed: number;
  /** Optional signed longitudinal acceleration in voxels/s² along `wheelHeading`. */
  readonly acceleration?: number;
}

/** Input contract for launching wheel-excavated soil without re-excavating terrain. */
export interface TireDirtLaunchRequest {
  readonly wheel: TireDirtWheelState;
  /** Signed drive demand in `[-1, 1]`, negative for reverse. */
  readonly throttle: number;
  /** Optional brake demand in `[0, 1]` (defaults to `0`). */
  readonly brake?: number;
  /** Displaced soil voxels already removed from the grid by the caller. */
  readonly displaced: readonly DisplacedSoilVoxel[];
  /** Optional active slice length inside `displaced` (defaults to `displaced.length`). */
  readonly displacedCount?: number;
  /** Optional per-call launch cap, clamped to `[0, MAX_TIRE_DIRT_VOXELS_PER_CALL]`. */
  readonly maxLaunchVoxels?: number;
}

export type TireDirtSuppressionReason =
  "none" | "empty_input" | "unsupported" | "non_soil_contact" | "idle";

export type UnlaunchedVoxelReason =
  | "suppressed"
  | "non_soil_material"
  | "out_of_bounds"
  | "not_selected"
  | "budget_capped"
  | "pool_full";

/** A supplied displaced voxel that was not launched, preserving index and reason for caller accounting. */
export interface UnlaunchedSoilVoxel extends DisplacedSoilVoxel {
  readonly inputIndex: number;
  readonly reason: UnlaunchedVoxelReason;
}

/** Exact per-call accounting of launched airborne soil and unlaunched material returned to the caller. */
export interface TireDirtLaunchResult {
  readonly suppliedCount: number;
  readonly launchedCount: number;
  readonly launchedClodVoxels: number;
  readonly launchedClods: number;
  readonly launchedEjecta: number;
  readonly dustEmitted: number;
  readonly unlaunchedCount: number;
  readonly unlaunched: readonly UnlaunchedSoilVoxel[];
  readonly suppression: TireDirtSuppressionReason;
  readonly launchIntensity: number;
  readonly throwDirX: number;
  readonly throwDirZ: number;
}

interface MutableUnlaunchedSoilVoxel {
  x: number;
  y: number;
  z: number;
  material: MaterialId;
  shade: number;
  inputIndex: number;
  reason: UnlaunchedVoxelReason;
}

interface MutableTireDirtLaunchResult {
  suppliedCount: number;
  launchedCount: number;
  launchedClodVoxels: number;
  launchedClods: number;
  launchedEjecta: number;
  dustEmitted: number;
  unlaunchedCount: number;
  unlaunched: UnlaunchedSoilVoxel[];
  suppression: TireDirtSuppressionReason;
  launchIntensity: number;
  throwDirX: number;
  throwDirZ: number;
}

/** Reusable scratch buffers for zero-allocation {@link launchTireDirt} calls in hot driving loops. */
export interface TireDirtLaunchScratch {
  readonly pool: MutableUnlaunchedSoilVoxel[];
  readonly unlaunched: UnlaunchedSoilVoxel[];
  readonly result: MutableTireDirtLaunchResult;
}

/** Create a reusable {@link TireDirtLaunchScratch} instance for steady-state zero-allocation launches. */
export function createTireDirtLaunchScratch(): TireDirtLaunchScratch {
  const unlaunched: UnlaunchedSoilVoxel[] = [];
  return {
    pool: [],
    unlaunched,
    result: {
      suppliedCount: 0,
      launchedCount: 0,
      launchedClodVoxels: 0,
      launchedClods: 0,
      launchedEjecta: 0,
      dustEmitted: 0,
      unlaunchedCount: 0,
      unlaunched,
      suppression: "none",
      launchIntensity: 0,
      throwDirX: 0,
      throwDirZ: 0,
    },
  };
}

function pushUnlaunched(
  unlaunched: UnlaunchedSoilVoxel[],
  scratch: TireDirtLaunchScratch | undefined,
  voxel: DisplacedSoilVoxel,
  inputIndex: number,
  reason: UnlaunchedVoxelReason,
): void {
  if (!scratch) {
    unlaunched.push({
      x: voxel.x,
      y: voxel.y,
      z: voxel.z,
      material: voxel.material,
      shade: voxel.shade,
      inputIndex,
      reason,
    });
    return;
  }
  const idx = unlaunched.length;
  let slot = scratch.pool[idx];
  if (!slot) {
    slot = {
      x: voxel.x,
      y: voxel.y,
      z: voxel.z,
      material: voxel.material,
      shade: voxel.shade,
      inputIndex,
      reason,
    };
    scratch.pool[idx] = slot;
  } else {
    slot.x = voxel.x;
    slot.y = voxel.y;
    slot.z = voxel.z;
    slot.material = voxel.material;
    slot.shade = voxel.shade;
    slot.inputIndex = inputIndex;
    slot.reason = reason;
  }
  unlaunched.push(slot);
}

function writeLaunchResult(
  scratch: TireDirtLaunchScratch | undefined,
  suppliedCount: number,
  launchedCount: number,
  launchedClodVoxels: number,
  launchedClods: number,
  launchedEjecta: number,
  dustEmitted: number,
  unlaunched: UnlaunchedSoilVoxel[],
  suppression: TireDirtSuppressionReason,
  launchIntensity: number,
  throwDirX: number,
  throwDirZ: number,
): TireDirtLaunchResult {
  if (!scratch) {
    return {
      suppliedCount,
      launchedCount,
      launchedClodVoxels,
      launchedClods,
      launchedEjecta,
      dustEmitted,
      unlaunchedCount: unlaunched.length,
      unlaunched,
      suppression,
      launchIntensity,
      throwDirX,
      throwDirZ,
    };
  }
  const out = scratch.result;
  out.suppliedCount = suppliedCount;
  out.launchedCount = launchedCount;
  out.launchedClodVoxels = launchedClodVoxels;
  out.launchedClods = launchedClods;
  out.launchedEjecta = launchedEjecta;
  out.dustEmitted = dustEmitted;
  out.unlaunchedCount = unlaunched.length;
  out.unlaunched = unlaunched;
  out.suppression = suppression;
  out.launchIntensity = launchIntensity;
  out.throwDirX = throwDirX;
  out.throwDirZ = throwDirZ;
  return out;
}

/** Structural subset of `Buggy` needed by {@link createTireDirtWheelState}. */
export interface TireDirtBuggyLike {
  readonly chassis: { readonly heading: number };
  readonly speed: number;
}

/** Structural subset of `BuggyWheel` needed by {@link createTireDirtWheelState}. */
export interface TireDirtWheelLike {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly steering: number;
  readonly material: MaterialId;
  readonly grounded: boolean;
}

/**
 * True for yieldable dirt/soil and granular materials (including Grass, Earth, Clay, and Sand),
 * and false for empty air, liquids, and unyielding rock such as Stone.
 */
export function isSoilMaterial(material: MaterialId): boolean {
  const spec = MATERIALS[material];
  if (spec === undefined) {
    return false;
  }
  return (spec.phase === "solid" || spec.phase === "powder") && spec.hardness < UNYIELDING_HARDNESS;
}

/** Build a {@link TireDirtWheelState} snapshot from a buggy and one of its wheels. */
export function createTireDirtWheelState(
  buggy: TireDirtBuggyLike,
  wheel: TireDirtWheelLike,
  acceleration?: number,
): TireDirtWheelState {
  const base: TireDirtWheelState = {
    contactX: wheel.x,
    contactY: wheel.y - wheel.radius,
    contactZ: wheel.z,
    contactMaterial: wheel.material,
    grounded: wheel.grounded,
    wheelRadius: wheel.radius,
    wheelHeading: buggy.chassis.heading + wheel.steering,
    speed: buggy.speed,
  };
  return acceleration !== undefined ? { ...base, acceleration } : base;
}

function makeSuppressedResult(
  displaced: readonly DisplacedSoilVoxel[],
  suppliedCount: number,
  suppression: TireDirtSuppressionReason,
  scratch?: TireDirtLaunchScratch,
): TireDirtLaunchResult {
  const unlaunched: UnlaunchedSoilVoxel[] = scratch ? scratch.unlaunched : [];
  unlaunched.length = 0;
  for (let i = 0; i < suppliedCount; i += 1) {
    const voxel = displaced[i];
    if (voxel !== undefined) {
      pushUnlaunched(unlaunched, scratch, voxel, i, "suppressed");
    }
  }
  return writeLaunchResult(scratch, suppliedCount, 0, 0, 0, 0, 0, unlaunched, suppression, 0, 0, 0);
}

function sanitizeShade(material: MaterialId, rawShade: number): number {
  const paletteLen = MATERIALS[material]?.palette.length ?? 1;
  if (paletteLen <= 1 || !Number.isFinite(rawShade)) {
    return 0;
  }
  const truncated = Math.trunc(rawShade);
  return ((truncated % paletteLen) + paletteLen) % paletteLen;
}

function isValidInBoundsVoxel(target: TireDirtTarget, voxel: DisplacedSoilVoxel): boolean {
  if (!Number.isFinite(voxel.x) || !Number.isFinite(voxel.y) || !Number.isFinite(voxel.z)) {
    return false;
  }
  return target.inBounds(Math.floor(voxel.x), Math.floor(voxel.y), Math.floor(voxel.z));
}

/**
 * Deterministically launch caller-excavated soil up and behind a grounded accelerating tire
 * into the world's ballistic debris pools (clods, single-voxel ejecta, and fine dust).
 *
 * - Never mutates or re-excavates the voxel grid; the caller owns terrain excavation and
 *   receives every unlaunched voxel in `result.unlaunched` with its exact reason so every
 *   supplied voxel is accounted for exactly once.
 * - Uses the world's PRNG and Froude-scales trajectories for target ~20-voxel tires while
 *   remaining well-behaved for smaller wheel fixtures.
 */
export function launchTireDirt(
  target: TireDirtTarget,
  request: TireDirtLaunchRequest,
  scratch?: TireDirtLaunchScratch,
): TireDirtLaunchResult {
  const { wheel, displaced } = request;
  const rawCount = request.displacedCount ?? displaced.length;
  const suppliedCount = Number.isFinite(rawCount)
    ? clamp(Math.floor(rawCount), 0, displaced.length)
    : 0;

  if (suppliedCount <= 0) {
    return makeSuppressedResult(displaced, 0, "empty_input", scratch);
  }

  const contactSpec = MATERIALS[wheel.contactMaterial];
  const isSupported =
    (wheel.grounded ?? true) &&
    wheel.contactMaterial !== MaterialId.Empty &&
    contactSpec !== undefined &&
    contactSpec.phase !== "empty" &&
    contactSpec.phase !== "liquid";

  if (!isSupported) {
    return makeSuppressedResult(displaced, suppliedCount, "unsupported", scratch);
  }

  if (!isSoilMaterial(wheel.contactMaterial)) {
    return makeSuppressedResult(displaced, suppliedCount, "non_soil_contact", scratch);
  }

  const throttle = Number.isFinite(request.throttle) ? clamp(request.throttle, -1, 1) : 0;
  const brake = Number.isFinite(request.brake) ? clamp(request.brake ?? 0, 0, 1) : 0;
  const speed = Number.isFinite(wheel.speed) ? wheel.speed : 0;
  const absSpeed = Math.abs(speed);
  const absThrottle = Math.abs(throttle);
  const effectiveThrottle = absThrottle * (1 - 0.65 * brake);

  if (absSpeed < IDLE_SPEED_THRESHOLD && effectiveThrottle < IDLE_THROTTLE_THRESHOLD) {
    return makeSuppressedResult(displaced, suppliedCount, "idle", scratch);
  }

  const driveSign =
    effectiveThrottle >= IDLE_THROTTLE_THRESHOLD ? Math.sign(throttle) : Math.sign(speed);
  const heading = Number.isFinite(wheel.wheelHeading) ? wheel.wheelHeading : 0;
  const wheelFwdX = Math.cos(heading);
  const wheelFwdZ = Math.sin(heading);
  // Launch soil opposite the driven wheel direction.
  const throwDirX = -driveSign * wheelFwdX;
  const throwDirZ = -driveSign * wheelFwdZ;

  const wheelRadius =
    Number.isFinite(wheel.wheelRadius) && wheel.wheelRadius > 0 ? wheel.wheelRadius : 0.6;
  const tireDiameter = Math.max(1, wheelRadius * 2);
  const refSpeed = Math.max(8, tireDiameter * 1.4);
  const speedNorm = clamp(absSpeed / refSpeed, 0, 1.25);
  const gripSlip = clamp(1 - contactSpec.tireGrip, 0, 1);

  const alignedAccel =
    wheel.acceleration !== undefined && Number.isFinite(wheel.acceleration)
      ? wheel.acceleration * driveSign
      : 0;
  const accelBoost =
    alignedAccel > 0 ? clamp(alignedAccel / Math.max(12, tireDiameter * 2), 0, 0.25) : 0;
  const opposingSpinBoost =
    effectiveThrottle >= IDLE_THROTTLE_THRESHOLD && speed * throttle < -0.5
      ? 0.14 * effectiveThrottle
      : 0;

  const coastSpeedFactor = clamp((absSpeed - IDLE_SPEED_THRESHOLD) / refSpeed, 0, 1);
  const coastFraction = 0.16 * coastSpeedFactor;
  const accelFraction =
    effectiveThrottle >= IDLE_THROTTLE_THRESHOLD
      ? (0.68 + 0.32 * Math.min(1, speedNorm) + gripSlip * 0.15 + accelBoost) *
        effectiveThrottle ** 0.8
      : 0;
  const launchFraction = clamp(coastFraction + accelFraction, 0, 1);

  const coastIntensity = 0.22 * Math.min(1, speedNorm);
  const accelIntensity =
    effectiveThrottle >= IDLE_THROTTLE_THRESHOLD
      ? effectiveThrottle * (0.66 + 0.3 * Math.min(1, speedNorm) + gripSlip * 0.12 + accelBoost) +
        opposingSpinBoost
      : 0;
  const launchIntensity = clamp(
    Math.max(coastIntensity, coastIntensity * 0.35 + accelIntensity),
    0,
    1,
  );

  // Pass 1: count valid in-bounds soil voxels so Knuth Algorithm S can select uniformly in O(N).
  let eligibleCount = 0;
  for (let i = 0; i < suppliedCount; i += 1) {
    const voxel = displaced[i];
    if (
      voxel !== undefined &&
      isValidInBoundsVoxel(target, voxel) &&
      isSoilMaterial(voxel.material)
    ) {
      eligibleCount += 1;
    }
  }

  const rawCap = request.maxLaunchVoxels ?? MAX_TIRE_DIRT_VOXELS_PER_CALL;
  const cap = Number.isFinite(rawCap)
    ? clamp(Math.floor(rawCap), 0, MAX_TIRE_DIRT_VOXELS_PER_CALL)
    : MAX_TIRE_DIRT_VOXELS_PER_CALL;

  let desiredCount = 0;
  if (eligibleCount > 0 && launchFraction > 0) {
    const expected = eligibleCount * launchFraction;
    desiredCount = Math.floor(expected);
    if (target.nextFloat() < expected - desiredCount) {
      desiredCount += 1;
    }
  }
  const targetLaunchCount = Math.min(cap, desiredCount);
  let budgetCappedRemaining = Math.max(0, desiredCount - targetLaunchCount);

  const unlaunched: UnlaunchedSoilVoxel[] = scratch ? scratch.unlaunched : [];
  unlaunched.length = 0;

  if (targetLaunchCount <= 0) {
    for (let i = 0; i < suppliedCount; i += 1) {
      const voxel = displaced[i];
      if (voxel === undefined) {
        continue;
      }
      let reason: UnlaunchedVoxelReason;
      if (!isValidInBoundsVoxel(target, voxel)) {
        reason = "out_of_bounds";
      } else if (!isSoilMaterial(voxel.material)) {
        reason = "non_soil_material";
      } else if (budgetCappedRemaining > 0) {
        reason = "budget_capped";
        budgetCappedRemaining -= 1;
      } else {
        reason = "not_selected";
      }
      pushUnlaunched(unlaunched, scratch, voxel, i, reason);
    }
    return writeLaunchResult(
      scratch,
      suppliedCount,
      0,
      0,
      0,
      0,
      0,
      unlaunched,
      "none",
      launchIntensity,
      0,
      0,
    );
  }

  // Froude scale: ballistic apex height scales linearly with tire diameter under constant gravity.
  const froudeScale = clamp(Math.sqrt(tireDiameter / TARGET_TIRE_DIAMETER_VOXELS), 0.45, 1.35);

  const contactX = Number.isFinite(wheel.contactX) ? wheel.contactX : 0;
  const contactY = Number.isFinite(wheel.contactY) ? wheel.contactY : 0;
  const contactZ = Number.isFinite(wheel.contactZ) ? wheel.contactZ : 0;

  const cfg = batchConfigScratch;
  cfg.contactX = contactX;
  cfg.contactY = contactY;
  cfg.contactZ = contactZ;
  cfg.dirX = throwDirX;
  cfg.dirZ = throwDirZ;
  cfg.backSpeedMin = (11 + 32 * launchIntensity) * froudeScale;
  cfg.backSpeedMax = (16 + 44 * launchIntensity) * froudeScale;
  cfg.liftSpeedMin = (15 + 42 * launchIntensity) * froudeScale;
  cfg.liftSpeedMax = (21 + 56 * launchIntensity) * froudeScale;
  cfg.lateralSpread = (2.8 + 6.5 * launchIntensity) * froudeScale;
  cfg.rearOffsetMin = Math.min(wheelRadius * 0.25, 2.5);
  cfg.rearOffsetMax = Math.min(wheelRadius * 0.62, 6.2);
  cfg.liftOffsetMin = 0.25 + Math.min(wheelRadius * 0.05, 0.55);
  cfg.liftOffsetMax = 0.55 + Math.min(wheelRadius * 0.18, 1.85);
  cfg.escapeRadius = clamp(wheelRadius * 0.28, 0.75, 3.0);
  cfg.dustSizeMin = clamp(0.16 + tireDiameter * 0.025 + launchIntensity * 0.25, 0.18, 0.95);
  cfg.dustSizeMax = clamp(0.28 + tireDiameter * 0.048 + launchIntensity * 0.45, 0.3, 1.65);
  cfg.dustAgeMin = Math.round(14 + 10 * launchIntensity);
  cfg.dustAgeMax = Math.round(22 + 16 * launchIntensity);
  cfg.maxDustCount = Math.min(
    MAX_TIRE_DIRT_DUST_PER_CALL,
    Math.max(1, Math.round((1 + 6 * launchIntensity) * Math.min(1, targetLaunchCount / 4))),
  );
  cfg.clodBounceChance = launchIntensity > 0.35 ? 0.55 : 0.15;
  cfg.ejectaBounceChance = launchIntensity > 0.35 ? 0.35 : 0.1;
  target.beginDirectionalDebrisBatch(cfg);

  // Pass 2: select `targetLaunchCount` of `eligibleCount` uniformly via Knuth Algorithm S.
  let remainingEligible = eligibleCount;
  let remainingNeeded = targetLaunchCount;
  let launchedCount = 0;

  for (let i = 0; i < suppliedCount; i += 1) {
    const voxel = displaced[i];
    if (voxel === undefined) {
      continue;
    }

    if (!isValidInBoundsVoxel(target, voxel)) {
      pushUnlaunched(unlaunched, scratch, voxel, i, "out_of_bounds");
      continue;
    }

    if (!isSoilMaterial(voxel.material)) {
      pushUnlaunched(unlaunched, scratch, voxel, i, "non_soil_material");
      continue;
    }

    const selected =
      remainingNeeded > 0 &&
      (remainingNeeded >= remainingEligible ||
        target.nextFloat() * remainingEligible < remainingNeeded);
    remainingEligible -= 1;

    if (!selected) {
      let reason: UnlaunchedVoxelReason;
      if (budgetCappedRemaining > 0) {
        reason = "budget_capped";
        budgetCappedRemaining -= 1;
      } else {
        reason = "not_selected";
      }
      pushUnlaunched(unlaunched, scratch, voxel, i, reason);
      continue;
    }

    remainingNeeded -= 1;
    const vx = Math.floor(voxel.x);
    const vy = Math.floor(voxel.y);
    const vz = Math.floor(voxel.z);
    const shade = sanitizeShade(voxel.material, voxel.shade);

    if (target.addDirectionalDebrisVoxel(vx, vy, vz, voxel.material, shade)) {
      launchedCount += 1;
    } else {
      pushUnlaunched(unlaunched, scratch, voxel, i, "pool_full");
    }
  }

  const flushStats = flushStatsScratch;
  flushStats.launchedClods = 0;
  flushStats.launchedClodVoxels = 0;
  flushStats.launchedEjecta = 0;
  flushStats.dustEmitted = 0;
  target.flushDirectionalDebrisBatch(flushStats);

  return writeLaunchResult(
    scratch,
    suppliedCount,
    launchedCount,
    flushStats.launchedClodVoxels,
    flushStats.launchedClods,
    flushStats.launchedEjecta,
    flushStats.dustEmitted,
    unlaunched,
    "none",
    launchIntensity,
    launchedCount > 0 ? throwDirX : 0,
    launchedCount > 0 ? throwDirZ : 0,
  );
}
