import { MATERIALS, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { CoursePose } from "./voxelCourse.ts";
import type { TerrainReadTarget } from "./voxelTypes.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

export {
  createTireDirtWheelState,
  type DisplacedSoilVoxel,
  isSoilMaterial,
  launchTireDirt,
  MAX_TIRE_DIRT_DUST_PER_CALL,
  MAX_TIRE_DIRT_VOXELS_PER_CALL,
  type TireDirtBuggyLike,
  type TireDirtLaunchRequest,
  type TireDirtLaunchResult,
  type TireDirtSuppressionReason,
  type TireDirtTarget,
  type TireDirtWheelLike,
  type TireDirtWheelState,
  type UnlaunchedSoilVoxel,
  type UnlaunchedVoxelReason,
} from "./tireDirt.ts";

export type TireSprayTarget = Pick<VoxelWorld, "spawnDust" | "nextFloat" | "nextInt">;

/** As for CoursePose, y is the initial ground plane under the chassis center. */
export type BuggyStart = Pick<CoursePose, "x" | "y" | "z" | "heading">;

export interface DrivingCommand {
  /** Signed drive demand in [-1, 1], negative for reverse. */
  readonly throttle: number;
  /** Steering demand in [-1, 1], positive to the driver's right. */
  readonly steer: number;
  /** Brake demand in [0, 1], opposing either direction of travel. */
  readonly brake: number;
}

const WHEELBASE = 3;
const TRACK = 2;
const RIDE_HEIGHT = 1.1;
const SUSPENSION_TRAVEL = 1;
const MAX_STEER = Math.PI / 6;
const DRIVE_ACCELERATION = 12;
const BRAKE_DECELERATION = 24;
const ROLLING_RESISTANCE = 0.8;
const DRAG = 0.65;
const GRAVITY = 110;

/** World-space hub center and tire state. Angles are in radians. */
export class BuggyWheel {
  x = 0;
  y = 0;
  z = 0;
  readonly radius = 0.6;
  /** Relative to chassis heading, positive toward the right. */
  steering = 0;
  /** Accumulated spin, positive forward (about the steered wheel's local -Z). */
  roll = 0;
  /** Supporting material, or Empty when the tire is off the ground. */
  material: MaterialId = MaterialId.Empty;

  readonly forward: number;
  readonly right: number;

  constructor(forward: number, right: number) {
    this.forward = forward;
    this.right = right;
  }

  get grounded(): boolean {
    return this.material !== MaterialId.Empty;
  }
}

/**
 * Kinematic buggy in right-handed Y-up voxel units, seconds and radians.
 * The chassis origin is midway between axles, RIDE_HEIGHT above average support.
 * Apply heading about -Y (0 faces +X, pi/2 faces +Z), then pitch about local
 * +Z (nose up), then bank about local -X (right side up). Wheel positions are
 * independent world coordinates, with vertical suspension and upright tires.
 * Read the same live objects after each step. No terrain is modified.
 */
export class Buggy {
  readonly chassis;
  /** Front left, front right, rear left, rear right. */
  readonly wheels = [
    new BuggyWheel(WHEELBASE / 2, -TRACK / 2),
    new BuggyWheel(WHEELBASE / 2, TRACK / 2),
    new BuggyWheel(-WHEELBASE / 2, -TRACK / 2),
    new BuggyWheel(-WHEELBASE / 2, TRACK / 2),
  ] as const;

  /** Signed longitudinal speed at the rear axle, in voxels per second. */
  speed = 0;
  private verticalSpeed = 0;
  private readonly terrain: TerrainReadTarget;

  constructor(terrain: TerrainReadTarget, start: BuggyStart) {
    this.terrain = terrain;
    this.chassis = {
      x: start.x,
      y: start.y + RIDE_HEIGHT,
      z: start.z,
      heading: start.heading,
      pitch: 0,
      bank: 0,
    };
    this.updateContacts();
  }

  /** Advance once per fixed update, using the same step duration as VoxelWorld. */
  step(command: DrivingCommand, dtSeconds = 1 / 60): void {
    // Edits and cellular motion can change the ground even while parked.
    this.updateContacts();
    const [fl, fr, rl, rr] = this.wheels;
    const grip =
      (MATERIALS[fl.material].tireGrip +
        MATERIALS[fr.material].tireGrip +
        MATERIALS[rl.material].tireGrip +
        MATERIALS[rr.material].tireGrip) /
      4;
    const throttle = clamp(command.throttle, -1, 1);
    const brake = clamp(command.brake, 0, 1);
    const steering = MAX_STEER * clamp(command.steer, -1, 1);
    fl.steering = steering;
    fr.steering = steering;

    const drivenSpeed = this.speed + throttle * grip * DRIVE_ACCELERATION * dtSeconds;
    const resistance = grip * (ROLLING_RESISTANCE + brake * BRAKE_DECELERATION);
    const magnitude = Math.max(0, Math.abs(drivenSpeed) - resistance * dtSeconds);
    this.speed =
      magnitude === 0 ? 0 : (Math.sign(drivenSpeed) * magnitude) / (1 + DRAG * dtSeconds);

    // Bicycle model. Move the rear axle along its tangent at the midpoint
    // of the turn, then recover the chassis center from the new heading.
    const distance = this.speed * dtSeconds;
    const frontSupport = (Number(fl.grounded) + Number(fr.grounded)) / 2;
    const turn = (distance * Math.tan(steering) * frontSupport) / WHEELBASE;
    const body = this.chassis;
    const mid = body.heading + turn / 2;
    const lateral = WHEELBASE * Math.sin(turn / 2);
    body.x += distance * Math.cos(mid) - lateral * Math.sin(mid);
    body.z += distance * Math.sin(mid) + lateral * Math.cos(mid);
    body.heading += turn;

    // Project each hub's travel onto its own rolling direction. Outside
    // wheels cover more distance and reversing unwinds the roll.
    for (const wheel of this.wheels) {
      if (wheel.grounded) {
        const along = distance - wheel.right * turn;
        const across = (wheel.forward + WHEELBASE / 2) * turn;
        wheel.roll +=
          (along * Math.cos(wheel.steering) + across * Math.sin(wheel.steering)) / wheel.radius;
      }
    }

    this.verticalSpeed -= GRAVITY * dtSeconds;
    body.y += this.verticalSpeed * dtSeconds;
    this.updateContacts();
  }

  private updateContacts(): void {
    const body = this.chassis;
    const cos = Math.cos(body.heading);
    const sin = Math.sin(body.heading);
    let highest = body.y - RIDE_HEIGHT;
    for (const wheel of this.wheels) {
      wheel.x = body.x + wheel.forward * cos - wheel.right * sin;
      wheel.z = body.z + wheel.forward * sin + wheel.right * cos;
      const x = Math.floor(wheel.x);
      const z = Math.floor(wheel.z);
      let cellY = this.terrain.getSurfaceY(x, z);
      // A negative index means open air. Calling get there would return Stone.
      wheel.material = MaterialId.Empty;
      while (cellY >= 0) {
        const material = this.terrain.get(x, cellY, z);
        const phase = MATERIALS[material].phase;
        if (phase !== "empty" && phase !== "liquid") {
          wheel.material = material;
          // Keep the integer contact plane until suspension reach is resolved.
          wheel.y = cellY + 1;
          highest = Math.max(highest, wheel.y);
          break;
        }
        cellY -= 1;
      }
    }

    // Allow a one-voxel step, but don't stretch a tire to the bottom of a pit.
    let heightSum = 0;
    let count = 0;
    for (const wheel of this.wheels) {
      if (wheel.grounded && wheel.y >= highest - SUSPENSION_TRAVEL) {
        heightSum += wheel.y;
        count += 1;
      } else {
        wheel.material = MaterialId.Empty;
      }
    }
    if (count > 0) {
      body.y = heightSum / count + RIDE_HEIGHT;
      this.verticalSpeed = 0;
    }
    for (const wheel of this.wheels) {
      wheel.y = (wheel.grounded ? wheel.y : body.y - RIDE_HEIGHT) + wheel.radius;
    }
    const [fl, fr, rl, rr] = this.wheels;
    body.pitch = Math.atan2(fl.y + fr.y - (rl.y + rr.y), 2 * WHEELBASE);
    body.bank = Math.atan2(fr.y + rr.y - (fl.y + rl.y), 2 * TRACK);
  }
}

interface TireSprayProfile {
  readonly rollRate: number;
  readonly slipRate: number;
  readonly sizeMin: number;
  readonly sizeMax: number;
  readonly liftMin: number;
  readonly liftMax: number;
  readonly kickSpeed: number;
  readonly ageMin: number;
  readonly ageMax: number;
  readonly fleckMaterial: MaterialId | null;
  readonly fleckChance: number;
}

const TIRE_SPRAY: Readonly<Partial<Record<MaterialId, TireSprayProfile>>> = {
  [MaterialId.Sand]: {
    rollRate: 0.65,
    slipRate: 0.75,
    sizeMin: 0.22,
    sizeMax: 0.34,
    liftMin: 5.5,
    liftMax: 9.0,
    kickSpeed: 3.4,
    ageMin: 18,
    ageMax: 26,
    fleckMaterial: null,
    fleckChance: 0,
  },
  [MaterialId.Earth]: {
    rollRate: 0.38,
    slipRate: 0.55,
    sizeMin: 0.18,
    sizeMax: 0.28,
    liftMin: 4.8,
    liftMax: 7.5,
    kickSpeed: 2.8,
    ageMin: 15,
    ageMax: 22,
    fleckMaterial: null,
    fleckChance: 0,
  },
  [MaterialId.Grass]: {
    rollRate: 0.22,
    slipRate: 0.42,
    sizeMin: 0.15,
    sizeMax: 0.24,
    liftMin: 4.2,
    liftMax: 6.6,
    kickSpeed: 2.5,
    ageMin: 13,
    ageMax: 20,
    fleckMaterial: MaterialId.Earth,
    fleckChance: 0.35,
  },
  [MaterialId.Clay]: {
    rollRate: 0.14,
    slipRate: 0.35,
    sizeMin: 0.14,
    sizeMax: 0.22,
    liftMin: 4.0,
    liftMax: 6.0,
    kickSpeed: 2.2,
    ageMin: 12,
    ageMax: 18,
    fleckMaterial: null,
    fleckChance: 0,
  },
  [MaterialId.Stone]: {
    rollRate: 0,
    slipRate: 0.45,
    sizeMin: 0.12,
    sizeMax: 0.19,
    liftMin: 3.4,
    liftMax: 5.2,
    kickSpeed: 2.0,
    ageMin: 10,
    ageMax: 16,
    fleckMaterial: null,
    fleckChance: 0,
  },
};

const MAX_SPRAY_PER_WHEEL_TICK = 2;

/**
 * Deterministically emit short-lived surface spray/dust behind grounded buggy tires
 * using the world's seeded PRNG and pre-allocated dust pool (zero terrain mutation).
 */
export function emitBuggyTireSpray(
  target: TireSprayTarget,
  buggy: Buggy,
  command: DrivingCommand,
  dtSeconds = 1 / 60,
): void {
  const absSpeed = Math.abs(buggy.speed);
  const throttle = clamp(command.throttle, -1, 1);
  const brake = clamp(command.brake, 0, 1);
  const steer = clamp(command.steer, -1, 1);
  if (absSpeed < 0.35 && Math.abs(throttle) < 0.05) {
    return;
  }

  const dtScale = dtSeconds > 0 ? dtSeconds * 60 : 1;
  const speedFactor = Math.min(1, absSpeed / 10);
  const brakeSlip = brake * Math.min(1, absSpeed / 4);
  const turnSlip = Math.abs(steer) * clamp((absSpeed - 3.5) / 8, 0, 1);
  const travelSign = absSpeed >= 0.2 ? Math.sign(buggy.speed) : Math.sign(throttle) || 1;

  for (const wheel of buggy.wheels) {
    if (!wheel.grounded) {
      continue;
    }
    const profile = TIRE_SPRAY[wheel.material];
    if (!profile) {
      continue;
    }

    const tractionSlip = Math.abs(throttle) * (1 - MATERIALS[wheel.material].tireGrip);
    const slipFactor = Math.min(1.5, brakeSlip + turnSlip + tractionSlip);
    const expected = (profile.rollRate * speedFactor + profile.slipRate * slipFactor) * dtScale;
    if (expected <= 0) {
      continue;
    }

    let count = Math.floor(expected);
    if (target.nextFloat() < expected - count) {
      count += 1;
    }
    if (count > MAX_SPRAY_PER_WHEEL_TICK) {
      count = MAX_SPRAY_PER_WHEEL_TICK;
    }
    if (count <= 0) {
      continue;
    }

    const wheelHeading = buggy.chassis.heading + wheel.steering;
    const fwdX = Math.cos(wheelHeading) * travelSign;
    const fwdZ = Math.sin(wheelHeading) * travelSign;
    const rightX = -fwdZ;
    const rightZ = fwdX;
    const contactOffset = wheel.radius * 0.72;
    const contactY = wheel.y - wheel.radius + 0.14;

    for (let i = 0; i < count; i += 1) {
      const lateral = (target.nextFloat() - 0.5) * 0.44;
      const px = wheel.x - fwdX * contactOffset + rightX * lateral;
      const py = contactY + target.nextFloat() * 0.08;
      const pz = wheel.z - fwdZ * contactOffset + rightZ * lateral;

      const kick = profile.kickSpeed + absSpeed * 0.22 + target.nextFloat() * 1.4;
      const spread = (target.nextFloat() - 0.5) * 2.2;
      const vx = -fwdX * kick + rightX * spread;
      const vy = profile.liftMin + target.nextFloat() * (profile.liftMax - profile.liftMin);
      const vz = -fwdZ * kick + rightZ * spread;

      const mat =
        profile.fleckMaterial !== null && target.nextFloat() < profile.fleckChance
          ? profile.fleckMaterial
          : wheel.material;
      const shade = target.nextInt(4);
      const size = profile.sizeMin + target.nextFloat() * (profile.sizeMax - profile.sizeMin);
      const maxAge = profile.ageMin + target.nextInt(profile.ageMax - profile.ageMin + 1);

      target.spawnDust(px, py, pz, vx, vy, vz, mat, shade, size, maxAge);
    }
  }
}
