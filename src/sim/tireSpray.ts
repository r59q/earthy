import type { Buggy, DrivingCommand } from "./buggy.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

export type TireSprayTarget = Pick<VoxelWorld, "spawnDust" | "nextFloat" | "nextInt">;

const BASE_WHEEL_RADIUS = 0.6;
const MAX_SPRAY_PER_WHEEL_TICK = 3;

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
    rollRate: 0.9,
    slipRate: 1.05,
    sizeMin: 0.25,
    sizeMax: 0.4,
    liftMin: 6.2,
    liftMax: 10.5,
    kickSpeed: 4.0,
    ageMin: 20,
    ageMax: 30,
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
  [MaterialId.Snow]: {
    rollRate: 0.75,
    slipRate: 0.9,
    sizeMin: 0.24,
    sizeMax: 0.38,
    liftMin: 5.8,
    liftMax: 9.6,
    kickSpeed: 3.6,
    ageMin: 20,
    ageMax: 30,
    fleckMaterial: null,
    fleckChance: 0,
  },
  [MaterialId.PackedSnow]: {
    rollRate: 0.35,
    slipRate: 0.58,
    sizeMin: 0.18,
    sizeMax: 0.29,
    liftMin: 4.6,
    liftMax: 7.4,
    kickSpeed: 2.7,
    ageMin: 15,
    ageMax: 23,
    fleckMaterial: MaterialId.Snow,
    fleckChance: 0.4,
  },
  [MaterialId.Ice]: {
    rollRate: 0,
    slipRate: 0.55,
    sizeMin: 0.13,
    sizeMax: 0.21,
    liftMin: 3.6,
    liftMax: 5.8,
    kickSpeed: 2.3,
    ageMin: 11,
    ageMax: 18,
    fleckMaterial: MaterialId.Snow,
    fleckChance: 0.35,
  },
};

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
  const handbrake = clamp(command.handbrake ?? 0, 0, 1);
  const steer = clamp(buggy.steering.normalized, -1, 1);
  if (absSpeed < 0.35 && Math.abs(throttle) < 0.05) {
    return;
  }

  const dtScale = dtSeconds > 0 ? dtSeconds * 60 : 1;
  const speedFactor = Math.min(1, absSpeed / 45);
  const brakeSlip = brake * Math.min(1, absSpeed / 18);
  const rearHandbrakeSlip = handbrake * 1.45 * Math.min(1, absSpeed / 14);
  const turnSlip = Math.abs(steer) * clamp((absSpeed - 14) / 32, 0, 1);
  const travelSign = absSpeed >= 0.2 ? Math.sign(buggy.speed) : Math.sign(throttle) || 1;

  for (let w = 0; w < buggy.wheels.length; w += 1) {
    const wheel = buggy.wheels[w];
    if (!wheel?.grounded) {
      continue;
    }
    const profile = TIRE_SPRAY[wheel.material];
    if (!profile) {
      continue;
    }

    const tractionSlip = Math.max(wheel.slip / 5, Math.abs(throttle) * clamp(1 - wheel.grip, 0, 1));
    const wheelBrakeSlip = w >= 2 ? Math.max(brakeSlip, rearHandbrakeSlip) : brakeSlip;
    const slipFactor = Math.min(1.8, wheelBrakeSlip + turnSlip + tractionSlip);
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
    const froudeScale = Math.sqrt(wheel.radius / BASE_WHEEL_RADIUS);
    const sizeScale = clamp(wheel.radius / 2.2, 1, 5);
    const contactOffset = wheel.radius * 0.65;
    const contactY = wheel.y - wheel.radius + Math.min(1.2, wheel.radius * 0.1);
    const treadSpan = wheel.width * 0.72;

    for (let i = 0; i < count; i += 1) {
      const lateral = (target.nextFloat() - 0.5) * treadSpan;
      const px = wheel.x - fwdX * contactOffset + rightX * lateral;
      const py = contactY + target.nextFloat() * Math.min(1.0, wheel.radius * 0.08);
      const pz = wheel.z - fwdZ * contactOffset + rightZ * lateral;

      const kick =
        profile.kickSpeed * froudeScale * 0.65 +
        absSpeed * 0.22 +
        target.nextFloat() * (1.4 * froudeScale * 0.65);
      const spread = (target.nextFloat() - 0.5) * (2.2 * froudeScale * 0.65);
      const vx = -fwdX * kick + rightX * spread;
      const vy =
        (profile.liftMin + target.nextFloat() * (profile.liftMax - profile.liftMin)) *
        froudeScale *
        0.65;
      const vz = -fwdZ * kick + rightZ * spread;

      const mat =
        profile.fleckMaterial !== null && target.nextFloat() < profile.fleckChance
          ? profile.fleckMaterial
          : wheel.material;
      const paletteLen = MATERIALS[mat]?.palette.length ?? 1;
      const shade = paletteLen > 1 ? target.nextInt(paletteLen) : 0;
      const size =
        (profile.sizeMin + target.nextFloat() * (profile.sizeMax - profile.sizeMin)) * sizeScale;
      const maxAge = profile.ageMin + target.nextInt(profile.ageMax - profile.ageMin + 1);

      target.spawnDust(px, py, pz, vx, vy, vz, mat, shade, size, maxAge);
    }
  }
}
