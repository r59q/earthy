import type { Buggy, BuggyWheel } from "./buggy.ts";
import { EXCAVATOR_BUCKET_WIDTH, type ExcavatorArmPose } from "./excavator.ts";
import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { PlayerCharacter } from "./player.ts";
import {
  integrateQuaternion,
  interpolatePose,
  type MutablePose,
  type PoseSnapshot,
} from "./quat.ts";
import { SKID_STEER_BUCKET_WIDTH, type SkidSteerBucketPose } from "./skidSteer.ts";
import {
  findSupportSurfaceFrom,
  findSupportSurfaceY,
  type SupportSurfaceHit,
  type TerrainReadTarget,
  type WorldDimensions,
} from "./voxelTypes.ts";

export { createDefaultCourseBallSpawns } from "./courseBallSpawns.ts";

export type CourseBallColorId = "coral" | "amber" | "sky" | "mint" | "violet";

export interface CourseBallSpawn {
  readonly x: number;
  readonly z: number;
  /** Optional initial center Y; defaults to resting on terrain surface + radius. */
  readonly y?: number;
  readonly radius: number;
  readonly color: CourseBallColorId;
  /** Optional relative mass (defaults to proportional to volume). */
  readonly mass?: number;
  /** Optional bounce restitution in `[0, 0.95]` (default `0.62`). */
  readonly restitution?: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly vz?: number;
}

export interface CourseBallRenderTransform extends MutablePose {
  radius: number;
  visible: boolean;
}

/** Read-only terrain surface + dimensions needed by {@link CourseBallSystem}. */
export type CourseBallTerrain = TerrainReadTarget & WorldDimensions;

const BALL_GRAVITY = 96;
const BALL_MAX_SPEED = 240;
const BALL_MAX_ANGULAR_SPEED = 36;
const BALL_AIR_DRAG = 0.08;
const BALL_AIR_ANGULAR_DAMPING = 0.45;
const BALL_DEFAULT_RESTITUTION = 0.62;
const BALL_PAIR_RESTITUTION = 0.78;
const MIN_BOUNCE_SPEED = 7;
const SLEEP_LINEAR_SPEED_SQ = 0.04;
const SLEEP_ANGULAR_SPEED_SQ = 0.01;
const MAX_SUBSTEPS = 12;

/** Maximum ball radius a vehicle tire/track can roll up and over. */
export const MAX_ROLLOVER_BALL_RADIUS = 7.5;
const CHASSIS_ROOF_ABOVE_GROUND = 26;
const REFERENCE_BALL_RADIUS = 14;
const REFERENCE_BALL_MASS = 0.42;

/**
 * A single dynamic 3D spherical ball rolling and bouncing across voxel terrain
 * and interacting physically with the buggy and other balls.
 *
 * 100% DOM-free, deterministic, and supports smooth `alpha` pose interpolation.
 */
export class CourseBall implements PoseSnapshot {
  readonly color: CourseBallColorId;
  readonly radius: number;
  readonly mass: number;
  readonly invMass: number;
  readonly restitution: number;

  x: number;
  y: number;
  z: number;
  previousX: number;
  previousY: number;
  previousZ: number;

  vx: number;
  vy: number;
  vz: number;

  qx = 0;
  qy = 0;
  qz = 0;
  qw = 1;
  previousQx = 0;
  previousQy = 0;
  previousQz = 0;
  previousQw = 1;

  wx = 0;
  wy = 0;
  wz = 0;

  grounded = false;
  sleeping = false;
  sleepSupportY = -1;
  sleepRawSurfaceY = -2;
  active = true;

  constructor(spawn: CourseBallSpawn, terrain?: CourseBallTerrain) {
    this.color = spawn.color;
    this.radius = Math.max(1, spawn.radius);
    const defaultMass = clamp(
      REFERENCE_BALL_MASS * (this.radius / REFERENCE_BALL_RADIUS) ** 3,
      0.035,
      1.2,
    );
    this.mass = Math.max(0.01, spawn.mass ?? defaultMass);
    this.invMass = 1 / this.mass;
    this.restitution = clamp(spawn.restitution ?? BALL_DEFAULT_RESTITUTION, 0, 0.95);

    this.x = spawn.x;
    this.z = spawn.z;
    if (spawn.y !== undefined) {
      this.y = spawn.y;
    } else if (terrain) {
      const surfaceTop = findBallSupportTopY(terrain, Math.floor(spawn.x), Math.floor(spawn.z));
      this.y = Math.max(surfaceTop, 0) + this.radius;
    } else {
      this.y = this.radius;
    }

    this.previousX = this.x;
    this.previousY = this.y;
    this.previousZ = this.z;

    this.vx = spawn.vx ?? 0;
    this.vy = spawn.vy ?? 0;
    this.vz = spawn.vz ?? 0;
  }

  wake(): void {
    this.sleeping = false;
  }

  snapshotPrevious(): void {
    this.previousX = this.x;
    this.previousY = this.y;
    this.previousZ = this.z;
    this.previousQx = this.qx;
    this.previousQy = this.qy;
    this.previousQz = this.qz;
    this.previousQw = this.qw;
  }

  interpolate(alpha: number, out: CourseBallRenderTransform): CourseBallRenderTransform {
    out.visible = this.active;
    out.radius = this.radius;
    if (!this.active) {
      return out;
    }
    interpolatePose(this, alpha, out);
    return out;
  }
}

function findBallSupportTopY(terrain: CourseBallTerrain, ix: number, iz: number): number {
  if (ix < 0 || ix >= terrain.width || iz < 0 || iz >= terrain.depth) {
    return -1;
  }
  const cellY = findSupportSurfaceY(terrain, ix, iz);
  return cellY >= 0 ? cellY + 1 : -1;
}

function materialRollingDrag(material: MaterialId): number {
  switch (material) {
    case MaterialId.Ice:
      return 0.12;
    case MaterialId.Stone:
      return 0.24;
    case MaterialId.Snow:
      return 1.6;
    case MaterialId.Sand:
      return 1.35;
    case MaterialId.Earth:
    case MaterialId.Clay:
    case MaterialId.PackedSnow:
      return 0.72;
    default:
      return 0.48;
  }
}

/**
 * Compute deterministic ball spawns placed across Grass, Sand, and Stone sections of an
 * expanded driving course. Keeps the exact straight-line center lane (`centerZ ± 30`)
 * unobstructed while placing vibrant small roll-over and giant punt balls right in view.
 */
/**
 * Deterministic, DOM-free physics manager for interactive spherical balls on the Drive course.
 * Handles 3D voxel terrain rolling/bouncing, ball-ball collisions, chassis/wheel impacts,
 * and dynamic wheel rollover support so the buggy can both punt large balls and roll over small ones.
 */
export class CourseBallSystem {
  readonly balls: readonly CourseBall[];
  private readonly terrain: CourseBallTerrain;
  private readonly wheelSupportFloor = new Float32Array(4);
  private readonly supportScratch: SupportSurfaceHit = {
    cellY: -1,
    material: MaterialId.Empty,
  };

  constructor(terrain: CourseBallTerrain, spawns: readonly CourseBallSpawn[]) {
    this.terrain = terrain;
    this.balls = spawns.map((spawn) => new CourseBall(spawn, terrain));
    this.wheelSupportFloor.fill(Number.NEGATIVE_INFINITY);
  }

  /**
   * Compute per-wheel dynamic elevation from roll-over balls and apply it to `buggy`
   * before `buggy.step(...)` runs so the tires physically climb over smaller balls.
   */
  prepareBuggySupport(buggy: Buggy): void {
    this.wheelSupportFloor.fill(Number.NEGATIVE_INFINITY);

    for (let b = 0; b < this.balls.length; b += 1) {
      const ball = this.balls[b];
      if (!ball?.active || ball.radius > MAX_ROLLOVER_BALL_RADIUS) {
        continue;
      }

      for (let w = 0; w < buggy.wheels.length; w += 1) {
        const wheel = buggy.wheels[w];
        if (!wheel) continue;
        const dx = wheel.x - ball.x;
        const dz = wheel.z - ball.z;
        const horizDistSq = dx * dx + dz * dz;
        const reach = wheel.radius * 0.85 + ball.radius;
        if (horizDistSq >= reach * reach) {
          continue;
        }
        // Only treat the ball as rollover support when the wheel is at or above the ball's lower half.
        const wheelBottom = wheel.y - wheel.radius;
        if (wheelBottom + ball.radius * 1.65 < ball.y) {
          continue;
        }
        const horizDist = Math.sqrt(horizDistSq);
        // Smooth dome profile so the tire rises progressively onto the ball crest and rolls off.
        const norm = clamp(horizDist / reach, 0, 1);
        const dome = Math.sqrt(Math.max(0, 1 - norm * norm));
        // Slight rubber compression (~15%) under vehicle weight so the ball squishes naturally.
        const supportY = ball.y + ball.radius * (0.85 * dome);
        if (supportY > (this.wheelSupportFloor[w] ?? Number.NEGATIVE_INFINITY)) {
          this.wheelSupportFloor[w] = supportY;
        }
      }
    }

    for (let w = 0; w < 4; w += 1) {
      buggy.setWheelDynamicFloor(w, this.wheelSupportFloor[w] ?? Number.NEGATIVE_INFINITY);
    }
  }

  /** Advance all active balls by `dtSeconds`, resolving vehicle/player impacts, ball-ball hits, and terrain. */
  step(
    vehicles: Buggy | readonly Buggy[] | null,
    dtSeconds = 1 / 60,
    gravityScale = 1,
    player: PlayerCharacter | null = null,
  ): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.25) : 0;
    if (dt === 0 || this.balls.length === 0) {
      return;
    }
    const safeGravityScale = Number.isFinite(gravityScale) ? clamp(gravityScale, 0.1, 4) : 1;

    for (let i = 0; i < this.balls.length; i += 1) {
      const ball = this.balls[i];
      if (ball?.active) {
        ball.snapshotPrevious();
        // Wake sleeping ball if the terrain directly underneath it dropped (e.g., crater/excavation).
        if (ball.sleeping) {
          const ix = Math.floor(ball.x);
          const iz = Math.floor(ball.z);
          const curRawY =
            ix >= 0 && ix < this.terrain.width && iz >= 0 && iz < this.terrain.depth
              ? this.terrain.getSurfaceY(ix, iz)
              : -1;
          if (curRawY !== ball.sleepRawSurfaceY) {
            const curTopY = findBallSupportTopY(this.terrain, ix, iz);
            if (curTopY !== ball.sleepSupportY) {
              ball.sleeping = false;
            } else {
              ball.sleepRawSurfaceY = curRawY;
            }
          }
        }
      }
    }

    if (vehicles) {
      if (Array.isArray(vehicles)) {
        for (let i = 0; i < vehicles.length; i += 1) {
          const v = vehicles[i];
          if (v) this.resolveBuggyInteractions(v, dt);
        }
      } else {
        this.resolveBuggyInteractions(vehicles as Buggy, dt);
      }
    }
    if (player && player.mountedVehicle === null) {
      this.resolvePlayerInteractions(player);
    }

    let anyAwake = false;
    for (let i = 0; i < this.balls.length; i += 1) {
      const ball = this.balls[i];
      if (ball?.active && !ball.sleeping) {
        anyAwake = true;
        this.stepSingleBall(ball, dt, safeGravityScale);
      }
    }

    if (!anyAwake) {
      return;
    }

    this.resolveBallPairCollisions();

    if (vehicles) {
      // Second pass prevents fast-moving balls or vehicle movement from ending overlapped.
      if (Array.isArray(vehicles)) {
        for (let i = 0; i < vehicles.length; i += 1) {
          const v = vehicles[i];
          if (v) this.resolveBuggyInteractions(v, dt);
        }
      } else {
        this.resolveBuggyInteractions(vehicles as Buggy, dt);
      }
    }
    if (player && player.mountedVehicle === null) {
      this.resolvePlayerInteractions(player);
    }
  }

  private resolvePlayerInteractions(player: PlayerCharacter): void {
    const playerMidY = player.y + player.height * 0.45;
    for (let b = 0; b < this.balls.length; b += 1) {
      const ball = this.balls[b];
      if (!ball?.active) continue;
      if (ball.y + ball.radius < player.y || ball.y - ball.radius > player.y + player.height) {
        continue;
      }
      const dx = ball.x - player.x;
      const dz = ball.z - player.z;
      const minDist = ball.radius + player.radius;
      const distSq = dx * dx + dz * dz;
      if (distSq >= minDist * minDist) {
        continue;
      }
      const dist = Math.sqrt(distSq);
      const nx = dist > 1e-6 ? dx / dist : 1;
      const nz = dist > 1e-6 ? dz / dist : 0;
      const overlap = minDist - dist;
      ball.x += nx * overlap * 0.85;
      ball.z += nz * overlap * 0.85;
      player.x -= nx * overlap * 0.15;
      player.z -= nz * overlap * 0.15;
      ball.wake();

      const rvx = player.vx - ball.vx;
      const rvz = player.vz - ball.vz;
      const vn = rvx * nx + rvz * nz;
      if (vn > 0) {
        const kick = Math.min(95, vn * 1.35 + 14);
        ball.vx += nx * kick;
        ball.vz += nz * kick;
        if (ball.y < playerMidY + 6) {
          ball.vy = Math.max(ball.vy, Math.min(26, kick * 0.22));
        }
      }
    }
  }

  private resolveBuggyInteractions(buggy: Buggy, dt: number): void {
    const { chassis, wheels, spec } = buggy;
    const cos = Math.cos(chassis.heading);
    const sin = Math.sin(chassis.heading);
    const buggyVx = buggy.speed * cos;
    const buggyVz = buggy.speed * sin;
    const bucket = (buggy as { readonly bucket?: SkidSteerBucketPose }).bucket;
    const arm = (buggy as { readonly arm?: ExcavatorArmPose }).arm;
    const chassisHalfLength = spec.wheelbase * 0.5 + 8;
    const extraReach = arm ? 105 : bucket ? 28 : 14;

    for (let b = 0; b < this.balls.length; b += 1) {
      const ball = this.balls[b];
      if (!ball?.active) {
        continue;
      }

      // Broadphase check: skip distant balls without testing all 4 wheels, chassis, or loader scoop.
      const broadReach = chassisHalfLength + ball.radius + extraReach;
      const bdx = ball.x - chassis.x;
      const bdz = ball.z - chassis.z;
      if (bdx * bdx + bdz * bdz > broadReach * broadReach) {
        continue;
      }

      // 1. Wheel / track-corner interactions (roll-over squish for small balls, kick/punt for larger balls).
      for (let w = 0; w < wheels.length; w += 1) {
        const wheel = wheels[w];
        if (!wheel) continue;
        this.resolveWheelBallCollision(buggy, wheel, ball, cos, sin, buggyVx, buggyVz, dt);
      }

      // 2. Chassis body oriented-box collision (bumper/grille/sides/underbody).
      this.resolveChassisBallCollision(buggy, ball, cos, sin, buggyVx, buggyVz);

      // 3. Optional front loader scoop or excavator digging bucket collision.
      if (bucket) {
        this.resolveBucketBallCollision(
          bucket,
          SKID_STEER_BUCKET_WIDTH,
          ball,
          cos,
          sin,
          buggyVx,
          buggyVz,
        );
      } else if (arm) {
        const armHeading = chassis.heading + arm.slewAngle;
        this.resolveBucketBallCollision(
          arm,
          EXCAVATOR_BUCKET_WIDTH,
          ball,
          Math.cos(armHeading),
          Math.sin(armHeading),
          buggyVx,
          buggyVz,
        );
      }
    }
  }

  private resolveWheelBallCollision(
    buggy: Buggy,
    wheel: BuggyWheel,
    ball: CourseBall,
    chassisCos: number,
    chassisSin: number,
    buggyVx: number,
    buggyVz: number,
    dt: number,
  ): void {
    const dx = ball.x - wheel.x;
    const dy = ball.y - wheel.y;
    const dz = ball.z - wheel.z;

    // Roll-over interaction for smaller balls passing underneath the tire tread.
    if (ball.radius <= MAX_ROLLOVER_BALL_RADIUS) {
      const horizDistSq = dx * dx + dz * dz;
      const reach = wheel.radius * 0.58 + ball.radius;
      const wheelBottom = wheel.y - wheel.radius;
      if (
        horizDistSq < reach * reach &&
        wheelBottom <= ball.y + ball.radius + 1.5 &&
        wheel.y >= ball.y - ball.radius * 0.5
      ) {
        const horizDist = Math.sqrt(horizDistSq);
        const treadHeading = buggy.chassis.heading + wheel.steering;
        const fwdX = Math.cos(treadHeading);
        const fwdZ = Math.sin(treadHeading);

        // Pinched under tire: push away from wheel center + tire tread spin kick once the tire climbs onto it.
        let pushX: number;
        let pushZ: number;
        if (horizDist > 0.25) {
          pushX = dx / horizDist;
          pushZ = dz / horizDist;
        } else {
          // Centered directly underneath: shoot out sideways from under the tread.
          const sideSign = wheel.right >= 0 ? 1 : -1;
          pushX = -fwdZ * sideSign;
          pushZ = fwdX * sideSign;
        }

        const loadFactor = clamp(wheel.load, 0.35, 2.2);
        const squeezeSpeed = (22 + Math.abs(buggy.speed) * 0.45) * loadFactor;
        const treadSlipKick = -wheel.spin * wheel.radius * 0.55;
        const targetVx = pushX * squeezeSpeed + fwdX * treadSlipKick;
        const targetVz = pushZ * squeezeSpeed + fwdZ * treadSlipKick;
        const blend = clamp(dt * 8, 0.06, 0.35);

        ball.vx += (targetVx - ball.vx) * blend;
        ball.vz += (targetVz - ball.vz) * blend;
        // Small hop as the ball squirts out from the trailing edge of the tire.
        if (horizDist > reach * 0.45 && ball.vy < 18) {
          ball.vy = Math.max(ball.vy, 12 + Math.abs(buggy.speed) * 0.18);
        }

        ball.wake();
        // Impart brisk spin matching the ejection velocity.
        ball.wx = clamp(ball.vz / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
        ball.wz = clamp(-ball.vx / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
        return;
      }
      // Keep the ball undisturbed until the tire actually climbs onto it (don't punt it away prematurely).
      return;
    }

    // Standard 3D tire-sphere impact for medium/large balls (or front/side tire strikes).
    const minDist = wheel.radius * 0.92 + ball.radius;
    const distSq = dx * dx + dy * dy + dz * dz;
    if (distSq >= minDist * minDist) {
      return;
    }

    ball.wake();
    const dist = Math.sqrt(distSq);
    let nx: number;
    let ny: number;
    let nz: number;
    if (dist > 1e-5) {
      nx = dx / dist;
      ny = dy / dist;
      nz = dz / dist;
    } else {
      nx = chassisCos;
      ny = 0.2;
      nz = chassisSin;
    }

    const overlap = minDist - dist;
    ball.x += nx * overlap;
    ball.y += Math.max(0, ny) * overlap * 0.5;
    ball.z += nz * overlap;

    const relVx = ball.vx - buggyVx;
    const relVy = ball.vy;
    const relVz = ball.vz - buggyVz;
    const vn = relVx * nx + relVy * ny + relVz * nz;
    if (vn < 0) {
      const impact = -(1 + ball.restitution) * vn;
      const massRatio = 1 / (1 + ball.mass * 0.65);
      const kick = impact * (1 + 0.35 * massRatio);
      ball.vx += nx * kick;
      ball.vy += Math.max(0, ny * kick) + clamp(-vn * 0.55, 0, 56);
      ball.vz += nz * kick;

      // Subtle speed drag on the buggy proportional to ball mass so big balls have tactile weight.
      const fwdDot = nx * chassisCos + nz * chassisSin;
      if (fwdDot * Math.sign(buggy.speed) > 0.1) {
        const recoil = clamp((ball.mass / (1 + ball.mass)) * 0.32 * Math.abs(fwdDot), 0, 0.28);
        buggy.speed *= 1 - recoil;
      }

      ball.wx = clamp(ball.vz / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
      ball.wz = clamp(-ball.vx / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
    }
  }

  private resolveChassisBallCollision(
    buggy: Buggy,
    ball: CourseBall,
    cos: number,
    sin: number,
    buggyVx: number,
    buggyVz: number,
  ): void {
    const { chassis, spec } = buggy;
    const chassisHalfLength = spec.wheelbase * 0.5 + 8;
    const chassisHalfWidth = spec.track * 0.5 - 3;
    const relX = ball.x - chassis.x;
    const relZ = ball.z - chassis.z;
    // Transform ball center into chassis horizontal frame (+u forward, +v right).
    const localU = relX * cos + relZ * sin;
    const localV = -relX * sin + relZ * cos;

    const minY = chassis.y - spec.underbodyDrop;
    const maxY = chassis.y + CHASSIS_ROOF_ABOVE_GROUND;

    const clampedU = clamp(localU, -chassisHalfLength, chassisHalfLength);
    const clampedV = clamp(localV, -chassisHalfWidth, chassisHalfWidth);
    const clampedY = clamp(ball.y, minY, maxY);

    const du = localU - clampedU;
    const dv = localV - clampedV;
    const dy = ball.y - clampedY;
    const distSq = du * du + dv * dv + dy * dy;

    if (distSq >= ball.radius * ball.radius) {
      return;
    }

    // Small balls passing cleanly beneath the belly only get tapped down/forward gently.
    if (ball.radius <= MAX_ROLLOVER_BALL_RADIUS && ball.y < minY) {
      const pushDown = ball.radius - Math.sqrt(distSq);
      if (pushDown > 0) {
        ball.wake();
        ball.vx += (buggyVx - ball.vx) * 0.15;
        ball.vz += (buggyVz - ball.vz) * 0.15;
      }
      return;
    }

    ball.wake();

    const dist = Math.sqrt(distSq);
    let nu: number;
    let nv: number;
    let ny: number;
    if (dist > 1e-5) {
      nu = du / dist;
      nv = dv / dist;
      ny = dy / dist;
    } else {
      // Center penetrated box: push out toward nearest horizontal face.
      const penU = chassisHalfLength - Math.abs(localU);
      const penV = chassisHalfWidth - Math.abs(localV);
      if (penU <= penV) {
        nu = localU >= 0 ? 1 : -1;
        nv = 0;
      } else {
        nu = 0;
        nv = localV >= 0 ? 1 : -1;
      }
      ny = 0.15;
      const invLen = 1 / Math.hypot(nu, ny, nv);
      nu *= invLen;
      ny *= invLen;
      nv *= invLen;
    }

    // Convert normal back to world space.
    const nx = nu * cos - nv * sin;
    const nz = nu * sin + nv * cos;
    const overlap = ball.radius - dist;

    ball.x += nx * overlap;
    ball.y += Math.max(0, ny) * overlap;
    ball.z += nz * overlap;

    const relVx = ball.vx - buggyVx;
    const relVy = ball.vy;
    const relVz = ball.vz - buggyVz;
    const vn = relVx * nx + relVy * ny + relVz * nz;

    if (vn < 0) {
      const impact = -(1 + ball.restitution) * vn;
      const massFactor = 1.25 / (1 + ball.mass * 0.45);
      const impulse = impact * massFactor;
      ball.vx += nx * impulse;
      ball.vy += Math.max(0, ny * impulse) + clamp(-vn * 0.6, 0, 60);
      ball.vz += nz * impulse;

      // Impart realistic rolling spin on bumper punts.
      ball.wx = clamp(ball.vz / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
      ball.wz = clamp(-ball.vx / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);

      // Tactile momentum recoil on the buggy when punting big balls head-on.
      const fwdDot = nx * cos + nz * sin;
      if (fwdDot * Math.sign(buggy.speed) > 0.1) {
        const recoil = clamp((ball.mass / (1 + ball.mass)) * 0.38 * Math.abs(fwdDot), 0, 0.32);
        buggy.speed *= 1 - recoil;
      }
    }
  }

  /** Push and lift course balls contacting an articulated loader scoop or excavator bucket. */
  private resolveBucketBallCollision(
    bucket: Pick<
      SkidSteerBucketPose,
      "edgeWorldX" | "edgeWorldY" | "edgeWorldZ" | "heelWorldX" | "heelWorldY" | "heelWorldZ"
    >,
    bucketWidth: number,
    ball: CourseBall,
    cos: number,
    sin: number,
    vehicleVx: number,
    vehicleVz: number,
  ): void {
    const cx = (bucket.edgeWorldX + bucket.heelWorldX) * 0.5;
    const cy = (bucket.edgeWorldY + bucket.heelWorldY) * 0.5 + 4.5;
    const cz = (bucket.edgeWorldZ + bucket.heelWorldZ) * 0.5;
    const halfLen = 8.5;
    const halfWid = bucketWidth * 0.5;
    const halfH = 6.5;

    const relX = ball.x - cx;
    const relZ = ball.z - cz;
    const localU = relX * cos + relZ * sin;
    const localV = -relX * sin + relZ * cos;
    const localY = ball.y - cy;

    const du = localU - clamp(localU, -halfLen, halfLen);
    const dv = localV - clamp(localV, -halfWid, halfWid);
    const dy = localY - clamp(localY, -halfH, halfH);
    const distSq = du * du + dv * dv + dy * dy;
    if (distSq >= ball.radius * ball.radius) {
      return;
    }

    ball.wake();
    const dist = Math.sqrt(distSq);
    let nu: number;
    let nv: number;
    let ny: number;
    if (dist > 1e-5) {
      nu = du / dist;
      nv = dv / dist;
      ny = dy / dist;
    } else {
      nu = 1;
      nv = 0;
      ny = 0.25;
      const inv = 1 / Math.hypot(nu, ny, nv);
      nu *= inv;
      ny *= inv;
      nv *= inv;
    }

    const nx = nu * cos - nv * sin;
    const nz = nu * sin + nv * cos;
    const overlap = ball.radius - dist;
    ball.x += nx * overlap;
    ball.y += Math.max(0, ny) * overlap;
    ball.z += nz * overlap;

    const relVn = (ball.vx - vehicleVx) * nx + ball.vy * ny + (ball.vz - vehicleVz) * nz;
    if (relVn < 0) {
      const bounce = -(1 + ball.restitution * 0.85) * relVn;
      ball.vx += nx * bounce;
      ball.vy += Math.max(0, ny * bounce);
      ball.vz += nz * bounce;
      ball.wx = clamp(ball.vz / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
      ball.wz = clamp(-ball.vx / ball.radius, -BALL_MAX_ANGULAR_SPEED, BALL_MAX_ANGULAR_SPEED);
    }
  }

  private stepSingleBall(ball: CourseBall, dt: number, gravityScale: number): void {
    const speed = Math.hypot(ball.vx, ball.vy, ball.vz);
    const maxStep = Math.max(0.75, ball.radius * 0.3);
    const substeps = clamp(Math.ceil((speed * dt) / maxStep), 1, MAX_SUBSTEPS);
    const h = dt / substeps;
    const gravity = BALL_GRAVITY * gravityScale;

    let wasGrounded = false;
    let groundMaterial: MaterialId = MaterialId.Grass;

    for (let s = 0; s < substeps; s += 1) {
      ball.vy -= gravity * h;
      const airScale = 1 / (1 + BALL_AIR_DRAG * h);
      ball.vx *= airScale;
      ball.vz *= airScale;

      const curSpeed = Math.hypot(ball.vx, ball.vy, ball.vz);
      if (curSpeed > BALL_MAX_SPEED) {
        const scale = BALL_MAX_SPEED / curSpeed;
        ball.vx *= scale;
        ball.vy *= scale;
        ball.vz *= scale;
      }

      ball.x += ball.vx * h;
      ball.y += ball.vy * h;
      ball.z += ball.vz * h;

      const hit = this.resolveBallTerrainCollision(ball, h);
      if (hit !== null) {
        wasGrounded = true;
        groundMaterial = hit;
      }

      // Advance quaternion orientation from live angular velocity.
      if (ball.wx !== 0 || ball.wy !== 0 || ball.wz !== 0) {
        integrateQuaternion(ball.qx, ball.qy, ball.qz, ball.qw, ball.wx, ball.wy, ball.wz, h, ball);
      }
    }

    ball.grounded = wasGrounded;

    if (!wasGrounded) {
      const damp = Math.exp(-BALL_AIR_ANGULAR_DAMPING * dt);
      ball.wx *= damp;
      ball.wy *= damp;
      ball.wz *= damp;
    } else {
      const drag = materialRollingDrag(groundMaterial);
      const rollDecay = Math.exp(-drag * dt);
      ball.vx *= rollDecay;
      ball.vz *= rollDecay;
      ball.wy *= Math.exp(-3.0 * dt);
      if (
        ball.vx * ball.vx + ball.vz * ball.vz < SLEEP_LINEAR_SPEED_SQ &&
        Math.abs(ball.vy) < 0.25 &&
        ball.wx * ball.wx + ball.wy * ball.wy + ball.wz * ball.wz < SLEEP_ANGULAR_SPEED_SQ
      ) {
        ball.vx = 0;
        ball.vz = 0;
        ball.wx = 0;
        ball.wy = 0;
        ball.wz = 0;
        ball.sleeping = true;
        const ix = Math.floor(ball.x);
        const iz = Math.floor(ball.z);
        const inCol = ix >= 0 && ix < this.terrain.width && iz >= 0 && iz < this.terrain.depth;
        ball.sleepRawSurfaceY = inCol ? this.terrain.getSurfaceY(ix, iz) : -1;
        ball.sleepSupportY = inCol ? findBallSupportTopY(this.terrain, ix, iz) : -1;
      }
    }

    // Deactivate if the ball rolled off the finite course and fell below the world.
    if (ball.y < -ball.radius * 3) {
      ball.active = false;
      ball.vx = 0;
      ball.vy = 0;
      ball.vz = 0;
      ball.wx = 0;
      ball.wy = 0;
      ball.wz = 0;
    }
  }

  private resolveBallTerrainCollision(ball: CourseBall, h: number): MaterialId | null {
    const r = ball.radius;
    const rSq = r * r;
    const minX = Math.max(0, Math.floor(ball.x - r));
    const maxX = Math.min(this.terrain.width - 1, Math.floor(ball.x + r));
    const minZ = Math.max(0, Math.floor(ball.z - r));
    const maxZ = Math.min(this.terrain.depth - 1, Math.floor(ball.z + r));
    if (minX > maxX || minZ > maxZ) {
      return null;
    }

    // Stride sampling keeps large-radius balls fast while always visiting the exact center column.
    const stride = r >= 10 ? 2 : 1;
    const centerIx = clamp(Math.floor(ball.x), minX, maxX);
    const centerIz = clamp(Math.floor(ball.z), minZ, maxZ);
    const startX = stride === 2 ? minX + ((centerIx - minX) & 1) : minX;
    const startZ = stride === 2 ? minZ + ((centerIz - minZ) & 1) : minZ;
    let normSumX = 0;
    let normSumY = 0;
    let normSumZ = 0;
    let maxPen = 0;
    let hitCount = 0;
    let bestMat: MaterialId = MaterialId.Grass;
    let bestPenForMat = -1;

    for (let iz = startZ; iz <= maxZ; iz += stride) {
      const cz = clamp(ball.z, iz, iz + 1);
      const dz = ball.z - cz;
      const dzSq = dz * dz;
      if (dzSq >= rSq) continue;

      for (let ix = startX; ix <= maxX; ix += stride) {
        const cx = clamp(ball.x, ix, ix + 1);
        const dx = ball.x - cx;
        const horizSq = dx * dx + dzSq;
        if (horizSq >= rSq) continue;

        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0) continue;
        const rawTopY = rawY + 1;
        if (ball.y > rawTopY) {
          const rawDy = ball.y - rawTopY;
          if (horizSq + rawDy * rawDy >= rSq) continue;
        }

        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) continue;
        const topY = cellY + 1;

        const cy = clamp(ball.y, 0, topY);
        const dy = ball.y - cy;
        const distSq = horizSq + dy * dy;
        if (distSq >= rSq) continue;

        let nx: number;
        let ny: number;
        let nz: number;
        let pen: number;
        if (distSq > 1e-8) {
          const dist = Math.sqrt(distSq);
          nx = dx / dist;
          ny = dy / dist;
          nz = dz / dist;
          pen = r - dist;
        } else {
          // Center inside column: push straight up to top surface.
          nx = 0;
          ny = 1;
          nz = 0;
          pen = topY + r - ball.y;
        }

        const weight = pen + 0.05;
        normSumX += nx * weight;
        normSumY += ny * weight;
        normSumZ += nz * weight;
        if (pen > maxPen) {
          maxPen = pen;
        }
        if (pen > bestPenForMat) {
          bestPenForMat = pen;
          bestMat = this.supportScratch.material;
        }
        hitCount += 1;
      }
    }

    if (hitCount === 0) {
      return null;
    }

    const normLen = Math.hypot(normSumX, normSumY, normSumZ);
    const nx = normLen > 1e-6 ? normSumX / normLen : 0;
    const ny = normLen > 1e-6 ? normSumY / normLen : 1;
    const nz = normLen > 1e-6 ? normSumZ / normLen : 0;

    // Resolve penetration along averaged contact normal.
    ball.x += nx * maxPen;
    ball.y += ny * maxPen;
    ball.z += nz * maxPen;

    const vn = ball.vx * nx + ball.vy * ny + ball.vz * nz;
    if (vn < 0) {
      const bounce = -vn > MIN_BOUNCE_SPEED ? ball.restitution : 0;
      const jn = -(1 + bounce) * vn;
      ball.vx += nx * jn;
      ball.vy += ny * jn;
      ball.vz += nz * jn;
    }

    // Couple angular velocity to true no-slip rolling (w = (n x v) / R) on grounded contact.
    const targetWx = clamp(
      (ny * ball.vz - nz * ball.vy) / r,
      -BALL_MAX_ANGULAR_SPEED,
      BALL_MAX_ANGULAR_SPEED,
    );
    const targetWy = clamp(
      (nz * ball.vx - nx * ball.vz) / r,
      -BALL_MAX_ANGULAR_SPEED,
      BALL_MAX_ANGULAR_SPEED,
    );
    const targetWz = clamp(
      (nx * ball.vy - ny * ball.vx) / r,
      -BALL_MAX_ANGULAR_SPEED,
      BALL_MAX_ANGULAR_SPEED,
    );
    const gripBlend = clamp(h * 18, 0, 1);
    ball.wx += (targetWx - ball.wx) * gripBlend;
    ball.wy += (targetWy - ball.wy) * gripBlend;
    ball.wz += (targetWz - ball.wz) * gripBlend;

    return ny > 0.35 ? bestMat : null;
  }

  private resolveBallPairCollisions(): void {
    const balls = this.balls;
    const count = balls.length;

    for (let i = 0; i < count; i += 1) {
      const a = balls[i];
      if (!a?.active) continue;

      for (let j = i + 1; j < count; j += 1) {
        const b = balls[j];
        if (!b?.active || (a.sleeping && b.sleeping)) continue;

        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const dz = b.z - a.z;
        const minDist = a.radius + b.radius;
        const distSq = dx * dx + dy * dy + dz * dz;
        if (distSq >= minDist * minDist) {
          continue;
        }

        a.wake();
        b.wake();

        const dist = Math.sqrt(distSq);
        const nx = dist > 1e-6 ? dx / dist : 1;
        const ny = dist > 1e-6 ? dy / dist : 0;
        const nz = dist > 1e-6 ? dz / dist : 0;

        const invSum = a.invMass + b.invMass;
        const overlap = minDist - dist;
        const shareA = a.invMass / invSum;
        const shareB = b.invMass / invSum;

        a.x -= nx * overlap * shareA;
        a.y -= ny * overlap * shareA;
        a.z -= nz * overlap * shareA;
        b.x += nx * overlap * shareB;
        b.y += ny * overlap * shareB;
        b.z += nz * overlap * shareB;

        const rvx = b.vx - a.vx;
        const rvy = b.vy - a.vy;
        const rvz = b.vz - a.vz;
        const vn = rvx * nx + rvy * ny + rvz * nz;
        if (vn < 0) {
          const e = Math.min(BALL_PAIR_RESTITUTION, Math.max(a.restitution, b.restitution));
          const jn = (-(1 + e) * vn) / invSum;
          a.vx -= nx * jn * a.invMass;
          a.vy -= ny * jn * a.invMass;
          a.vz -= nz * jn * a.invMass;
          b.vx += nx * jn * b.invMass;
          b.vy += ny * jn * b.invMass;
          b.vz += nz * jn * b.invMass;
        }
      }
    }
  }
}
