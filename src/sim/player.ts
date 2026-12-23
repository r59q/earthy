import type { Buggy } from "./buggy.ts";
import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import {
  type DriveVehicleId,
  type PlayerStartPose,
  VEHICLE_ENVELOPES,
  type VehicleEnvelope,
} from "./vehicleParking.ts";
import { findSupportSurfaceY, type TerrainReadTarget, type WorldDimensions } from "./voxelTypes.ts";

/** Scale-true human player constants (`20 vx = 1 m`). */
export const PLAYER_HEIGHT = 35;
export const PLAYER_RADIUS = 5.5;
export const PLAYER_EYE_HEIGHT = 31;
/** Chest/upper-torso target height for smooth third-person orbit camera framing. */
export const PLAYER_CAMERA_TARGET_Y = 23;
export const PLAYER_WALK_SPEED = 56;
export const PLAYER_SPRINT_SPEED = 104;
export const PLAYER_JUMP_SPEED = 88;
export const PLAYER_GRAVITY = 196;
export const PLAYER_MAX_STEP_HEIGHT = 6;

/** Distance between successive contacts of the same boot, in voxels. */
export function playerStrideLength(sprintBlend: number): number {
  return 36 + 20 * sprintBlend;
}

const GROUND_ACCEL = 520;
const GROUND_DECEL = 460;
const ICE_ACCEL = 150;
const ICE_DECEL = 95;
const AIR_ACCEL = 160;
const TURN_RATE = 13;
const COYOTE_TIME_SECONDS = 0.1;
const JUMP_BUFFER_SECONDS = 0.1;
const FOOT_SAMPLE_OFFSETS: readonly (readonly [number, number])[] = [
  [0, 0],
  [PLAYER_RADIUS * 0.72, 0],
  [-PLAYER_RADIUS * 0.72, 0],
  [0, PLAYER_RADIUS * 0.72],
  [0, -PLAYER_RADIUS * 0.72],
  [PLAYER_RADIUS * 0.52, PLAYER_RADIUS * 0.52],
  [-PLAYER_RADIUS * 0.52, PLAYER_RADIUS * 0.52],
  [PLAYER_RADIUS * 0.52, -PLAYER_RADIUS * 0.52],
  [-PLAYER_RADIUS * 0.52, -PLAYER_RADIUS * 0.52],
];

export type PlayerTerrain = TerrainReadTarget & WorldDimensions;

export interface PlayerCommand {
  /** Signed forward/back demand in `[-1, 1]` relative to camera azimuth. */
  readonly moveForward: number;
  /** Signed right/left demand in `[-1, 1]` relative to camera azimuth. */
  readonly moveRight: number;
  /** True while Jump (`Space`) is held. */
  readonly jump: boolean;
  /** True while Sprint (`Shift`) is held. */
  readonly sprint: boolean;
  /** Current camera orbit azimuth in radians so movement is camera-relative. */
  readonly cameraAzimuth: number;
}

export interface VehicleTarget {
  readonly id: DriveVehicleId;
  readonly vehicle: Buggy;
  readonly envelope: VehicleEnvelope;
}

function normalizeAngle(angle: number): number {
  let a = angle % (Math.PI * 2);
  if (a > Math.PI) a -= Math.PI * 2;
  if (a < -Math.PI) a += Math.PI * 2;
  return a;
}

interface FootprintSupportScratch {
  y: number;
  material: MaterialId;
}

function sampleColumnGround(
  terrain: PlayerTerrain,
  x: number,
  z: number,
  refY: number,
  out: FootprintSupportScratch,
): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  if (ix < 0 || ix >= terrain.width || iz < 0 || iz >= terrain.depth) {
    return -1000;
  }
  const rawTop = terrain.getSurfaceY(ix, iz);
  if (rawTop < 0) {
    return -1000;
  }
  // Scan downward from head clearance height (clamped by O(1) column top) to find the highest
  // supporting surface below head level, allowing walking under overhangs and stepping onto ledges.
  const scanTop = Math.min(
    rawTop,
    clamp(Math.floor(refY + PLAYER_MAX_STEP_HEIGHT), 0, terrain.height - 1),
  );
  for (let y = scanTop; y >= 0; y -= 1) {
    const mat = terrain.get(ix, y, iz);
    if (mat !== MaterialId.Empty && mat !== MaterialId.Water) {
      out.y = y + 1;
      out.material = mat;
      return y + 1;
    }
  }
  return -1000;
}

function isColumnBlockedAt(terrain: PlayerTerrain, x: number, z: number, feetY: number): boolean {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  if (ix < 0 || ix >= terrain.width || iz < 0 || iz >= terrain.depth) {
    return false;
  }
  const minY = clamp(Math.floor(feetY + PLAYER_MAX_STEP_HEIGHT + 0.5), 0, terrain.height - 1);
  const rawTop = terrain.getSurfaceY(ix, iz);
  if (rawTop < minY) {
    return false;
  }
  const maxY = Math.min(
    rawTop,
    clamp(Math.floor(feetY + PLAYER_HEIGHT - 1), 0, terrain.height - 1),
  );
  for (let y = minY; y <= maxY; y += 1) {
    const mat = terrain.get(ix, y, iz);
    if (mat !== MaterialId.Empty && mat !== MaterialId.Water) {
      return true;
    }
  }
  return false;
}

/**
 * Deterministic, DOM-free 3D player character walking, sprinting, jumping, colliding with voxel
 * terrain and vehicles, and boarding/exiting vehicles on the driving course.
 */
export class PlayerCharacter {
  readonly height = PLAYER_HEIGHT;
  readonly radius = PLAYER_RADIUS;

  x: number;
  y: number;
  z: number;
  vx = 0;
  vy = 0;
  vz = 0;
  heading: number;

  grounded = true;
  groundMaterial: MaterialId = MaterialId.Grass;
  speed = 0;
  sprinting = false;
  /** Smoothed sprint blend in `[0, 1]` for fluid walk-to-run posture transitions. */
  sprintBlend = 0;
  walkCycle = 0;
  strideAmplitude = 0;
  mountedVehicle: DriveVehicleId | null = null;

  private readonly terrain: PlayerTerrain;
  private coyoteTimer = 0;
  private jumpHeldPrev = false;
  private jumpBuffer = 0;
  private readonly supportScratch: FootprintSupportScratch = {
    y: -1000,
    material: MaterialId.Empty,
  };
  private readonly colScratch: FootprintSupportScratch = {
    y: -1000,
    material: MaterialId.Empty,
  };

  constructor(terrain: PlayerTerrain, start: PlayerStartPose) {
    this.terrain = terrain;
    this.x = start.x;
    this.y = start.y;
    this.z = start.z;
    this.heading = start.heading;
    this.snapToGround();
  }

  /** Reposition the player on foot (e.g. respawn or dismount) with zero velocity. */
  setPose(pose: PlayerStartPose): void {
    this.x = pose.x;
    this.y = pose.y;
    this.z = pose.z;
    this.heading = pose.heading;
    this.vx = 0;
    this.vy = 0;
    this.vz = 0;
    this.speed = 0;
    this.sprinting = false;
    this.sprintBlend = 0;
    this.strideAmplitude = 0;
    this.coyoteTimer = 0;
    this.jumpBuffer = 0;
    this.snapToGround();
  }

  mount(vehicleId: DriveVehicleId): void {
    this.mountedVehicle = vehicleId;
    this.vx = 0;
    this.vy = 0;
    this.vz = 0;
    this.speed = 0;
    this.sprinting = false;
    this.sprintBlend = 0;
    this.strideAmplitude = 0;
    this.grounded = true;
    this.coyoteTimer = 0;
    this.jumpBuffer = 0;
  }

  dismount(exitPose: PlayerStartPose): void {
    this.mountedVehicle = null;
    this.setPose(exitPose);
  }

  snapToGround(): void {
    const support = this.sampleFootprintSupport(this.x, this.z, this.y + 8);
    if (support.y > -500) {
      this.y = support.y;
      this.grounded = true;
      this.groundMaterial = support.material;
    } else {
      this.grounded = false;
      this.groundMaterial = MaterialId.Empty;
    }
  }

  /** Advance on-foot player locomotion, terrain step-up, jumping, and wall collision. */
  step(command: PlayerCommand, dtSeconds: number): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.1) : 0;
    if (dt === 0 || this.mountedVehicle !== null) {
      this.jumpHeldPrev = command.jump;
      return;
    }

    // Camera-relative horizontal wish direction in XZ.
    const camFwdX = -Math.sin(command.cameraAzimuth);
    const camFwdZ = -Math.cos(command.cameraAzimuth);
    const camRightX = -camFwdZ;
    const camRightZ = camFwdX;

    let wishX = camFwdX * command.moveForward + camRightX * command.moveRight;
    let wishZ = camFwdZ * command.moveForward + camRightZ * command.moveRight;
    const wishLen = Math.hypot(wishX, wishZ);
    if (wishLen > 1e-5) {
      wishX /= wishLen;
      wishZ /= wishLen;
    } else {
      wishX = 0;
      wishZ = 0;
    }

    const wantsMove = wishLen > 0.05;
    this.sprinting = wantsMove && command.sprint;
    const maxSpeed = this.sprinting ? PLAYER_SPRINT_SPEED : PLAYER_WALK_SPEED;

    const onIce = this.grounded && this.groundMaterial === MaterialId.Ice;
    const accel = this.grounded ? (onIce ? ICE_ACCEL : GROUND_ACCEL) : AIR_ACCEL;
    const decel = this.grounded ? (onIce ? ICE_DECEL : GROUND_DECEL) : 45;

    if (wantsMove) {
      const targetVx = wishX * maxSpeed;
      const targetVz = wishZ * maxSpeed;
      const dvx = targetVx - this.vx;
      const dvz = targetVz - this.vz;
      const dvLen = Math.hypot(dvx, dvz);
      const maxDelta = accel * dt;
      if (dvLen <= maxDelta || dvLen <= 1e-6) {
        this.vx = targetVx;
        this.vz = targetVz;
      } else {
        const scale = maxDelta / dvLen;
        this.vx += dvx * scale;
        this.vz += dvz * scale;
      }

      // Smoothly turn character heading toward travel direction (`0 = +X`, `PI/2 = +Z`).
      const desiredHeading = Math.atan2(wishZ, wishX);
      const deltaHeading = normalizeAngle(desiredHeading - this.heading);
      const maxTurn = TURN_RATE * dt;
      this.heading = normalizeAngle(this.heading + clamp(deltaHeading, -maxTurn, maxTurn));
    } else {
      const horizSpeed = Math.hypot(this.vx, this.vz);
      const drop = decel * dt;
      if (horizSpeed <= drop || horizSpeed <= 1e-5) {
        this.vx = 0;
        this.vz = 0;
      } else {
        const keep = (horizSpeed - drop) / horizSpeed;
        this.vx *= keep;
        this.vz *= keep;
      }
    }

    if (this.grounded) {
      this.coyoteTimer = COYOTE_TIME_SECONDS;
    } else {
      this.coyoteTimer = Math.max(0, this.coyoteTimer - dt);
    }

    const jumpPressed = command.jump && !this.jumpHeldPrev;
    this.jumpHeldPrev = command.jump;
    // A tap just before touchdown survives until the next grounded tick.
    this.jumpBuffer = jumpPressed ? JUMP_BUFFER_SECONDS : Math.max(0, this.jumpBuffer - dt);
    if (this.jumpBuffer > 0 && this.coyoteTimer > 0) {
      this.jumpBuffer = 0;
      this.vy = PLAYER_JUMP_SPEED;
      this.grounded = false;
      this.coyoteTimer = 0;
    }

    // Horizontal motion with axis-separated voxel wall sliding so walking along cliffs/walls is smooth.
    if (this.vx !== 0) {
      const nextX = this.x + this.vx * dt;
      if (!this.isFootprintBlocked(nextX, this.z, this.y)) {
        this.x = nextX;
      } else {
        this.vx = 0;
      }
    }

    if (this.vz !== 0) {
      const nextZ = this.z + this.vz * dt;
      if (!this.isFootprintBlocked(this.x, nextZ, this.y)) {
        this.z = nextZ;
      } else {
        this.vz = 0;
      }
    }

    // Vertical integration & terrain ground contact / step-up.
    this.vy -= PLAYER_GRAVITY * dt;
    const prevY = this.y;
    const candidateY = prevY + this.vy * dt;
    const support = this.sampleFootprintSupport(this.x, this.z, Math.max(prevY, candidateY));

    if (this.vy <= 0 && support.y > -500 && candidateY <= support.y + 0.05) {
      if (support.y - prevY <= PLAYER_MAX_STEP_HEIGHT + 0.5) {
        this.y = support.y;
        this.vy = 0;
        this.grounded = true;
        this.groundMaterial = support.material;
      } else {
        this.y = candidateY;
        this.grounded = false;
        this.groundMaterial = MaterialId.Empty;
      }
    } else if (
      this.grounded &&
      this.vy <= 0 &&
      support.y > -500 &&
      prevY - support.y > 0 &&
      prevY - support.y <= PLAYER_MAX_STEP_HEIGHT
    ) {
      // Stick smoothly when walking down gentle ramps/stairs without micro-hops.
      this.y = support.y;
      this.vy = 0;
      this.grounded = true;
      this.groundMaterial = support.material;
    } else {
      this.y = candidateY;
      this.grounded = false;
      this.groundMaterial = MaterialId.Empty;
    }

    // Each half-cycle starts with a footfall, shared by the rig and terrain effects.
    this.speed = Math.hypot(this.vx, this.vz);
    const targetStride = this.grounded ? clamp(this.speed / PLAYER_WALK_SPEED, 0, 1) : 0;
    const blend = 1 - Math.exp(-16 * dt);
    this.strideAmplitude += (targetStride - this.strideAmplitude) * blend;

    const targetSprint = this.grounded
      ? clamp((this.speed - PLAYER_WALK_SPEED) / (PLAYER_SPRINT_SPEED - PLAYER_WALK_SPEED), 0, 1)
      : 0;
    this.sprintBlend += (targetSprint - this.sprintBlend) * (1 - Math.exp(-15 * dt));

    if (this.grounded && this.speed > 1.5) {
      const fullCycleDistance = playerStrideLength(this.sprintBlend);
      this.walkCycle =
        (this.walkCycle + ((this.speed * dt) / fullCycleDistance) * Math.PI * 2) % (Math.PI * 2);
    }
  }

  /** Push the on-foot player cleanly outside a vehicle's oriented horizontal hull. */
  resolveVehicleCollision(vehicle: Buggy, envelope: VehicleEnvelope): boolean {
    if (this.mountedVehicle !== null) {
      return false;
    }
    const { chassis } = vehicle;
    const vMinY = chassis.y - envelope.bottomBelowChassis;
    const vMaxY = chassis.y + envelope.roofAboveChassis;
    if (this.y + this.height <= vMinY || this.y >= vMaxY) {
      return false;
    }

    const cos = Math.cos(chassis.heading);
    const sin = Math.sin(chassis.heading);
    const rightX = -sin;
    const rightZ = cos;

    const dx = this.x - chassis.x;
    const dz = this.z - chassis.z;
    const broad = envelope.boundingRadius + this.radius + 4;
    if (dx * dx + dz * dz > broad * broad) {
      return false;
    }

    const localU = dx * cos + dz * sin;
    const localV = dx * rightX + dz * rightZ;
    const clampedU = clamp(localU, -envelope.halfLength, envelope.halfLength);
    const clampedV = clamp(localV, -envelope.halfWidth, envelope.halfWidth);
    const du = localU - clampedU;
    const dv = localV - clampedV;
    const distSq = du * du + dv * dv;
    if (distSq >= this.radius * this.radius) {
      return false;
    }

    let nu: number;
    let nv: number;
    let overlap: number;
    if (distSq > 1e-8) {
      const dist = Math.sqrt(distSq);
      nu = du / dist;
      nv = dv / dist;
      overlap = this.radius - dist;
    } else {
      const penU = envelope.halfLength - Math.abs(localU);
      const penV = envelope.halfWidth - Math.abs(localV);
      if (penU <= penV) {
        nu = localU >= 0 ? 1 : -1;
        nv = 0;
        overlap = penU + this.radius;
      } else {
        nu = 0;
        nv = localV >= 0 ? 1 : -1;
        overlap = penV + this.radius;
      }
    }

    const nx = nu * cos + nv * rightX;
    const nz = nu * sin + nv * rightZ;
    this.x += nx * overlap;
    this.z += nz * overlap;

    const vn = this.vx * nx + this.vz * nz;
    if (vn < 0) {
      this.vx -= nx * vn;
      this.vz -= nz * vn;
    }
    return true;
  }

  /** Find the nearest vehicle whose boarding envelope contains the on-foot player, or `null`. */
  findNearestVehicle(targets: readonly VehicleTarget[]): DriveVehicleId | null {
    if (this.mountedVehicle !== null) {
      return null;
    }
    let bestId: DriveVehicleId | null = null;
    let bestDistSq = Number.POSITIVE_INFINITY;

    for (let i = 0; i < targets.length; i += 1) {
      const entry = targets[i];
      if (!entry) continue;
      const { chassis } = entry.vehicle;
      const env = entry.envelope;
      const dy = Math.abs(this.y + this.height * 0.5 - chassis.y);
      if (dy > 48) {
        continue;
      }

      const cos = Math.cos(chassis.heading);
      const sin = Math.sin(chassis.heading);
      const rightX = -sin;
      const rightZ = cos;
      const dx = this.x - chassis.x;
      const dz = this.z - chassis.z;
      const localU = dx * cos + dz * sin;
      const localV = dx * rightX + dz * rightZ;
      const clampedU = clamp(localU, -env.halfLength, env.halfLength);
      const clampedV = clamp(localV, -env.halfWidth, env.halfWidth);
      const du = localU - clampedU;
      const dv = localV - clampedV;
      const edgeDistSq = du * du + dv * dv;
      const maxDist = env.interactPadding;
      if (edgeDistSq <= maxDist * maxDist && edgeDistSq < bestDistSq) {
        bestDistSq = edgeDistSq;
        bestId = entry.id;
      }
    }

    return bestId;
  }

  /**
   * Compute a safe grounded dismount pose beside a vehicle (preferring the driver's left side,
   * falling back to right, rear, front, or above the chassis if obstacles block the door).
   */
  computeVehicleExitPose(
    vehicleId: DriveVehicleId,
    vehicle: Buggy,
    otherTargets: readonly VehicleTarget[],
  ): PlayerStartPose {
    const env = VEHICLE_ENVELOPES[vehicleId];
    const { chassis } = vehicle;
    const cos = Math.cos(chassis.heading);
    const sin = Math.sin(chassis.heading);
    const rightX = -sin;
    const rightZ = cos;

    const candidates: readonly (readonly [number, number])[] = [
      // Left (driver) side
      [0, -env.exitSideOffset],
      // Right (passenger) side
      [0, env.exitSideOffset],
      // Slightly further left/right in case of bank or neighbor
      [0, -(env.exitSideOffset + 12)],
      [0, env.exitSideOffset + 12],
      // Rear and front
      [-(env.halfLength + this.radius + 8), 0],
      [env.halfLength + this.radius + 8, 0],
    ];

    for (let i = 0; i < candidates.length; i += 1) {
      const pair = candidates[i];
      if (!pair) continue;
      const [fwd, side] = pair;
      const cx = chassis.x + cos * fwd + rightX * side;
      const cz = chassis.z + sin * fwd + rightZ * side;
      const ix = Math.floor(cx);
      const iz = Math.floor(cz);
      if (ix < 2 || ix >= this.terrain.width - 2 || iz < 2 || iz >= this.terrain.depth - 2) {
        continue;
      }
      const groundCell = findSupportSurfaceY(this.terrain, ix, iz);
      if (groundCell < 0) {
        continue;
      }
      const gy = groundCell + 1;
      if (Math.abs(gy - (chassis.y - env.bottomBelowChassis)) > 36) {
        continue;
      }
      if (this.isFootprintBlocked(cx, cz, gy)) {
        continue;
      }
      if (this.overlapsAnyVehicle(cx, cz, otherTargets)) {
        continue;
      }
      return {
        x: cx,
        y: gy,
        z: cz,
        heading: chassis.heading,
      };
    }

    // Fallback: step out safely at left side clamped inside bounds.
    const fallbackX = clamp(
      chassis.x - rightX * env.exitSideOffset,
      2,
      Math.max(2, this.terrain.width - 3),
    );
    const fallbackZ = clamp(
      chassis.z - rightZ * env.exitSideOffset,
      2,
      Math.max(2, this.terrain.depth - 3),
    );
    const groundCell = findSupportSurfaceY(
      this.terrain,
      Math.floor(fallbackX),
      Math.floor(fallbackZ),
    );
    return {
      x: fallbackX,
      y: groundCell >= 0 ? groundCell + 1 : Math.max(0, chassis.y),
      z: fallbackZ,
      heading: chassis.heading,
    };
  }

  private overlapsAnyVehicle(x: number, z: number, targets: readonly VehicleTarget[]): boolean {
    for (let i = 0; i < targets.length; i += 1) {
      const target = targets[i];
      if (!target) continue;
      const { chassis } = target.vehicle;
      const env = target.envelope;
      const cos = Math.cos(chassis.heading);
      const sin = Math.sin(chassis.heading);
      const rightX = -sin;
      const rightZ = cos;
      const dx = x - chassis.x;
      const dz = z - chassis.z;
      const localU = dx * cos + dz * sin;
      const localV = dx * rightX + dz * rightZ;
      if (
        Math.abs(localU) < env.halfLength + this.radius &&
        Math.abs(localV) < env.halfWidth + this.radius
      ) {
        return true;
      }
    }
    return false;
  }

  private isFootprintBlocked(x: number, z: number, feetY: number): boolean {
    for (let i = 0; i < FOOT_SAMPLE_OFFSETS.length; i += 1) {
      const off = FOOT_SAMPLE_OFFSETS[i];
      if (!off) continue;
      if (isColumnBlockedAt(this.terrain, x + off[0], z + off[1], feetY)) {
        return true;
      }
    }
    return false;
  }

  private sampleFootprintSupport(x: number, z: number, refY: number): FootprintSupportScratch {
    let bestY = -1000;
    let bestMat: MaterialId = MaterialId.Empty;

    for (let i = 0; i < FOOT_SAMPLE_OFFSETS.length; i += 1) {
      const off = FOOT_SAMPLE_OFFSETS[i];
      if (!off) continue;
      const sx = x + off[0];
      const sz = z + off[1];
      const gy = sampleColumnGround(this.terrain, sx, sz, refY, this.colScratch);
      if (gy > bestY) {
        bestY = gy;
        bestMat = this.colScratch.material;
      }
    }
    this.supportScratch.y = bestY;
    this.supportScratch.material = bestMat;
    return this.supportScratch;
  }
}
