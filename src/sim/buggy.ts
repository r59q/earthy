import { BuggyDrivetrain } from "./buggyDrivetrain.ts";
import { BuggySteering } from "./buggySteering.ts";
import {
  BuggySuspension,
  MAX_BUMP,
  MAX_DROOP,
  PATCH_FLAT_HALF_LENGTH,
  SUSPENSION_GRAVITY,
} from "./buggySuspension.ts";
import { BuggyTuning } from "./buggyTuning.ts";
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

/** Return true when the supporting terrain changed and contacts need refreshing. */
export type RollingContactHandler = (
  buggy: Buggy,
  command: DrivingCommand,
  acceleration: number,
  /** Time spent in this part of the swept footprint, in seconds. */
  sampleDt: number,
) => boolean;

const BASE_WHEEL_RADIUS = 0.6;
const VEHICLE_SCALE = 20 / (BASE_WHEEL_RADIUS * 2);

/** Playable buggy tire radius in voxels (~20-voxel tire diameter). */
export const BUGGY_WHEEL_RADIUS = BASE_WHEEL_RADIUS * VEHICLE_SCALE;
/** Tire tread width in voxels (matches BuggyMeshOverlay's 0.8 × radius tread width). */
export const BUGGY_WHEEL_WIDTH = BUGGY_WHEEL_RADIUS * 0.8;
/** Distance between front and rear axle hubs in voxels. */
export const BUGGY_WHEELBASE = 3 * VEHICLE_SCALE;
/** Distance between left and right wheel hubs in voxels. */
export const BUGGY_TRACK = 2 * VEHICLE_SCALE;
/** Nominal chassis center height above average supporting ground plane in voxels. */
export const BUGGY_RIDE_HEIGHT = 1.1 * VEHICLE_SCALE;
/** Vertical suspension articulation reach below the highest supported wheel, in voxels. */
export const BUGGY_SUSPENSION_TRAVEL = MAX_BUMP + MAX_DROOP;
/** Oriented tire contact patch half-length along the steered rolling direction, in voxels. */
export const BUGGY_CONTACT_PATCH_HALF_LENGTH = 5;
/** Oriented tire contact patch half-width across the tire tread, in voxels. */
export const BUGGY_CONTACT_PATCH_HALF_WIDTH = BUGGY_WHEEL_WIDTH * 0.5;

const CONTACT_HEIGHT_TOLERANCE = 0.25;
const MAX_PATCH_CELLS = 256;
// Covers even an outside tire at full lock and top speed in a 250 ms tick.
const MAX_SWEEP_SAMPLES = 48;

const BRAKE_DECELERATION = 205;
const ROLLING_RESISTANCE = 4.5;
const DRAG = 0.6;
/** Nominal ground clearance under the chassis belly and axle housings on level terrain, in voxels. */
export const BUGGY_UNDERBODY_CLEARANCE = 5.5;
const UNDERBODY_DROP = BUGGY_RIDE_HEIGHT - BUGGY_UNDERBODY_CLEARANCE;
const UNDERBODY_FORWARD_NORMS = [-0.75, -0.375, 0, 0.375, 0.75] as const;
const UNDERBODY_RIGHT_NORMS = [-0.36, 0, 0.36] as const;
const UNDERBODY_SAMPLE_COUNT = UNDERBODY_FORWARD_NORMS.length * UNDERBODY_RIGHT_NORMS.length;
const BELLY_FRICTION = 0.85;
const BELLY_PLOW_DRAG = 36;
const WALL_LATERAL_BINS = 8;
const WALL_DEADBAND = 0.4;
const WALL_CLIMB_SCALE = 0.55;
const WALL_LIMIT_RADIUS_RATIO = 0.65;

/**
 * Oriented tire contact patch and exact supporting terrain columns for one wheel,
 * updated in place on every contact resolution with zero per-tick allocations.
 *
 * Exposed so separate terrain-editing / track-digging work operates on the exact
 * same oriented footprint and supporting columns used by vehicle support physics.
 */
export interface WheelContactFootprint {
  /** Number of active supporting terrain columns (valid indices `0 .. count - 1`). */
  readonly count: number;
  /** World-space bottom contact plane Y of the tire (`wheel.y - wheel.radius`). */
  readonly contactY: number;
  /** World-space steered wheel heading in radians (`chassis.heading + wheel.steering`). */
  readonly heading: number;
  /** Unit forward direction X along the steered wheel heading (`cos(heading)`). */
  readonly forwardX: number;
  /** Unit forward direction Z along the steered wheel heading (`sin(heading)`). */
  readonly forwardZ: number;
  /** Unit right direction X across the tire tread (`-sin(heading)`). */
  readonly rightX: number;
  /** Unit right direction Z across the tire tread (`cos(heading)`). */
  readonly rightZ: number;
  /** Half-length of the oriented contact patch along the rolling direction, in voxels. */
  readonly halfLength: number;
  /** Half-width of the oriented contact patch across the tread, in voxels. */
  readonly halfWidth: number;
  /** Inclusive integer world bounds covering the oriented contact patch. */
  readonly minX: number;
  readonly maxX: number;
  readonly minZ: number;
  readonly maxZ: number;
  /** Average tire traction/grip factor across active supporting columns in `[0, 1]`. */
  readonly grip: number;
  /** Integer X coordinates of the `count` active supporting terrain columns. */
  readonly cellX: Int32Array;
  /** Integer Y coordinates of the top supporting solid/powder voxel in each column. */
  readonly cellY: Int32Array;
  /** Integer Z coordinates of the `count` active supporting terrain columns. */
  readonly cellZ: Int32Array;
  /** `MaterialId` of the top supporting voxel in each column. */
  readonly cellMaterial: Uint8Array;
  /** Longitudinal offset `u` of each supporting column center in the steered wheel frame. */
  readonly cellU: Float32Array;
  /** Lateral offset `v` of each supporting column center in the steered wheel frame. */
  readonly cellV: Float32Array;
}

interface MutableWheelContactFootprint {
  count: number;
  contactY: number;
  heading: number;
  forwardX: number;
  forwardZ: number;
  rightX: number;
  rightZ: number;
  halfLength: number;
  halfWidth: number;
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
  grip: number;
  readonly cellX: Int32Array;
  readonly cellY: Int32Array;
  readonly cellZ: Int32Array;
  readonly cellMaterial: Uint8Array;
  readonly cellU: Float32Array;
  readonly cellV: Float32Array;
}

function createWheelContactFootprint(): MutableWheelContactFootprint {
  return {
    count: 0,
    contactY: 0,
    heading: 0,
    forwardX: 1,
    forwardZ: 0,
    rightX: 0,
    rightZ: 1,
    halfLength: BUGGY_CONTACT_PATCH_HALF_LENGTH,
    halfWidth: BUGGY_CONTACT_PATCH_HALF_WIDTH,
    minX: 0,
    maxX: 0,
    minZ: 0,
    maxZ: 0,
    grip: 0,
    cellX: new Int32Array(MAX_PATCH_CELLS),
    cellY: new Int32Array(MAX_PATCH_CELLS),
    cellZ: new Int32Array(MAX_PATCH_CELLS),
    cellMaterial: new Uint8Array(MAX_PATCH_CELLS),
    cellU: new Float32Array(MAX_PATCH_CELLS),
    cellV: new Float32Array(MAX_PATCH_CELLS),
  };
}

/** World-space hub center and tire state. Angles are in radians. */
export class BuggyWheel {
  x = 0;
  y = 0;
  z = 0;
  readonly radius = BUGGY_WHEEL_RADIUS;
  readonly width = BUGGY_WHEEL_WIDTH;
  /** Relative to chassis heading, positive toward the right. */
  steering = 0;
  /** Accumulated spin, positive forward (about the steered wheel's local -Z). */
  roll = 0;
  /** Signed shaft speed and excess tread spin magnitude, in radians/s. */
  spin = 0;
  slip = 0;
  /** Signed hub speed along the steered tread, excluding excess spin (voxels/s). */
  rollingSpeed = 0;
  /** Magnitude of drive force after traction and differential limits, in acceleration units. */
  driveForce = 0;
  /** Magnitude of applied braking shear force at the tire patch, in acceleration units. */
  brakeForce = 0;
  /** Spring travel relative to ride height (+ compressed), in voxels. */
  compression = 0;
  /** Normal force relative to a quarter of the static vehicle weight. */
  load = 1;
  /** Loaded half-length of the flat tire chord, in voxels. */
  flatLength = PATCH_FLAT_HALF_LENGTH;
  /** Dominant supporting material across the contact patch, or Empty when off the ground. */
  material: MaterialId = MaterialId.Empty;
  /** Live oriented tire contact patch and supporting terrain columns. */
  readonly contact: WheelContactFootprint = createWheelContactFootprint();

  readonly forward: number;
  readonly right: number;

  constructor(forward: number, right: number) {
    this.forward = forward;
    this.right = right;
  }

  get grounded(): boolean {
    return this.material !== MaterialId.Empty && this.contact.count > 0;
  }

  /** Effective tire traction averaged across active supporting columns in `[0, 1]`. */
  get grip(): number {
    return this.contact.grip;
  }
}

/**
 * Sprung buggy in right-handed Y-up voxel units, seconds and radians.
 * The chassis origin is midway between axles, BUGGY_RIDE_HEIGHT above average support.
 * Apply heading about -Y (0 faces +X, pi/2 faces +Z), then pitch about local
 * +Z (nose up), then bank about local -X (right side up). Wheel positions are
 * independent world coordinates, with vertical suspension, upright tires, and
 * multi-voxel oriented contact patches. Read the same live objects after each step.
 * The buggy only reads terrain. An optional rolling contact handler can edit it.
 */
export class Buggy {
  readonly chassis;
  /** Front left, front right, rear left, rear right. */
  readonly wheels = [
    new BuggyWheel(BUGGY_WHEELBASE / 2, -BUGGY_TRACK / 2),
    new BuggyWheel(BUGGY_WHEELBASE / 2, BUGGY_TRACK / 2),
    new BuggyWheel(-BUGGY_WHEELBASE / 2, -BUGGY_TRACK / 2),
    new BuggyWheel(-BUGGY_WHEELBASE / 2, BUGGY_TRACK / 2),
  ] as const;

  readonly tuning: BuggyTuning;
  readonly drivetrain = new BuggyDrivetrain(this.wheels);
  readonly steering = new BuggySteering();

  readonly suspension = new BuggySuspension();

  /** Signed longitudinal speed at the rear axle, in voxels per second. */
  speed = 0;
  /** World-space chassis Y floor imposed by terrain contacting the underbody, or `-Infinity` when clear. */
  underbodyFloor = Number.NEGATIVE_INFINITY;
  /** Fraction of the underbody sample grid currently contacting terrain in `[0, 1]`. */
  underbodyContact = 0;
  /** Mean terrain intrusion above the underbody clearance plane, in voxels. */
  underbodyDepth = 0;
  private readonly terrain: TerrainReadTarget;

  // Reusable per-instance scratch buffers so contact resolution allocates nothing per tick.
  private readonly candX = new Int32Array(MAX_PATCH_CELLS);
  private readonly candY = new Int32Array(MAX_PATCH_CELLS);
  private readonly candZ = new Int32Array(MAX_PATCH_CELLS);
  private readonly candMaterial = new Uint8Array(MAX_PATCH_CELLS);
  private readonly candU = new Float32Array(MAX_PATCH_CELLS);
  private readonly candV = new Float32Array(MAX_PATCH_CELLS);
  private readonly candBottom = new Float32Array(MAX_PATCH_CELLS);
  private readonly materialCounts = new Uint16Array(256);
  private readonly materialMinDistSq = new Float32Array(256);
  private readonly seenMaterials = new Uint8Array(256);
  private readonly wheelMeanU = new Float32Array(4);
  private readonly wheelHubFloorY = new Float32Array(4);
  private readonly wallBins = new Float32Array(WALL_LATERAL_BINS);

  constructor(terrain: TerrainReadTarget, start: BuggyStart, tuning = new BuggyTuning()) {
    this.terrain = terrain;
    this.tuning = tuning;
    this.chassis = {
      x: start.x,
      y: start.y + BUGGY_RIDE_HEIGHT,
      z: start.z,
      heading: start.heading,
      pitch: 0,
      bank: 0,
    };
    this.materialMinDistSq.fill(Number.POSITIVE_INFINITY);
    this.updateContacts();
    this.suspension.place(this, BUGGY_RIDE_HEIGHT);
    this.updateContacts();
  }

  /** Advance once per fixed update, using the same step duration as VoxelWorld. */
  step(command: DrivingCommand, dtSeconds = 1 / 60, onRoll?: RollingContactHandler): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.25) : 0;
    const throttle = Number.isFinite(command.throttle) ? clamp(command.throttle, -1, 1) : 0;
    const brake = Number.isFinite(command.brake) ? clamp(command.brake, 0, 1) : 0;
    const steerInput = Number.isFinite(command.steer) ? clamp(command.steer, -1, 1) : 0;
    const steering = this.steering.step(steerInput, this.tuning, dt);

    const [fl, fr, rl, rr] = this.wheels;
    fl.steering = steering;
    fr.steering = steering;

    // Edits, cellular motion, and steering angle can change wheel support even while parked.
    this.updateContacts();

    const grip = (fl.grip + fr.grip + rl.grip + rr.grip) / 4;
    if (dt === 0) return;
    const previousSpeed = this.speed;
    const thrust = this.drivetrain.step(
      throttle * (1 - brake),
      previousSpeed / BUGGY_WHEEL_RADIUS,
      this.tuning,
      dt,
      this.suspension.bellyLoad,
    );
    const drivenSpeed = previousSpeed + thrust * dt;
    const travelDir = Math.sign(drivenSpeed);
    const wallResistance = travelDir !== 0 ? this.computeWallResistance(travelDir) : 0;
    const bellyResistance =
      this.suspension.bellyLoad * SUSPENSION_GRAVITY * BELLY_FRICTION +
      this.underbodyDepth * BELLY_PLOW_DRAG;
    const brakeDecel = grip * brake * BRAKE_DECELERATION * this.tuning.friction;
    const resistance = grip * ROLLING_RESISTANCE + brakeDecel + bellyResistance + wallResistance;
    const appliedBrake =
      brakeDecel > 0 && Math.abs(drivenSpeed) > 0
        ? clamp(Math.abs(drivenSpeed) / (resistance * dt), 0, 1) *
          brake *
          BRAKE_DECELERATION *
          this.tuning.friction
        : 0;
    for (const wheel of this.wheels) {
      wheel.brakeForce = wheel.grounded ? wheel.grip * appliedBrake : 0;
    }
    const magnitude = Math.max(0, Math.abs(drivenSpeed) - resistance * dt);
    this.speed =
      magnitude === 0
        ? 0
        : (Math.sign(drivenSpeed) * magnitude) / (1 + (DRAG + 0.0015 * magnitude) * dt);

    // Bicycle model. Move the rear axle along its tangent at the midpoint
    // of the turn, then recover the chassis center from the new heading.
    const distance = this.speed * dt;
    const frontSupport = (Number(fl.grounded) + Number(fr.grounded)) / 2;
    const turn = (distance * Math.tan(steering) * frontSupport) / BUGGY_WHEELBASE;
    const body = this.chassis;
    const mid = body.heading + turn / 2;
    const lateral = BUGGY_WHEELBASE * Math.sin(turn / 2);
    const dx = distance * Math.cos(mid) - lateral * Math.sin(mid);
    const dz = distance * Math.sin(mid) + lateral * Math.cos(mid);

    // Project each hub's travel onto its own rolling direction. Outside
    // wheels cover more distance and reversing unwinds the roll.
    for (const wheel of this.wheels) {
      if (wheel.grounded) {
        const along = distance - wheel.right * turn;
        const across = (wheel.forward + BUGGY_WHEELBASE / 2) * turn;
        const travel = along * Math.cos(wheel.steering) + across * Math.sin(wheel.steering);
        wheel.rollingSpeed = travel / dt;
        wheel.spin = wheel.rollingSpeed / wheel.radius + Math.sign(throttle) * wheel.slip;
        wheel.roll += wheel.spin * dt;
      } else {
        wheel.rollingSpeed = 0;
        wheel.spin = 0;
      }
    }

    const acceleration = (this.speed - previousSpeed) / dt;
    // At low tick rates even the outside front tire must sample overlapping
    // patches. Integrate drive forces just once and resolve real support along the way.
    const travel = Math.abs(distance) + Math.abs(turn) * (BUGGY_WHEELBASE + BUGGY_TRACK / 2);
    const samples = onRoll
      ? clamp(Math.ceil(travel / PATCH_FLAT_HALF_LENGTH), 1, MAX_SWEEP_SAMPLES)
      : 1;
    const sampleDt = dt / samples;
    const rolling = distance !== 0 || fl.slip + fr.slip + rl.slip + rr.slip > 0;
    for (let i = 0; i < samples; i++) {
      this.suspension.step(
        this,
        BUGGY_RIDE_HEIGHT,
        acceleration,
        (this.speed * turn) / dt,
        sampleDt,
      );
      body.x += dx / samples;
      body.z += dz / samples;
      body.heading += turn / samples;
      this.updateContacts();
      if (rolling && body.y >= 0 && onRoll?.(this, command, acceleration, sampleDt)) {
        this.updateContacts();
      }
    }
  }

  private findSupportSurfaceY(ix: number, iz: number): number {
    let cellY = this.terrain.getSurfaceY(ix, iz);
    // A negative index means open air or out-of-bounds. Calling get there would return Stone.
    while (cellY >= 0) {
      const phase = MATERIALS[this.terrain.get(ix, cellY, iz)].phase;
      if (phase !== "empty" && phase !== "liquid") {
        return cellY;
      }
      cellY -= 1;
    }
    return -1;
  }

  private computeWallResistance(dir: number): number {
    let totalDrag = 0;
    for (let i = 0; i < this.wheels.length; i += 1) {
      const wheel = this.wheels[i];
      if (!wheel?.grounded) {
        continue;
      }
      const obstruction = this.measureWheelWallObstruction(i, wheel, dir);
      const excess = obstruction - WALL_DEADBAND;
      if (excess <= 0) {
        continue;
      }
      const sinAngle = clamp(excess / (wheel.radius * WALL_LIMIT_RADIUS_RATIO), 0, 0.96);
      const tanAngle = sinAngle / Math.sqrt(1 - sinAngle * sinAngle);
      totalDrag += SUSPENSION_GRAVITY * WALL_CLIMB_SCALE * tanAngle;
    }
    return totalDrag / this.wheels.length;
  }

  private measureWheelWallObstruction(wheelIndex: number, wheel: BuggyWheel, dir: number): number {
    const contact = wheel.contact;
    const radius = wheel.radius;
    const radiusSq = radius * radius;
    const halfWidth = contact.halfWidth;
    const fwdX = contact.forwardX * dir;
    const fwdZ = contact.forwardZ * dir;
    const rightX = contact.rightX;
    const rightZ = contact.rightZ;

    const extentX = Math.abs(fwdX) * radius + Math.abs(rightX) * halfWidth;
    const extentZ = Math.abs(fwdZ) * radius + Math.abs(rightZ) * halfWidth;
    const minX = Math.floor(wheel.x - extentX);
    const maxX = Math.floor(wheel.x + extentX);
    const minZ = Math.floor(wheel.z - extentZ);
    const maxZ = Math.floor(wheel.z + extentZ);

    this.wallBins.fill(0);
    const binScale = WALL_LATERAL_BINS / (halfWidth * 2);

    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - wheel.z;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const dx = ix + 0.5 - wheel.x;
        const s = dx * fwdX + dz * fwdZ;
        if (s <= 0 || s > radius) {
          continue;
        }
        const v = dx * rightX + dz * rightZ;
        if (Math.abs(v) > halfWidth) {
          continue;
        }
        const cellY = this.findSupportSurfaceY(ix, iz);
        if (cellY < 0) {
          continue;
        }
        const rimY = contact.contactY + (radius - Math.sqrt(Math.max(0, radiusSq - s * s)));
        const protrusion = cellY + 1 - rimY;
        if (protrusion > 0) {
          const bin = clamp(Math.floor((v + halfWidth) * binScale), 0, WALL_LATERAL_BINS - 1);
          if (protrusion > (this.wallBins[bin] ?? 0)) {
            this.wallBins[bin] = protrusion;
          }
        }
      }
    }

    let protrusionSum = 0;
    for (let b = 0; b < WALL_LATERAL_BINS; b += 1) {
      protrusionSum += this.wallBins[b] ?? 0;
    }
    const meanProtrusion = protrusionSum / WALL_LATERAL_BINS;

    // Catch steep walls already lifting the tire's leading contact shoulder above the rut floor.
    const meanU = (this.wheelMeanU[wheelIndex] ?? 0) * dir;
    const hubFloorY = this.wheelHubFloorY[wheelIndex] ?? contact.contactY;
    let perchLift = 0;
    if (meanU > wheel.flatLength && contact.contactY > hubFloorY) {
      const span = Math.max(0.5, contact.halfLength - wheel.flatLength);
      const edgeFactor = clamp((meanU - wheel.flatLength) / span, 0, 1);
      perchLift = (contact.contactY - hubFloorY) * edgeFactor;
    }

    return meanProtrusion + perchLift;
  }

  private resolveWheelPatch(wheelIndex: number, wheel: BuggyWheel, heading: number): boolean {
    const contact = wheel.contact as MutableWheelContactFootprint;
    const fwdX = Math.cos(heading);
    const fwdZ = Math.sin(heading);
    const rightX = -fwdZ;
    const rightZ = fwdX;

    const halfLength = BUGGY_CONTACT_PATCH_HALF_LENGTH;
    const halfWidth = BUGGY_CONTACT_PATCH_HALF_WIDTH;
    const extentX = Math.abs(fwdX) * halfLength + Math.abs(rightX) * halfWidth;
    const extentZ = Math.abs(fwdZ) * halfLength + Math.abs(rightZ) * halfWidth;
    const minX = Math.floor(wheel.x - extentX);
    const maxX = Math.floor(wheel.x + extentX);
    const minZ = Math.floor(wheel.z - extentZ);
    const maxZ = Math.floor(wheel.z + extentZ);

    contact.heading = heading;
    contact.forwardX = fwdX;
    contact.forwardZ = fwdZ;
    contact.rightX = rightX;
    contact.rightZ = rightZ;
    contact.halfLength = halfLength;
    contact.halfWidth = halfWidth;
    contact.minX = minX;
    contact.maxX = maxX;
    contact.minZ = minZ;
    contact.maxZ = maxZ;

    const flat = wheel.flatLength || PATCH_FLAT_HALF_LENGTH;
    const radiusSq = wheel.radius * wheel.radius;
    const chordHeight = Math.sqrt(radiusSq - flat * flat);
    let candCount = 0;
    let maxBottom = Number.NEGATIVE_INFINITY;
    let hubFloorSum = 0;
    let hubFloorCount = 0;

    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - wheel.z;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const dx = ix + 0.5 - wheel.x;
        const u = dx * fwdX + dz * fwdZ;
        const absU = Math.abs(u);
        if (absU > halfLength) {
          continue;
        }
        const v = dx * rightX + dz * rightZ;
        if (Math.abs(v) > halfWidth) {
          continue;
        }

        const cellY = this.findSupportSurfaceY(ix, iz);
        if (cellY < 0 || candCount >= MAX_PATCH_CELLS) {
          continue;
        }
        const foundMaterial = this.terrain.get(ix, cellY, iz);

        const rise = absU <= flat ? 0 : chordHeight - Math.sqrt(radiusSq - u * u);
        const impliedBottom = cellY + 1 - rise;
        this.candX[candCount] = ix;
        this.candY[candCount] = cellY;
        this.candZ[candCount] = iz;
        this.candMaterial[candCount] = foundMaterial;
        this.candU[candCount] = u;
        this.candV[candCount] = v;
        this.candBottom[candCount] = impliedBottom;
        candCount += 1;

        if (absU <= flat) {
          hubFloorSum += cellY + 1;
          hubFloorCount += 1;
        }

        if (impliedBottom > maxBottom) {
          maxBottom = impliedBottom;
        }
      }
    }

    if (candCount === 0) {
      contact.count = 0;
      contact.grip = 0;
      wheel.material = MaterialId.Empty;
      this.wheelMeanU[wheelIndex] = 0;
      this.wheelHubFloorY[wheelIndex] = 0;
      return false;
    }

    const minActiveBottom = maxBottom - CONTACT_HEIGHT_TOLERANCE;
    let activeCount = 0;
    let gripSum = 0;
    let uSum = 0;
    let seenCount = 0;

    for (let i = 0; i < candCount; i += 1) {
      if ((this.candBottom[i] ?? Number.NEGATIVE_INFINITY) < minActiveBottom) {
        continue;
      }
      const mat = (this.candMaterial[i] ?? MaterialId.Empty) as MaterialId;
      const u = this.candU[i] ?? 0;
      const v = this.candV[i] ?? 0;

      contact.cellX[activeCount] = this.candX[i] ?? 0;
      contact.cellY[activeCount] = this.candY[i] ?? 0;
      contact.cellZ[activeCount] = this.candZ[i] ?? 0;
      contact.cellMaterial[activeCount] = mat;
      contact.cellU[activeCount] = u;
      contact.cellV[activeCount] = v;
      activeCount += 1;

      gripSum += MATERIALS[mat].tireGrip;
      uSum += u;

      const prevCount = this.materialCounts[mat] ?? 0;
      if (prevCount === 0) {
        this.seenMaterials[seenCount] = mat;
        seenCount += 1;
      }
      this.materialCounts[mat] = prevCount + 1;
      const distSq = u * u + v * v;
      if (distSq < (this.materialMinDistSq[mat] ?? Number.POSITIVE_INFINITY)) {
        this.materialMinDistSq[mat] = distSq;
      }
    }

    let dominantMaterial: MaterialId = MaterialId.Empty;
    let bestCount = -1;
    let bestDistSq = Number.POSITIVE_INFINITY;

    for (let i = 0; i < seenCount; i += 1) {
      const mat = (this.seenMaterials[i] ?? MaterialId.Empty) as MaterialId;
      const matCount = this.materialCounts[mat] ?? 0;
      const minDistSq = this.materialMinDistSq[mat] ?? Number.POSITIVE_INFINITY;
      if (
        matCount > bestCount ||
        (matCount === bestCount &&
          (minDistSq < bestDistSq - 1e-6 ||
            (Math.abs(minDistSq - bestDistSq) <= 1e-6 && mat < dominantMaterial)))
      ) {
        bestCount = matCount;
        bestDistSq = minDistSq;
        dominantMaterial = mat;
      }
      this.materialCounts[mat] = 0;
      this.materialMinDistSq[mat] = Number.POSITIVE_INFINITY;
    }

    contact.count = activeCount;
    contact.contactY = maxBottom;
    contact.grip = activeCount > 0 ? gripSum / activeCount : 0;
    wheel.material = dominantMaterial;
    this.wheelMeanU[wheelIndex] = activeCount > 0 ? uSum / activeCount : 0;
    this.wheelHubFloorY[wheelIndex] = hubFloorCount > 0 ? hubFloorSum / hubFloorCount : maxBottom;
    // Keep the resolved contact plane until suspension reach is settled across all four wheels.
    wheel.y = maxBottom;
    return activeCount > 0;
  }

  private wheelOverTerrain(wheel: BuggyWheel): boolean {
    return (
      wheel.grounded || this.findSupportSurfaceY(Math.floor(wheel.x), Math.floor(wheel.z)) >= 0
    );
  }

  private resolveUnderbody(cos: number, sin: number): void {
    const [fl, fr, rl, rr] = this.wheels;
    // Only engage underbody high-centering while both axles remain over terrain,
    // so driving off a world edge falls cleanly instead of snagging the belly on the lip.
    if (
      (!this.wheelOverTerrain(fl) && !this.wheelOverTerrain(fr)) ||
      (!this.wheelOverTerrain(rl) && !this.wheelOverTerrain(rr))
    ) {
      this.underbodyContact = 0;
      this.underbodyDepth = 0;
      this.underbodyFloor = Number.NEGATIVE_INFINITY;
      return;
    }

    const body = this.chassis;
    const halfWheelbase = BUGGY_WHEELBASE / 2;
    const halfTrack = BUGGY_TRACK / 2;
    let intrusionSum = 0;
    let hitCount = 0;
    let frontHits = 0;
    let rearHits = 0;

    for (const nf of UNDERBODY_FORWARD_NORMS) {
      const fx = nf * halfWheelbase;
      for (const nr of UNDERBODY_RIGHT_NORMS) {
        const fz = nr * halfTrack;
        const ix = Math.floor(body.x + fx * cos - fz * sin);
        const iz = Math.floor(body.z + fx * sin + fz * cos);
        const cellY = this.findSupportSurfaceY(ix, iz);
        if (cellY < 0) {
          continue;
        }
        const localBottom = body.y + this.suspension.planeRise(nf, nr) - UNDERBODY_DROP;
        const intrusion = cellY + 1 - localBottom;
        if (intrusion > 0) {
          intrusionSum += intrusion;
          hitCount += 1;
          if (nf > 0) frontHits += 1;
          if (nf < 0) rearHits += 1;
        }
      }
    }

    if (hitCount > 0 && frontHits > 0 && rearHits > 0) {
      this.underbodyContact = hitCount / UNDERBODY_SAMPLE_COUNT;
      this.underbodyDepth = intrusionSum / UNDERBODY_SAMPLE_COUNT;
      this.underbodyFloor = body.y + intrusionSum / hitCount;
    } else {
      this.underbodyContact = 0;
      this.underbodyDepth = 0;
      this.underbodyFloor = Number.NEGATIVE_INFINITY;
    }
  }

  private updateContacts(): void {
    const body = this.chassis;
    const cos = Math.cos(body.heading);
    const sin = Math.sin(body.heading);
    const restBottom = body.y - BUGGY_RIDE_HEIGHT;
    let highest = restBottom;

    for (let i = 0; i < this.wheels.length; i += 1) {
      const wheel = this.wheels[i];
      if (!wheel) continue;
      wheel.x = body.x + wheel.forward * cos - wheel.right * sin;
      wheel.z = body.z + wheel.forward * sin + wheel.right * cos;
      if (this.resolveWheelPatch(i, wheel, body.heading + wheel.steering)) {
        if (wheel.y > highest) {
          highest = wheel.y;
        }
      }
    }

    for (const wheel of this.wheels) {
      const contact = wheel.contact as MutableWheelContactFootprint;
      const extended = restBottom + this.suspension.mountRise(wheel) - MAX_DROOP;
      if (!wheel.grounded || wheel.y < Math.max(highest - BUGGY_SUSPENSION_TRAVEL, extended)) {
        wheel.material = MaterialId.Empty;
        contact.count = 0;
        contact.grip = 0;
        contact.contactY = extended;
        wheel.load = 0;
        wheel.flatLength = 0;
      } else if (wheel.flatLength === 0) {
        wheel.flatLength = PATCH_FLAT_HALF_LENGTH;
      }
      wheel.y = contact.contactY + wheel.radius;
      wheel.compression = contact.contactY - (extended + MAX_DROOP);
    }

    this.resolveUnderbody(cos, sin);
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
  const steer = clamp(buggy.steering.normalized, -1, 1);
  if (absSpeed < 0.35 && Math.abs(throttle) < 0.05) {
    return;
  }

  const dtScale = dtSeconds > 0 ? dtSeconds * 60 : 1;
  const speedFactor = Math.min(1, absSpeed / 45);
  const brakeSlip = brake * Math.min(1, absSpeed / 18);
  const turnSlip = Math.abs(steer) * clamp((absSpeed - 14) / 32, 0, 1);
  const travelSign = absSpeed >= 0.2 ? Math.sign(buggy.speed) : Math.sign(throttle) || 1;

  for (const wheel of buggy.wheels) {
    if (!wheel.grounded) {
      continue;
    }
    const profile = TIRE_SPRAY[wheel.material];
    if (!profile) {
      continue;
    }

    const tractionSlip = Math.max(wheel.slip / 5, Math.abs(throttle) * clamp(1 - wheel.grip, 0, 1));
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
      const shade = target.nextInt(4);
      const size =
        (profile.sizeMin + target.nextFloat() * (profile.sizeMax - profile.sizeMin)) * sizeScale;
      const maxAge = profile.ageMin + target.nextInt(profile.ageMax - profile.ageMin + 1);

      target.spawnDust(px, py, pz, vx, vy, vz, mat, shade, size, maxAge);
    }
  }
}
