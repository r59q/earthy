import { BuggyDrivetrain } from "./buggyDrivetrain.ts";
import { BuggySteering } from "./buggySteering.ts";
import {
  BuggySuspension,
  HULL_CONTACT_POINTS,
  type HullContactPoint,
  MAX_BUMP,
  MAX_DROOP,
  PATCH_FLAT_HALF_LENGTH,
  ROLL_WHEEL_GROUND_MIN_COS,
} from "./buggySuspension.ts";
import { BuggyTuning } from "./buggyTuning.ts";
import { isLoosePowder, MATERIALS, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { CoursePose } from "./voxelCourse.ts";
import {
  findSupportSurface,
  findSupportSurfaceFrom,
  findSupportSurfaceY,
  type SupportSurfaceHit,
  type TerrainReadTarget,
} from "./voxelTypes.ts";

export { emitBuggyTireSpray, type TireSprayTarget } from "./tireSpray.ts";

/** As for CoursePose, y is the initial ground plane under the chassis center. */
export type BuggyStart = Pick<CoursePose, "x" | "y" | "z" | "heading">;

export interface DrivingCommand {
  /** Signed drive demand in [-1, 1], negative for reverse. */
  readonly throttle: number;
  /** Steering demand in [-1, 1], positive to the driver's right. */
  readonly steer: number;
  /** Brake demand in [0, 1], opposing either direction of travel. */
  readonly brake: number;
  /** Optional rear-axle handbrake demand in [0, 1] that locks the rear tires for skid braking and handbrake turns. */
  readonly handbrake?: number;
  /** Optional clutch engagement in [0, 1] (`1` = engaged, `0` = disengaged). Leaves `drivetrain.clutch` unchanged when omitted. */
  readonly clutch?: number;
}

/** Return true when the supporting terrain changed and contacts need refreshing. */
export type RollingContactHandler = (
  buggy: Buggy,
  command: DrivingCommand,
  acceleration: number,
  /** Time spent in this part of the swept footprint, in seconds. */
  sampleDt: number,
) => boolean;

export interface WallImpactResult {
  /** Number of blocking wall voxels shattered on this impact step. */
  readonly shatteredCount: number;
  /** Signed buggy speed (voxels/s) remaining after absorbing fracture work. */
  readonly remainingSpeed: number;
}

/**
 * Optional handler invoked when a horizontal micro-step collides with a steep voxel wall.
 * May fracture blocking voxels using the buggy's kinetic energy and return the post-impact speed.
 */
export type WallImpactHandler = (
  buggy: Buggy,
  nextBodyX: number,
  nextBodyZ: number,
  nextHeading: number,
) => WallImpactResult;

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

/** Vertical unsprung tire compliance time constant (seconds) on yielding loose sand at normal driving speeds. */
const SAND_CONTACT_SMOOTH_TAU = 0.052;
/** Fraction of highest loose-sand contact cells averaged for continuous upper-bearing support. */
const LOOSE_TOP_SUPPORT_FRACTION = 0.35;
const CONTACT_HEIGHT_TOLERANCE = 0.25;
const MAX_PATCH_CELLS = 256;
// Covers even an outside tire at full lock and top speed in a 250 ms tick.
const MAX_SWEEP_SAMPLES = 48;

const BRAKE_DECELERATION = 310;
/** Rear-axle handbrake braking deceleration scale (2 locked rear tires on the friction circle). */
const HANDBRAKE_DECELERATION = 185;
/** Extra plowing shear multiplier for locked rear tires sliding across soil and sand. */
const HANDBRAKE_SKID_SHEAR_SCALE = 1.65;
const ROLLING_RESISTANCE = 3.8;
/** Base plowing rolling resistance (vx/s²) in deep loose powder (e.g. dry Sand) at speed. */
const LOOSE_POWDER_ROLLING_DRAG = 11.5;
/** Linear speed-proportional plowing drag (1/s) while pushing tires through loose powder. */
const LOOSE_POWDER_SPEED_DRAG = 0.12;
/** Extra deceleration per voxel of positive bump compression while plowing into a loose sand mound. */
const LOOSE_POWDER_BUMP_PLOW_DRAG = 7.5;
const DRAG = 0.042;
const REVERSE_DRAG = 0.1;
const QUAD_DRAG = 0.00026;
const REVERSE_QUAD_DRAG = 0.021;
/** Nominal ground clearance under the chassis belly and axle housings on level terrain, in voxels. */
export const BUGGY_UNDERBODY_CLEARANCE = 5.5;
/** Effective radius of the solid front/rear axle differential housings below axle centerline, in voxels. */
const AXLE_HOUSING_RADIUS = 3.6;
const UNDERBODY_DROP = BUGGY_RIDE_HEIGHT - BUGGY_UNDERBODY_CLEARANCE;

/** Physical dimensions and drive style for a 4-corner rigid-body voxel vehicle. */
export interface VehicleSpec {
  readonly wheelbase: number;
  readonly track: number;
  readonly wheelRadius: number;
  readonly wheelWidth: number;
  readonly rideHeight: number;
  readonly underbodyDrop: number;
  readonly hullPoints: readonly HullContactPoint[];
  readonly driveMode: "steered" | "skid";
  readonly skidMaxSpeed: number;
  readonly skidMaxYawRate: number;
  /** Roll and pitch rotational inertia multiplier relative to baseline (`> 1` resists pitch/roll jitter). */
  readonly rollPitchInertiaScale: number;
  /** Suspension spring stiffness multiplier (`> 1` for stiff heavy-duty undercarriages). */
  readonly springScale: number;
  /** Suspension damping ratio multiplier (`> 1` for heavier, less bouncy settling). */
  readonly dampingScale: number;
  /** Ground-crushing weight multiplier for excavating/flattening loose sand and soft soil underfoot. */
  readonly groundCrushScale: number;
}

export const DEFAULT_BUGGY_SPEC: VehicleSpec = {
  wheelbase: BUGGY_WHEELBASE,
  track: BUGGY_TRACK,
  wheelRadius: BUGGY_WHEEL_RADIUS,
  wheelWidth: BUGGY_WHEEL_WIDTH,
  rideHeight: BUGGY_RIDE_HEIGHT,
  underbodyDrop: UNDERBODY_DROP,
  hullPoints: HULL_CONTACT_POINTS,
  driveMode: "steered",
  skidMaxSpeed: 0,
  skidMaxYawRate: 0,
  rollPitchInertiaScale: 1.22,
  springScale: 1.0,
  dampingScale: 1.12,
  groundCrushScale: 1.0,
};
const UNDERBODY_FORWARD_NORMS = [-0.75, -0.375, 0, 0.375, 0.75] as const;
const UNDERBODY_RIGHT_NORMS = [-0.33, 0, 0.33] as const;
const AXLE_RIGHT_NORMS = [-0.5, -0.25, 0, 0.25, 0.5] as const;
const UNDERBODY_SAMPLE_COUNT = UNDERBODY_FORWARD_NORMS.length * UNDERBODY_RIGHT_NORMS.length;
const MAX_UNDERBODY_CELLS = 256;
const BELLY_FRICTION = 0.85;
const BELLY_PLOW_DRAG = 32;
const HULL_FRICTION = 0.65;
const NOMINAL_WEIGHT_GRAVITY = 180;
const AIR_DROOP_RATE = 10;
const ROLL_HUB_BLEND_START = 0.25;
const ROLL_HUB_BLEND_END = 0.65;
const WALL_LATERAL_BINS = 8;
const WALL_DEADBAND = 0.4;
const WALL_CLIMB_SCALE = 0.55;
const WALL_LIMIT_RADIUS_RATIO = 0.65;
/** Maximum vertical step height (in voxels) a tire can climb without being blocked as a wall. */
export const BUGGY_MAX_CLIMB_STEP = 5;
const WALL_MICRO_STEP = 1;
const WALL_TREAD_INSET = 0.5;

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
  /** Fraction of active supporting columns made of loose non-compactable powder (e.g. Sand) in `[0, 1]`. */
  readonly looseFraction: number;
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

type MutableWheelContactFootprint = {
  -readonly [K in keyof WheelContactFootprint]: WheelContactFootprint[K];
};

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
    looseFraction: 0,
    cellX: new Int32Array(MAX_PATCH_CELLS),
    cellY: new Int32Array(MAX_PATCH_CELLS),
    cellZ: new Int32Array(MAX_PATCH_CELLS),
    cellMaterial: new Uint8Array(MAX_PATCH_CELLS),
    cellU: new Float32Array(MAX_PATCH_CELLS),
    cellV: new Float32Array(MAX_PATCH_CELLS),
  };
}

/**
 * Live terrain columns contacting the chassis skidplate/belly pan and front/rear axle housings,
 * updated in place on every contact resolution with zero per-tick allocations.
 */
export interface UnderbodyContactFootprint {
  /** Number of active contacting terrain columns (`0 .. count - 1`). */
  readonly count: number;
  /** Mean material hardness across contacting columns in `[0, 1]`. */
  readonly meanHardness: number;
  /** Integer X coordinates of the `count` contacting terrain columns. */
  readonly cellX: Int32Array;
  /** Integer Y coordinates of the top solid/powder voxel in each contacting column. */
  readonly cellY: Int32Array;
  /** Integer Z coordinates of the `count` contacting terrain columns. */
  readonly cellZ: Int32Array;
  /** `MaterialId` of the top voxel in each contacting column. */
  readonly cellMaterial: Uint8Array;
  /** Vertical intrusion above the local underbody or axle clearance plane, in voxels. */
  readonly cellIntrusion: Float32Array;
}

type MutableUnderbodyContactFootprint = {
  -readonly [K in keyof UnderbodyContactFootprint]: UnderbodyContactFootprint[K];
};

function createUnderbodyContactFootprint(): MutableUnderbodyContactFootprint {
  return {
    count: 0,
    meanHardness: 0,
    cellX: new Int32Array(MAX_UNDERBODY_CELLS),
    cellY: new Int32Array(MAX_UNDERBODY_CELLS),
    cellZ: new Int32Array(MAX_UNDERBODY_CELLS),
    cellMaterial: new Uint8Array(MAX_UNDERBODY_CELLS),
    cellIntrusion: new Float32Array(MAX_UNDERBODY_CELLS),
  };
}

/** World-space hub center and tire state. Angles are in radians. */
export class BuggyWheel {
  x = 0;
  y = 0;
  z = 0;
  readonly radius: number;
  readonly width: number;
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
  /** True when the wheel is rotationally locked (e.g. rear axle under handbrake) and sliding rather than rolling. */
  locked = false;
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

  constructor(
    forward: number,
    right: number,
    radius = BUGGY_WHEEL_RADIUS,
    width = BUGGY_WHEEL_WIDTH,
  ) {
    this.forward = forward;
    this.right = right;
    this.radius = radius;
    this.width = width;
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
  readonly spec: VehicleSpec;
  readonly hullPoints: readonly HullContactPoint[];
  readonly chassis;
  /** Front left, front right, rear left, rear right. */
  readonly wheels: readonly [BuggyWheel, BuggyWheel, BuggyWheel, BuggyWheel];

  readonly tuning: BuggyTuning;
  readonly drivetrain: BuggyDrivetrain;
  readonly steering = new BuggySteering();

  readonly suspension = new BuggySuspension();

  private _speed = 0;
  /** Signed longitudinal speed along the chassis heading, in voxels per second. */
  get speed(): number {
    return this._speed;
  }

  set speed(value: number) {
    const next = Number.isFinite(value) ? value : 0;
    this._speed = next;
    this.suspension.setForwardSpeed(next, this.chassis.heading);
    if (next !== 0) {
      this.sleeping = false;
      this.sleepSettledTicks = 0;
    }
  }
  /** World-space chassis Y floor imposed by terrain contacting the underbody, or `-Infinity` when clear. */
  underbodyFloor = Number.NEGATIVE_INFINITY;
  /** Fraction of the underbody sample grid currently contacting terrain in `[0, 1]`. */
  underbodyContact = 0;
  /** Mean terrain intrusion above the underbody clearance plane, in voxels. */
  underbodyDepth = 0;
  /** Mean material hardness of terrain currently contacting the underbody/axles in `[0, 1]`. */
  underbodyHardness = 0;
  /** Live terrain columns contacting the chassis underbody and axle housings. */
  readonly underbody: UnderbodyContactFootprint = createUnderbodyContactFootprint();
  /** World-space terrain surface top Y under each chassis hull/roll-cage contact point, or `-Infinity`. */
  readonly hullGroundY: Float32Array;
  protected readonly terrain: TerrainReadTarget;

  // Reusable per-instance scratch buffers so contact resolution allocates nothing per tick.
  private readonly candX = new Int32Array(MAX_PATCH_CELLS);
  private readonly candY = new Int32Array(MAX_PATCH_CELLS);
  private readonly candZ = new Int32Array(MAX_PATCH_CELLS);
  private readonly candMaterial = new Uint8Array(MAX_PATCH_CELLS);
  private readonly candU = new Float32Array(MAX_PATCH_CELLS);
  private readonly candV = new Float32Array(MAX_PATCH_CELLS);
  private readonly candBottom = new Float32Array(MAX_PATCH_CELLS);
  private readonly looseBottoms = new Float32Array(MAX_PATCH_CELLS);
  private readonly materialCounts = new Uint16Array(256);
  private readonly materialMinDistSq = new Float32Array(256);
  private readonly seenMaterials = new Uint8Array(256);
  private readonly wheelMeanU = new Float32Array(4);
  private readonly wheelHubFloorY = new Float32Array(4);
  private readonly wheelDynamicFloor = new Float32Array(4);
  private readonly wheelHardSupported = new Uint8Array(4);
  private readonly wheelSubstepStartContactY = new Float64Array(4);
  private readonly wheelSubstepStartGrounded = new Uint8Array(4);
  private wheelSubstepDt = 0;
  private readonly wallBins = new Float32Array(WALL_LATERAL_BINS);
  private readonly hullVecScratch = { x: 0, y: 0, z: 0 };
  private readonly supportScratch: SupportSurfaceHit = {
    cellY: -1,
    material: MaterialId.Empty,
  };
  private readonly stepInputScratch = {
    rideHeight: 0,
    longitudinalAccel: 0,
    pitchAccel: 0,
    steerInput: 0,
    handbrake: 0,
    skidYawRateTarget: undefined as number | undefined,
  };

  // Stationary parked sleep fast-path fingerprint (zero allocations).
  private sleeping = false;
  private sleepSettledTicks = 0;
  private sleepChassisX = 0;
  private sleepChassisY = 0;
  private sleepChassisZ = 0;
  private sleepHeading = 0;
  private sleepPitch = 0;
  private sleepBank = 0;
  private sleepBrake = 0;
  private sleepHandbrake = 0;
  private sleepSteering = 0;
  private sleepClutch = 1;
  private sleepGravity = 0;
  private sleepStiffness = 0;
  private sleepDamping = 0;
  private sleepFriction = 0;
  private sleepPressure = 0;
  private sleepAuxDownLoad = 0;
  private readonly sleepWheelSurfaceY = new Int32Array(4);
  private readonly sleepWheelDynFloor = new Float32Array(4);

  constructor(
    terrain: TerrainReadTarget,
    start: BuggyStart,
    tuning = new BuggyTuning(),
    specOverrides?: Partial<VehicleSpec>,
  ) {
    this.spec = specOverrides ? { ...DEFAULT_BUGGY_SPEC, ...specOverrides } : DEFAULT_BUGGY_SPEC;
    this.hullPoints = this.spec.hullPoints;
    this.hullGroundY = new Float32Array(this.hullPoints.length);
    const halfWb = this.spec.wheelbase * 0.5;
    const halfTrk = this.spec.track * 0.5;
    this.wheels = [
      new BuggyWheel(halfWb, -halfTrk, this.spec.wheelRadius, this.spec.wheelWidth),
      new BuggyWheel(halfWb, halfTrk, this.spec.wheelRadius, this.spec.wheelWidth),
      new BuggyWheel(-halfWb, -halfTrk, this.spec.wheelRadius, this.spec.wheelWidth),
      new BuggyWheel(-halfWb, halfTrk, this.spec.wheelRadius, this.spec.wheelWidth),
    ];
    this.drivetrain = new BuggyDrivetrain(this.wheels);
    this.terrain = terrain;
    this.tuning = tuning;
    this.chassis = {
      x: start.x,
      y: start.y + this.spec.rideHeight,
      z: start.z,
      heading: start.heading,
      pitch: 0,
      bank: 0,
      qx: 0,
      qy: 0,
      qz: 0,
      qw: 1,
    };
    this.materialMinDistSq.fill(Number.POSITIVE_INFINITY);
    this.wheelDynamicFloor.fill(Number.NEGATIVE_INFINITY);
    this.hullGroundY.fill(Number.NEGATIVE_INFINITY);
    for (const wheel of this.wheels) {
      wheel.y = start.y + wheel.radius;
    }
    this.updateContacts(false);
    this.suspension.place(this, this.spec.rideHeight);
    this.updateContacts(false);
  }

  /** Half overall body length (including tires/tracks) for solid prop/ball collision. */
  get halfLength(): number {
    return this.spec.wheelbase * 0.5 + this.spec.wheelRadius;
  }

  /** Half overall body width (outer tire/track edge) for solid prop/ball collision. */
  get halfWidth(): number {
    return this.spec.track * 0.5 + this.spec.wheelWidth * 0.5;
  }

  /** Set an external dynamic support surface (e.g. a roll-over ball) under `wheelIndex`, or `-Infinity` to clear. */
  setWheelDynamicFloor(wheelIndex: number, floorY: number): void {
    if (wheelIndex >= 0 && wheelIndex < 4) {
      if (this.wheelDynamicFloor[wheelIndex] !== floorY) {
        this.wheelDynamicFloor[wheelIndex] = floorY;
        this.sleeping = false;
        this.sleepSettledTicks = 0;
      }
    }
  }

  /** Advance once per fixed update, using the same step duration as VoxelWorld. */
  step(
    command: DrivingCommand,
    dtSeconds = 1 / 60,
    onRoll?: RollingContactHandler,
    onWallImpact?: WallImpactHandler,
  ): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.25) : 0;
    const throttle = Number.isFinite(command.throttle) ? clamp(command.throttle, -1, 1) : 0;
    const brake = Number.isFinite(command.brake) ? clamp(command.brake, 0, 1) : 0;
    const handbrake = Number.isFinite(command.handbrake) ? clamp(command.handbrake ?? 0, 0, 1) : 0;
    if (command.clutch !== undefined && Number.isFinite(command.clutch)) {
      this.drivetrain.clutch = clamp(command.clutch, 0, 1);
    }
    const steerInput = Number.isFinite(command.steer) ? clamp(command.steer, -1, 1) : 0;
    const isSkid = this.spec.driveMode === "skid";
    const steering = isSkid ? 0 : this.steering.step(steerInput, this.tuning, dt);

    const [fl, fr, rl, rr] = this.wheels;
    fl.steering = steering;
    fr.steering = steering;

    // Fast-path for a completely settled parked vehicle: verify zero command/external/terrain
    // changes using an O(1) 4-wheel surface fingerprint before skipping contact & suspension work.
    if (
      dt > 0 &&
      this.sleeping &&
      this.canStayAsleep(throttle, brake, handbrake, steerInput, steering)
    ) {
      return;
    }
    this.sleeping = false;

    // Edits, cellular motion, and steering angle can change wheel support even while parked.
    this.updateContacts();

    const frontGrip = (fl.grip + fr.grip) / 2;
    const rearGrip = (rl.grip + rr.grip) / 2;
    const grip = (frontGrip + rearGrip) / 2;
    if (dt === 0) return;
    const previousSpeed = this.speed;
    const stopDemand = Math.max(brake, handbrake);
    const skidYawRateTarget = isSkid
      ? stopDemand > 0.5
        ? 0
        : steerInput * this.spec.skidMaxYawRate
      : undefined;

    let looseSum = 0;
    let looseBumpSum = 0;
    for (const wheel of this.wheels) {
      if (!wheel.grounded) continue;
      const loose = wheel.contact.looseFraction;
      if (loose > 0) {
        looseSum += loose;
        if (wheel.compression > 0) {
          looseBumpSum += loose * wheel.compression;
        }
      }
    }
    const meanLoose = looseSum * 0.25;
    const meanLooseBump = looseBumpSum * 0.25;

    let targetSpeed = 0;
    if (isSkid) {
      // Heavy hydrostatic crawler drive: crisp high-torque throttle and automatic braking when released.
      const desired =
        stopDemand > 0.5 ? 0 : throttle * this.spec.skidMaxSpeed * (1 - meanLoose * 0.14);
      const wallRes =
        Math.sign(desired || previousSpeed) !== 0
          ? this.computeWallResistance(Math.sign(desired || previousSpeed))
          : 0;
      const crawlRate =
        (Math.abs(desired) > Math.abs(previousSpeed) ? 185 : 260) * Math.max(0.35, grip);
      const speedStep = clamp(desired - previousSpeed, -crawlRate * dt, crawlRate * dt);
      const cand = previousSpeed + speedStep;
      const sandSkidDrag = meanLoose * (4.5 + Math.abs(previousSpeed) * 0.06);
      const mag = Math.max(0, Math.abs(cand) - (wallRes + sandSkidDrag) * dt);
      targetSpeed = Math.abs(desired) < 1e-4 && mag < 0.25 ? 0 : Math.sign(cand) * mag;
      const turnShear = Math.abs(skidYawRateTarget ?? 0);
      const baseDriveForce =
        Math.abs(throttle) > 0.05
          ? 48 * Math.abs(throttle)
          : turnShear > 0.05
            ? 42 * Math.min(1, turnShear)
            : 0;
      const baseSlip = turnShear > 0.05 ? turnShear * 0.48 : 0;
      for (const w of this.wheels) {
        const trackLoose = w.contact.looseFraction;
        w.driveForce = w.grounded
          ? baseDriveForce * (Math.max(0.4, w.grip) + trackLoose * 0.45)
          : 0;
        w.brakeForce = w.grounded && stopDemand > 0.5 ? 90 * Math.max(w.grip, trackLoose * 0.8) : 0;
        w.slip = w.grounded ? baseSlip * (1 + trackLoose * 0.6) : 0;
        w.locked = stopDemand > 0.5;
      }
    } else {
      const thrust = this.drivetrain.step(
        throttle * (1 - stopDemand),
        previousSpeed / this.spec.wheelRadius,
        this.tuning,
        dt,
        this.suspension.bellyLoad,
      );
      const drivenSpeed = previousSpeed + thrust * dt;
      const absDriven = Math.abs(drivenSpeed);
      const travelDir = Math.sign(drivenSpeed);
      const wallResistance = travelDir !== 0 ? this.computeWallResistance(travelDir) : 0;
      const sandRollBlend = clamp(absDriven / 10, 0.25, 1);
      const sandPlowResistance =
        meanLoose *
          (LOOSE_POWDER_ROLLING_DRAG * sandRollBlend + absDriven * LOOSE_POWDER_SPEED_DRAG) +
        meanLooseBump * LOOSE_POWDER_BUMP_PLOW_DRAG * clamp(absDriven / 12, 0.2, 1);
      const underbodyDragScale = 0.42 + 0.58 * this.underbodyHardness;
      const bellyResistance =
        this.suspension.bellyLoad *
          NOMINAL_WEIGHT_GRAVITY *
          this.tuning.gravity *
          BELLY_FRICTION *
          underbodyDragScale +
        this.underbodyDepth * BELLY_PLOW_DRAG * underbodyDragScale;
      // Upright hull touches already receive true 3D Coulomb friction in BuggySuspension;
      // smoothly blend longitudinal hull drag as the body tilts onto its cage.
      const hullTiltBlend = clamp((0.85 - this.suspension.upY) / 0.3, 0, 1);
      const hullResistance =
        hullTiltBlend *
        this.suspension.hullLoad *
        NOMINAL_WEIGHT_GRAVITY *
        this.tuning.gravity *
        HULL_FRICTION;
      const frontBrakeDecel = frontGrip * brake * BRAKE_DECELERATION * this.tuning.friction * 0.5;
      const rearBrakeRate = Math.max(
        brake * BRAKE_DECELERATION,
        handbrake * HANDBRAKE_DECELERATION,
      );
      const rearBrakeDecel = rearGrip * rearBrakeRate * this.tuning.friction * 0.5;
      const brakeDecel = frontBrakeDecel + rearBrakeDecel;
      const resistance =
        grip * ROLLING_RESISTANCE +
        sandPlowResistance +
        brakeDecel +
        bellyResistance +
        hullResistance +
        wallResistance;
      const decelScale =
        brakeDecel > 0 && Math.abs(drivenSpeed) > 0
          ? clamp(Math.abs(drivenSpeed) / (resistance * dt), 0, 1)
          : 0;
      const appliedFrontBrake = decelScale * brake * BRAKE_DECELERATION * this.tuning.friction;
      const rearShearBoost = 1 + handbrake * (HANDBRAKE_SKID_SHEAR_SCALE - 1);
      const appliedRearBrake = decelScale * rearBrakeRate * this.tuning.friction * rearShearBoost;
      fl.brakeForce = fl.grounded ? fl.grip * appliedFrontBrake : 0;
      fr.brakeForce = fr.grounded ? fr.grip * appliedFrontBrake : 0;
      rl.brakeForce = rl.grounded ? rl.grip * appliedRearBrake : 0;
      rr.brakeForce = rr.grounded ? rr.grip * appliedRearBrake : 0;
      const magnitude = Math.max(0, Math.abs(drivenSpeed) - resistance * dt);
      const linearDrag = drivenSpeed < 0 ? REVERSE_DRAG : DRAG;
      const quadDrag = drivenSpeed < 0 ? REVERSE_QUAD_DRAG : QUAD_DRAG;
      targetSpeed =
        magnitude === 0
          ? 0
          : (Math.sign(drivenSpeed) * magnitude) / (1 + (linearDrag + quadDrag * magnitude) * dt);

      for (let i = 0; i < this.wheels.length; i += 1) {
        const wheel = this.wheels[i];
        if (!wheel) {
          continue;
        }
        wheel.locked = i >= 2 && handbrake >= 0.5;
      }
    }
    const longitudinalAccel = (targetSpeed - previousSpeed) / dt;
    const body = this.chassis;

    // Substep horizontal sweeps so fast tires/tracks sample overlapping terrain patches without gaps.
    const horizSpeed = Math.hypot(this.suspension.vx, this.suspension.vz);
    const maxSpeedEst = Math.max(Math.abs(targetSpeed), horizSpeed);
    const travel =
      maxSpeedEst * dt +
      Math.max(Math.abs(this.suspension.wy), Math.abs(skidYawRateTarget ?? 0)) *
        dt *
        (this.spec.wheelbase + this.spec.track / 2);
    const samples = onRoll
      ? clamp(Math.ceil(travel / PATCH_FLAT_HALF_LENGTH), 1, MAX_SWEEP_SAMPLES)
      : 1;
    const sampleDt = dt / samples;
    const stepInput = this.stepInputScratch;
    stepInput.rideHeight = this.spec.rideHeight;
    stepInput.longitudinalAccel = longitudinalAccel;
    stepInput.pitchAccel =
      skidYawRateTarget !== undefined ? longitudinalAccel * 0.45 : longitudinalAccel;
    stepInput.steerInput = steerInput;
    stepInput.handbrake = handbrake;
    stepInput.skidYawRateTarget = skidYawRateTarget;

    const startBodyY = body.y;
    const startPitch = body.pitch;
    const startBank = body.bank;
    let allStationary = true;
    let anySubstepMotion = false;
    let anySoftCrest = false;
    let anyRollEdit = false;
    let anyBumpProjection = false;

    for (let i = 0; i < samples; i++) {
      const prevHeading = body.heading;
      const beforeY = body.y;
      const beforePitch = body.pitch;
      const beforeBank = body.bank;
      const beforeFlFlat = fl.flatLength;
      const beforeFrFlat = fr.flatLength;
      const beforeRlFlat = rl.flatLength;
      const beforeRrFlat = rr.flatLength;
      const move = this.suspension.step(this, stepInput, sampleDt);
      const skidTurning = skidYawRateTarget !== undefined && Math.abs(skidYawRateTarget) > 0.02;
      const stationaryHold =
        !skidTurning &&
        previousSpeed === 0 &&
        targetSpeed === 0 &&
        this.suspension.upY > 0.7 &&
        (brake > 0 ||
          (throttle === 0 &&
            Math.hypot(this.suspension.vx, this.suspension.vz) < 0.05 &&
            Math.abs(this.suspension.wy) < 0.05));
      if (!stationaryHold) {
        allStationary = false;
      }
      if (stationaryHold) {
        this.suspension.stopHorizontalVelocity();
        this._speed = 0;
      } else if (
        targetSpeed === 0 &&
        this.suspension.hullLoad > 0.5 &&
        this.suspension.upY <= 0.5 &&
        Math.hypot(this.suspension.vx, this.suspension.vz) < 0.25
      ) {
        this.suspension.stopHorizontalVelocity();
        this._speed = 0;
      } else if (
        targetSpeed === 0 &&
        Math.abs(move.forwardSpeed) < 0.05 &&
        this.suspension.upY > 0.5
      ) {
        const heading = body.heading;
        const cosH = Math.cos(heading);
        const sinH = Math.sin(heading);
        const lat = this.suspension.vx * -sinH + this.suspension.vz * cosH;
        this.suspension.vx = lat * -sinH;
        this.suspension.vz = lat * cosH;
        this._speed = 0;
      } else {
        this._speed = move.forwardSpeed;
      }
      const beforeX = body.x;
      const beforeZ = body.z;
      if (!stationaryHold) {
        this.advanceChassisHorizontally(move.dx, move.dz, 0, onWallImpact);
      }
      const actualDx = body.x - beforeX;
      const actualDz = body.z - beforeZ;
      const skipSecondContacts =
        stationaryHold &&
        Math.abs(body.y - beforeY) < 1e-6 &&
        Math.abs(body.pitch - beforePitch) < 1e-6 &&
        Math.abs(body.bank - beforeBank) < 1e-6 &&
        Math.abs(move.dHeading) < 1e-6 &&
        Math.abs(fl.flatLength - beforeFlFlat) < 1e-6 &&
        Math.abs(fr.flatLength - beforeFrFlat) < 1e-6 &&
        Math.abs(rl.flatLength - beforeRlFlat) < 1e-6 &&
        Math.abs(rr.flatLength - beforeRrFlat) < 1e-6;
      if (!skipSecondContacts) {
        this.updateContacts(true, sampleDt);
      }

      // Update each grounded wheel's rolling speed and spin from actual swept hub travel so
      // `wheel.roll * wheel.radius` tracks true ground travel accurately.
      const midHeading = prevHeading + move.dHeading * 0.5;
      const cosMid = Math.cos(midHeading);
      const sinMid = Math.sin(midHeading);
      const avgVx = actualDx / sampleDt;
      const avgVz = actualDz / sampleDt;
      const avgWy = -move.dHeading / sampleDt;
      let anyMotion =
        Math.hypot(actualDx, actualDz) > 1e-6 ||
        Math.abs(move.dHeading) > 1e-5 ||
        Math.abs(this.suspension.vy) > 6;
      for (let w = 0; w < this.wheels.length; w += 1) {
        const wheel = this.wheels[w];
        if (!wheel?.grounded) {
          continue;
        }
        const rx = wheel.forward * cosMid - wheel.right * sinMid;
        const rz = wheel.forward * sinMid + wheel.right * cosMid;
        const vHubX = avgVx + avgWy * rz;
        const vHubZ = avgVz - avgWy * rx;
        const wheelHeading = midHeading + wheel.steering;
        wheel.rollingSpeed = vHubX * Math.cos(wheelHeading) + vHubZ * Math.sin(wheelHeading);
        if (wheel.locked) {
          wheel.spin = 0;
        } else {
          const slipSign =
            throttle !== 0 ? Math.sign(throttle) : Math.sign(wheel.rollingSpeed) || 1;
          wheel.spin = wheel.rollingSpeed / wheel.radius + slipSign * wheel.slip;
          wheel.roll += wheel.spin * sampleDt;
        }
        if (wheel.slip > 0 || Math.abs(wheel.rollingSpeed) > 1e-3) {
          anyMotion = true;
        }
      }
      if (anyMotion) {
        anySubstepMotion = true;
      }

      // Let loose/soft ground deform under live tire contact (or when resting/pushing on a soft
      // underbody/axle crest or thin dirt lip) BEFORE hard mechanical bump-stops project the
      // chassis upward, so soft crests crush naturally instead of pinning or bouncing the buggy.
      const pressingSoftCrest =
        this.suspension.upY > 0.35 &&
        ((this.underbody.count > 0 &&
          this.underbodyHardness < 0.7 &&
          (Math.abs(throttle) > 0.05 ||
            this.underbody.count < 110 ||
            this.underbodyContact < 0.5)) ||
          (Math.abs(throttle) > 0.05 && !stationaryHold));
      if (pressingSoftCrest) {
        anySoftCrest = true;
      }
      if (
        (anyMotion || pressingSoftCrest) &&
        body.y >= 0 &&
        onRoll?.(this, command, longitudinalAccel, sampleDt)
      ) {
        anyRollEdit = true;
        this.updateContacts(true, 0);
      }
      if (this.suspension.enforceBumpStops(this, this.spec.rideHeight)) {
        anyBumpProjection = true;
        const cosPost = Math.cos(body.heading);
        const sinPost = Math.sin(body.heading);
        this.resolveUnderbody(cosPost, sinPost);
        this.resolveHullContacts();
      }
    }
    if (!isSkid) {
      this.drivetrain.stepAirborneWheels(throttle, brake, dt, handbrake);
    }

    const canEnterSleep =
      samples === 1 &&
      allStationary &&
      !anySubstepMotion &&
      !anySoftCrest &&
      !anyRollEdit &&
      !anyBumpProjection &&
      throttle === 0 &&
      steerInput === 0 &&
      fl.grounded &&
      fr.grounded &&
      rl.grounded &&
      rr.grounded &&
      !this.suspension.auxContacts[0].active &&
      !this.suspension.auxContacts[1].active &&
      this.terrain.isSettling !== true &&
      Math.abs(this.suspension.vy) < 1e-5 &&
      Math.abs(this.suspension.wx) < 1e-5 &&
      Math.abs(this.suspension.wy) < 1e-5 &&
      Math.abs(this.suspension.wz) < 1e-5 &&
      Math.abs(body.y - startBodyY) < 1e-7 &&
      Math.abs(body.pitch - startPitch) < 1e-7 &&
      Math.abs(body.bank - startBank) < 1e-7 &&
      this.suspension.antennaForward.isSettled &&
      this.suspension.antennaRight.isSettled &&
      (isSkid ||
        (Math.abs(this.drivetrain.rpm - 950) < 0.5 &&
          this.drivetrain.torque === 0 &&
          this.drivetrain.power === 0));

    if (canEnterSleep) {
      this.sleepSettledTicks += 1;
      if (this.sleepSettledTicks >= 3) {
        this.captureSleepSnapshot(brake, handbrake, steering);
        this.sleeping = true;
      }
    } else {
      this.sleepSettledTicks = 0;
    }
  }

  private canStayAsleep(
    throttle: number,
    brake: number,
    handbrake: number,
    steerInput: number,
    steering: number,
  ): boolean {
    if (
      throttle !== 0 ||
      steerInput !== 0 ||
      steering !== this.sleepSteering ||
      brake !== this.sleepBrake ||
      handbrake !== this.sleepHandbrake ||
      this.drivetrain.clutch !== this.sleepClutch ||
      this._speed !== 0 ||
      this.terrain.isSettling === true
    ) {
      return false;
    }
    const susp = this.suspension;
    if (
      susp.vx !== 0 ||
      susp.vz !== 0 ||
      Math.abs(susp.vy) > 1e-3 ||
      Math.abs(susp.wx) > 1e-3 ||
      Math.abs(susp.wy) > 1e-3 ||
      Math.abs(susp.wz) > 1e-3 ||
      susp.auxContacts[0].active ||
      susp.auxContacts[1].active ||
      susp.auxDownLoad.weightRatio !== this.sleepAuxDownLoad
    ) {
      return false;
    }
    const body = this.chassis;
    if (
      body.x !== this.sleepChassisX ||
      body.y !== this.sleepChassisY ||
      body.z !== this.sleepChassisZ ||
      body.heading !== this.sleepHeading ||
      body.pitch !== this.sleepPitch ||
      body.bank !== this.sleepBank
    ) {
      return false;
    }
    const t = this.tuning;
    if (
      t.gravity !== this.sleepGravity ||
      t.stiffness !== this.sleepStiffness ||
      t.damping !== this.sleepDamping ||
      t.friction !== this.sleepFriction ||
      t.pressure !== this.sleepPressure
    ) {
      return false;
    }
    for (let i = 0; i < 4; i += 1) {
      if (this.wheelDynamicFloor[i] !== this.sleepWheelDynFloor[i]) {
        return false;
      }
      const wheel = this.wheels[i];
      if (
        !wheel ||
        this.terrain.getSurfaceY(Math.floor(wheel.x), Math.floor(wheel.z)) !==
          this.sleepWheelSurfaceY[i]
      ) {
        return false;
      }
    }
    return true;
  }

  private captureSleepSnapshot(brake: number, handbrake: number, steering: number): void {
    const body = this.chassis;
    this.sleepChassisX = body.x;
    this.sleepChassisY = body.y;
    this.sleepChassisZ = body.z;
    this.sleepHeading = body.heading;
    this.sleepPitch = body.pitch;
    this.sleepBank = body.bank;
    this.sleepBrake = brake;
    this.sleepHandbrake = handbrake;
    this.sleepSteering = steering;
    this.sleepClutch = this.drivetrain.clutch;
    this.sleepGravity = this.tuning.gravity;
    this.sleepStiffness = this.tuning.stiffness;
    this.sleepDamping = this.tuning.damping;
    this.sleepFriction = this.tuning.friction;
    this.sleepPressure = this.tuning.pressure;
    this.sleepAuxDownLoad = this.suspension.auxDownLoad.weightRatio;
    for (let i = 0; i < 4; i += 1) {
      const wheel = this.wheels[i];
      this.sleepWheelDynFloor[i] = this.wheelDynamicFloor[i] ?? Number.NEGATIVE_INFINITY;
      this.sleepWheelSurfaceY[i] = wheel
        ? this.terrain.getSurfaceY(Math.floor(wheel.x), Math.floor(wheel.z))
        : -1;
    }
  }

  private findSupportSurfaceY(ix: number, iz: number): number {
    return findSupportSurfaceY(this.terrain, ix, iz);
  }

  /**
   * True when an obstructing soft soil column is a narrow unconfined crest (`<= 3` voxels thick
   * along `(dirX, dirZ)`) rather than a thick solid bank or sheer wall.
   */
  private isThinSoftCrest(
    ix: number,
    iz: number,
    dirX: number,
    dirZ: number,
    maxClearTop: number,
  ): boolean {
    const colX = ix + 0.5;
    const colZ = iz + 0.5;
    for (let dist = 1; dist <= 3; dist += 1) {
      const bx = Math.floor(colX + dirX * dist);
      const bz = Math.floor(colZ + dirZ * dist);
      if (bx === ix && bz === iz) {
        continue;
      }
      const behindY = this.findSupportSurfaceY(bx, bz);
      if (behindY < 0 || behindY + 1 <= maxClearTop) {
        return true;
      }
    }
    return false;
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
      totalDrag += NOMINAL_WEIGHT_GRAVITY * this.tuning.gravity * WALL_CLIMB_SCALE * tanAngle;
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
        const rimY = contact.contactY + (radius - Math.sqrt(Math.max(0, radiusSq - s * s)));
        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= rimY) {
          continue;
        }
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) {
          continue;
        }
        let protrusion = cellY + 1 - rimY;
        if (protrusion > 0) {
          const mat = this.supportScratch.material;
          const hardness = MATERIALS[mat].hardness;
          // Loose sand mounds and thin unconfined soft-soil crests yield deeply under the leading
          // tread instead of acting like rigid ledges.
          if (isLoosePowder(mat)) {
            protrusion *= 0.25;
          } else if (hardness < 0.65 && this.isThinSoftCrest(ix, iz, fwdX, fwdZ, rimY)) {
            protrusion *= 0.25 + 0.45 * hardness;
          }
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

  private advanceChassisHorizontally(
    dx: number,
    dz: number,
    turn: number,
    onWallImpact?: WallImpactHandler,
  ): void {
    const body = this.chassis;
    const linear = Math.hypot(dx, dz);
    const angular = Math.abs(turn) * (this.spec.wheelbase * 0.5 + this.spec.track * 0.5);
    const totalMove = linear + angular;
    if (totalMove <= 1e-12) {
      return;
    }

    const substeps = Math.max(1, Math.ceil(totalMove / WALL_MICRO_STEP));
    let subDx = dx / substeps;
    let subDz = dz / substeps;
    let subTurn = turn / substeps;

    for (let s = 0; s < substeps; s += 1) {
      const nextX = body.x + subDx;
      const nextZ = body.z + subDz;
      const nextHeading = body.heading + subTurn;

      if (!this.isMoveBlockedByWall(nextX, nextZ, nextHeading)) {
        body.x = nextX;
        body.z = nextZ;
        body.heading = nextHeading;
        continue;
      }

      if (onWallImpact && Math.abs(this.speed) > 1e-3) {
        const preSpeed = this.speed;
        const impact = onWallImpact(this, nextX, nextZ, nextHeading);
        if (impact.shatteredCount > 0) {
          this.speed = impact.remainingSpeed;
          const speedRatio = clamp(Math.abs(this.speed) / Math.abs(preSpeed), 0, 1);
          subDx *= speedRatio;
          subDz *= speedRatio;
          subTurn *= speedRatio;

          if (!this.isMoveBlockedByWall(nextX, nextZ, nextHeading)) {
            body.x = nextX;
            body.z = nextZ;
            body.heading = nextHeading;
            if (Math.abs(this.speed) <= 1e-3) {
              this.speed = 0;
              break;
            }
            continue;
          }
          if (Math.abs(this.speed) <= 1e-3) {
            this.speed = 0;
            break;
          }
        }
      }

      // Blocked: try sliding along whichever world axis remains clear (without turning into the wall).
      const canSlideX =
        Math.abs(subDx) > 1e-6 && !this.isMoveBlockedByWall(nextX, body.z, body.heading);
      const canSlideZ =
        Math.abs(subDz) > 1e-6 && !this.isMoveBlockedByWall(body.x, nextZ, body.heading);

      if (canSlideX && (!canSlideZ || Math.abs(subDx) >= Math.abs(subDz))) {
        body.x = nextX;
        this.suspension.projectHorizontalVelocity(1, 0);
        this._speed =
          this.suspension.vx * Math.cos(body.heading) + this.suspension.vz * Math.sin(body.heading);
      } else if (canSlideZ) {
        body.z = nextZ;
        this.suspension.projectHorizontalVelocity(0, 1);
        this._speed =
          this.suspension.vx * Math.cos(body.heading) + this.suspension.vz * Math.sin(body.heading);
      } else {
        this.suspension.stopHorizontalVelocity();
        this._speed = 0;
        break;
      }
    }
  }

  private isMoveBlockedByWall(nextBodyX: number, nextBodyZ: number, nextHeading: number): boolean {
    const body = this.chassis;
    const curCos = Math.cos(body.heading);
    const curSin = Math.sin(body.heading);
    const nextCos = Math.cos(nextHeading);
    const nextSin = Math.sin(nextHeading);

    for (let i = 0; i < this.wheels.length; i += 1) {
      const wheel = this.wheels[i];
      if (!wheel) continue;

      const curWX = body.x + wheel.forward * curCos - wheel.right * curSin;
      const curWZ = body.z + wheel.forward * curSin + wheel.right * curCos;
      const nextWX = nextBodyX + wheel.forward * nextCos - wheel.right * nextSin;
      const nextWZ = nextBodyZ + wheel.forward * nextSin + wheel.right * nextCos;

      const wdx = nextWX - curWX;
      const wdz = nextWZ - curWZ;
      if (wdx * wdx + wdz * wdz <= 1e-12) {
        continue;
      }

      if (
        this.isWheelBlockedByWall(
          wheel,
          curWX,
          curWZ,
          nextWX,
          nextWZ,
          nextHeading + wheel.steering,
          wdx,
          wdz,
        )
      ) {
        return true;
      }
    }

    // Also probe the leading chassis nose/tail between the tires so narrow vertical pillars
    // cannot pass through the hood or grille.
    const moveDx = nextBodyX - body.x;
    const moveDz = nextBodyZ - body.z;
    const fwdDot = moveDx * nextCos + moveDz * nextSin;
    if (Math.abs(fwdDot) > 1e-6) {
      const leadSign = fwdDot >= 0 ? 1 : -1;
      const leadFwd = leadSign * (this.spec.wheelbase * 0.5 + this.spec.wheelRadius * 0.65);
      const rightX = -nextSin;
      const rightZ = nextCos;
      const leadWheelA = leadSign > 0 ? this.wheels[0] : this.wheels[2];
      const leadWheelB = leadSign > 0 ? this.wheels[1] : this.wheels[3];
      const avgWheelBottom =
        0.5 * (leadWheelA.y - leadWheelA.radius + (leadWheelB.y - leadWheelB.radius));
      const bumperClear = Math.max(7, this.spec.rideHeight - 7);
      const chassisBumperY =
        body.y + leadFwd * this.suspension.forwardY - (this.spec.rideHeight - bumperClear);
      const bumperMinTop = Math.max(avgWheelBottom + bumperClear, chassisBumperY);
      const bumperHalfW = this.spec.track * 0.36;
      const baseX = nextBodyX + leadFwd * nextCos;
      const baseZ = nextBodyZ + leadFwd * nextSin;

      for (let r = -bumperHalfW; r <= bumperHalfW; r += 3) {
        const ix = Math.floor(baseX + r * rightX);
        const iz = Math.floor(baseZ + r * rightZ);
        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= bumperMinTop) {
          continue;
        }
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY >= 0 && cellY + 1 > bumperMinTop) {
          const mat = this.supportScratch.material;
          // Loose dry sand mounds and thin soft dirt crests yield under the nose/tail bumper
          // instead of dead-stopping like stone or thick clay/earth walls.
          if (isLoosePowder(mat) && cellY + 1 <= bumperMinTop + 4) {
            continue;
          }
          if (
            MATERIALS[mat].hardness < 0.45 &&
            cellY + 1 <= bumperMinTop + 3 &&
            this.isThinSoftCrest(ix, iz, leadSign * nextCos, leadSign * nextSin, bumperMinTop)
          ) {
            continue;
          }
          return true;
        }
      }
    }

    return false;
  }

  private isWheelBlockedByWall(
    wheel: BuggyWheel,
    curX: number,
    curZ: number,
    nextX: number,
    nextZ: number,
    wheelHeading: number,
    wdx: number,
    wdz: number,
  ): boolean {
    const radius = wheel.radius;
    const radiusSq = radius * radius;
    const halfWidth = Math.max(0.5, BUGGY_CONTACT_PATCH_HALF_WIDTH - WALL_TREAD_INSET);
    const absBank = Math.abs(this.chassis.bank);
    const sideBlend = clamp(
      (absBank - ROLL_HUB_BLEND_START) / (Math.PI * 0.5 - ROLL_HUB_BLEND_START),
      0,
      1,
    );
    const verticalRadius = radius + (wheel.width * 0.5 - radius) * sideBlend;
    const curBottom = wheel.y - verticalRadius;
    const sandClimbRelief =
      wheel.contact.looseFraction * (this.spec.driveMode === "skid" ? 0.9 : 0.65);
    const maxClimbTop = curBottom + BUGGY_MAX_CLIMB_STEP + sandClimbRelief;

    const fwdX = Math.cos(wheelHeading);
    const fwdZ = Math.sin(wheelHeading);
    const rightX = -fwdZ;
    const rightZ = fwdX;

    const extentX = Math.abs(fwdX) * radius + Math.abs(rightX) * halfWidth;
    const extentZ = Math.abs(fwdZ) * radius + Math.abs(rightZ) * halfWidth;
    const minX = Math.floor(nextX - extentX);
    const maxX = Math.floor(nextX + extentX);
    const minZ = Math.floor(nextZ - extentZ);
    const maxZ = Math.floor(nextZ + extentZ);

    const moveLen = Math.hypot(wdx, wdz);
    const moveDirX = moveLen > 1e-6 ? wdx / moveLen : fwdX;
    const moveDirZ = moveLen > 1e-6 ? wdz / moveLen : fwdZ;
    let softBlockingCols = 0;

    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const colZ = iz + 0.5;
      const dzNext = colZ - nextZ;
      const dzCur = colZ - curZ;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const colX = ix + 0.5;
        const dxCur = colX - curX;
        // Only columns ahead along the wheel's displacement can block this micro-step.
        if (dxCur * wdx + dzCur * wdz <= 1e-6) {
          continue;
        }
        const dxNext = colX - nextX;
        const u = dxNext * fwdX + dzNext * fwdZ;
        if (Math.abs(u) > radius) {
          continue;
        }
        const v = dxNext * rightX + dzNext * rightZ;
        if (Math.abs(v) > halfWidth) {
          continue;
        }
        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= maxClimbTop) {
          continue;
        }
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) {
          continue;
        }
        const surfaceTop = cellY + 1;
        if (surfaceTop <= maxClimbTop) {
          continue;
        }
        const mat = this.supportScratch.material;
        // Loose dry sand yields under deeply sunken tires instead of acting like an impenetrable stone wall.
        if (isLoosePowder(mat) && surfaceTop <= maxClimbTop + 4) {
          continue;
        }
        // Smooth continuous ramps ahead of the contact patch are climbable slopes, not sheer walls
        // (including emerging out of a deeply rutted loose-sand pocket onto an adjacent slope).
        if (Math.abs(u) > BUGGY_CONTACT_PATCH_HALF_LENGTH) {
          const prevIx = ix - Math.sign(dxCur);
          const prevIz = iz - Math.sign(dzCur);
          const prevY = findSupportSurface(this.terrain, prevIx, prevIz, this.supportScratch);
          const maxSlopeStep = prevY >= 0 && isLoosePowder(this.supportScratch.material) ? 4 : 2;
          if (prevY >= 0 && cellY - prevY <= maxSlopeStep) {
            continue;
          }
        }
        const rimY = curBottom + (radius - Math.sqrt(Math.max(0, radiusSq - u * u)));
        if (surfaceTop > rimY) {
          const hardness = MATERIALS[mat].hardness;
          // Thin unconfined soft-soil crests below hub height yield under the tire face instead
          // of dead-stopping the entire vehicle; tall or hard walls still block cleanly.
          if (hardness < 0.65 && surfaceTop <= maxClimbTop + 5) {
            if (this.isThinSoftCrest(ix, iz, moveDirX, moveDirZ, maxClimbTop)) {
              continue;
            }
            softBlockingCols += 1;
            if (softBlockingCols < 3) {
              continue;
            }
          }
          return true;
        }
      }
    }

    return false;
  }

  private resolveWheelPatch(
    wheelIndex: number,
    wheel: BuggyWheel,
    heading: number,
    maxClimbTop: number,
  ): boolean {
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
    let maxHardBottom = Number.NEGATIVE_INFINITY;
    let maxSoftBottom = Number.NEGATIVE_INFINITY;
    let softCandCount = 0;
    let looseCandCount = 0;
    let hubFloorSum = 0;
    let hubFloorCount = 0;
    let hubCenterTotal = 0;
    let hubCenterBuried = 0;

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

        const cellY = findSupportSurface(this.terrain, ix, iz, this.supportScratch);
        if (cellY < 0 || candCount >= MAX_PATCH_CELLS) {
          continue;
        }
        const surfaceTop = cellY + 1;
        if (absU <= flat) {
          hubCenterTotal += 1;
        }
        if (surfaceTop > maxClimbTop) {
          if (absU <= flat) {
            hubCenterBuried += 1;
          }
          continue;
        }
        const foundMaterial = this.supportScratch.material;

        const rise = absU <= flat ? 0 : chordHeight - Math.sqrt(radiusSq - u * u);
        const impliedBottom = surfaceTop - rise;
        this.candX[candCount] = ix;
        this.candY[candCount] = cellY;
        this.candZ[candCount] = iz;
        this.candMaterial[candCount] = foundMaterial;
        this.candU[candCount] = u;
        this.candV[candCount] = v;
        this.candBottom[candCount] = impliedBottom;
        candCount += 1;

        if (absU <= flat) {
          hubFloorSum += surfaceTop;
          hubFloorCount += 1;
        }

        if (impliedBottom > maxBottom) {
          maxBottom = impliedBottom;
        }
        if (MATERIALS[foundMaterial].hardness >= 0.65) {
          if (impliedBottom > maxHardBottom) {
            maxHardBottom = impliedBottom;
          }
        } else {
          softCandCount += 1;
          if (impliedBottom > maxSoftBottom) {
            maxSoftBottom = impliedBottom;
          }
        }
        if (isLoosePowder(foundMaterial)) {
          this.looseBottoms[looseCandCount] = impliedBottom;
          looseCandCount += 1;
        }
      }
    }

    if (candCount === 0) {
      // Only lift onto surfaces above `maxClimbTop` when the entire hub footprint is buried
      // (e.g., terrain raised directly underneath a parked tire), never when grazing a wall edge.
      if (
        Number.isFinite(maxClimbTop) &&
        hubCenterTotal > 0 &&
        hubCenterBuried === hubCenterTotal
      ) {
        return this.resolveWheelPatch(wheelIndex, wheel, heading, Number.POSITIVE_INFINITY);
      }
      contact.count = 0;
      contact.grip = 0;
      contact.looseFraction = 0;
      wheel.material = MaterialId.Empty;
      this.wheelMeanU[wheelIndex] = 0;
      this.wheelHubFloorY[wheelIndex] = 0;
      return false;
    }

    // Soft-ground bearing resolution:
    // - Loose powder (dry Sand) supports the tire continuously across the whole weighted contact
    //   patch (tapering smoothly to 0 at patch edges so individual uncarved or slumping grains
    //   never snap the wheel upward), depressed by vehicle bearing sinkage.
    // - Heavy tracked skid-steer belts bridge across ditches/holes while crushing isolated loose
    //   displaced soil clods (requiring >= 22% of the patch area to support a soft height),
    //   while still respecting firm Stone/Clay ramps at full height.
    const isSkid = this.spec.driveMode === "skid";
    let supportBottom = maxBottom;
    if (looseCandCount > 0) {
      const looseShare = looseCandCount / candCount;
      // Compute a continuous upper-trimmed mean over the tallest supporting loose-sand cells
      // (zero-allocation in-place descending insertion sort on <= ~80 cells) so individual
      // uncarved leading-edge or berm grains never snap the wheel upward while real dunes and
      // mogul peaks keep full vertical articulation.
      const arr = this.looseBottoms;
      for (let i = 1; i < looseCandCount; i += 1) {
        const val = arr[i] ?? 0;
        let j = i - 1;
        while (j >= 0 && (arr[j] ?? 0) < val) {
          arr[j + 1] = arr[j] ?? 0;
          j -= 1;
        }
        arr[j + 1] = val;
      }
      const highSpeedPlane = isSkid ? 0 : clamp((Math.abs(this._speed) - 85) / 35, 0, 1);
      const topFrac = LOOSE_TOP_SUPPORT_FRACTION * (1 - highSpeedPlane * 0.95);
      const topCount = Math.max(1, Math.min(looseCandCount, Math.round(looseCandCount * topFrac)));
      let topSum = 0;
      for (let i = 0; i < topCount; i += 1) {
        topSum += arr[i] ?? 0;
      }
      const looseBearing = topSum / topCount;
      const bearingSink = (isSkid ? 0.9 : 0.65) * (1 - highSpeedPlane * 0.85);
      const sandSupport = looseBearing - bearingSink;
      const blendedSand = maxBottom + (sandSupport - maxBottom) * looseShare;
      supportBottom = Math.max(maxHardBottom, blendedSand);
    } else if (isSkid && softCandCount > 0) {
      const minSupportCells = Math.max(1, Math.floor(candCount * 0.22));
      let softTrackSupport = maxSoftBottom;
      for (let drop = 0; drop <= 4; drop += 1) {
        const probe = maxSoftBottom - drop;
        let supported = 0;
        for (let i = 0; i < candCount; i += 1) {
          if ((this.candBottom[i] ?? Number.NEGATIVE_INFINITY) >= probe - 0.35) {
            supported += 1;
          }
        }
        if (supported >= minSupportCells) {
          softTrackSupport = probe;
          break;
        }
      }
      supportBottom = Math.max(maxHardBottom, softTrackSupport);
    }

    const minActiveBottom = Math.min(maxBottom, supportBottom) - CONTACT_HEIGHT_TOLERANCE;
    let activeCount = 0;
    let gripSum = 0;
    let looseCount = 0;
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
      if (isLoosePowder(mat)) {
        looseCount += 1;
      }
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

    const dynamicFloor = this.wheelDynamicFloor[wheelIndex] ?? Number.NEGATIVE_INFINITY;
    const useDynamicFloor = dynamicFloor > supportBottom && dynamicFloor <= maxClimbTop + 2;
    const resolvedBottom = useDynamicFloor ? dynamicFloor : supportBottom;
    this.wheelHardSupported[wheelIndex] =
      useDynamicFloor || maxHardBottom >= supportBottom - 1e-4 ? 1 : 0;

    contact.count = activeCount;
    contact.contactY = resolvedBottom;
    contact.grip = activeCount > 0 ? gripSum / activeCount : 0;
    contact.looseFraction = activeCount > 0 ? looseCount / activeCount : 0;
    wheel.material = dominantMaterial;
    this.wheelMeanU[wheelIndex] = activeCount > 0 ? uSum / activeCount : 0;
    this.wheelHubFloorY[wheelIndex] = hubFloorCount > 0 ? hubFloorSum / hubFloorCount : maxBottom;
    // Keep the resolved contact plane until suspension reach is settled across all four wheels.
    wheel.y = resolvedBottom;
    return activeCount > 0;
  }

  private wheelOverTerrain(wheel: BuggyWheel): boolean {
    return (
      wheel.grounded || this.findSupportSurfaceY(Math.floor(wheel.x), Math.floor(wheel.z)) >= 0
    );
  }

  private resolveUnderbody(cos: number, sin: number): void {
    const [fl, fr, rl, rr] = this.wheels;
    const ub = this.underbody as MutableUnderbodyContactFootprint;
    // Only engage underbody high-centering while upright and both axles remain over terrain,
    // so tipped rollovers and driving off a world edge never snag the belly.
    if (
      this.suspension.upY <= 0.35 ||
      (!this.wheelOverTerrain(fl) && !this.wheelOverTerrain(fr)) ||
      (!this.wheelOverTerrain(rl) && !this.wheelOverTerrain(rr))
    ) {
      this.underbodyContact = 0;
      this.underbodyDepth = 0;
      this.underbodyHardness = 0;
      this.underbodyFloor = Number.NEGATIVE_INFINITY;
      ub.count = 0;
      ub.meanHardness = 0;
      return;
    }

    const body = this.chassis;
    const halfWheelbase = this.spec.wheelbase / 2;
    const halfTrack = this.spec.track / 2;
    const underbodyDrop = this.spec.underbodyDrop;
    let intrusionSum = 0;
    let hardnessSum = 0;
    let hitCount = 0;
    let frontHits = 0;
    let rearHits = 0;

    for (const nf of UNDERBODY_FORWARD_NORMS) {
      const fx = nf * halfWheelbase;
      for (const nr of UNDERBODY_RIGHT_NORMS) {
        const fz = nr * halfTrack;
        const ix = Math.floor(body.x + fx * cos - fz * sin);
        const iz = Math.floor(body.z + fx * sin + fz * cos);
        const localBottom = body.y + this.suspension.planeRise(nf, nr) - underbodyDrop;
        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= localBottom) {
          continue;
        }
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) {
          continue;
        }
        const intrusion = cellY + 1 - localBottom;
        if (intrusion > 0) {
          intrusionSum += intrusion;
          hardnessSum += MATERIALS[this.supportScratch.material].hardness;
          hitCount += 1;
          if (nf > 0) frontHits += 1;
          if (nf < 0) rearHits += 1;
        }
      }
    }

    // Also check front and rear axle differential housings and axle tubes between the inner tire sidewalls.
    const frontAxleBottom = (fl.y + fr.y) * 0.5 - AXLE_HOUSING_RADIUS;
    const rearAxleBottom = (rl.y + rr.y) * 0.5 - AXLE_HOUSING_RADIUS;
    let axleHitCount = 0;
    let axleIntrusionSum = 0;
    let axleHardnessSum = 0;
    for (let a = 0; a < 2; a += 1) {
      const axleFwd = a === 0 ? halfWheelbase : -halfWheelbase;
      const axleBottom = a === 0 ? frontAxleBottom : rearAxleBottom;
      for (const nr of AXLE_RIGHT_NORMS) {
        const fz = nr * halfTrack;
        const ix = Math.floor(body.x + axleFwd * cos - fz * sin);
        const iz = Math.floor(body.z + axleFwd * sin + fz * cos);
        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= axleBottom) continue;
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) continue;
        const intrusion = cellY + 1 - axleBottom;
        if (intrusion > 0) {
          axleHitCount += 1;
          axleIntrusionSum += intrusion;
          axleHardnessSum += MATERIALS[this.supportScratch.material].hardness;
        }
      }
    }

    if (hitCount > 0 && frontHits > 0 && rearHits > 0) {
      this.underbodyContact = hitCount / UNDERBODY_SAMPLE_COUNT;
      this.underbodyDepth = intrusionSum / UNDERBODY_SAMPLE_COUNT;
      this.underbodyHardness = hardnessSum / hitCount;
      this.underbodyFloor = body.y + intrusionSum / hitCount;
    } else if (hitCount > 0 || axleHitCount > 0) {
      // Partial belly or axle housing graze: report soft plowing depth without snapping the
      // chassis upward onto a full high-centering floor.
      const totalHits = hitCount + axleHitCount;
      this.underbodyContact = 0;
      this.underbodyDepth = (intrusionSum + axleIntrusionSum) / (UNDERBODY_SAMPLE_COUNT + 6);
      this.underbodyHardness = (hardnessSum + axleHardnessSum) / totalHits;
      this.underbodyFloor = Number.NEGATIVE_INFINITY;
    } else {
      this.underbodyContact = 0;
      this.underbodyDepth = 0;
      this.underbodyHardness = 0;
      this.underbodyFloor = Number.NEGATIVE_INFINITY;
      ub.count = 0;
      ub.meanHardness = 0;
      return;
    }

    // Fast path completed above when clear; now collect exact contacting voxel columns under the
    // chassis belly and axle housings so terrain interaction (scraping/plowing) can deform soft soil.
    const rightX = -sin;
    const rightZ = cos;
    const bellyHalfLen = halfWheelbase + 3;
    const bellyHalfWid = halfTrack * 0.56;
    const extentX = Math.abs(cos) * bellyHalfLen + Math.abs(rightX) * bellyHalfWid;
    const extentZ = Math.abs(sin) * bellyHalfLen + Math.abs(rightZ) * bellyHalfWid;
    const minX = Math.floor(body.x - extentX);
    const maxX = Math.floor(body.x + extentX);
    const minZ = Math.floor(body.z - extentZ);
    const maxZ = Math.floor(body.z + extentZ);

    let cellCount = 0;
    let cellHardnessSum = 0;
    underbodyLoop: for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - body.z;
      for (let ix = minX; ix <= maxX; ix += 1) {
        if (cellCount >= MAX_UNDERBODY_CELLS) {
          break underbodyLoop;
        }
        const dx = ix + 0.5 - body.x;
        const u = dx * cos + dz * sin;
        const absU = Math.abs(u);
        if (absU > bellyHalfLen) {
          continue;
        }
        const v = dx * rightX + dz * rightZ;
        const absV = Math.abs(v);
        if (absV > bellyHalfWid) {
          continue;
        }

        const inBelly = absU <= halfWheelbase * 0.82 && absV <= halfTrack * 0.42;
        const inFrontAxle = Math.abs(u - halfWheelbase) <= 3 && absV <= bellyHalfWid;
        const inRearAxle = Math.abs(u + halfWheelbase) <= 3 && absV <= bellyHalfWid;
        if (!inBelly && !inFrontAxle && !inRearAxle) {
          continue;
        }

        let localBottom = Number.POSITIVE_INFINITY;
        if (inBelly) {
          localBottom =
            body.y + this.suspension.planeRise(u / halfWheelbase, v / halfTrack) - underbodyDrop;
        }
        if (inFrontAxle && frontAxleBottom < localBottom) {
          localBottom = frontAxleBottom;
        }
        if (inRearAxle && rearAxleBottom < localBottom) {
          localBottom = rearAxleBottom;
        }

        const rawY = this.terrain.getSurfaceY(ix, iz);
        if (rawY < 0 || rawY + 1 <= localBottom) {
          continue;
        }
        const cellY = findSupportSurfaceFrom(this.terrain, ix, iz, rawY, this.supportScratch);
        if (cellY < 0) {
          continue;
        }

        const intrusion = cellY + 1 - localBottom;
        if (intrusion <= 0) {
          continue;
        }

        const mat = this.supportScratch.material;
        ub.cellX[cellCount] = ix;
        ub.cellY[cellCount] = cellY;
        ub.cellZ[cellCount] = iz;
        ub.cellMaterial[cellCount] = mat;
        ub.cellIntrusion[cellCount] = intrusion;
        cellHardnessSum += MATERIALS[mat].hardness;
        cellCount += 1;
      }
    }

    ub.count = cellCount;
    ub.meanHardness = cellCount > 0 ? cellHardnessSum / cellCount : this.underbodyHardness;
  }

  protected resolveHullContacts(): void {
    const body = this.chassis;
    const v = this.hullVecScratch;
    for (let p = 0; p < this.hullPoints.length; p += 1) {
      const pt = this.hullPoints[p];
      if (!pt) {
        this.hullGroundY[p] = Number.NEGATIVE_INFINITY;
        continue;
      }
      this.suspension.rotateLocalToWorld(pt.localX, pt.localY, pt.localZ, v);
      const cellY = this.findSupportSurfaceY(Math.floor(body.x + v.x), Math.floor(body.z + v.z));
      this.hullGroundY[p] = cellY >= 0 ? cellY + 1 : Number.NEGATIVE_INFINITY;
    }
  }

  protected updateContacts(constrainStep = true, dt = 0): void {
    const body = this.chassis;
    const cos = Math.cos(body.heading);
    const sin = Math.sin(body.heading);
    const upY = this.suspension.upY;
    const absBank = Math.abs(body.bank);
    const rideHeight = this.spec.rideHeight;
    const restBottom = body.y - rideHeight;
    const treadCanGround = upY > ROLL_WHEEL_GROUND_MIN_COS;

    // Upright turns keep axles centered under the chassis via suspension links; once the body
    // rolls past normal suspension articulation, wheel hubs follow the rigid 3D rotated frame.
    const blendRaw = clamp(
      (absBank - ROLL_HUB_BLEND_START) / (ROLL_HUB_BLEND_END - ROLL_HUB_BLEND_START),
      0,
      1,
    );
    const rollBlend = blendRaw * blendRaw * (3 - 2 * blendRaw);

    if (!treadCanGround) {
      const v = this.hullVecScratch;
      for (const wheel of this.wheels) {
        const contact = wheel.contact as MutableWheelContactFootprint;
        wheel.material = MaterialId.Empty;
        contact.count = 0;
        contact.grip = 0;
        contact.looseFraction = 0;
        wheel.load = 0;
        wheel.flatLength = 0;
        const targetRest = upY < 0 ? 0 : -MAX_DROOP * 0.5;
        const nextComp = constrainStep
          ? clamp(
              wheel.compression +
                clamp(targetRest - wheel.compression, -AIR_DROOP_RATE * dt, AIR_DROOP_RATE * dt),
              -MAX_DROOP,
              MAX_BUMP,
            )
          : targetRest;
        wheel.compression = nextComp;
        const localHubY = -(rideHeight - wheel.radius) + nextComp;
        this.suspension.rotateLocalToWorld(wheel.forward, localHubY, wheel.right, v);
        wheel.x = body.x + v.x;
        wheel.y = body.y + v.y;
        wheel.z = body.z + v.z;
        contact.contactY = wheel.y - wheel.radius;
      }
      this.resolveUnderbody(cos, sin);
      this.resolveHullContacts();
      return;
    }

    const v = this.hullVecScratch;
    if (dt > 0) {
      this.wheelSubstepDt = dt;
      for (let i = 0; i < this.wheels.length; i += 1) {
        const wheel = this.wheels[i];
        if (!wheel) continue;
        this.wheelSubstepStartGrounded[i] = wheel.grounded ? 1 : 0;
        this.wheelSubstepStartContactY[i] = wheel.contact.contactY;
      }
    }
    for (let i = 0; i < this.wheels.length; i += 1) {
      const wheel = this.wheels[i];
      if (!wheel) continue;
      const flatX = body.x + wheel.forward * cos - wheel.right * sin;
      const flatZ = body.z + wheel.forward * sin + wheel.right * cos;
      if (rollBlend > 0) {
        const localHubY = -(rideHeight - wheel.radius) + wheel.compression;
        this.suspension.rotateLocalToWorld(wheel.forward, localHubY, wheel.right, v);
        wheel.x = flatX + (body.x + v.x - flatX) * rollBlend;
        wheel.z = flatZ + (body.z + v.z - flatZ) * rollBlend;
      } else {
        wheel.x = flatX;
        wheel.z = flatZ;
      }
      const mountBottom = restBottom + this.suspension.mountRise(wheel);
      const maxClimbTop = constrainStep
        ? Math.max(wheel.y - wheel.radius, mountBottom) + BUGGY_MAX_CLIMB_STEP
        : Number.POSITIVE_INFINITY;
      this.resolveWheelPatch(i, wheel, body.heading + wheel.steering, maxClimbTop);
    }

    const smoothDt = dt > 0 ? dt : this.wheelSubstepDt;
    const highSpeedTighten = clamp((Math.abs(this._speed) - 85) / 30, 0, 1);
    const speedTauScale = 1 - highSpeedTighten * 0.98;
    for (let i = 0; i < this.wheels.length; i += 1) {
      const wheel = this.wheels[i];
      if (!wheel) continue;
      const contact = wheel.contact as MutableWheelContactFootprint;
      const mountBottom = restBottom + this.suspension.mountRise(wheel);
      const extended = mountBottom - MAX_DROOP;
      // Smooth unsprung vertical compliance on yielding loose sand so discrete voxel rutting and
      // cellular grain slumping never cause high-frequency vertical wheel chatter, while tightening
      // response at flat-out racing speeds so large moguls articulate crisply.
      if (
        constrainStep &&
        wheel.grounded &&
        smoothDt > 0 &&
        this.wheelSubstepStartGrounded[i] === 1 &&
        contact.looseFraction > 0 &&
        this.wheelHardSupported[i] === 0
      ) {
        const prevContactY = this.wheelSubstepStartContactY[i] ?? contact.contactY;
        const tau = SAND_CONTACT_SMOOTH_TAU * speedTauScale * contact.looseFraction;
        const alpha = tau > 1e-4 ? 1 - Math.exp(-smoothDt / tau) : 1;
        const smoothedY = prevContactY + (contact.contactY - prevContactY) * alpha;
        contact.contactY = smoothedY;
        wheel.y = smoothedY;
      }
      if (!wheel.grounded || wheel.y < extended) {
        wheel.material = MaterialId.Empty;
        contact.count = 0;
        contact.grip = 0;
        contact.looseFraction = 0;
        // Extend airborne suspension smoothly rather than snapping instantly to full droop like stilts.
        const targetCompression = constrainStep
          ? clamp(wheel.compression - AIR_DROOP_RATE * dt, -MAX_DROOP, MAX_BUMP)
          : -MAX_DROOP;
        if (rollBlend > 0) {
          const flatWheelY = mountBottom + targetCompression + wheel.radius;
          const localHubY = -(rideHeight - wheel.radius) + targetCompression;
          this.suspension.rotateLocalToWorld(wheel.forward, localHubY, wheel.right, v);
          const blendedWheelY = flatWheelY + (body.y + v.y - flatWheelY) * rollBlend;
          wheel.y = blendedWheelY;
          contact.contactY = blendedWheelY - wheel.radius;
        } else {
          contact.contactY = mountBottom + targetCompression;
          wheel.y = contact.contactY + wheel.radius;
        }
        wheel.compression = targetCompression;
        wheel.load = 0;
        wheel.flatLength = 0;
      } else {
        if (wheel.flatLength === 0) {
          wheel.flatLength = PATCH_FLAT_HALF_LENGTH;
        }
        wheel.y = contact.contactY + wheel.radius;
        wheel.compression = clamp(contact.contactY - mountBottom, -MAX_DROOP, MAX_BUMP);
      }
    }

    this.resolveUnderbody(cos, sin);
    this.resolveHullContacts();
  }
}
