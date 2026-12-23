import {
  Buggy,
  type BuggyStart,
  type DrivingCommand,
  type RollingContactHandler,
  type VehicleSpec,
  type WallImpactHandler,
} from "./buggy.ts";
import type { HullContactPoint } from "./buggySuspension.ts";
import { BuggyTuning } from "./buggyTuning.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import {
  findSupportSurface,
  type SupportSurfaceHit,
  type TerrainReadTarget,
} from "./voxelTypes.ts";

/** Scale-true medium crawler excavator constants (`20 vx = 1 m`). */
export const EXCAVATOR_TRACK_LENGTH = 54;
export const EXCAVATOR_TRACK_GAUGE = 36;
export const EXCAVATOR_TRACK_WIDTH = 10;
export const EXCAVATOR_RIDE_HEIGHT = 13;
export const EXCAVATOR_BUCKET_WIDTH = 22;
export const EXCAVATOR_BUCKET_CAPACITY = 1800;

/**
 * Discrete 1×1×1 voxel interior grid dimensions inside the curved steel backhoe bucket.
 * In bucket-local coordinates: origin = stick-tip hinge pin, `+bX` = back wall, `-bX` = teeth,
 * `+bY` = out of open mouth, `-bY` = curved floor at `bY = -13.5`.
 */
export const EXCAVATOR_CARGO_GRID_X = 14;
export const EXCAVATOR_CARGO_GRID_Z = 19;
export const EXCAVATOR_CARGO_ORIGIN_X = -11.5;
export const EXCAVATOR_CARGO_ORIGIN_Y = -11.5;
export const EXCAVATOR_CARGO_ORIGIN_Z = -9.0;

/** Articulated arm geometry in upper-house-local voxels (`+X` forward, `+Y` up, `+Z` right). */
export const EXCAVATOR_BOOM_PIVOT_X = 6;
export const EXCAVATOR_BOOM_PIVOT_Y = 12;
export const EXCAVATOR_BOOM_LENGTH = 56;
export const EXCAVATOR_STICK_LENGTH = 42;

/** Bucket geometry anchors in bucket-local voxels relative to the stick-tip hinge pin `(0, 0)`. */
export const EXCAVATOR_BUCKET_FLOOR_Y = -13.5;
export const EXCAVATOR_BUCKET_HEEL_X = 2.5;
export const EXCAVATOR_BUCKET_EDGE_X = -15.5;
/** Angular offset aligning `bucketPlaneAngle = boom + stick + OFFSET - bucketAngle` to horizontal dig. */
export const EXCAVATOR_BUCKET_ZERO_OFFSET = 2.15;

/** Hydraulic joint bounds (radians). */
export const EXCAVATOR_BOOM_MIN = -0.55;
export const EXCAVATOR_BOOM_STOW = 0.58;
export const EXCAVATOR_BOOM_MAX = 1.22;

export const EXCAVATOR_STICK_MIN = -2.45;
export const EXCAVATOR_STICK_STOW = -1.65;
export const EXCAVATOR_STICK_MAX = -0.4;

/** Bucket curl angle relative to stick: higher = curled closed (hold/dig), lower = uncurled open (dump). */
export const EXCAVATOR_BUCKET_OPEN_MIN = -0.95;
export const EXCAVATOR_BUCKET_STOW = 0.95;
export const EXCAVATOR_BUCKET_CURL_MAX = 2.15;

const MAX_DRIVE_SPEED = 48;
const MAX_YAW_RATE = 1.25;
const SLEW_SPEED = 1.15;
const BOOM_SPEED = 0.78;
const STICK_SPEED = 1.05;
const BUCKET_CURL_SPEED = 1.55;
/** Match `ExcavatorTerrain` unyielding bedrock threshold so diggable Clay (0.78) never bounces the chassis. */
const HARDNESS_LIFT_THRESHOLD = 0.85;
const TWO_PI = Math.PI * 2;

/** Rigid 3D undercarriage track sidewalls, turntable deck, and cab/counterweight hull points. */
export const EXCAVATOR_HULL_POINTS: readonly HullContactPoint[] = [
  // Upper house roof / ROPS envelope
  { localX: 12.0, localY: 34.5, localZ: -15.0, friction: 0.55, sideNormalZ: 0 },
  { localX: 12.0, localY: 34.5, localZ: 15.0, friction: 0.55, sideNormalZ: 0 },
  { localX: -18.0, localY: 26.0, localZ: -15.0, friction: 0.55, sideNormalZ: 0 },
  { localX: -18.0, localY: 26.0, localZ: 15.0, friction: 0.55, sideNormalZ: 0 },
  // Turntable deck corners
  { localX: 22.0, localY: 7.0, localZ: -14.0, friction: 0.6, sideNormalZ: 0 },
  { localX: 22.0, localY: 7.0, localZ: 14.0, friction: 0.6, sideNormalZ: 0 },
  { localX: -24.0, localY: 7.0, localZ: -14.0, friction: 0.6, sideNormalZ: 0 },
  { localX: -24.0, localY: 7.0, localZ: 14.0, friction: 0.6, sideNormalZ: 0 },
  // Outer crawler track upper shoulders
  { localX: 27.0, localY: -1.0, localZ: -23.2, friction: 0.5, sideNormalZ: -1 },
  { localX: 27.0, localY: -1.0, localZ: 23.2, friction: 0.5, sideNormalZ: 1 },
  { localX: -27.0, localY: -1.0, localZ: -23.2, friction: 0.5, sideNormalZ: -1 },
  { localX: -27.0, localY: -1.0, localZ: 23.2, friction: 0.5, sideNormalZ: 1 },
  // Outer crawler track hub sides
  { localX: 27.0, localY: -6.8, localZ: -23.2, friction: 0.5, sideNormalZ: -1 },
  { localX: 27.0, localY: -6.8, localZ: 23.2, friction: 0.5, sideNormalZ: 1 },
  { localX: -27.0, localY: -6.8, localZ: -23.2, friction: 0.5, sideNormalZ: -1 },
  { localX: -27.0, localY: -6.8, localZ: 23.2, friction: 0.5, sideNormalZ: 1 },
];

export const EXCAVATOR_VEHICLE_SPEC: VehicleSpec = {
  wheelbase: EXCAVATOR_TRACK_LENGTH,
  track: EXCAVATOR_TRACK_GAUGE,
  wheelRadius: 6.5,
  wheelWidth: EXCAVATOR_TRACK_WIDTH,
  rideHeight: EXCAVATOR_RIDE_HEIGHT,
  underbodyDrop: 7.5,
  hullPoints: EXCAVATOR_HULL_POINTS,
  driveMode: "skid",
  skidMaxSpeed: MAX_DRIVE_SPEED,
  skidMaxYawRate: MAX_YAW_RATE,
  rollPitchInertiaScale: 2.8,
  springScale: 1.55,
  dampingScale: 1.85,
  groundCrushScale: 2.3,
};

export interface ExcavatorCommand extends Omit<DrivingCommand, "brake"> {
  /** Optional track brake in `[0, 1]`. */
  readonly brake?: number;
  /** Upper house turntable slew (`+1` right / clockwise, `-1` left / counter-clockwise). */
  readonly slew?: number;
  /** Main boom lift (`+1` raise, `-1` lower). */
  readonly excavatorBoom?: number;
  /** Dipper stick extend (`+1` out) / crowd (`-1` pull in toward cab). */
  readonly stick?: number;
  /** Backhoe bucket curl closed (`+1` dig/hold) / open (`-1` dump). */
  readonly bucketTilt?: number;
  /** Optional one-tap stow trigger (`C` key) returning turret & arm to travel pose. */
  readonly stow?: boolean;
}

export interface ExcavatorArmPose {
  /** Upper house slew yaw relative to undercarriage (`+` clockwise / right, continuous radians). */
  slewAngle: number;
  /** Main boom pitch in house-local radians (`+` up, `-` down). */
  boomAngle: number;
  /** Dipper stick angle relative to main boom in radians (`-` crowded inward). */
  stickAngle: number;
  /** Bucket curl relative to stick in radians (`+` curled closed, `-` opened to dump). */
  bucketAngle: number;
  /** Composite rotation of the bucket mesh in the house XY plane (`boom + stick + OFFSET - bucketAngle`). */
  bucketPlaneAngle: number;

  /** Stick pivot (boom tip) in house-local XY. */
  stickPivotHouseX: number;
  stickPivotHouseY: number;
  /** Bucket hinge pin (stick tip) in house-local XY. */
  pinHouseX: number;
  pinHouseY: number;

  /** Bucket hinge pin in chassis-local XYZ. */
  pinLocalX: number;
  pinLocalY: number;
  pinLocalZ: number;
  /** Bucket cutting teeth tip center in chassis-local XYZ. */
  edgeLocalX: number;
  edgeLocalY: number;
  edgeLocalZ: number;
  /** Bucket rear heel bottom center in chassis-local XYZ. */
  heelLocalX: number;
  heelLocalY: number;
  heelLocalZ: number;

  /** World-space bucket hinge pin center. */
  hingeWorldX: number;
  hingeWorldY: number;
  hingeWorldZ: number;
  /** World-space cutting teeth tip center. */
  edgeWorldX: number;
  edgeWorldY: number;
  edgeWorldZ: number;
  /** World-space rear bucket heel bottom center. */
  heelWorldX: number;
  heelWorldY: number;
  heelWorldZ: number;

  /** World-space gravity retention angle in radians (`+` curled up holding dirt, `-` tipped down dumping). */
  retainPitch: number;
  /** Highest solid unyielding terrain directly under the bucket. */
  groundY: number;
  /** Mean material hardness under the bucket in `[0, 1]`. */
  groundHardness: number;
  /** True when pressing the arm onto solid rock/ramps is supporting undercarriage weight. */
  supportingChassis: boolean;
  /** Normalized upward hydraulic load carried by the bucket against hard ground in `[0, 1]`. */
  liftLoad: number;
  /** Normalized digging resistance load in `[0, 1]` for hydraulic strain and diesel RPM telemetry. */
  digLoad: number;

  /** Number of discrete 1×1×1 voxels currently held inside the excavator bucket. */
  cargoCount: number;
  /** Maximum voxel cargo capacity of the bucket. */
  readonly cargoCapacity: number;
  /** Average RGB `[0..255]` of held materials. */
  cargoColorR: number;
  cargoColorG: number;
  cargoColorB: number;
}

export interface ExcavatorCargoVoxel {
  material: MaterialId;
  shade: number;
  /** Bucket-local lateral offset `bZ` where this voxel rested inside the scoop. */
  localZ: number;
}

export type ExcavatorTerrainHandler = (
  excavator: Excavator,
  command: ExcavatorCommand,
  dt: number,
) => boolean;

/**
 * Tracked hydraulic crawler excavator built directly on the shared 4-corner rigid-body {@link Buggy}
 * vehicle & {@link BuggySuspension} engine.
 *
 * Features counter-rotating crawler tracks, continuous 360° rotating upper house (turntable),
 * 3-stage articulated hydraulic boom + stick + backhoe bucket kinematics, exact-conservation
 * discrete voxel cargo, and physical rigid-body arm support against solid stone/bedrock.
 */
export class Excavator extends Buggy {
  readonly arm: ExcavatorArmPose;

  /** Cumulative linear belt scroll distance (voxels) for animated left & right crawler tracks. */
  leftTrackScroll = 0;
  rightTrackScroll = 0;
  /** Live crawler belt speeds (voxels/s). */
  leftTrackSpeed = 0;
  rightTrackSpeed = 0;
  /** Approximate diesel engine RPM (850..2400) for HUD gauge & engine audio. */
  rpm = 850;
  /** Approximate engine power (hp) & torque (N·m) for HUD telemetry. */
  power = 0;
  torque = 0;

  /** Parallel flat typed arrays storing every discrete 1×1×1 voxel currently inside the bucket. */
  readonly cargoMaterials = new Uint8Array(EXCAVATOR_BUCKET_CAPACITY);
  readonly cargoShades = new Uint8Array(EXCAVATOR_BUCKET_CAPACITY);
  readonly cargoCellX = new Uint8Array(EXCAVATOR_BUCKET_CAPACITY);
  readonly cargoCellY = new Uint8Array(EXCAVATOR_BUCKET_CAPACITY);
  readonly cargoCellZ = new Uint8Array(EXCAVATOR_BUCKET_CAPACITY);
  /** Monotonic revision counter bumped whenever cargo voxels are pushed or popped. */
  cargoRevision = 0;

  private readonly cargoColHeights = new Uint8Array(
    EXCAVATOR_CARGO_GRID_X * EXCAVATOR_CARGO_GRID_Z,
  );
  private readonly cargoColMaxHeights = buildExcavatorCargoMaxHeights();
  private readonly bestGxForZ = new Int8Array(EXCAVATOR_CARGO_GRID_Z);
  private readonly bestScoreForZ = new Float64Array(EXCAVATOR_CARGO_GRID_Z);
  private stowing = false;
  private cargoColorSumR = 0;
  private cargoColorSumG = 0;
  private cargoColorSumB = 0;
  private readonly vecScratch = { x: 0, y: 0, z: 0 };
  private readonly bucketSupportScratch: SupportSurfaceHit = {
    cellY: -1,
    material: MaterialId.Empty,
  };
  private readonly edgeLeftSamples = new Float32Array(3);
  private readonly edgeRightSamples = new Float32Array(3);
  private readonly heelLeftSamples = new Float32Array(3);
  private readonly heelRightSamples = new Float32Array(3);
  private readonly normalizedCommandScratch = {
    throttle: 0,
    steer: 0,
    brake: 0,
    handbrake: 0,
  };

  constructor(terrain: TerrainReadTarget, start: BuggyStart, tuning = new BuggyTuning()) {
    super(terrain, start, tuning, EXCAVATOR_VEHICLE_SPEC);
    this.arm = {
      slewAngle: 0,
      boomAngle: EXCAVATOR_BOOM_STOW,
      stickAngle: EXCAVATOR_STICK_STOW,
      bucketAngle: EXCAVATOR_BUCKET_STOW,
      bucketPlaneAngle: 0,
      stickPivotHouseX: 0,
      stickPivotHouseY: 0,
      pinHouseX: 0,
      pinHouseY: 0,
      pinLocalX: 0,
      pinLocalY: 0,
      pinLocalZ: 0,
      edgeLocalX: 0,
      edgeLocalY: 0,
      edgeLocalZ: 0,
      heelLocalX: 0,
      heelLocalY: 0,
      heelLocalZ: 0,
      hingeWorldX: start.x,
      hingeWorldY: start.y,
      hingeWorldZ: start.z,
      edgeWorldX: start.x,
      edgeWorldY: start.y,
      edgeWorldZ: start.z,
      heelWorldX: start.x,
      heelWorldY: start.y,
      heelWorldZ: start.z,
      retainPitch: 0,
      groundY: Number.NEGATIVE_INFINITY,
      groundHardness: 0,
      supportingChassis: false,
      liftLoad: 0,
      digLoad: 0,
      cargoCount: 0,
      cargoCapacity: EXCAVATOR_BUCKET_CAPACITY,
      cargoColorR: 130,
      cargoColorG: 100,
      cargoColorB: 72,
    };
    for (let gz = 0; gz < EXCAVATOR_CARGO_GRID_Z; gz += 1) {
      this.recomputeCargoZSlice(gz);
    }
    this.updateArmKinematics();
    this.syncBucketAuxContacts();
  }

  /** Alias for the 4 shared track contact stations (`FL, FR, RL, RR`). */
  get tracks() {
    return this.wheels;
  }

  private recomputeCargoZSlice(gz: number): void {
    let bestGx = -1;
    let bestBase = Number.POSITIVE_INFINITY;
    for (let gx = 0; gx < EXCAVATOR_CARGO_GRID_X; gx += 1) {
      const idx = gx * EXCAVATOR_CARGO_GRID_Z + gz;
      const h = this.cargoColHeights[idx] ?? 0;
      const maxH = this.cargoColMaxHeights[idx] ?? 0;
      if (h >= maxH) continue;
      // Higher `gx` is deeper against the curved steel back wall; fill the back & floor first.
      const distFromBack = EXCAVATOR_CARGO_GRID_X - 1 - gx;
      const jitter = ((gx * 37 + gz * 17 + h * 13) & 7) * 0.08;
      const base = h * 2.0 + distFromBack * 0.48 + jitter;
      if (base < bestBase) {
        bestBase = base;
        bestGx = gx;
      }
    }
    this.bestGxForZ[gz] = bestGx;
    this.bestScoreForZ[gz] = bestBase;
  }

  /**
   * Push one excavated voxel into the bucket's discrete 3D voxel pile near bucket-local lateral
   * coordinate `localZ` (in `[-9, +9]`), packing against the curved back wall & floor organically.
   */
  pushCargo(material: MaterialId, shade: number, localZ = 0): boolean {
    const count = this.arm.cargoCount;
    if (count >= EXCAVATOR_BUCKET_CAPACITY || material === MaterialId.Empty) {
      return false;
    }

    const targetGz = clamp(
      Math.round(localZ - EXCAVATOR_CARGO_ORIGIN_Z),
      0,
      EXCAVATOR_CARGO_GRID_Z - 1,
    );
    let bestGx = -1;
    let bestGz = -1;
    let bestScore = Number.POSITIVE_INFINITY;

    for (let gz = 0; gz < EXCAVATOR_CARGO_GRID_Z; gz += 1) {
      const gx = this.bestGxForZ[gz] ?? -1;
      if (gx < 0) continue;
      const score =
        (this.bestScoreForZ[gz] ?? Number.POSITIVE_INFINITY) + Math.abs(gz - targetGz) * 0.6;
      if (score < bestScore || (score === bestScore && gx < bestGx)) {
        bestScore = score;
        bestGx = gx;
        bestGz = gz;
      }
    }

    if (bestGx < 0) {
      return false;
    }

    const cellIdx = bestGx * EXCAVATOR_CARGO_GRID_Z + bestGz;
    const bestGy = this.cargoColHeights[cellIdx] ?? 0;
    this.cargoColHeights[cellIdx] = bestGy + 1;
    this.recomputeCargoZSlice(bestGz);
    this.cargoMaterials[count] = material;
    this.cargoShades[count] = shade;
    this.cargoCellX[count] = bestGx;
    this.cargoCellY[count] = bestGy;
    this.cargoCellZ[count] = bestGz;
    this.arm.cargoCount = count + 1;
    this.cargoRevision += 1;

    const palette = MATERIALS[material].palette;
    const rgb = palette[shade % palette.length] ?? palette[0] ?? [130, 100, 72];
    this.cargoColorSumR += rgb[0];
    this.cargoColorSumG += rgb[1];
    this.cargoColorSumB += rgb[2];
    this.refreshCargoColor();
    return true;
  }

  /** Pop the most recently added voxel from the bucket's cargo pile for dumping back into the world. */
  popCargo(out: ExcavatorCargoVoxel): boolean {
    const count = this.arm.cargoCount;
    if (count <= 0) {
      return false;
    }
    const next = count - 1;
    const material = (this.cargoMaterials[next] ?? MaterialId.Earth) as MaterialId;
    const shade = this.cargoShades[next] ?? 0;
    const gx = this.cargoCellX[next] ?? 0;
    const gz = this.cargoCellZ[next] ?? 0;
    const cellIdx = gx * EXCAVATOR_CARGO_GRID_Z + gz;
    const curH = this.cargoColHeights[cellIdx] ?? 0;
    if (curH > 0) {
      this.cargoColHeights[cellIdx] = curH - 1;
      this.recomputeCargoZSlice(gz);
    }
    this.arm.cargoCount = next;
    this.cargoRevision += 1;

    const palette = MATERIALS[material].palette;
    const rgb = palette[shade % palette.length] ?? palette[0] ?? [130, 100, 72];
    this.cargoColorSumR = Math.max(0, this.cargoColorSumR - rgb[0]);
    this.cargoColorSumG = Math.max(0, this.cargoColorSumG - rgb[1]);
    this.cargoColorSumB = Math.max(0, this.cargoColorSumB - rgb[2]);
    this.refreshCargoColor();
    out.material = material;
    out.shade = shade;
    out.localZ = EXCAVATOR_CARGO_ORIGIN_Z + gz;
    return true;
  }

  /** Test whether bucket-local `(bX, bY, bZ)` intersects the carried voxel pile (`O(1)`). */
  hasCargoAt(bX: number, bY: number, bZ: number): boolean {
    if (this.arm.cargoCount <= 0) {
      return false;
    }
    const gx = Math.floor(bX - EXCAVATOR_CARGO_ORIGIN_X + 0.5);
    if (gx < 0 || gx >= EXCAVATOR_CARGO_GRID_X) {
      return false;
    }
    const gz = Math.floor(bZ - EXCAVATOR_CARGO_ORIGIN_Z + 0.5);
    if (gz < 0 || gz >= EXCAVATOR_CARGO_GRID_Z) {
      return false;
    }
    const gy = Math.floor(bY - EXCAVATOR_CARGO_ORIGIN_Y + 0.5);
    if (gy < 0) {
      return false;
    }
    const colH = this.cargoColHeights[gx * EXCAVATOR_CARGO_GRID_Z + gz] ?? 0;
    return gy < colH;
  }

  /** Transform a chassis-local point `(lx, ly, lz)` into world offset from chassis origin. */
  rotateLocalToWorld(
    lx: number,
    ly: number,
    lz: number,
    out: { x: number; y: number; z: number },
  ): void {
    this.suspension.rotateLocalToWorld(lx, ly, lz, out);
  }

  /** Transform a house-local point `(hx, hy, hz)` into chassis-local `(lx, ly, lz)` via `slewAngle`. */
  houseToChassis(
    hx: number,
    hy: number,
    hz: number,
    out: { x: number; y: number; z: number },
  ): void {
    const cosS = Math.cos(this.arm.slewAngle);
    const sinS = Math.sin(this.arm.slewAngle);
    out.x = hx * cosS - hz * sinS;
    out.y = hy;
    out.z = hx * sinS + hz * cosS;
  }

  /** Apply digging resistance back onto the undercarriage tracks when dragging a buried bucket. */
  applyDigResistance(dragFactor: number, yawDragFactor = 0): void {
    const drag = clamp(dragFactor, 0, 0.7);
    const yawDrag = clamp(yawDragFactor, 0, 0.6);
    if (yawDrag > 1e-6) {
      this.suspension.wy *= 1 - yawDrag;
    }
    if (drag <= 1e-6) {
      return;
    }
    const retain = 1 - drag;
    this.suspension.vx *= retain;
    this.suspension.vz *= retain;
    const cosH = Math.cos(this.chassis.heading);
    const sinH = Math.sin(this.chassis.heading);
    const nextSpeed = this.suspension.vx * cosH + this.suspension.vz * sinH;
    if (Math.abs(nextSpeed) > 1e-4) {
      const prevVx = this.suspension.vx;
      const prevVz = this.suspension.vz;
      this.speed = nextSpeed;
      this.suspension.vx = prevVx;
      this.suspension.vz = prevVz;
    } else {
      this.speed = 0;
    }
  }

  /**
   * Advance one fixed simulation step: articulate turret slew, boom, stick, and bucket;
   * update rigid-body crawler chassis & WheelTracks; and run 3D backhoe terrain digging/dumping.
   */
  override step(
    command: ExcavatorCommand,
    dtSeconds = 1 / 60,
    onRoll?: RollingContactHandler,
    onWallImpact?: WallImpactHandler,
    onArmTerrain?: ExcavatorTerrainHandler,
  ): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.25) : 0;
    const slewInput = clamp(command.slew ?? 0, -1, 1);
    const boomInput = clamp(command.excavatorBoom ?? 0, -1, 1);
    const stickInput = clamp(command.stick ?? 0, -1, 1);
    const curlInput = clamp(command.bucketTilt ?? 0, -1, 1);

    const anyManualArm =
      Math.abs(slewInput) > 0.05 ||
      Math.abs(boomInput) > 0.05 ||
      Math.abs(stickInput) > 0.05 ||
      Math.abs(curlInput) > 0.05;

    if (anyManualArm) {
      this.stowing = false;
    } else if (command.stow) {
      this.stowing = true;
    }

    // 1. Articulate turret slew, boom, stick, and bucket (with mild hydraulic strain under heavy dig).
    const strain = 1 - clamp(this.arm.digLoad, 0, 1) * 0.35;
    if (this.stowing) {
      const slewErr = wrapAngleSigned(-this.arm.slewAngle);
      const slewStep = clamp(slewErr, -SLEW_SPEED * 1.1 * dt, SLEW_SPEED * 1.1 * dt);
      this.arm.slewAngle = wrapAngleSigned(this.arm.slewAngle + slewStep);

      const boomErr = EXCAVATOR_BOOM_STOW - this.arm.boomAngle;
      this.arm.boomAngle = clamp(
        this.arm.boomAngle + clamp(boomErr, -BOOM_SPEED * 1.1 * dt, BOOM_SPEED * 1.1 * dt),
        EXCAVATOR_BOOM_MIN,
        EXCAVATOR_BOOM_MAX,
      );

      const stickErr = EXCAVATOR_STICK_STOW - this.arm.stickAngle;
      this.arm.stickAngle = clamp(
        this.arm.stickAngle + clamp(stickErr, -STICK_SPEED * 1.1 * dt, STICK_SPEED * 1.1 * dt),
        EXCAVATOR_STICK_MIN,
        EXCAVATOR_STICK_MAX,
      );

      const bucketErr = EXCAVATOR_BUCKET_STOW - this.arm.bucketAngle;
      this.arm.bucketAngle = clamp(
        this.arm.bucketAngle +
          clamp(bucketErr, -BUCKET_CURL_SPEED * 1.1 * dt, BUCKET_CURL_SPEED * 1.1 * dt),
        EXCAVATOR_BUCKET_OPEN_MIN,
        EXCAVATOR_BUCKET_CURL_MAX,
      );

      if (
        Math.abs(slewErr) < 0.015 &&
        Math.abs(boomErr) < 0.015 &&
        Math.abs(stickErr) < 0.015 &&
        Math.abs(bucketErr) < 0.015
      ) {
        this.arm.slewAngle = 0;
        this.arm.boomAngle = EXCAVATOR_BOOM_STOW;
        this.arm.stickAngle = EXCAVATOR_STICK_STOW;
        this.arm.bucketAngle = EXCAVATOR_BUCKET_STOW;
        this.stowing = false;
      }
    } else {
      // Hydraulic pressure relief: pressing the boom down onto unyielding bedrock lifts the
      // undercarriage smoothly up to ~12° then stalls safely instead of over-pitching.
      const atReliefPitch =
        this.arm.supportingChassis &&
        this.arm.liftLoad > 0.2 &&
        (this.suspension.upY < 0.98 ||
          Math.abs(this.chassis.pitch) > 0.16 ||
          Math.abs(this.chassis.bank) > 0.16);
      const effectiveBoomInput = boomInput < 0 && atReliefPitch ? 0 : boomInput;
      const effectiveStickInput = stickInput < 0 && atReliefPitch ? 0 : stickInput;
      this.arm.slewAngle = wrapAngleSigned(
        this.arm.slewAngle + slewInput * SLEW_SPEED * strain * dt,
      );
      this.arm.boomAngle = clamp(
        this.arm.boomAngle + effectiveBoomInput * BOOM_SPEED * strain * dt,
        EXCAVATOR_BOOM_MIN,
        EXCAVATOR_BOOM_MAX,
      );
      this.arm.stickAngle = clamp(
        this.arm.stickAngle + effectiveStickInput * STICK_SPEED * strain * dt,
        EXCAVATOR_STICK_MIN,
        EXCAVATOR_STICK_MAX,
      );
      this.arm.bucketAngle = clamp(
        this.arm.bucketAngle + curlInput * BUCKET_CURL_SPEED * strain * dt,
        EXCAVATOR_BUCKET_OPEN_MIN,
        EXCAVATOR_BUCKET_CURL_MAX,
      );
    }

    // 2. Refresh 3D arm kinematics & sample solid rock support under bucket.
    this.updateArmKinematics();
    this.syncBucketAuxContacts();

    const preEdgeX = this.arm.edgeWorldX;
    const preEdgeY = this.arm.edgeWorldY;
    const preEdgeZ = this.arm.edgeWorldZ;
    const preHeelX = this.arm.heelWorldX;
    const preHeelY = this.arm.heelWorldY;
    const preHeelZ = this.arm.heelWorldZ;
    const preCargoCount = this.arm.cargoCount;

    // 3. Step shared rigid-body crawler chassis, WheelTracks, and wall impact.
    const norm = this.normalizedCommandScratch;
    norm.throttle = command.throttle;
    norm.steer = command.steer;
    norm.brake = command.brake ?? 0;
    norm.handbrake = command.handbrake ?? 0;
    super.step(norm, dt, onRoll, onWallImpact);

    // 4. Refresh live bucket world pose & apply 3D backhoe digging/scraping/dumping.
    this.updateArmKinematics();
    const armTerrainMutated = dt > 0 && Boolean(onArmTerrain?.(this, command, dt));
    if (
      armTerrainMutated ||
      Math.abs(this.arm.edgeWorldX - preEdgeX) > 1e-6 ||
      Math.abs(this.arm.edgeWorldY - preEdgeY) > 1e-6 ||
      Math.abs(this.arm.edgeWorldZ - preEdgeZ) > 1e-6 ||
      Math.abs(this.arm.heelWorldX - preHeelX) > 1e-6 ||
      Math.abs(this.arm.heelWorldY - preHeelY) > 1e-6 ||
      Math.abs(this.arm.heelWorldZ - preHeelZ) > 1e-6 ||
      this.arm.cargoCount !== preCargoCount
    ) {
      this.syncBucketAuxContacts();
    }

    // 5. Update crawler track belt scroll from live track station rolling speeds.
    const [fl, fr, rl, rr] = this.wheels;
    const yawRate = -this.suspension.wy;
    const leftSpeed =
      fl.grounded || rl.grounded
        ? (fl.rollingSpeed + rl.rollingSpeed) * 0.5
        : this.speed + yawRate * (EXCAVATOR_TRACK_GAUGE * 0.5);
    const rightSpeed =
      fr.grounded || rr.grounded
        ? (fr.rollingSpeed + rr.rollingSpeed) * 0.5
        : this.speed - yawRate * (EXCAVATOR_TRACK_GAUGE * 0.5);
    this.leftTrackSpeed = leftSpeed;
    this.rightTrackSpeed = rightSpeed;
    this.leftTrackScroll += leftSpeed * dt;
    this.rightTrackScroll += rightSpeed * dt;

    // 6. Update hydraulic lift telemetry & heavy diesel engine RPM/torque.
    const auxLoad = this.suspension.auxLoad;
    this.arm.liftLoad = auxLoad;
    this.arm.supportingChassis = auxLoad > 0.08;

    const hydraulicEffort = clamp(
      Math.abs(slewInput) * 0.35 +
        Math.abs(boomInput) * 0.55 +
        Math.abs(stickInput) * 0.5 +
        Math.abs(curlInput) * 0.4 +
        auxLoad * 0.45 +
        this.arm.digLoad * 0.5,
      0,
      1,
    );
    const driveEffort = clamp(
      Math.abs(this.speed) / MAX_DRIVE_SPEED + (Math.abs(yawRate) / MAX_YAW_RATE) * 0.6,
      0,
      1,
    );
    const loadRatio = clamp(Math.max(driveEffort, hydraulicEffort), 0, 1);
    const targetRpm = 850 + loadRatio * 1550;
    this.rpm += (targetRpm - this.rpm) * clamp(dt * 7, 0, 1);
    this.power = Math.round(loadRatio * 145);
    this.torque = Math.round(260 + loadRatio * 520);
  }

  /** Recompute exact 3D boom, stick, and bucket pin/teeth/heel transforms and gravity retention pitch. */
  updateArmKinematics(): void {
    const a = this.arm;
    const cosBoom = Math.cos(a.boomAngle);
    const sinBoom = Math.sin(a.boomAngle);
    const stickHX = EXCAVATOR_BOOM_PIVOT_X + cosBoom * EXCAVATOR_BOOM_LENGTH;
    const stickHY = EXCAVATOR_BOOM_PIVOT_Y + sinBoom * EXCAVATOR_BOOM_LENGTH;

    const armAngle = a.boomAngle + a.stickAngle;
    const pinHX = stickHX + Math.cos(armAngle) * EXCAVATOR_STICK_LENGTH;
    const pinHY = stickHY + Math.sin(armAngle) * EXCAVATOR_STICK_LENGTH;
    const planeAngle = armAngle + EXCAVATOR_BUCKET_ZERO_OFFSET - a.bucketAngle;

    a.stickPivotHouseX = stickHX;
    a.stickPivotHouseY = stickHY;
    a.pinHouseX = pinHX;
    a.pinHouseY = pinHY;
    a.bucketPlaneAngle = planeAngle;

    const cosP = Math.cos(planeAngle);
    const sinP = Math.sin(planeAngle);

    // Bucket cutting teeth tip `(EXCAVATOR_BUCKET_EDGE_X, EXCAVATOR_BUCKET_FLOOR_Y)` in house XY.
    const edgeHX = pinHX + EXCAVATOR_BUCKET_EDGE_X * cosP - EXCAVATOR_BUCKET_FLOOR_Y * sinP;
    const edgeHY = pinHY + EXCAVATOR_BUCKET_EDGE_X * sinP + EXCAVATOR_BUCKET_FLOOR_Y * cosP;
    // Bucket rear heel `(EXCAVATOR_BUCKET_HEEL_X, EXCAVATOR_BUCKET_FLOOR_Y)` in house XY.
    const heelHX = pinHX + EXCAVATOR_BUCKET_HEEL_X * cosP - EXCAVATOR_BUCKET_FLOOR_Y * sinP;
    const heelHY = pinHY + EXCAVATOR_BUCKET_HEEL_X * sinP + EXCAVATOR_BUCKET_FLOOR_Y * cosP;

    const cosS = Math.cos(a.slewAngle);
    const sinS = Math.sin(a.slewAngle);

    a.pinLocalX = pinHX * cosS;
    a.pinLocalY = pinHY;
    a.pinLocalZ = pinHX * sinS;

    a.edgeLocalX = edgeHX * cosS;
    a.edgeLocalY = edgeHY;
    a.edgeLocalZ = edgeHX * sinS;

    a.heelLocalX = heelHX * cosS;
    a.heelLocalY = heelHY;
    a.heelLocalZ = heelHX * sinS;

    this.rotateLocalToWorld(a.pinLocalX, a.pinLocalY, a.pinLocalZ, this.vecScratch);
    a.hingeWorldX = this.chassis.x + this.vecScratch.x;
    a.hingeWorldY = this.chassis.y + this.vecScratch.y;
    a.hingeWorldZ = this.chassis.z + this.vecScratch.z;

    this.rotateLocalToWorld(a.edgeLocalX, a.edgeLocalY, a.edgeLocalZ, this.vecScratch);
    a.edgeWorldX = this.chassis.x + this.vecScratch.x;
    a.edgeWorldY = this.chassis.y + this.vecScratch.y;
    a.edgeWorldZ = this.chassis.z + this.vecScratch.z;

    this.rotateLocalToWorld(a.heelLocalX, a.heelLocalY, a.heelLocalZ, this.vecScratch);
    a.heelWorldX = this.chassis.x + this.vecScratch.x;
    a.heelWorldY = this.chassis.y + this.vecScratch.y;
    a.heelWorldZ = this.chassis.z + this.vecScratch.z;

    // World-space lip direction (-bBack = edge - heel) and mouth normal (+bUp) for 3D gravity retention.
    const lipDx = a.edgeWorldX - a.heelWorldX;
    const lipDy = a.edgeWorldY - a.heelWorldY;
    const lipDz = a.edgeWorldZ - a.heelWorldZ;
    const lipLen = Math.hypot(lipDx, lipDy, lipDz);
    const lipY = lipLen > 1e-6 ? lipDy / lipLen : 0;

    // Compute world bUp.y = rotateLocalToWorld(houseToChassis(-sinP, cosP, 0)).y.
    const upHouseX = -sinP;
    const upHouseY = cosP;
    this.rotateLocalToWorld(upHouseX * cosS, upHouseY, upHouseX * sinS, this.vecScratch);
    const upY = this.vecScratch.y;
    a.retainPitch = Math.atan2(lipY, upY);
  }

  /**
   * Sample truly unyielding rock/bedrock (`hardness >= 0.85`) strictly beneath the excavator bucket
   * floor/teeth and feed upward hydraulic support into `this.suspension.auxContacts`.
   *
   * Diggable soils (Grass, Earth, Sand, Snow, Clay) are never treated as rigid lift surfaces so
   * resting or pressing the bucket into dirt never jiggles or bounces the excavator.
   */
  private syncBucketAuxContacts(): void {
    const a = this.arm;
    const halfW = EXCAVATOR_BUCKET_WIDTH * 0.36;
    const cosS = Math.cos(a.slewAngle);
    const sinS = Math.sin(a.slewAngle);
    // House-right in chassis-local XZ is `(-sinS, 0, cosS)`.
    const rightLX = -sinS;
    const rightLZ = cosS;

    let edgeLeftCount = 0;
    let edgeRightCount = 0;
    let edgeHardSum = 0;
    let edgeHits = 0;

    let heelLeftCount = 0;
    let heelRightCount = 0;
    let heelHardSum = 0;
    let heelHits = 0;

    for (let row = 0; row < 2; row += 1) {
      const baseLX = row === 0 ? a.edgeLocalX : a.heelLocalX;
      const baseLY = row === 0 ? a.edgeLocalY : a.heelLocalY;
      const baseLZ = row === 0 ? a.edgeLocalZ : a.heelLocalZ;

      for (let side = 0; side < 2; side += 1) {
        const zStart = side === 0 ? -halfW : 1.5;
        const zEnd = side === 0 ? -1.5 : halfW;
        for (let i = 0; i < 3; i += 1) {
          const hz = zStart + (i / 2) * (zEnd - zStart);
          const lx = baseLX + rightLX * hz;
          const ly = baseLY;
          const lz = baseLZ + rightLZ * hz;
          this.rotateLocalToWorld(lx, ly, lz, this.vecScratch);
          const ix = Math.floor(this.chassis.x + this.vecScratch.x);
          const sampleWorldY = this.chassis.y + this.vecScratch.y;
          const iz = Math.floor(this.chassis.z + this.vecScratch.z);

          const skyY = findSupportSurface(this.terrain, ix, iz, this.bucketSupportScratch);
          if (skyY < 0) continue;

          let hardTopY = Number.NEGATIVE_INFINITY;
          let hardValue = 0;
          const skyMat = this.bucketSupportScratch.material;
          const skyHard =
            skyMat !== MaterialId.Empty && MATERIALS[skyMat].phase !== "liquid"
              ? MATERIALS[skyMat].hardness
              : 0;
          // Probe strictly downward through any diggable soil (Grass/Earth/Sand/Clay) to find
          // the true continuous surface of unyielding bedrock (`hardness >= 0.85`) underneath.
          if (
            skyHard >= HARDNESS_LIFT_THRESHOLD &&
            skyY + 1 <= Math.max(this.chassis.y + 4, sampleWorldY + 12)
          ) {
            hardTopY = skyY + 1;
            hardValue = skyHard;
          } else {
            const probeTop = Math.min(skyY, Math.floor(sampleWorldY + 2.5));
            const probeMin = Math.max(0, Math.floor(sampleWorldY) - 2);
            for (let py = probeTop; py >= probeMin; py -= 1) {
              const pMat = this.terrain.get(ix, py, iz);
              if (pMat === MaterialId.Empty || MATERIALS[pMat].phase === "liquid") continue;
              const pHard = MATERIALS[pMat].hardness;
              if (pHard >= HARDNESS_LIFT_THRESHOLD) {
                // Walk up to the true top of this contiguous bedrock layer so penetration never
                // under-reports or flickers as the bucket crosses integer Y cell boundaries.
                let topRockY = py;
                const maxRockY = Math.min(skyY, Math.floor(this.chassis.y));
                while (topRockY < maxRockY) {
                  const aboveMat = this.terrain.get(ix, topRockY + 1, iz);
                  if (
                    aboveMat === MaterialId.Empty ||
                    MATERIALS[aboveMat].phase === "liquid" ||
                    MATERIALS[aboveMat].hardness < HARDNESS_LIFT_THRESHOLD
                  ) {
                    break;
                  }
                  topRockY += 1;
                }
                hardTopY = topRockY + 1;
                hardValue = pHard;
                break;
              }
            }
          }

          if (!Number.isFinite(hardTopY)) continue;
          if (row === 0) {
            if (side === 0) {
              this.edgeLeftSamples[edgeLeftCount] = hardTopY;
              edgeLeftCount += 1;
            } else {
              this.edgeRightSamples[edgeRightCount] = hardTopY;
              edgeRightCount += 1;
            }
            if (hardTopY >= sampleWorldY - 1.2) {
              edgeHardSum += hardValue;
              edgeHits += 1;
            }
          } else {
            if (side === 0) {
              this.heelLeftSamples[heelLeftCount] = hardTopY;
              heelLeftCount += 1;
            } else {
              this.heelRightSamples[heelRightCount] = hardTopY;
              heelRightCount += 1;
            }
            if (hardTopY >= sampleWorldY - 1.2) {
              heelHardSum += hardValue;
              heelHits += 1;
            }
          }
        }
      }
    }

    const edgeLeftMax = robustSupportHeight(this.edgeLeftSamples, edgeLeftCount);
    const edgeRightMax = robustSupportHeight(this.edgeRightSamples, edgeRightCount);
    const heelLeftMax = robustSupportHeight(this.heelLeftSamples, heelLeftCount);
    const heelRightMax = robustSupportHeight(this.heelRightSamples, heelRightCount);

    const edgeMax = Math.max(edgeLeftMax, edgeRightMax);
    const heelMax = Math.max(heelLeftMax, heelRightMax);
    const edgePen = Number.isFinite(edgeMax) ? edgeMax - a.edgeWorldY : Number.NEGATIVE_INFINITY;
    const heelPen = Number.isFinite(heelMax) ? heelMax - a.heelWorldY : Number.NEGATIVE_INFINITY;
    const useEdge =
      edgePen > heelPen + 0.1 || (edgePen === heelPen && a.edgeLocalY <= a.heelLocalY);

    const baseLX = useEdge ? a.edgeLocalX : a.heelLocalX;
    const baseLY = useEdge ? a.edgeLocalY : a.heelLocalY;
    const baseLZ = useEdge ? a.edgeLocalZ : a.heelLocalZ;
    const leftMax = useEdge ? edgeLeftMax : heelLeftMax;
    const rightMax = useEdge ? edgeRightMax : heelRightMax;
    const overallMax = useEdge ? edgeMax : heelMax;
    const hardSum = useEdge ? edgeHardSum : heelHardSum;
    const hits = useEdge ? edgeHits : heelHits;

    a.groundY = overallMax;
    a.groundHardness = hits > 0 ? hardSum / hits : 0;

    const canLift = Number.isFinite(overallMax) && a.groundHardness >= HARDNESS_LIFT_THRESHOLD;
    const [auxL, auxR] = this.suspension.auxContacts;
    const zContact = EXCAVATOR_BUCKET_WIDTH * 0.3;

    auxL.localX = baseLX - rightLX * zContact;
    auxL.localY = baseLY;
    auxL.localZ = baseLZ - rightLZ * zContact;
    auxL.groundY = leftMax;
    auxL.active = canLift && Number.isFinite(leftMax);
    auxL.stiffnessScale = canLift ? 0.9 : 0;

    auxR.localX = baseLX + rightLX * zContact;
    auxR.localY = baseLY;
    auxR.localZ = baseLZ + rightLZ * zContact;
    auxR.groundY = rightMax;
    auxR.active = canLift && Number.isFinite(rightMax);
    auxR.stiffnessScale = canLift ? 0.9 : 0;

    // Subtle real tipping/suspension squat toward a loaded extended bucket (counterweighted heavily).
    const cargoRatio = a.cargoCount / Math.max(1, a.cargoCapacity);
    this.suspension.auxDownLoad.localX = (a.heelLocalX + a.edgeLocalX) * 0.5;
    this.suspension.auxDownLoad.localY = (a.heelLocalY + a.edgeLocalY) * 0.5;
    this.suspension.auxDownLoad.localZ = (a.heelLocalZ + a.edgeLocalZ) * 0.5;
    this.suspension.auxDownLoad.weightRatio = clamp(cargoRatio * 0.06, 0, 0.06);
  }

  private refreshCargoColor(): void {
    const count = this.arm.cargoCount;
    if (count > 0) {
      this.arm.cargoColorR = this.cargoColorSumR / count;
      this.arm.cargoColorG = this.cargoColorSumG / count;
      this.arm.cargoColorB = this.cargoColorSumB / count;
    } else {
      this.arm.cargoColorR = 130;
      this.arm.cargoColorG = 100;
      this.arm.cargoColorB = 72;
    }
  }
}

function wrapAngleSigned(angle: number): number {
  let wrapped = (angle + Math.PI) % TWO_PI;
  if (wrapped < 0) {
    wrapped += TWO_PI;
  }
  return wrapped - Math.PI;
}

function robustSupportHeight(samples: Float32Array, count: number): number {
  if (count <= 0) {
    return Number.NEGATIVE_INFINITY;
  }
  if (count === 1) {
    return samples[0] ?? Number.NEGATIVE_INFINITY;
  }
  let highest = Number.NEGATIVE_INFINITY;
  let second = Number.NEGATIVE_INFINITY;
  for (let i = 0; i < count; i += 1) {
    const v = samples[i] ?? Number.NEGATIVE_INFINITY;
    if (v >= highest) {
      second = highest;
      highest = v;
    } else if (v > second) {
      second = v;
    }
  }
  return second;
}

/**
 * Precompute maximum stack height per interior column `(gx, gz)` matching the curved steel
 * backhoe bucket cavity so voxels fill cleanly inside the steel shell and mound slightly at the top.
 */
function buildExcavatorCargoMaxHeights(): Uint8Array {
  const heights = new Uint8Array(EXCAVATOR_CARGO_GRID_X * EXCAVATOR_CARGO_GRID_Z);
  for (let gx = 0; gx < EXCAVATOR_CARGO_GRID_X; gx += 1) {
    // `gx = 0` is near the front cutting lip, `gx = GRID_X - 1` is against the curved steel back wall.
    const tFront = gx / Math.max(1, EXCAVATOR_CARGO_GRID_X - 1);
    const lipProfile = tFront < 0.25 ? 4 + Math.round((tFront / 0.25) * 4) : 10;
    const domeBonus = Math.round(Math.sin(tFront * Math.PI) * 2);
    for (let gz = 0; gz < EXCAVATOR_CARGO_GRID_Z; gz += 1) {
      const zNorm = (gz + 0.5) / EXCAVATOR_CARGO_GRID_Z - 0.5;
      const edgeTaper = Math.abs(zNorm) > 0.36 ? -2 : 0;
      heights[gx * EXCAVATOR_CARGO_GRID_Z + gz] = Math.max(2, lipProfile + domeBonus + edgeTaper);
    }
  }
  return heights;
}
