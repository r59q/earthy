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
import { findSupportSurfaceY, type TerrainReadTarget } from "./voxelTypes.ts";

/** Scale-true compact tracked skid-steer loader constants (`20 vx = 1 m`). */
export const SKID_STEER_TRACK_LENGTH = 36;
export const SKID_STEER_TRACK_GAUGE = 28;
export const SKID_STEER_TRACK_WIDTH = 8;
export const SKID_STEER_RIDE_HEIGHT = 12;
export const SKID_STEER_BUCKET_WIDTH = 38;
export const SKID_STEER_BUCKET_DEPTH = 15;
export const SKID_STEER_BUCKET_CAPACITY = 2250;

/** Discrete 1×1×1 voxel interior grid dimensions inside the steel loader scoop. */
export const SKID_STEER_CARGO_GRID_X = 12;
export const SKID_STEER_CARGO_GRID_Z = 35;
export const SKID_STEER_CARGO_ORIGIN_X = 3.0;
export const SKID_STEER_CARGO_ORIGIN_Y = -3.2 + 1.9;
export const SKID_STEER_CARGO_ORIGIN_Z = -17.0;

/** Boom arm geometry in chassis-local voxels (`+X` forward, `+Y` up, `+Z` right). */
export const SKID_STEER_BOOM_PIVOT_X = -11;
export const SKID_STEER_BOOM_PIVOT_Y = 16;
export const SKID_STEER_BOOM_LENGTH = 44;
export const SKID_STEER_BUCKET_BOTTOM_OFFSET = -3.2;

/** Boom pitch bounds (radians relative to chassis +X): `-0.88` pushes 9 vx below grade for nose-lift. */
export const SKID_STEER_BOOM_MIN = -0.88;
export const SKID_STEER_BOOM_GROUND = -0.6;
export const SKID_STEER_BOOM_CARRY = -0.35;
export const SKID_STEER_BOOM_MAX = 0.55;

/** Bucket tilt bounds (radians relative to chassis horizontal): `+` curls back to scoop, `-` dumps forward. */
export const SKID_STEER_BUCKET_DUMP_MIN = -1.15;
export const SKID_STEER_BUCKET_CURL_MAX = 0.72;

const MAX_DRIVE_SPEED = 74;
const MAX_YAW_RATE = 1.85;
const BOOM_SPEED = 0.85;
const BUCKET_TILT_SPEED = 1.4;
/** Soft magnetic detent window (radians) around horizon-level when tilt input is released. */
const BUCKET_LEVEL_DETENT = 0.065;
const HARDNESS_LIFT_THRESHOLD = 0.65;

/** Rigid 3D ROPS canopy, rear counterweight, and outer track sidewall contact points for SkidSteer. */
export const SKID_STEER_HULL_POINTS: readonly HullContactPoint[] = [
  // ROPS safety roof corners
  { localX: 8.5, localY: 31.8, localZ: -9.5, friction: 0.55, sideNormalZ: 0 },
  { localX: 8.5, localY: 31.8, localZ: 9.5, friction: 0.55, sideNormalZ: 0 },
  { localX: -9.5, localY: 31.8, localZ: -9.5, friction: 0.55, sideNormalZ: 0 },
  { localX: -9.5, localY: 31.8, localZ: 9.5, friction: 0.55, sideNormalZ: 0 },
  // Rear engine hood & heavy counterweight corners
  { localX: -23.0, localY: 8.5, localZ: -10.0, friction: 0.6, sideNormalZ: 0 },
  { localX: -23.0, localY: 8.5, localZ: 10.0, friction: 0.6, sideNormalZ: 0 },
  { localX: 16.5, localY: 5.5, localZ: -9.5, friction: 0.6, sideNormalZ: 0 },
  { localX: 16.5, localY: 5.5, localZ: 9.5, friction: 0.6, sideNormalZ: 0 },
  // Outer track upper shoulders
  { localX: 18.0, localY: -1.0, localZ: -18.2, friction: 0.48, sideNormalZ: -1 },
  { localX: 18.0, localY: -1.0, localZ: 18.2, friction: 0.48, sideNormalZ: 1 },
  { localX: -18.0, localY: -1.0, localZ: -18.2, friction: 0.48, sideNormalZ: -1 },
  { localX: -18.0, localY: -1.0, localZ: 18.2, friction: 0.48, sideNormalZ: 1 },
  // Outer track hub sides
  { localX: 18.0, localY: -6.5, localZ: -18.2, friction: 0.48, sideNormalZ: -1 },
  { localX: 18.0, localY: -6.5, localZ: 18.2, friction: 0.48, sideNormalZ: 1 },
  { localX: -18.0, localY: -6.5, localZ: -18.2, friction: 0.48, sideNormalZ: -1 },
  { localX: -18.0, localY: -6.5, localZ: 18.2, friction: 0.48, sideNormalZ: 1 },
];

export const SKID_STEER_VEHICLE_SPEC: VehicleSpec = {
  wheelbase: SKID_STEER_TRACK_LENGTH,
  track: SKID_STEER_TRACK_GAUGE,
  wheelRadius: 6,
  wheelWidth: SKID_STEER_TRACK_WIDTH,
  rideHeight: SKID_STEER_RIDE_HEIGHT,
  underbodyDrop: 6.5,
  hullPoints: SKID_STEER_HULL_POINTS,
  driveMode: "skid",
  skidMaxSpeed: MAX_DRIVE_SPEED,
  skidMaxYawRate: MAX_YAW_RATE,
};

export interface SkidSteerCommand extends Omit<DrivingCommand, "brake"> {
  /** Optional parking brake in `[0, 1]`. */
  readonly brake?: number;
  /** Boom raise (`+1`) / lower (`-1`) input in `[-1, 1]`. */
  readonly boom?: number;
  /** Bucket curl back (`+1`) / dump forward (`-1`) input in `[-1, 1]`. */
  readonly bucketTilt?: number;
  /** Optional one-tap auto-level trigger (`C` key) that glides the bucket floor to horizon-level. */
  readonly bucketLevel?: boolean;
}

export interface SkidSteerBucketPose {
  /** Boom arm hinge angle in chassis-local radians (`-0.60` ≈ ground level, `+0.55` full high). */
  boomAngle: number;
  /** Bucket angle relative to chassis horizontal (`0` level, `+` curled, `-` dumped). */
  bucketAngle: number;
  /** Bucket hinge position in chassis-local voxels. */
  hingeLocalX: number;
  hingeLocalY: number;
  /** Front cutting edge position in chassis-local voxels. */
  edgeLocalX: number;
  edgeLocalY: number;
  /** Rear bucket heel bottom in chassis-local voxels. */
  heelLocalX: number;
  heelLocalY: number;
  /** World-space bucket hinge center. */
  hingeWorldX: number;
  hingeWorldY: number;
  hingeWorldZ: number;
  /** World-space cutting edge center. */
  edgeWorldX: number;
  edgeWorldY: number;
  edgeWorldZ: number;
  /** World-space rear bucket heel center. */
  heelWorldX: number;
  heelWorldY: number;
  heelWorldZ: number;
  /** World-space bucket floor inclination in radians (`+` curled back, `-` tipped forward). */
  worldPitch: number;
  /** Highest solid terrain surface directly under the bucket cutting edge / bottom. */
  groundY: number;
  /** Mean material hardness under the bucket in `[0, 1]`. */
  groundHardness: number;
  /** True when the bucket is currently bearing vehicle weight against the ground / ramp. */
  supportingNose: boolean;
  /** Normalized upward hydraulic load carried by the bucket in `[0, 1]`. */
  liftLoad: number;
  /** Number of voxels currently held inside the scoop. */
  cargoCount: number;
  /** Maximum voxel cargo capacity of the scoop. */
  readonly cargoCapacity: number;
  /** Average RGB `[0..255]` of scooped materials for visual dirt-pile tinting. */
  cargoColorR: number;
  cargoColorG: number;
  cargoColorB: number;
}

export interface SkidSteerCargoVoxel {
  material: MaterialId;
  shade: number;
  /** Bucket-local lateral offset `bZ` where this voxel rested inside the scoop. */
  localZ: number;
}

export type SkidSteerTerrainHandler = (
  loader: SkidSteer,
  command: SkidSteerCommand,
  dt: number,
) => boolean;

/**
 * Tracked skid-steer loader built directly on the shared 4-corner rigid-body {@link Buggy}
 * vehicle & {@link BuggySuspension} engine.
 *
 * Shares multi-voxel terrain contacts, jump-ramp climbing, wall obstruction/fracture,
 * ground track carving (`WheelTracks`), tire/track spray, course-ball collision, and
 * course-prop collision identically with the buggy — adding differential belt scroll,
 * an articulated hydraulic front boom & scoop, exact-conservation voxel cargo, and
 * physical rigid-body hydraulic nose-lifting through `suspension.auxContacts`.
 */
export class SkidSteer extends Buggy {
  readonly bucket: SkidSteerBucketPose;

  /** Cumulative linear belt scroll distance (voxels) for animated left & right rubber tracks. */
  leftTrackScroll = 0;
  rightTrackScroll = 0;
  /** Live belt speeds (voxels/s) for animation & telemetry. */
  leftTrackSpeed = 0;
  rightTrackSpeed = 0;
  /** Approximate engine RPM (950..2900) for HUD gauge & engine audio. */
  rpm = 950;
  /** Approximate engine power & torque for HUD telemetry. */
  power = 0;
  torque = 0;

  /** Parallel flat typed arrays storing every discrete 1×1×1 voxel currently inside the scoop. */
  readonly cargoMaterials = new Uint8Array(SKID_STEER_BUCKET_CAPACITY);
  readonly cargoShades = new Uint8Array(SKID_STEER_BUCKET_CAPACITY);
  readonly cargoCellX = new Uint8Array(SKID_STEER_BUCKET_CAPACITY);
  readonly cargoCellY = new Uint8Array(SKID_STEER_BUCKET_CAPACITY);
  readonly cargoCellZ = new Uint8Array(SKID_STEER_BUCKET_CAPACITY);
  /** Monotonic revision counter bumped whenever cargo voxels are pushed or popped. */
  cargoRevision = 0;

  private readonly cargoColHeights = new Uint8Array(
    SKID_STEER_CARGO_GRID_X * SKID_STEER_CARGO_GRID_Z,
  );
  private readonly cargoColMaxHeights = buildBucketCargoMaxHeights();
  private autoLeveling = false;
  private cargoColorSumR = 0;
  private cargoColorSumG = 0;
  private cargoColorSumB = 0;
  private readonly bucketVecScratch = { x: 0, y: 0, z: 0 };
  private readonly edgeLeftSamples = new Float32Array(4);
  private readonly edgeRightSamples = new Float32Array(4);
  private readonly heelLeftSamples = new Float32Array(4);
  private readonly heelRightSamples = new Float32Array(4);
  private readonly normalizedCommandScratch = {
    throttle: 0,
    steer: 0,
    brake: 0,
    handbrake: 0,
  };

  constructor(terrain: TerrainReadTarget, start: BuggyStart, tuning = new BuggyTuning()) {
    super(terrain, start, tuning, SKID_STEER_VEHICLE_SPEC);
    this.bucket = {
      boomAngle: SKID_STEER_BOOM_CARRY,
      bucketAngle: 0.08,
      hingeLocalX: 0,
      hingeLocalY: 0,
      edgeLocalX: 0,
      edgeLocalY: 0,
      heelLocalX: 0,
      heelLocalY: 0,
      hingeWorldX: start.x,
      hingeWorldY: start.y,
      hingeWorldZ: start.z,
      edgeWorldX: start.x,
      edgeWorldY: start.y,
      edgeWorldZ: start.z,
      heelWorldX: start.x,
      heelWorldY: start.y,
      heelWorldZ: start.z,
      worldPitch: 0.08,
      groundY: Number.NEGATIVE_INFINITY,
      groundHardness: 0,
      supportingNose: false,
      liftLoad: 0,
      cargoCount: 0,
      cargoCapacity: SKID_STEER_BUCKET_CAPACITY,
      cargoColorR: 130,
      cargoColorG: 100,
      cargoColorB: 72,
    };
    this.updateBucketKinematics();
    this.syncBucketAuxContacts(false);
  }

  /** Alias for the 4 shared track contact stations (`FL, FR, RL, RR`). */
  get tracks() {
    return this.wheels;
  }

  /**
   * Push one excavated voxel into the scoop's discrete 3D voxel pile near bucket-local lateral
   * coordinate `localZ` (in `[-17, +17]`), stacking organically with natural angle-of-repose.
   */
  pushCargo(material: MaterialId, shade: number, localZ = 0): boolean {
    const count = this.bucket.cargoCount;
    if (count >= SKID_STEER_BUCKET_CAPACITY || material === MaterialId.Empty) {
      return false;
    }

    const targetGz = clamp(
      Math.round(localZ - SKID_STEER_CARGO_ORIGIN_Z),
      0,
      SKID_STEER_CARGO_GRID_Z - 1,
    );
    let bestGx = -1;
    let bestGz = -1;
    let bestGy = 0;
    let bestScore = Number.POSITIVE_INFINITY;

    for (let gx = 0; gx < SKID_STEER_CARGO_GRID_X; gx += 1) {
      const rowOff = gx * SKID_STEER_CARGO_GRID_Z;
      for (let gz = 0; gz < SKID_STEER_CARGO_GRID_Z; gz += 1) {
        const idx = rowOff + gz;
        const h = this.cargoColHeights[idx] ?? 0;
        const maxH = this.cargoColMaxHeights[idx] ?? 0;
        if (h >= maxH) continue;
        // Favor packing against the floor/back wall near the incoming `targetGz`, spilling
        // naturally sideways & forward as columns rise (organic angle-of-repose voxel heap).
        const jitter = ((gx * 37 + gz * 17 + count * 13) & 7) * 0.08;
        const score = h * 2.15 + gx * 0.52 + Math.abs(gz - targetGz) * 0.65 + jitter;
        if (score < bestScore) {
          bestScore = score;
          bestGx = gx;
          bestGz = gz;
          bestGy = h;
        }
      }
    }

    if (bestGx < 0) {
      return false;
    }

    const cellIdx = bestGx * SKID_STEER_CARGO_GRID_Z + bestGz;
    this.cargoColHeights[cellIdx] = bestGy + 1;
    this.cargoMaterials[count] = material;
    this.cargoShades[count] = shade;
    this.cargoCellX[count] = bestGx;
    this.cargoCellY[count] = bestGy;
    this.cargoCellZ[count] = bestGz;
    this.bucket.cargoCount = count + 1;
    this.cargoRevision += 1;

    const palette = MATERIALS[material].palette;
    const rgb = palette[shade % palette.length] ?? palette[0] ?? [130, 100, 72];
    this.cargoColorSumR += rgb[0];
    this.cargoColorSumG += rgb[1];
    this.cargoColorSumB += rgb[2];
    this.refreshCargoColor();
    return true;
  }

  /** Pop the top-most/front-most voxel from the scoop's cargo pile for dumping back into the world. */
  popCargo(out: SkidSteerCargoVoxel): boolean {
    const count = this.bucket.cargoCount;
    if (count <= 0) {
      return false;
    }
    const next = count - 1;
    const material = (this.cargoMaterials[next] ?? MaterialId.Earth) as MaterialId;
    const shade = this.cargoShades[next] ?? 0;
    const gx = this.cargoCellX[next] ?? 0;
    const gz = this.cargoCellZ[next] ?? 0;
    const cellIdx = gx * SKID_STEER_CARGO_GRID_Z + gz;
    const curH = this.cargoColHeights[cellIdx] ?? 0;
    if (curH > 0) {
      this.cargoColHeights[cellIdx] = curH - 1;
    }
    this.bucket.cargoCount = next;
    this.cargoRevision += 1;

    const palette = MATERIALS[material].palette;
    const rgb = palette[shade % palette.length] ?? palette[0] ?? [130, 100, 72];
    this.cargoColorSumR = Math.max(0, this.cargoColorSumR - rgb[0]);
    this.cargoColorSumG = Math.max(0, this.cargoColorSumG - rgb[1]);
    this.cargoColorSumB = Math.max(0, this.cargoColorSumB - rgb[2]);
    this.refreshCargoColor();
    out.material = material;
    out.shade = shade;
    out.localZ = SKID_STEER_CARGO_ORIGIN_Z + gz;
    return true;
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

  /**
   * Apply smooth horizontal carving/plowing resistance from the loader bucket biting into terrain.
   * Scales translational velocity gently without reversing direction or clobbering steering yaw.
   */
  applyBucketResistance(dragFactor: number): void {
    const drag = clamp(dragFactor, 0, 0.35);
    if (drag <= 1e-6) {
      return;
    }
    const retain = 1 - drag;
    this.suspension.vx *= retain;
    this.suspension.vz *= retain;
    const cosH = Math.cos(this.chassis.heading);
    const sinH = Math.sin(this.chassis.heading);
    const nextSpeed = this.suspension.vx * cosH + this.suspension.vz * sinH;
    // Preserve yaw rate and lateral velocity while syncing longitudinal speed telemetry.
    if (Math.abs(nextSpeed) > 1e-4) {
      const prevVx = this.suspension.vx;
      const prevVz = this.suspension.vz;
      this.speed = nextSpeed;
      this.suspension.vx = prevVx;
      this.suspension.vz = prevVz;
    }
  }

  /**
   * Advance one fixed simulation step through the shared rigid-body vehicle engine,
   * updating boom/bucket articulation, hydraulic scoop support contacts, rubber-belt scroll,
   * ground tracks/walls, and scoop terrain scooping/grading/dumping.
   */
  override step(
    command: SkidSteerCommand,
    dtSeconds = 1 / 60,
    onRoll?: RollingContactHandler,
    onWallImpact?: WallImpactHandler,
    onBucketTerrain?: SkidSteerTerrainHandler,
  ): void {
    const dt = Number.isFinite(dtSeconds) ? clamp(dtSeconds, 0, 0.25) : 0;
    const boomInput = clamp(command.boom ?? 0, -1, 1);
    const tiltInput = clamp(command.bucketTilt ?? 0, -1, 1);

    // 1. Articulate hydraulic boom & bucket tilt (with one-tap auto-level and soft level detent).
    const prevBoom = this.bucket.boomAngle;
    this.bucket.boomAngle = clamp(
      this.bucket.boomAngle + boomInput * BOOM_SPEED * dt,
      SKID_STEER_BOOM_MIN,
      SKID_STEER_BOOM_MAX,
    );
    if (Math.abs(tiltInput) > 0.05) {
      this.autoLeveling = false;
      this.bucket.bucketAngle = clamp(
        this.bucket.bucketAngle + tiltInput * BUCKET_TILT_SPEED * dt,
        SKID_STEER_BUCKET_DUMP_MIN,
        SKID_STEER_BUCKET_CURL_MAX,
      );
    } else {
      if (command.bucketLevel) {
        this.autoLeveling = true;
      }
      if (this.autoLeveling) {
        this.updateBucketKinematics();
        const err = -this.bucket.worldPitch;
        const maxStep = BUCKET_TILT_SPEED * 1.35 * dt;
        if (Math.abs(err) <= Math.max(0.012, maxStep)) {
          this.bucket.bucketAngle = clamp(
            this.bucket.bucketAngle + err,
            SKID_STEER_BUCKET_DUMP_MIN,
            SKID_STEER_BUCKET_CURL_MAX,
          );
          this.autoLeveling = false;
        } else {
          this.bucket.bucketAngle = clamp(
            this.bucket.bucketAngle + Math.sign(err) * maxStep,
            SKID_STEER_BUCKET_DUMP_MIN,
            SKID_STEER_BUCKET_CURL_MAX,
          );
        }
      } else if (Math.abs(this.bucket.worldPitch) < BUCKET_LEVEL_DETENT) {
        // Gentle magnetic detent right near horizon-level so hitting flat grade feels effortless.
        const settle = clamp(-this.bucket.worldPitch, -0.35 * dt, 0.35 * dt);
        this.bucket.bucketAngle = clamp(
          this.bucket.bucketAngle + settle,
          SKID_STEER_BUCKET_DUMP_MIN,
          SKID_STEER_BUCKET_CURL_MAX,
        );
      }
    }

    // 2. Sample bucket ground contacts & feed hydraulic support into shared `BuggySuspension.auxContacts`.
    this.updateBucketKinematics();
    const loweringBoom = boomInput < -0.05 || this.bucket.boomAngle < prevBoom - 1e-4;
    this.syncBucketAuxContacts(loweringBoom);

    // 3. Step the shared 3D rigid-body vehicle, terrain contacts, wall impacts, and WheelTracks!
    const norm = this.normalizedCommandScratch;
    norm.throttle = command.throttle;
    norm.steer = command.steer;
    norm.brake = command.brake ?? 0;
    norm.handbrake = command.handbrake ?? 0;
    super.step(norm, dt, onRoll, onWallImpact);

    // 4. Refresh live bucket world pose & apply scoop terrain interaction (scoop / flatten / dump).
    this.updateBucketKinematics();
    if (dt > 0 && onBucketTerrain?.(this, command, dt)) {
      this.updateContacts(true, 0);
      this.syncBucketAuxContacts(loweringBoom);
      this.suspension.enforceBumpStops(this, this.spec.rideHeight);
      this.updateBucketKinematics();
    } else {
      this.syncBucketAuxContacts(loweringBoom);
    }

    // 5. Derive live belt scroll from actual left & right track station rolling speeds!
    const [fl, fr, rl, rr] = this.wheels;
    const yawRate = -this.suspension.wy;
    const leftSpeed =
      fl.grounded || rl.grounded
        ? (fl.rollingSpeed + rl.rollingSpeed) * 0.5
        : this.speed + yawRate * (SKID_STEER_TRACK_GAUGE * 0.5);
    const rightSpeed =
      fr.grounded || rr.grounded
        ? (fr.rollingSpeed + rr.rollingSpeed) * 0.5
        : this.speed - yawRate * (SKID_STEER_TRACK_GAUGE * 0.5);
    this.leftTrackSpeed = leftSpeed;
    this.rightTrackSpeed = rightSpeed;
    this.leftTrackScroll += leftSpeed * dt;
    this.rightTrackScroll += rightSpeed * dt;

    // 6. Report live hydraulic nose-lift & diesel hydrostatic telemetry.
    const auxLoad = this.suspension.auxLoad;
    this.bucket.liftLoad = auxLoad;
    this.bucket.supportingNose = auxLoad > 0.08;

    const hydraulicEffort = Math.abs(boomInput) * 0.45 + Math.abs(tiltInput) * 0.35 + auxLoad * 0.4;
    const driveEffort = clamp(
      Math.abs(this.speed) / MAX_DRIVE_SPEED + (Math.abs(yawRate) / MAX_YAW_RATE) * 0.6,
      0,
      1,
    );
    const loadRatio = clamp(Math.max(driveEffort, hydraulicEffort), 0, 1);
    const targetRpm = 950 + loadRatio * 1850;
    this.rpm += (targetRpm - this.rpm) * clamp(dt * 8, 0, 1);
    this.power = Math.round(loadRatio * 96);
    this.torque = Math.round(140 + loadRatio * 340);
  }

  private updateBucketKinematics(): void {
    const b = this.bucket;
    const hingeX = SKID_STEER_BOOM_PIVOT_X + Math.cos(b.boomAngle) * SKID_STEER_BOOM_LENGTH;
    const hingeY = SKID_STEER_BOOM_PIVOT_Y + Math.sin(b.boomAngle) * SKID_STEER_BOOM_LENGTH;
    const cosB = Math.cos(b.bucketAngle);
    const sinB = Math.sin(b.bucketAngle);
    const heelX = hingeX - sinB * SKID_STEER_BUCKET_BOTTOM_OFFSET;
    const heelY = hingeY + cosB * SKID_STEER_BUCKET_BOTTOM_OFFSET;
    const edgeX = heelX + cosB * SKID_STEER_BUCKET_DEPTH;
    const edgeY = heelY + sinB * SKID_STEER_BUCKET_DEPTH;

    b.hingeLocalX = hingeX;
    b.hingeLocalY = hingeY;
    b.heelLocalX = heelX;
    b.heelLocalY = heelY;
    b.edgeLocalX = edgeX;
    b.edgeLocalY = edgeY;

    this.rotateLocalToWorld(hingeX, hingeY, 0, this.bucketVecScratch);
    b.hingeWorldX = this.chassis.x + this.bucketVecScratch.x;
    b.hingeWorldY = this.chassis.y + this.bucketVecScratch.y;
    b.hingeWorldZ = this.chassis.z + this.bucketVecScratch.z;

    this.rotateLocalToWorld(edgeX, edgeY, 0, this.bucketVecScratch);
    b.edgeWorldX = this.chassis.x + this.bucketVecScratch.x;
    b.edgeWorldY = this.chassis.y + this.bucketVecScratch.y;
    b.edgeWorldZ = this.chassis.z + this.bucketVecScratch.z;

    this.rotateLocalToWorld(heelX, heelY, 0, this.bucketVecScratch);
    b.heelWorldX = this.chassis.x + this.bucketVecScratch.x;
    b.heelWorldY = this.chassis.y + this.bucketVecScratch.y;
    b.heelWorldZ = this.chassis.z + this.bucketVecScratch.z;

    // World-space floor pitch: asin of unit (edge - heel).y.
    const floorDx = b.edgeWorldX - b.heelWorldX;
    const floorDy = b.edgeWorldY - b.heelWorldY;
    const floorDz = b.edgeWorldZ - b.heelWorldZ;
    const floorLen = Math.hypot(floorDx, floorDy, floorDz);
    b.worldPitch = floorLen > 1e-6 ? Math.asin(clamp(floorDy / floorLen, -1, 1)) : b.bucketAngle;
  }

  /**
   * Sample terrain beneath the left & right halves of the loader scoop and populate
   * `this.suspension.auxContacts` so the shared 3D rigid-body solver naturally lifts the nose
   * when pressing the scoop down onto solid ground, bedrock, or an elevated ramp.
   *
   * Evaluates cutting edge and rear heel against their own world heights independently and filters
   * isolated 1-voxel clod spikes (2nd-highest of 4 samples per side) so single fallen dirt voxels
   * never jerk the skid-steer upward.
   */
  private syncBucketAuxContacts(loweringBoom: boolean): void {
    const b = this.bucket;
    const halfW = SKID_STEER_BUCKET_WIDTH * 0.44;
    const samplesPerSide = 4;

    let edgeLeftCount = 0;
    let edgeRightCount = 0;
    let edgeHardSum = 0;
    let edgeHits = 0;

    let heelLeftCount = 0;
    let heelRightCount = 0;
    let heelHardSum = 0;
    let heelHits = 0;

    for (let row = 0; row < 2; row += 1) {
      const lx = row === 0 ? b.edgeLocalX : b.heelLocalX;
      const ly = row === 0 ? b.edgeLocalY : b.heelLocalY;
      const rowWorldY = row === 0 ? b.edgeWorldY : b.heelWorldY;
      for (let side = 0; side < 2; side += 1) {
        const zStart = side === 0 ? -halfW : 2;
        const zEnd = side === 0 ? -2 : halfW;
        for (let i = 0; i < samplesPerSide; i += 1) {
          const lz = zStart + (i / (samplesPerSide - 1)) * (zEnd - zStart);
          this.rotateLocalToWorld(lx, ly, lz, this.bucketVecScratch);
          const ix = Math.floor(this.chassis.x + this.bucketVecScratch.x);
          const iz = Math.floor(this.chassis.z + this.bucketVecScratch.z);
          const cellY = findSupportSurfaceY(this.terrain, ix, iz);
          if (cellY < 0) continue;
          const topY = cellY + 1;
          const mat = this.terrain.get(ix, cellY, iz);
          if (mat === MaterialId.Empty || MATERIALS[mat].phase === "liquid") continue;
          const hardness = MATERIALS[mat].hardness;
          // On hard ground/ramps, ignore only ceilings high above the chassis. On soft soil,
          // clamp tall dirt walls above the cutting teeth instead of dropping the floor to -Infinity
          // so ground contact never vanishes and snaps back while digging.
          if (
            hardness >= HARDNESS_LIFT_THRESHOLD &&
            topY > Math.max(this.chassis.y + 4, rowWorldY + 14)
          ) {
            continue;
          }
          const effectiveTopY =
            hardness >= HARDNESS_LIFT_THRESHOLD ? topY : Math.min(topY, rowWorldY + 3.5);

          if (row === 0) {
            if (side === 0) {
              this.edgeLeftSamples[edgeLeftCount] = effectiveTopY;
              edgeLeftCount += 1;
            } else {
              this.edgeRightSamples[edgeRightCount] = effectiveTopY;
              edgeRightCount += 1;
            }
            if (effectiveTopY >= rowWorldY - 1.5) {
              edgeHardSum += hardness;
              edgeHits += 1;
            }
          } else {
            if (side === 0) {
              this.heelLeftSamples[heelLeftCount] = effectiveTopY;
              heelLeftCount += 1;
            } else {
              this.heelRightSamples[heelRightCount] = effectiveTopY;
              heelRightCount += 1;
            }
            if (effectiveTopY >= rowWorldY - 1.5) {
              heelHardSum += hardness;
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

    // Choose whichever contact line (cutting edge vs rear heel) has the deeper actual terrain
    // penetration relative to its own world elevation (falling back to the lower line in air).
    const edgeMax = Math.max(edgeLeftMax, edgeRightMax);
    const heelMax = Math.max(heelLeftMax, heelRightMax);
    const edgePen = Number.isFinite(edgeMax) ? edgeMax - b.edgeWorldY : Number.NEGATIVE_INFINITY;
    const heelPen = Number.isFinite(heelMax) ? heelMax - b.heelWorldY : Number.NEGATIVE_INFINITY;
    const useEdge =
      edgePen > heelPen + 0.05 || (edgePen === heelPen && b.edgeLocalY <= b.heelLocalY);

    const supportLocalX = useEdge ? b.edgeLocalX : b.heelLocalX;
    const supportLocalY = useEdge ? b.edgeLocalY : b.heelLocalY;
    const leftMax = useEdge ? edgeLeftMax : heelLeftMax;
    const rightMax = useEdge ? edgeRightMax : heelRightMax;
    const overallMax = useEdge ? edgeMax : heelMax;
    const hardSum = useEdge ? edgeHardSum : heelHardSum;
    const hitCount = useEdge ? edgeHits : heelHits;

    b.groundY = overallMax;
    b.groundHardness = hitCount > 0 ? hardSum / hitCount : 0;

    // Continuous normalized hydraulic compliance in `[0, 1]` (zero binary switches!):
    // - On hard ground / stone / ramps (`hardness >= 0.65`), full solid hydraulic support (`1.0`).
    // - On soft soil, smoothly ramps reaction only when pushed below track grade or actively
    //   pressing the boom down — so scooping at grade slices smoothly with zero chatter!
    const depthBelowTracks = -SKID_STEER_RIDE_HEIGHT - supportLocalY;
    let stiffness = 0;
    if (Number.isFinite(overallMax)) {
      if (b.groundHardness >= HARDNESS_LIFT_THRESHOLD) {
        stiffness = 1.0;
      } else {
        const pushBlend = clamp((depthBelowTracks - 0.8) / 2.6, 0, 1);
        const pressBoost = loweringBoom ? clamp((depthBelowTracks + 0.6) / 2.2, 0, 0.75) : 0;
        const soilFirmness = 0.5 + b.groundHardness * 0.5;
        stiffness = clamp(Math.max(pushBlend * 0.9, pressBoost) * soilFirmness, 0, 0.9);
      }
    }
    const canLift = stiffness > 0.04;

    const [auxL, auxR] = this.suspension.auxContacts;
    const zContact = SKID_STEER_BUCKET_WIDTH * 0.34;
    auxL.localX = supportLocalX;
    auxL.localY = supportLocalY;
    auxL.localZ = -zContact;
    auxL.groundY = leftMax;
    auxL.active = canLift && Number.isFinite(leftMax);
    auxL.stiffnessScale = stiffness;

    auxR.localX = supportLocalX;
    auxR.localY = supportLocalY;
    auxR.localZ = zContact;
    auxR.groundY = rightMax;
    auxR.active = canLift && Number.isFinite(rightMax);
    auxR.stiffnessScale = stiffness;
  }

  private refreshCargoColor(): void {
    const count = this.bucket.cargoCount;
    if (count > 0) {
      this.bucket.cargoColorR = this.cargoColorSumR / count;
      this.bucket.cargoColorG = this.cargoColorSumG / count;
      this.bucket.cargoColorB = this.cargoColorSumB / count;
    } else {
      this.bucket.cargoColorR = 130;
      this.bucket.cargoColorG = 100;
      this.bucket.cargoColorB = 72;
    }
  }
}

/**
 * Return the 2nd-highest terrain surface across `count` samples (or the sole sample if `count === 1`),
 * ignoring isolated 1-voxel dirt clods/spikes while tracking flat ground and ramps accurately.
 */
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
 * Precompute the maximum discrete voxel stack height at every `(gx, gz)` cell inside the steel
 * loader scoop, matching the rear wall height, angled side cheek plates, and a natural front-lip taper.
 */
function buildBucketCargoMaxHeights(): Uint8Array {
  const maxHeights = new Uint8Array(SKID_STEER_CARGO_GRID_X * SKID_STEER_CARGO_GRID_Z);
  const halfZ = (SKID_STEER_CARGO_GRID_Z - 1) * 0.5;
  for (let gx = 0; gx < SKID_STEER_CARGO_GRID_X; gx += 1) {
    // Taper down smoothly toward the open front lip (`gx = 9..11`) so voxels never hover over the teeth.
    const depthProfile =
      gx <= 5 ? 9.2 : gx <= 7 ? 8.2 : gx === 8 ? 7.0 : gx === 9 ? 5.2 : gx === 10 ? 3.5 : 2.0;
    for (let gz = 0; gz < SKID_STEER_CARGO_GRID_Z; gz += 1) {
      const nz = Math.abs(gz - halfZ) / halfZ; // 0 at center, 1 at side cheek plates
      const crown = Math.max(1, Math.round(depthProfile - nz * nz * 1.8));
      maxHeights[gx * SKID_STEER_CARGO_GRID_Z + gz] = crown;
    }
  }
  return maxHeights;
}
