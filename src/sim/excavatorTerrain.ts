import {
  EXCAVATOR_BUCKET_EDGE_X,
  EXCAVATOR_BUCKET_FLOOR_Y,
  EXCAVATOR_BUCKET_WIDTH,
  type Excavator,
  type ExcavatorCargoVoxel,
  type ExcavatorCommand,
  type ExcavatorTerrainHandler,
} from "./excavator.ts";
import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import type { DirectionalDebrisFlushStats } from "./voxelDebris.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

/** Minimal structural world contract required by {@link ExcavatorTerrain}. */
export type ExcavatorTerrainWorld = Pick<
  VoxelWorld,
  | "width"
  | "height"
  | "depth"
  | "inBounds"
  | "get"
  | "getShade"
  | "getSurfaceY"
  | "set"
  | "compactVoxel"
  | "placeDebrisVoxel"
  | "beginDirectionalDebrisBatch"
  | "addDirectionalDebrisVoxel"
  | "flushDirectionalDebrisBatch"
  | "collapseOverhangsInBounds"
  | "nextInt"
> & {
  setSolidBlocker?: VoxelWorld["setSolidBlocker"];
};

/**
 * Bucket 3D OBB bounds in bucket-local voxels tightly inset within the visual steel plates of
 * `excavatorBucketGeometry()` so smooth Surface Nets terrain hugs the steel with zero air-gap
 * forcefield (origin = stick-tip hinge pin, `+bX` = curved back wall, `-bX` = cutting lip & teeth,
 * `+bY` = out of open mouth, `-bY` = curved bottom floor).
 */
const BOX_MIN_X = EXCAVATOR_BUCKET_EDGE_X;
const BOX_MAX_X = 4.65;
const BOX_MIN_Y = EXCAVATOR_BUCKET_FLOOR_Y + 0.25;
const BOX_MAX_Y = -0.35;
const BOX_HALF_Z = EXCAVATOR_BUCKET_WIDTH * 0.5 - 0.35;
const BOX_CENTER_X = (BOX_MIN_X + BOX_MAX_X) * 0.5;
const BOX_CENTER_Y = (BOX_MIN_Y + BOX_MAX_Y) * 0.5;
const BOX_HALF_X = (BOX_MAX_X - BOX_MIN_X) * 0.5;
const BOX_HALF_Y = (BOX_MAX_Y - BOX_MIN_Y) * 0.5;

/** Solid steel shell plate bounds tightly matched inside `excavatorBucketGeometry()`. */
const SHELL_FLOOR_TOP_Y = EXCAVATOR_BUCKET_FLOOR_Y + 1.45;
const SHELL_FLOOR_MIN_X = -14.0;
const CHEEK_INNER_HALF_Z = BOX_HALF_Z - 1.35;
const CHEEK_MAX_Y = -1.4;

/** Open cutting mouth & teeth bounds in bucket-local voxels. */
const CUTTING_LIP_MAX_X = -10.5;
const FRONT_CLOD_ZONE_MAX_X = -8.5;
const MOUTH_MIN_Y = BOX_MIN_Y;
const MOUTH_MAX_Y = CHEEK_MAX_Y;

/** World-space gravity retention thresholds (`retainPitch = atan2(lipDir.y, bUp.y)`). */
const SPILL_EMPTY_PITCH = -0.55;
const SPILL_FULL_PITCH = 0.28;
const SPILL_OVER_BACK_START = 1.78;
const SPILL_OVER_BACK_EMPTY = 2.45;
const SCOOP_HYSTERESIS_PITCH = 0.08;
/** Minimum retention pitch where active digging/crowding still bites dirt into the bucket. */
const MIN_DIG_RETAIN_PITCH = -0.78;

const MAX_DUMP_VOXELS_PER_STEP = 34;
const MAX_MOUTH_CUTS_PER_STEP = 64;
const MAX_STEEL_CLEAR_PER_STEP = 320;
const MAX_LAYERS_PER_COLUMN = 4;
const MAX_SHELL_LAYERS_PER_COLUMN = 10;
const MIN_CONTACT_MOTION = 1.35;
const MAX_PUSH_CHAIN_LEN = 12;

/** Inner (cavity-facing) X surface of the curved steel back wall at height `bY`. */
function backWallInnerX(bY: number): number {
  const dy = bY + 6.8;
  return 3.1 - dy * dy * 0.036;
}

/** Outer (rear-facing) X surface of the curved steel back wall, inset inside the visual exterior. */
function backWallOuterX(bY: number): number {
  return backWallInnerX(bY) + 1.55;
}

/** Front edge `bX` of the steel side cheek plates (and floor/teeth below `bY = -11.5`) at height `bY`. */
function bucketFrontProfileX(bY: number): number {
  if (bY <= -11.5) {
    return SHELL_FLOOR_MIN_X;
  }
  const t = clamp((bY + 11.5) / 10.0, 0, 1);
  return -13.8 + t * 4.8;
}

/** True when bucket-local `(bX, bY, bZ)` intersects the solid steel plates of the backhoe bucket. */
function isInSteelShell(bX: number, bY: number, bZ: number): boolean {
  if (bY < BOX_MIN_Y || bY > BOX_MAX_Y || Math.abs(bZ) > BOX_HALF_Z) {
    return false;
  }
  if (bX > backWallOuterX(bY) || bX < BOX_MIN_X) {
    return false;
  }
  // 1. Solid steel bottom floor plate & cutting lip.
  if (bY <= SHELL_FLOOR_TOP_Y && bX >= SHELL_FLOOR_MIN_X) {
    return true;
  }
  // 2. Curved steel back wall.
  if (bX >= backWallInnerX(bY) && bY <= -0.5) {
    return true;
  }
  // 3. Left and right steel side cheek plates.
  if (Math.abs(bZ) >= CHEEK_INNER_HALF_Z && bY <= CHEEK_MAX_Y && bX >= bucketFrontProfileX(bY)) {
    return true;
  }
  return false;
}

/** True when bucket-local `(bX, bY, bZ)` lies inside the open hollow interior cavity. */
function isInHollowCavity(bX: number, bY: number, bZ: number): boolean {
  return (
    bY > SHELL_FLOOR_TOP_Y &&
    bY <= MOUTH_MAX_Y &&
    Math.abs(bZ) < CHEEK_INNER_HALF_Z &&
    bX >= bucketFrontProfileX(bY) &&
    bX < backWallInnerX(bY)
  );
}

/**
 * Geometric cargo retention capacity for the curved backhoe bucket at world-space retention
 * angle `retainPitch` (radians: `+` curled up holding dirt, `0` level, `-` tipped down dumping).
 */
export function excavatorRetentionCapacity(retainPitch: number, capacity: number): number {
  if (capacity <= 0 || retainPitch <= SPILL_EMPTY_PITCH || retainPitch >= SPILL_OVER_BACK_EMPTY) {
    return 0;
  }
  if (retainPitch >= SPILL_FULL_PITCH && retainPitch <= SPILL_OVER_BACK_START) {
    return capacity;
  }
  if (retainPitch > SPILL_OVER_BACK_START) {
    const t =
      (SPILL_OVER_BACK_EMPTY - retainPitch) / (SPILL_OVER_BACK_EMPTY - SPILL_OVER_BACK_START);
    return Math.round(clamp(t, 0, 1) * capacity);
  }
  const t = (retainPitch - SPILL_EMPTY_PITCH) / (SPILL_FULL_PITCH - SPILL_EMPTY_PITCH);
  const smooth = t * t * (3 - 2 * t);
  const frac = smooth * 0.3 + t * 0.7;
  return Math.round(clamp(frac, 0, 1) * capacity);
}

/**
 * Physical 3D backhoe bucket-terrain interaction for the tracked crawler excavator:
 * - Transforms candidate terrain voxels into the live 3D slewed/pitched bucket coordinate frame.
 * - Carves trenches and pits cleanly when the digging teeth / open mouth slice, crowd, stab, or
 *   curl through soft earth, grass, sand, clay, or snow, splitting volume between bucket cargo
 *   and tumbling breakout clods with 100% exact voxel conservation.
 * - Pours carried material naturally out of the teeth/mouth under gravity whenever uncurled.
 * - Displaces soft soil cleanly outside the solid steel back/cheeks when backfilling or side-sweeping.
 */
export class ExcavatorTerrain {
  private readonly world: ExcavatorTerrainWorld;
  private readonly cargoScratch: ExcavatorCargoVoxel = {
    material: MaterialId.Earth,
    shade: 0,
    localZ: 0,
  };
  private readonly bBack = { x: 1, y: 0, z: 0 };
  private readonly bUp = { x: 0, y: 1, z: 0 };
  private readonly bRight = { x: 0, y: 0, z: 1 };
  private readonly localScratch = { x: 0, y: 0, z: 0 };
  private readonly slabScratch = { min: 0, max: 0 };
  private readonly chainX = new Int16Array(MAX_PUSH_CHAIN_LEN + 2);
  private readonly chainZ = new Int16Array(MAX_PUSH_CHAIN_LEN + 2);
  private readonly batchConfigScratch = {
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    dirX: 1,
    dirZ: 0,
    backSpeedMin: 1,
    backSpeedMax: 4,
    liftSpeedMin: 0,
    liftSpeedMax: 2,
    lateralSpread: 2,
    rearOffsetMin: 0.15,
    rearOffsetMax: 1.0,
    liftOffsetMin: 0,
    liftOffsetMax: 0.5,
    escapeRadius: 0.8,
    dustSizeMin: 0.45,
    dustSizeMax: 1.05,
    dustAgeMin: 10,
    dustAgeMax: 22,
    maxDustCount: 5,
    clodBounceChance: 0.12,
    ejectaBounceChance: 0.08,
  };
  private readonly flushStatsScratch: DirectionalDebrisFlushStats = {
    launchedClods: 0,
    launchedClodVoxels: 0,
    launchedEjecta: 0,
    dustEmitted: 0,
  };

  private prevEdgeX = Number.NaN;
  private prevEdgeY = Number.NaN;
  private prevEdgeZ = Number.NaN;
  private prevHeelX = Number.NaN;
  private prevHeelY = Number.NaN;
  private prevHeelZ = Number.NaN;
  private activeExcavator: Excavator | null = null;
  private solidAabbMinX = 0;
  private solidAabbMaxX = -1;
  private solidAabbMinY = 0;
  private solidAabbMaxY = -1;
  private solidAabbMinZ = 0;
  private solidAabbMaxZ = -1;

  private readonly isCellBlockedByBucket = (x: number, y: number, z: number): boolean => {
    const excavator = this.activeExcavator;
    if (
      !excavator ||
      x < this.solidAabbMinX ||
      x > this.solidAabbMaxX ||
      y < this.solidAabbMinY ||
      y > this.solidAabbMaxY ||
      z < this.solidAabbMinZ ||
      z > this.solidAabbMaxZ
    ) {
      return false;
    }
    return this.isInsideSolidBucket(excavator, x, y, z);
  };

  readonly onStep: ExcavatorTerrainHandler = (excavator, command, dt) =>
    this.update(excavator, command, dt);

  constructor(world: ExcavatorTerrainWorld) {
    this.world = world;
  }

  dispose(): void {
    this.activeExcavator = null;
    this.world.setSolidBlocker?.(null);
  }

  update(excavator: Excavator, command: ExcavatorCommand, dt: number): boolean {
    this.activeExcavator = excavator;
    this.world.setSolidBlocker?.(this.isCellBlockedByBucket);
    this.refreshBucketFrame(excavator);

    const a = excavator.arm;
    const invDt = 1 / Math.max(dt, 1e-6);
    const hasPrev = Number.isFinite(this.prevEdgeX) && Number.isFinite(this.prevHeelX);
    const vEdgeX = hasPrev ? (a.edgeWorldX - this.prevEdgeX) * invDt : 0;
    const vEdgeY = hasPrev ? (a.edgeWorldY - this.prevEdgeY) * invDt : 0;
    const vEdgeZ = hasPrev ? (a.edgeWorldZ - this.prevEdgeZ) * invDt : 0;
    const vHeelX = hasPrev ? (a.heelWorldX - this.prevHeelX) * invDt : 0;
    const vHeelY = hasPrev ? (a.heelWorldY - this.prevHeelY) * invDt : 0;
    const vHeelZ = hasPrev ? (a.heelWorldZ - this.prevHeelZ) * invDt : 0;

    let mutated = false;
    const spillLimit = excavatorRetentionCapacity(a.retainPitch, a.cargoCapacity);
    const scoopLimit = excavatorRetentionCapacity(
      a.retainPitch - SCOOP_HYSTERESIS_PITCH,
      a.cargoCapacity,
    );

    // 1. Gravity pouring whenever held load exceeds current bucket orientation's retention limit.
    if (a.cargoCount > spillLimit) {
      if (this.spillExcessCargo(excavator, a.cargoCount - spillLimit, vEdgeX, vEdgeY, vEdgeZ)) {
        mutated = true;
      }
    }

    // 2. 3D geometric backhoe digging, trenching, and solid-steel backfilling/clearing.
    if (
      this.digAndClear3D(
        excavator,
        command,
        scoopLimit,
        vEdgeX,
        vEdgeY,
        vEdgeZ,
        vHeelX,
        vHeelY,
        vHeelZ,
      )
    ) {
      mutated = true;
    }

    this.prevEdgeX = a.edgeWorldX;
    this.prevEdgeY = a.edgeWorldY;
    this.prevEdgeZ = a.edgeWorldZ;
    this.prevHeelX = a.heelWorldX;
    this.prevHeelY = a.heelWorldY;
    this.prevHeelZ = a.heelWorldZ;
    return mutated;
  }

  /** Compute orthonormal world-space bucket axes `(bBack, bUp, bRight)` and tight world AABB. */
  private refreshBucketFrame(excavator: Excavator): void {
    const a = excavator.arm;
    const cosP = Math.cos(a.bucketPlaneAngle);
    const sinP = Math.sin(a.bucketPlaneAngle);

    // `+bX` (toward back wall) in house XY is `(cosP, sinP, 0)`.
    excavator.houseToChassis(cosP, sinP, 0, this.localScratch);
    excavator.rotateLocalToWorld(
      this.localScratch.x,
      this.localScratch.y,
      this.localScratch.z,
      this.bBack,
    );

    // `+bY` (out of open mouth) in house XY is `(-sinP, cosP, 0)`.
    excavator.houseToChassis(-sinP, cosP, 0, this.localScratch);
    excavator.rotateLocalToWorld(
      this.localScratch.x,
      this.localScratch.y,
      this.localScratch.z,
      this.bUp,
    );

    // `+bZ` (across bucket width) in house XYZ is `(0, 0, 1)`.
    excavator.houseToChassis(0, 0, 1, this.localScratch);
    excavator.rotateLocalToWorld(
      this.localScratch.x,
      this.localScratch.y,
      this.localScratch.z,
      this.bRight,
    );

    const wCX = a.hingeWorldX + BOX_CENTER_X * this.bBack.x + BOX_CENTER_Y * this.bUp.x;
    const wCY = a.hingeWorldY + BOX_CENTER_X * this.bBack.y + BOX_CENTER_Y * this.bUp.y;
    const wCZ = a.hingeWorldZ + BOX_CENTER_X * this.bBack.z + BOX_CENTER_Y * this.bUp.z;
    const extX =
      Math.abs(this.bBack.x) * BOX_HALF_X +
      Math.abs(this.bUp.x) * BOX_HALF_Y +
      Math.abs(this.bRight.x) * BOX_HALF_Z;
    const extY =
      Math.abs(this.bBack.y) * BOX_HALF_X +
      Math.abs(this.bUp.y) * BOX_HALF_Y +
      Math.abs(this.bRight.y) * BOX_HALF_Z;
    const extZ =
      Math.abs(this.bBack.z) * BOX_HALF_X +
      Math.abs(this.bUp.z) * BOX_HALF_Y +
      Math.abs(this.bRight.z) * BOX_HALF_Z;

    this.solidAabbMinX = Math.floor(wCX - extX);
    this.solidAabbMaxX = Math.floor(wCX + extX);
    this.solidAabbMinY = Math.floor(wCY - extY);
    this.solidAabbMaxY = Math.floor(wCY + extY);
    this.solidAabbMinZ = Math.floor(wCZ - extZ);
    this.solidAabbMaxZ = Math.floor(wCZ + extZ);
  }

  /** Pour `excess` cargo voxels out of the open cutting lip under gravity with exact conservation. */
  private spillExcessCargo(
    excavator: Excavator,
    excess: number,
    vEdgeX: number,
    vEdgeY: number,
    vEdgeZ: number,
  ): boolean {
    const a = excavator.arm;
    const tiltUrgency = clamp((0.2 - a.retainPitch) / 0.85, 0.16, 1);
    const excessUrgency = clamp(excess / 100, 0.25, 1);
    const maxPour = Math.max(
      1,
      Math.round(Math.max(tiltUrgency, excessUrgency * 0.7) * MAX_DUMP_VOXELS_PER_STEP),
    );
    const toDump = Math.min(a.cargoCount, excess, maxPour);
    if (toDump <= 0) {
      return false;
    }

    // Pour out along the lip direction (`-bBack`).
    const lipX = -this.bBack.x;
    const lipZ = -this.bBack.z;
    const lipHoriz = Math.hypot(lipX, lipZ);
    const dirX = lipHoriz > 1e-4 ? lipX / lipHoriz : Math.cos(excavator.chassis.heading);
    const dirZ = lipHoriz > 1e-4 ? lipZ / lipHoriz : Math.sin(excavator.chassis.heading);
    const edgeSpeed = Math.max(0, vEdgeX * dirX + vEdgeZ * dirZ);
    const pourSpeed = Math.max(2.6, edgeSpeed * 0.22 + 2.4 + tiltUrgency * 3.2);
    const halfSpan = EXCAVATOR_BUCKET_WIDTH * 0.4;

    const cfg = this.batchConfigScratch;
    cfg.contactX = a.edgeWorldX;
    cfg.contactY = clamp(a.edgeWorldY, 1, this.world.height - 2);
    cfg.contactZ = a.edgeWorldZ;
    cfg.dirX = dirX;
    cfg.dirZ = dirZ;
    cfg.backSpeedMin = pourSpeed * 0.25;
    cfg.backSpeedMax = pourSpeed;
    cfg.liftSpeedMin = clamp(vEdgeY * 0.25 - 7, -16, -1.5);
    cfg.liftSpeedMax = clamp(vEdgeY * 0.25 - 1.5, -10, 1.5);
    cfg.lateralSpread = 1.8;
    cfg.rearOffsetMin = 0.15;
    cfg.rearOffsetMax = 1.0;
    cfg.liftOffsetMin = -0.6;
    cfg.liftOffsetMax = 0.2;
    cfg.escapeRadius = 0.8;
    cfg.dustSizeMin = 0.55;
    cfg.dustSizeMax = 1.2;
    cfg.dustAgeMin = 12;
    cfg.dustAgeMax = 24;
    cfg.maxDustCount = 5;
    cfg.clodBounceChance = 0.12;
    cfg.ejectaBounceChance = 0.08;
    this.world.beginDirectionalDebrisBatch(cfg);

    let dumped = 0;
    let debrisAdded = 0;
    const lipMaxStackY = Math.floor(Math.max(a.edgeWorldY, a.hingeWorldY - 4));
    for (let i = 0; i < toDump; i += 1) {
      if (!excavator.popCargo(this.cargoScratch)) {
        break;
      }
      const jitterZ = ((this.world.nextInt(1000) / 999) * 2 - 1) * 1.4;
      const lz = clamp(this.cargoScratch.localZ + jitterZ, -halfSpan, halfSpan);
      // Spawn just past the cutting teeth (`bX = -17.4`, `bY = -11.5`) so dumped dirt drops cleanly.
      const wx = a.hingeWorldX - 17.4 * this.bBack.x - 11.5 * this.bUp.x + lz * this.bRight.x;
      const wy = a.hingeWorldY - 17.4 * this.bBack.y - 11.5 * this.bUp.y + lz * this.bRight.y;
      const wz = a.hingeWorldZ - 17.4 * this.bBack.z - 11.5 * this.bUp.z + lz * this.bRight.z;
      const sx = Math.floor(wx);
      const sz = Math.floor(wz);

      let released = false;
      if (this.world.inBounds(sx, 1, sz)) {
        const surfaceY = this.world.getSurfaceY(sx, sz);
        if (surfaceY <= lipMaxStackY + 2) {
          const sy = clamp(Math.max(Math.floor(wy), surfaceY + 1), 1, this.world.height - 1);
          if (
            this.world.addDirectionalDebrisVoxel(
              sx,
              sy,
              sz,
              this.cargoScratch.material,
              this.cargoScratch.shade,
            )
          ) {
            debrisAdded += 1;
            released = true;
          } else {
            const placeY = Math.max(0, surfaceY + 1);
            if (placeY <= lipMaxStackY + 2 && placeY < this.world.height) {
              released = this.world.placeDebrisVoxel(
                sx,
                placeY,
                sz,
                this.cargoScratch.material,
                this.cargoScratch.shade,
              );
            }
          }
        }
      }

      if (released) {
        dumped += 1;
      } else {
        excavator.pushCargo(
          this.cargoScratch.material,
          this.cargoScratch.shade,
          this.cargoScratch.localZ,
        );
        break;
      }
    }

    if (debrisAdded > 0) {
      this.world.flushDirectionalDebrisBatch(this.flushStatsScratch);
    }
    return dumped > 0;
  }

  /** Intersect the 3D backhoe bucket OBB with terrain columns to dig trenches or displace soil. */
  private digAndClear3D(
    excavator: Excavator,
    command: ExcavatorCommand,
    holdLimit: number,
    vEdgeX: number,
    vEdgeY: number,
    vEdgeZ: number,
    vHeelX: number,
    vHeelY: number,
    vHeelZ: number,
  ): boolean {
    const a = excavator.arm;
    const edgeSpeed = Math.hypot(vEdgeX, vEdgeY, vEdgeZ);
    const heelSpeed = Math.hypot(vHeelX, vHeelY, vHeelZ);
    const activeBoomPress = (command.excavatorBoom ?? 0) < -0.1;
    const activeBoomLift = (command.excavatorBoom ?? 0) > 0.1;
    const activeCrowdIn = (command.stick ?? 0) < -0.1;
    const activeExtendOut = (command.stick ?? 0) > 0.1;
    const activeCurlIn = (command.bucketTilt ?? 0) > 0.1;
    const activeCurlOut = (command.bucketTilt ?? 0) < -0.1;
    const activeSlew = Math.abs(command.slew ?? 0) > 0.1;
    const activeDrive =
      Math.abs(command.throttle) > 0.05 ||
      Math.abs(command.steer) > 0.05 ||
      Math.abs(excavator.speed) > 0.6;
    const hasOperatorInput =
      activeBoomPress ||
      activeBoomLift ||
      activeCrowdIn ||
      activeExtendOut ||
      activeCurlIn ||
      activeCurlOut ||
      activeSlew ||
      activeDrive;
    const hasActiveMotion =
      hasOperatorInput || edgeSpeed >= MIN_CONTACT_MOTION || heelSpeed >= MIN_CONTACT_MOTION;

    // Resting stationary bucket never chews, pushes, or creates a forcefield crater underneath itself.
    if (!hasActiveMotion) {
      a.digLoad = 0;
      return false;
    }

    // Decompose cutting-teeth velocity in bucket-local coordinates (`lipDir = -bBack`).
    const vToothSlice = -(vEdgeX * this.bBack.x + vEdgeY * this.bBack.y + vEdgeZ * this.bBack.z);
    const vToothUp = vEdgeX * this.bUp.x + vEdgeY * this.bUp.y + vEdgeZ * this.bUp.z;

    // Active digging / scooping conditions:
    // 1) Teeth slicing in their cutting direction (crowding stick in, curling bucket, or driving back).
    const slicingEarth =
      hasActiveMotion &&
      (vToothSlice > 0.7 || activeCrowdIn) &&
      a.retainPitch >= MIN_DIG_RETAIN_PITCH &&
      a.retainPitch <= 1.7;
    // 2) Breakout curl: teeth sweeping upward into the open cavity.
    const curlingEarth =
      hasActiveMotion &&
      (activeCurlIn || vToothUp > 0.9) &&
      a.retainPitch >= MIN_DIG_RETAIN_PITCH &&
      a.retainPitch <= 1.75;
    // 3) Plunging / stabbing teeth downward into ground with boom press.
    const plungingTeeth =
      activeBoomPress &&
      vEdgeY < -0.5 &&
      a.retainPitch >= MIN_DIG_RETAIN_PITCH &&
      a.retainPitch <= 1.4;
    // 4) Lifting a buried cavity up out of a trench.
    const liftingLoad =
      hasActiveMotion &&
      activeBoomLift &&
      vEdgeY > 0.6 &&
      a.retainPitch >= -0.25 &&
      a.retainPitch <= 1.7;

    const mouthCanIngest = slicingEarth || curlingEarth || plungingTeeth || liftingLoad;

    const minIX = Math.max(0, this.solidAabbMinX);
    const maxIX = Math.min(this.world.width - 1, this.solidAabbMaxX);
    const minIZ = Math.max(0, this.solidAabbMinZ);
    const maxIZ = Math.min(this.world.depth - 1, this.solidAabbMaxZ);
    if (minIX > maxIX || minIZ > maxIZ) {
      a.digLoad = 0;
      return false;
    }

    const avgVx = (vEdgeX + vHeelX) * 0.5;
    const avgVz = (vEdgeZ + vHeelZ) * 0.5;
    const avgHoriz = Math.hypot(avgVx, avgVz);
    const pushDirX = avgHoriz > 0.4 ? avgVx / avgHoriz : -this.bBack.x;
    const pushDirZ = avgHoriz > 0.4 ? avgVz / avgHoriz : -this.bBack.z;
    const pushLen = Math.hypot(pushDirX, pushDirZ);
    const normPushX = pushLen > 1e-4 ? pushDirX / pushLen : 1;
    const normPushZ = pushLen > 1e-4 ? pushDirZ / pushLen : 0;

    const xForward = normPushX >= 0;
    const zForward = normPushZ >= 0;
    const xStart = xForward ? maxIX : minIX;
    const xStep = xForward ? -1 : 1;
    const zStart = zForward ? maxIZ : minIZ;
    const zStep = zForward ? -1 : 1;

    const maxMouthCuts = hasActiveMotion ? MAX_MOUTH_CUTS_PER_STEP : 0;
    const maxShellClear = MAX_STEEL_CLEAR_PER_STEP;

    let mouthCuts = 0;
    let shellClears = 0;
    let cutHardnessSum = 0;
    let clodBatchStarted = false;
    let clodCount = 0;

    let minCutX = this.world.width;
    let maxCutX = -1;
    let minCutY = this.world.height;
    let maxCutY = -1;
    let minCutZ = this.world.depth;
    let maxCutZ = -1;

    for (
      let ix = xStart;
      (xForward ? ix >= minIX : ix <= maxIX) &&
      (mouthCuts < maxMouthCuts || shellClears < maxShellClear);
      ix += xStep
    ) {
      const dx = ix + 0.5 - a.hingeWorldX;
      for (
        let iz = zStart;
        (zForward ? iz >= minIZ : iz <= maxIZ) &&
        (mouthCuts < maxMouthCuts || shellClears < maxShellClear);
        iz += zStep
      ) {
        const topY = this.world.getSurfaceY(ix, iz);
        if (topY < 1 || topY < this.solidAabbMinY) continue;

        const dz = iz + 0.5 - a.hingeWorldZ;
        const x0 = dx * this.bBack.x + dz * this.bBack.z;
        const y0 = dx * this.bUp.x + dz * this.bUp.z;
        const z0 = dx * this.bRight.x + dz * this.bRight.z;

        this.slabScratch.min = Number.NEGATIVE_INFINITY;
        this.slabScratch.max = Number.POSITIVE_INFINITY;
        if (
          !this.intersectSlab(x0, this.bBack.y, BOX_MIN_X, BOX_MAX_X) ||
          !this.intersectSlab(y0, this.bUp.y, BOX_MIN_Y, BOX_MAX_Y) ||
          !this.intersectSlab(z0, this.bRight.y, -BOX_HALF_Z, BOX_HALF_Z)
        ) {
          continue;
        }

        const yLo = Math.max(1, Math.ceil(a.hingeWorldY + this.slabScratch.min - 0.5));
        const yHi = Math.min(topY, Math.floor(a.hingeWorldY + this.slabScratch.max - 0.5));
        if (yLo > yHi) continue;

        let colMoved = 0;
        for (let y = yHi; y >= yLo && colMoved < MAX_SHELL_LAYERS_PER_COLUMN; y -= 1) {
          const mat = this.world.get(ix, y, iz);
          if (mat === MaterialId.Empty || MATERIALS[mat].phase === "liquid") continue;
          const spec = MATERIALS[mat];
          // Bedrock & unyielding stone cannot be excavated (boom pushes off them via auxContacts).
          if (spec.hardness >= UNYIELDING_HARDNESS || spec.hardness >= 0.85) {
            break;
          }

          const dy = y + 0.5 - a.hingeWorldY;
          const bX = x0 + dy * this.bBack.y;
          const bY = y0 + dy * this.bUp.y;
          const bZ = z0 + dy * this.bRight.y;

          const inHollow = isInHollowCavity(bX, bY, bZ);
          const inSteel = isInSteelShell(bX, bY, bZ);
          const inCuttingEdge =
            bX >= BOX_MIN_X &&
            bX <= CUTTING_LIP_MAX_X &&
            bY >= MOUTH_MIN_Y &&
            bY <= SHELL_FLOOR_TOP_Y + 1.4 &&
            Math.abs(bZ) < CHEEK_INNER_HALF_Z + 0.4;

          const canMouthCut =
            mouthCanIngest &&
            colMoved < MAX_LAYERS_PER_COLUMN &&
            (inHollow || inCuttingEdge) &&
            (a.cargoCount < holdLimit || inCuttingEdge);
          const inClosedShell = !canMouthCut && (inSteel || excavator.hasCargoAt(bX, bY, bZ));

          if (canMouthCut) {
            if (mouthCuts >= maxMouthCuts && (!inSteel || shellClears >= maxShellClear)) {
              continue;
            }
          } else if (inClosedShell) {
            if (shellClears >= maxShellClear) continue;
          } else {
            continue;
          }

          const handleAsOpenMouth = canMouthCut && mouthCuts < maxMouthCuts;
          const shade = this.world.getShade(ix, y, iz);
          let moved = false;

          if (handleAsOpenMouth && a.cargoCount < holdLimit) {
            const deepInterior =
              bX > FRONT_CLOD_ZONE_MAX_X && Math.abs(bZ) <= CHEEK_INNER_HALF_Z - 0.8;
            const captureChance = deepInterior ? 100 : 88;
            if (captureChance >= 100 || this.world.nextInt(100) < captureChance) {
              moved = excavator.pushCargo(mat, shade, bZ);
            }
          }

          // Sheared breakout clods at the cutting teeth or pushed spoil when bucket is full / sweeping.
          if (!moved && (handleAsOpenMouth || clodCount < 4) && edgeSpeed >= 1.0) {
            const spawnX = clamp(Math.round(ix + normPushX * 2.4), 0, this.world.width - 1);
            const spawnZ = clamp(Math.round(iz + normPushZ * 2.4), 0, this.world.depth - 1);
            const spawnSurf = this.world.getSurfaceY(spawnX, spawnZ);
            const launchY = Math.min(
              this.world.height - 1,
              Math.max(y + 1, Math.min(spawnSurf + 1, y + 3)),
            );
            if (!clodBatchStarted) {
              clodBatchStarted = true;
              const launchSpeed = Math.max(4.5, Math.min(18, edgeSpeed * 0.25 + 4.0));
              const cfg = this.batchConfigScratch;
              cfg.contactX = a.edgeWorldX;
              cfg.contactY = clamp(a.edgeWorldY, 1, this.world.height - 2);
              cfg.contactZ = a.edgeWorldZ;
              cfg.dirX = normPushX;
              cfg.dirZ = normPushZ;
              cfg.backSpeedMin = launchSpeed * 0.4;
              cfg.backSpeedMax = launchSpeed;
              cfg.liftSpeedMin = 2.5;
              cfg.liftSpeedMax = 7.5;
              cfg.lateralSpread = 3.8;
              cfg.rearOffsetMin = 0.2;
              cfg.rearOffsetMax = 1.4;
              cfg.liftOffsetMin = 0.2;
              cfg.liftOffsetMax = 0.9;
              cfg.escapeRadius = 0.8;
              cfg.dustSizeMin = 0.45;
              cfg.dustSizeMax = 1.05;
              cfg.dustAgeMin = 10;
              cfg.dustAgeMax = 22;
              cfg.maxDustCount = 5;
              cfg.clodBounceChance = 0.14;
              cfg.ejectaBounceChance = 0.1;
              this.world.beginDirectionalDebrisBatch(cfg);
            }
            if (this.world.addDirectionalDebrisVoxel(spawnX, launchY, spawnZ, mat, shade)) {
              clodCount += 1;
              moved = true;
            }
          }

          // Compact loose snow/sand underfoot when gently pressing down before displacing.
          if (!moved && inClosedShell && activeBoomPress && this.world.compactVoxel(ix, y, iz)) {
            shellClears += 1;
            colMoved += 1;
            cutHardnessSum += spec.hardness * 0.4;
            continue;
          }

          // Chain-push / displace soft dirt cleanly outside the solid steel shell (backfilling / sweeping).
          if (!moved && inClosedShell) {
            moved = this.tryPushOrDisplace(excavator, ix, y, iz, normPushX, normPushZ, mat, shade);
          }

          if (!moved && inSteel && handleAsOpenMouth && a.cargoCount < holdLimit) {
            moved = excavator.pushCargo(mat, shade, bZ);
          }

          if (moved) {
            this.world.set(ix, y, iz, MaterialId.Empty);
            colMoved += 1;
            if (handleAsOpenMouth) {
              mouthCuts += 1;
              cutHardnessSum += spec.hardness;
            } else {
              shellClears += 1;
              cutHardnessSum += spec.hardness * 0.65;
            }
            if (ix < minCutX) minCutX = ix;
            if (ix > maxCutX) maxCutX = ix;
            if (y < minCutY) minCutY = y;
            if (y > maxCutY) maxCutY = y;
            if (iz < minCutZ) minCutZ = iz;
            if (iz > maxCutZ) maxCutZ = iz;
          }
        }
      }
    }

    if (clodBatchStarted && clodCount > 0) {
      this.world.flushDirectionalDebrisBatch(this.flushStatsScratch);
    }
    if (maxCutX >= minCutX) {
      const margin = mouthCuts + shellClears >= 8 ? 1 : 0;
      this.world.collapseOverhangsInBounds(
        minCutX - margin,
        maxCutX + margin,
        Math.max(1, minCutY - 1),
        maxCutY + 2,
        minCutZ - margin,
        maxCutZ + margin,
      );
    }

    a.digLoad = clamp(cutHardnessSum / 26, 0, 1);
    if (cutHardnessSum > 4 && Math.abs(excavator.speed) > 0.5) {
      excavator.applyDigResistance(
        clamp((cutHardnessSum - 4) * 0.005, 0, 0.14),
        clamp((cutHardnessSum - 4) * 0.004, 0, 0.1),
      );
    }

    return mouthCuts + shellClears > 0;
  }

  /** Narrow `this.slabScratch` to the `dy` interval satisfying `lo <= v0 + dy * slope <= hi`. */
  private intersectSlab(v0: number, slope: number, lo: number, hi: number): boolean {
    if (Math.abs(slope) < 1e-6) {
      return v0 >= lo && v0 <= hi;
    }
    const inv = 1 / slope;
    let t1 = (lo - v0) * inv;
    let t2 = (hi - v0) * inv;
    if (t1 > t2) {
      const tmp = t1;
      t1 = t2;
      t2 = tmp;
    }
    if (t1 > this.slabScratch.min) this.slabScratch.min = t1;
    if (t2 < this.slabScratch.max) this.slabScratch.max = t2;
    return this.slabScratch.min <= this.slabScratch.max;
  }

  /** Test whether voxel center `(x + 0.5, y + 0.5, z + 0.5)` intersects solid steel or cargo. */
  private isInsideSolidBucket(excavator: Excavator, x: number, y: number, z: number): boolean {
    const a = excavator.arm;
    const rdx = x + 0.5 - a.hingeWorldX;
    const rdy = y + 0.5 - a.hingeWorldY;
    const rdz = z + 0.5 - a.hingeWorldZ;
    const bX = rdx * this.bBack.x + rdy * this.bBack.y + rdz * this.bBack.z;
    const bY = rdx * this.bUp.x + rdy * this.bUp.y + rdz * this.bUp.z;
    const bZ = rdx * this.bRight.x + rdy * this.bRight.y + rdz * this.bRight.z;
    return isInSteelShell(bX, bY, bZ) || excavator.hasCargoAt(bX, bY, bZ);
  }

  /** Chain-push or displace a soft voxel cleanly outside the moving steel bucket shell. */
  private tryPushOrDisplace(
    excavator: Excavator,
    ix: number,
    y: number,
    iz: number,
    pushDirX: number,
    pushDirZ: number,
    mat: MaterialId,
    shade: number,
  ): boolean {
    let startDist = 1;
    let fx = ix;
    let fz = iz;
    let foundOutside = false;
    for (let step = 1; step <= 16; step += 1) {
      const cx = Math.round(ix + pushDirX * step);
      const cz = Math.round(iz + pushDirZ * step);
      if (cx === fx && cz === fz) continue;
      fx = cx;
      fz = cz;
      if (!this.world.inBounds(fx, y, fz)) {
        return false;
      }
      if (!this.isInsideSolidBucket(excavator, fx, y, fz)) {
        startDist = step;
        foundOutside = true;
        break;
      }
    }
    if (!foundOutside) {
      return false;
    }

    // Attempt short horizontal granular chain push at height `y`.
    let chainLen = 0;
    let prevX = ix;
    let prevZ = iz;
    let foundEmpty = false;
    let emptyX = fx;
    let emptyZ = fz;
    for (let step = startDist; step <= startDist + MAX_PUSH_CHAIN_LEN * 2; step += 1) {
      const nx = Math.round(ix + pushDirX * step);
      const nz = Math.round(iz + pushDirZ * step);
      if (nx === prevX && nz === prevZ) continue;
      prevX = nx;
      prevZ = nz;
      if (!this.world.inBounds(nx, y, nz)) break;
      const cellMat = this.world.get(nx, y, nz);
      if (cellMat === MaterialId.Empty) {
        emptyX = nx;
        emptyZ = nz;
        foundEmpty = true;
        break;
      }
      const cellSpec = MATERIALS[cellMat];
      if (
        cellSpec.phase === "liquid" ||
        cellSpec.hardness >= UNYIELDING_HARDNESS ||
        cellSpec.hardness >= 0.85 ||
        chainLen >= MAX_PUSH_CHAIN_LEN
      ) {
        break;
      }
      this.chainX[chainLen] = nx;
      this.chainZ[chainLen] = nz;
      chainLen += 1;
    }

    if (foundEmpty) {
      const frontDropY = Math.min(y, Math.max(1, this.world.getSurfaceY(emptyX, emptyZ) + 1));
      let dstX = emptyX;
      let dstY = frontDropY;
      let dstZ = emptyZ;
      for (let m = chainLen - 1; m >= 0; m -= 1) {
        const srcX = this.chainX[m] ?? 0;
        const srcZ = this.chainZ[m] ?? 0;
        const srcMat = this.world.get(srcX, y, srcZ);
        const srcShade = this.world.getShade(srcX, y, srcZ);
        if (!this.world.placeDebrisVoxel(dstX, dstY, dstZ, srcMat, srcShade)) {
          return false;
        }
        this.world.set(srcX, y, srcZ, MaterialId.Empty);
        dstX = srcX;
        dstY = y;
        dstZ = srcZ;
      }
      return this.world.placeDebrisVoxel(dstX, dstY, dstZ, mat, shade);
    }

    // Fallback: heave displaced soil onto the crest right outside the bucket face.
    const maxHeapY = Math.min(this.world.height - 2, y + 6);
    for (let dist = 0; dist <= 5; dist += 1) {
      const tx = Math.round(fx + pushDirX * dist);
      const tz = Math.round(fz + pushDirZ * dist);
      if (!this.world.inBounds(tx, 1, tz)) continue;
      const topY = this.world.getSurfaceY(tx, tz);
      const placeY = Math.max(y + 1, topY + 1);
      if (placeY > maxHeapY || this.isInsideSolidBucket(excavator, tx, placeY, tz)) continue;
      if (this.world.placeDebrisVoxel(tx, placeY, tz, mat, shade)) {
        return true;
      }
    }
    return false;
  }
}
