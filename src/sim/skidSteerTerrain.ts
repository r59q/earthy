import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import {
  SKID_STEER_BUCKET_BOTTOM_OFFSET,
  SKID_STEER_BUCKET_DEPTH,
  SKID_STEER_BUCKET_WIDTH,
  type SkidSteer,
  type SkidSteerCargoVoxel,
  type SkidSteerCommand,
  type SkidSteerTerrainHandler,
} from "./skidSteer.ts";
import type { DirectionalDebrisFlushStats } from "./voxelDebris.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

/** Minimal structural world contract required by {@link SkidSteerTerrain}. */
export type SkidSteerTerrainWorld = Pick<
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
  readonly terrainRevision?: number;
  setSolidBlocker?: VoxelWorld["setSolidBlocker"];
};

/** Bucket 3D OBB bounds in bucket-local voxels (origin = quick-tach hinge, +X = floor -> teeth, +Y = floor normal). */
const BOX_MIN_X = -1.6;
const BOX_MAX_X = SKID_STEER_BUCKET_DEPTH + 3.6;
const BOX_MIN_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET - 0.35;
const BOX_MAX_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 13.6;
const BOX_HALF_Z = SKID_STEER_BUCKET_WIDTH * 0.5;
const BOX_CENTER_X = (BOX_MIN_X + BOX_MAX_X) * 0.5;
const BOX_CENTER_Y = (BOX_MIN_Y + BOX_MAX_Y) * 0.5;
const BOX_HALF_X = (BOX_MAX_X - BOX_MIN_X) * 0.5;
const BOX_HALF_Y = (BOX_MAX_Y - BOX_MIN_Y) * 0.5;

/** Solid steel shell plate bounds matching `skidSteerBucketGeometry()` with anti-tunnel thickness. */
const SHELL_FLOOR_TOP_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 1.6;
const SHELL_FLOOR_MAX_X = SKID_STEER_BUCKET_DEPTH + 2.1;
const CHEEK_INNER_HALF_Z = BOX_HALF_Z - 2.0;
const CHEEK_MAX_Y = 7.2;

/** Open cutting mouth & hollow scoop interior bounds in bucket-local voxels. */
const CUTTING_LIP_MIN_X = 13.0;
const FRONT_CLOD_ZONE_MIN_X = 10.5;
const MOUTH_MIN_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 0.05;
const MOUTH_MAX_Y = CHEEK_MAX_Y;

/** World-space floor pitch bounds (radians) governing continuous gravity retention & spilling. */
const SPILL_EMPTY_PITCH = -0.58;
const SPILL_FULL_PITCH = 0.32;
/** Pitch margin (radians) between scoop intake cap and gravity spill threshold to prevent scoop<->spill oscillation. */
const SCOOP_HYSTERESIS_PITCH = 0.1;
/** Minimum world-space floor pitch (~-20.6°) to ingest dirt into cargo; steeper downward tilts act purely as a dozer/scraper blade. */
const MIN_FORWARD_SLICE_PITCH = -0.36;
/** Maximum world-space upward pitch (~32°) at which forward travel slices with the cutting edge instead of riding the underside belly. */
const MAX_FORWARD_SLICE_PITCH = 0.56;

/** Maximum cargo voxels poured from the front lip in a single tick at steep forward tilt. */
const MAX_DUMP_VOXELS_PER_STEP = 28;
/** Per-tick excavation & pushing budgets separating open cutting-mouth carving from steel anti-penetration. */
const MAX_MOUTH_CUTS_PER_STEP = 44;
const MAX_PUSH_VOXELS_PER_STEP = 420;
const MAX_STEEL_CLEAR_PER_STEP = 600;
/** Maximum horizontal voxel chain length shoved as a cohesive granular block before passive upward shear. */
const MAX_PUSH_CHAIN_LEN = 16;
/** Minimum horizontal travel speed (voxels/s) required to eject bow-wave / scraped clods ahead of the bucket. */
const MIN_CLOD_TRANSLATION_SPEED = 1.8;
/** Maximum vertical layers shaved off a single column per tick during mouth carving vs steel-shell clearing. */
const MAX_LAYERS_PER_COLUMN = 3;
const MAX_PUSH_LAYERS_PER_COLUMN = 14;
/** Minimum bucket edge/heel speed (voxels/s) required to actively excavate or scrape terrain. */
const MIN_CONTACT_MOTION = 0.9;
/** Free breakout displacement budget per tick before hydrostatic drive feels heavy digging drag. */
const PUSH_FREE_HARDNESS = 5.5;
/** Carving drag scale per unit of excess excavated material hardness in a single tick. */
const CARVE_DRAG_PER_HARDNESS = 0.0044;
const MAX_CARVE_DRAG = 0.095;
/** Overburden voxel count representing a heavy buried mound above the bucket floor (`overburdenLoad = 1`). */
const OVERBURDEN_FULL_VOXELS = 420;
/** Overburden voxel count for full squeeze-anchoring when combined with solid subsoil underneath. */
const ANCHOR_FULL_VOXELS = 360;
/** Subsoil support column count under the steel floor for full squeeze-anchoring. */
const ANCHOR_FULL_SUBSOIL_COLS = 110;

interface FloorDisplaceOffset {
  readonly ox: number;
  readonly oz: number;
  readonly distPenalty: number;
}

/** 5×5 neighborhood offsets sorted by ascending Euclidean distance from `(0, 0)` for fast early-exit. */
const FLOOR_DISPLACE_OFFSETS: readonly FloorDisplaceOffset[] = (() => {
  const list: FloorDisplaceOffset[] = [];
  for (let ox = -2; ox <= 2; ox += 1) {
    for (let oz = -2; oz <= 2; oz += 1) {
      list.push({ ox, oz, distPenalty: Math.hypot(ox, oz) * 0.18 });
    }
  }
  list.sort((a, b) => a.distPenalty - b.distPenalty || a.ox - b.ox || a.oz - b.oz);
  return list;
})();

/**
 * Inner (cavity-facing) X surface of the angled steel back wall & upper spill guard at height `bY`,
 * matching `skidSteerBucketGeometry()`.
 */
function backWallInnerX(bY: number): number {
  if (bY >= 7.8) {
    // Upper yellow spill guard lip tilts slightly forward over the back wall (`bY ∈ [7.8, 10.4]`).
    return 2.2;
  }
  return 2.35 - (bY + 2.6) * 0.182;
}

/** Outer (rear-facing) X surface of the steel back wall (at least 2.2 vx thick to prevent tunneling). */
function backWallOuterX(bY: number): number {
  return Math.min(-0.8, backWallInnerX(bY) - 2.2);
}

/**
 * Front edge `bX` of the steel side cheek plates (and floor/teeth below `bY = -1.2`) at height `bY`,
 * matching `skidSteerBucketGeometry()`.
 */
function bucketFrontProfileX(bY: number): number {
  if (bY <= -1.2) {
    return BOX_MAX_X;
  }
  if (bY <= 2.2) {
    const t = (bY + 1.2) / 3.4;
    return BOX_MAX_X - t * (BOX_MAX_X - 13.2);
  }
  return 13.2;
}

/**
 * True when bucket-local point `(bX, bY, bZ)` intersects the actual SOLID steel plates of the
 * hollow loader scoop (floor + cutting lip/teeth, angled back wall + upper spill guard, or
 * left/right side cheek plates) — returning `false` throughout the open hollow interior cavity.
 */
function isInSteelShell(bX: number, bY: number, bZ: number): boolean {
  if (bY < BOX_MIN_Y || bY > BOX_MAX_Y || Math.abs(bZ) > BOX_HALF_Z) {
    return false;
  }
  if (bX < backWallOuterX(bY)) {
    return false;
  }
  // 1. Solid steel bottom floor plate and beveled cutting lip (forged teeth past 16.7 are narrow).
  if (bY <= SHELL_FLOOR_TOP_Y && bX <= SHELL_FLOOR_MAX_X) {
    return true;
  }
  // 2. Solid angled steel back wall and upper yellow spill guard lip.
  if (bX <= backWallInnerX(bY)) {
    return true;
  }
  // 3. Solid left and right steel side cheek plates (strictly along the outer Z rims).
  if (Math.abs(bZ) >= CHEEK_INNER_HALF_Z && bY <= CHEEK_MAX_Y && bX <= bucketFrontProfileX(bY)) {
    return true;
  }
  return false;
}

/**
 * True when bucket-local point `(bX, bY, bZ)` lies inside the open hollow interior cavity
 * bounded by the steel back wall, floor plate, and left/right side cheek plates.
 */
function isInHollowCavity(bX: number, bY: number, bZ: number): boolean {
  return (
    bY > SHELL_FLOOR_TOP_Y &&
    bY <= MOUTH_MAX_Y &&
    Math.abs(bZ) < CHEEK_INNER_HALF_Z &&
    bX > backWallInnerX(bY) &&
    bX <= bucketFrontProfileX(bY)
  );
}

/**
 * Geometric cargo retention limit for an open-fronted loader bucket at world-space floor pitch
 * `worldPitch` (radians, `+` curled back, `0` horizon-level, `-` tipped forward / downhill).
 *
 * - Curled back (`>= +0.32 rad`): holds `100%` heaped capacity.
 * - Level (`0 rad`): holds a natural angle-of-repose wedge (`~65%`).
 * - Tipped forward (`<= -0.58 rad`): holds `0%` — empties completely under gravity.
 */
export function bucketRetentionCapacity(worldPitch: number, capacity: number): number {
  if (capacity <= 0 || worldPitch <= SPILL_EMPTY_PITCH) {
    return 0;
  }
  if (worldPitch >= SPILL_FULL_PITCH) {
    return capacity;
  }
  const t = (worldPitch - SPILL_EMPTY_PITCH) / (SPILL_FULL_PITCH - SPILL_EMPTY_PITCH);
  const smooth = t * t * (3 - 2 * t);
  const frac = smooth * 0.25 + t * 0.75;
  return Math.round(clamp(frac, 0, 1) * capacity);
}

/**
 * Physical 3D bucket-terrain interaction for the tracked skid-steer loader:
 * - Transforms candidate terrain voxels into the exact 3D rotated bucket coordinate frame.
 * - Carves material ONLY where the open front cutting edge/mouth physically slices into soft
 *   terrain, splitting excavated volume between bucket cargo and live tumbling bow-wave clods
 *   while applying proportional carving resistance back to the chassis.
 * - Treats the closed steel underside, rear heel, and back wall strictly as exterior scraping /
 *   grading / bulldozing surfaces — never vacuuming dirt through solid steel when curled upward.
 * - Enforces continuous world-space gravity retention (`chassis.pitch + bucket.bucketAngle`) so
 *   excess dirt spills naturally out of the front lip when tilted forward or driving nose-down.
 * - Preserves 100% exact voxel conservation and deterministic replay with zero per-tick allocations.
 */
export class SkidSteerTerrain {
  private readonly world: SkidSteerTerrainWorld;
  private readonly cargoScratch: SkidSteerCargoVoxel = {
    material: MaterialId.Earth,
    shade: 0,
    localZ: 0,
  };
  private readonly fwdScratch = { x: 1, y: 0, z: 0 };
  private readonly upScratch = { x: 0, y: 1, z: 0 };
  private readonly rightScratch = { x: 0, y: 0, z: 1 };
  private readonly bFwd = { x: 1, y: 0, z: 0 };
  private readonly bUp = { x: 0, y: 1, z: 0 };
  private readonly bRight = { x: 0, y: 0, z: 1 };
  private readonly slabScratch = { min: 0, max: 0 };

  private readonly edgeLowX = new Int16Array(64);
  private readonly edgeLowZ = new Int16Array(64);
  private readonly edgeLowY = new Int16Array(64);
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
    dustSizeMax: 1.0,
    dustAgeMin: 10,
    dustAgeMax: 20,
    maxDustCount: 4,
    clodBounceChance: 0.1,
    ejectaBounceChance: 0.08,
  };
  private readonly flushStatsScratch: DirectionalDebrisFlushStats = {
    launchedClods: 0,
    launchedClodVoxels: 0,
    launchedEjecta: 0,
    dustEmitted: 0,
  };
  private hasOverburdenSnapshot = false;
  private lastTerrainRev = -1;

  private prevEdgeX = Number.NaN;
  private prevEdgeY = Number.NaN;
  private prevEdgeZ = Number.NaN;
  private prevHeelX = Number.NaN;
  private prevHeelY = Number.NaN;
  private prevHeelZ = Number.NaN;
  private activeLoader: SkidSteer | null = null;
  private solidAabbMinX = 0;
  private solidAabbMaxX = -1;
  private solidAabbMinY = 0;
  private solidAabbMaxY = -1;
  private solidAabbMinZ = 0;
  private solidAabbMaxZ = -1;

  private readonly isCellBlockedByBucket = (x: number, y: number, z: number): boolean => {
    const loader = this.activeLoader;
    if (
      !loader ||
      x < this.solidAabbMinX ||
      x > this.solidAabbMaxX ||
      y < this.solidAabbMinY ||
      y > this.solidAabbMaxY ||
      z < this.solidAabbMinZ ||
      z > this.solidAabbMaxZ
    ) {
      return false;
    }
    return this.isInsideSolidBucket(loader, x, y, z);
  };

  readonly onStep: SkidSteerTerrainHandler = (loader, command, dt) =>
    this.update(loader, command, dt);

  constructor(world: SkidSteerTerrainWorld) {
    this.world = world;
  }

  dispose(): void {
    this.activeLoader = null;
    this.hasOverburdenSnapshot = false;
    this.lastTerrainRev = -1;
    this.world.setSolidBlocker?.(null);
  }

  update(loader: SkidSteer, command: SkidSteerCommand, dt: number): boolean {
    this.activeLoader = loader;
    this.world.setSolidBlocker?.(this.isCellBlockedByBucket);
    this.refreshBucketFrame(loader);
    const b = loader.bucket;
    const invDt = 1 / Math.max(dt, 1e-6);

    const hasPrev = Number.isFinite(this.prevEdgeX) && Number.isFinite(this.prevHeelX);
    const vEdgeX = hasPrev ? (b.edgeWorldX - this.prevEdgeX) * invDt : 0;
    const vEdgeY = hasPrev ? (b.edgeWorldY - this.prevEdgeY) * invDt : 0;
    const vEdgeZ = hasPrev ? (b.edgeWorldZ - this.prevEdgeZ) * invDt : 0;
    const vHeelX = hasPrev ? (b.heelWorldX - this.prevHeelX) * invDt : 0;
    const vHeelY = hasPrev ? (b.heelWorldY - this.prevHeelY) * invDt : 0;
    const vHeelZ = hasPrev ? (b.heelWorldZ - this.prevHeelZ) * invDt : 0;

    const edgeSpeed = Math.hypot(vEdgeX, vEdgeY, vEdgeZ);
    const heelSpeed = Math.hypot(vHeelX, vHeelY, vHeelZ);
    const activeBoomPress = (command.boom ?? 0) < -0.1;
    const hasActiveMotion =
      edgeSpeed >= MIN_CONTACT_MOTION || heelSpeed >= MIN_CONTACT_MOTION || activeBoomPress;
    const poseUnchanged =
      hasPrev &&
      Math.abs(b.edgeWorldX - this.prevEdgeX) < 1e-5 &&
      Math.abs(b.edgeWorldY - this.prevEdgeY) < 1e-5 &&
      Math.abs(b.edgeWorldZ - this.prevEdgeZ) < 1e-5 &&
      Math.abs(b.heelWorldX - this.prevHeelX) < 1e-5 &&
      Math.abs(b.heelWorldY - this.prevHeelY) < 1e-5 &&
      Math.abs(b.heelWorldZ - this.prevHeelZ) < 1e-5;

    let mutated = false;
    const spillLimit = bucketRetentionCapacity(b.worldPitch, b.cargoCapacity);
    const scoopLimit = bucketRetentionCapacity(
      b.worldPitch - SCOOP_HYSTERESIS_PITCH,
      b.cargoCapacity,
    );

    // 1. Gravity-based spilling / dumping whenever carried load exceeds the bucket's world-angle hold limit.
    if (b.cargoCount > spillLimit) {
      if (this.spillExcessCargo(loader, b.cargoCount - spillLimit, vEdgeX, vEdgeY, vEdgeZ)) {
        mutated = true;
      }
    }

    const currentTerrainRev = this.world.terrainRevision ?? -1;
    const terrainUnchanged = currentTerrainRev >= 0 && currentTerrainRev === this.lastTerrainRev;

    // 2. 3D geometric cutting-mouth carving and solid-steel anti-penetration/grading/bulldozing.
    if (
      (hasActiveMotion || !poseUnchanged || !terrainUnchanged) &&
      this.carveAndGrade3D(
        loader,
        command,
        scoopLimit,
        spillLimit,
        activeBoomPress,
        edgeSpeed,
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

    // 3. Measure live overburden dirt sitting ABOVE the steel floor vs subsoil BELOW it,
    //    and apply physical squeeze-anchoring resistance when buried in a heavy mound.
    this.updateOverburdenAndAnchor(
      loader,
      command,
      hasActiveMotion,
      mutated || !terrainUnchanged,
      poseUnchanged,
    );
    this.lastTerrainRev = this.world.terrainRevision ?? -1;

    this.prevEdgeX = b.edgeWorldX;
    this.prevEdgeY = b.edgeWorldY;
    this.prevEdgeZ = b.edgeWorldZ;
    this.prevHeelX = b.heelWorldX;
    this.prevHeelY = b.heelWorldY;
    this.prevHeelZ = b.heelWorldZ;
    return mutated;
  }

  /** Compute orthonormal world-space bucket axes `(bFwd, bUp, bRight)` with zero allocations. */
  private refreshBucketFrame(loader: SkidSteer): void {
    loader.rotateLocalToWorld(1, 0, 0, this.fwdScratch);
    loader.rotateLocalToWorld(0, 1, 0, this.upScratch);
    loader.rotateLocalToWorld(0, 0, 1, this.rightScratch);

    const cosB = Math.cos(loader.bucket.bucketAngle);
    const sinB = Math.sin(loader.bucket.bucketAngle);
    this.bFwd.x = this.fwdScratch.x * cosB + this.upScratch.x * sinB;
    this.bFwd.y = this.fwdScratch.y * cosB + this.upScratch.y * sinB;
    this.bFwd.z = this.fwdScratch.z * cosB + this.upScratch.z * sinB;

    this.bUp.x = -this.fwdScratch.x * sinB + this.upScratch.x * cosB;
    this.bUp.y = -this.fwdScratch.y * sinB + this.upScratch.y * cosB;
    this.bUp.z = -this.fwdScratch.z * sinB + this.upScratch.z * cosB;

    this.bRight.x = this.rightScratch.x;
    this.bRight.y = this.rightScratch.y;
    this.bRight.z = this.rightScratch.z;

    const b = loader.bucket;
    const wCX = b.hingeWorldX + BOX_CENTER_X * this.bFwd.x + BOX_CENTER_Y * this.bUp.x;
    const wCY = b.hingeWorldY + BOX_CENTER_X * this.bFwd.y + BOX_CENTER_Y * this.bUp.y;
    const wCZ = b.hingeWorldZ + BOX_CENTER_X * this.bFwd.z + BOX_CENTER_Y * this.bUp.z;
    const extX =
      Math.abs(this.bFwd.x) * BOX_HALF_X +
      Math.abs(this.bUp.x) * BOX_HALF_Y +
      Math.abs(this.bRight.x) * BOX_HALF_Z;
    const extY =
      Math.abs(this.bFwd.y) * BOX_HALF_X +
      Math.abs(this.bUp.y) * BOX_HALF_Y +
      Math.abs(this.bRight.y) * BOX_HALF_Z;
    const extZ =
      Math.abs(this.bFwd.z) * BOX_HALF_X +
      Math.abs(this.bUp.z) * BOX_HALF_Y +
      Math.abs(this.bRight.z) * BOX_HALF_Z;

    this.solidAabbMinX = Math.floor(wCX - extX);
    this.solidAabbMaxX = Math.floor(wCX + extX);
    this.solidAabbMinY = Math.floor(wCY - extY);
    this.solidAabbMaxY = Math.floor(wCY + extY);
    this.solidAabbMinZ = Math.floor(wCZ - extZ);
    this.solidAabbMaxZ = Math.floor(wCZ + extZ);
  }

  /** Pour `excess` cargo voxels out of the front cutting lip under gravity with exact conservation. */
  private spillExcessCargo(
    loader: SkidSteer,
    excess: number,
    vEdgeX: number,
    vEdgeY: number,
    vEdgeZ: number,
  ): boolean {
    const b = loader.bucket;
    // Scale pour rate smoothly with how steeply the floor is pitched below level and excess load.
    const tiltUrgency = clamp((0.15 - b.worldPitch) / 0.85, 0.12, 1);
    const excessUrgency = clamp(excess / 120, 0.2, 1);
    const maxPour = Math.max(
      1,
      Math.round(Math.max(tiltUrgency, excessUrgency * 0.65) * MAX_DUMP_VOXELS_PER_STEP),
    );
    const toDump = Math.min(b.cargoCount, excess, maxPour);
    if (toDump <= 0) {
      return false;
    }

    const fwdHoriz = Math.hypot(this.bFwd.x, this.bFwd.z);
    const dirX = fwdHoriz > 1e-4 ? this.bFwd.x / fwdHoriz : Math.cos(loader.chassis.heading);
    const dirZ = fwdHoriz > 1e-4 ? this.bFwd.z / fwdHoriz : Math.sin(loader.chassis.heading);
    const edgeFwdSpeed = Math.max(0, vEdgeX * dirX + vEdgeZ * dirZ);
    const pourSpeed = Math.max(3, edgeFwdSpeed * 0.2 + 2.8 + tiltUrgency * 3.0);
    const halfSpan = SKID_STEER_BUCKET_WIDTH * 0.42;

    const cfg = this.batchConfigScratch;
    cfg.contactX = b.edgeWorldX;
    cfg.contactY = clamp(b.edgeWorldY, 1, this.world.height - 2);
    cfg.contactZ = b.edgeWorldZ;
    cfg.dirX = dirX;
    cfg.dirZ = dirZ;
    cfg.backSpeedMin = pourSpeed * 0.3;
    cfg.backSpeedMax = pourSpeed;
    cfg.liftSpeedMin = clamp(vEdgeY * 0.25 - 6, -14, -1);
    cfg.liftSpeedMax = clamp(vEdgeY * 0.25 - 1, -10, 2);
    cfg.lateralSpread = 1.5;
    cfg.rearOffsetMin = 0.15;
    cfg.rearOffsetMax = 1.1;
    cfg.liftOffsetMin = -0.6;
    cfg.liftOffsetMax = 0.3;
    cfg.escapeRadius = 0.8;
    cfg.dustSizeMin = 0.55;
    cfg.dustSizeMax = 1.15;
    cfg.dustAgeMin = 12;
    cfg.dustAgeMax = 24;
    cfg.maxDustCount = 4;
    cfg.clodBounceChance = 0.1;
    cfg.ejectaBounceChance = 0.08;
    this.world.beginDirectionalDebrisBatch(cfg);

    let dumped = 0;
    let debrisAdded = 0;
    const lipMaxStackY = Math.floor(b.edgeWorldY);
    for (let i = 0; i < toDump; i += 1) {
      if (!loader.popCargo(this.cargoScratch)) {
        break;
      }
      // Pour from the voxel's actual lateral position inside the scoop (with slight natural jitter)
      // so dirt piled on one side of the bucket physically pours out of that side of the lip!
      const jitterZ = ((this.world.nextInt(1000) / 999) * 2 - 1) * 1.6;
      const lz = clamp(this.cargoScratch.localZ + jitterZ, -halfSpan, halfSpan);
      // Spawn outside the cutting teeth (`bX = 19.4 > BOX_MAX_X`) so dumped dirt pours cleanly
      // ahead of the bucket instead of landing back inside the scoop mouth.
      const wx = b.hingeWorldX + 19.4 * this.bFwd.x - 1.4 * this.bUp.x + lz * this.bRight.x;
      const wy = b.hingeWorldY + 19.4 * this.bFwd.y - 1.4 * this.bUp.y + lz * this.bRight.y;
      const wz = b.hingeWorldZ + 19.4 * this.bFwd.z - 1.4 * this.bUp.z + lz * this.bRight.z;
      const sx = Math.floor(wx);
      const sz = Math.floor(wz);

      let released = false;
      if (this.world.inBounds(sx, 1, sz)) {
        const surfaceY = this.world.getSurfaceY(sx, sz);
        // Do not pour into a solid wall/ground plugging the lip — dirt stays inside until clear.
        if (surfaceY <= lipMaxStackY + 1) {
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
            if (placeY <= lipMaxStackY && placeY < this.world.height) {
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
        // Exact conservation: if blocked by ground/wall, out-of-bounds, or pool full, retain in scoop.
        loader.pushCargo(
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

  /**
   * Intersect the bucket's 3D OBB against terrain columns, routing cutting-mouth intersections to
   * physical scooping/carving and closed bottom/heel/back intersections strictly to scraping/grading.
   */
  private carveAndGrade3D(
    loader: SkidSteer,
    command: SkidSteerCommand,
    holdLimit: number,
    spillLimit: number,
    activeBoomPress: boolean,
    edgeSpeed: number,
    vEdgeX: number,
    vEdgeY: number,
    vEdgeZ: number,
    vHeelX: number,
    vHeelY: number,
    vHeelZ: number,
  ): boolean {
    const b = loader.bucket;
    const activeBoomLift = (command.boom ?? 0) > 0.1;
    const activeCurlInput = (command.bucketTilt ?? 0) > 0.1;

    // Decompose cutting-edge velocity into the bucket's own frame.
    const vMouthFwd = vEdgeX * this.bFwd.x + vEdgeY * this.bFwd.y + vEdgeZ * this.bFwd.z;
    const vMouthUp = vEdgeX * this.bUp.x + vEdgeY * this.bUp.y + vEdgeZ * this.bUp.z;
    const vHeelDown = -(vHeelX * this.bUp.x + vHeelY * this.bUp.y + vHeelZ * this.bUp.z);

    // Determine whether the open front cutting edge / hollow cavity is physically ingesting dirt:
    // 1) Forward cutting: vehicle driving forward with bucket within a scoopable pitch window.
    const forwardCutting =
      loader.speed > 1.2 &&
      vMouthFwd > 1.0 &&
      b.worldPitch >= MIN_FORWARD_SLICE_PITCH &&
      b.worldPitch < MAX_FORWARD_SLICE_PITCH;
    // 2) Breakout curl: teeth actively sweeping upward through material engaged at the front lip.
    const curlingIntoMaterial =
      activeCurlInput &&
      vMouthUp > 1.2 &&
      b.worldPitch >= MIN_FORWARD_SLICE_PITCH &&
      b.worldPitch < 0.68;
    // 3) Lifting out of a buried mound: open top facing upward while boom raises dirt resting
    //    inside the hollow cavity into bucket cargo (excess above holdLimit spills off naturally!).
    const liftingMoundLoad =
      activeBoomLift &&
      vEdgeY > 0.8 &&
      vHeelY > 0.8 &&
      b.worldPitch >= MIN_FORWARD_SLICE_PITCH &&
      b.worldPitch < 0.72;
    const mouthCanIngest = forwardCutting || curlingIntoMaterial || liftingMoundLoad;
    const backDragging = vMouthFwd < -0.8 || loader.speed < -0.2;
    const forwardPushing = loader.speed > 1.2 && !backDragging;
    const fullBladeBulldoze = forwardPushing && (!mouthCanIngest || b.cargoCount >= holdLimit);

    // Actual lowest ground-contact elevation of the bucket (never a raised heel high in the air!).
    const contactGroundY = Math.min(b.edgeWorldY, b.heelWorldY);
    // Collect low depressions near the leading scraping edge so shaved bumps fill hollows smoothly.
    const targetGradeY = Math.floor(contactGroundY);
    const lowCount = this.collectLowPockets(loader, backDragging, targetGradeY);

    // Reuse precomputed world AABB from `refreshBucketFrame`.
    const minIX = Math.max(0, this.solidAabbMinX);
    const maxIX = Math.min(this.world.width - 1, this.solidAabbMaxX);
    const minIZ = Math.max(0, this.solidAabbMinZ);
    const maxIZ = Math.min(this.world.depth - 1, this.solidAabbMaxZ);
    if (minIX > maxIX || minIZ > maxIZ) {
      return false;
    }

    // Dominant horizontal push direction for tumbled carved clods & scraped spoil.
    const avgVx = (vEdgeX + vHeelX) * 0.5;
    const avgVz = (vEdgeZ + vHeelZ) * 0.5;
    const avgHoriz = Math.hypot(avgVx, avgVz);
    const pushDirX = avgHoriz > 0.5 ? avgVx / avgHoriz : Math.cos(loader.chassis.heading);
    const pushDirZ = avgHoriz > 0.5 ? avgVz / avgHoriz : Math.sin(loader.chassis.heading);

    // Sweep columns front-to-back along the active motion direction so leading cells clear first.
    const sweepDirX = avgHoriz > 0.5 ? pushDirX : this.bFwd.x;
    const sweepDirZ = avgHoriz > 0.5 ? pushDirZ : this.bFwd.z;
    const xForward = sweepDirX >= 0;
    const zForward = sweepDirZ >= 0;
    const xStart = xForward ? maxIX : minIX;
    const xStep = xForward ? -1 : 1;
    const zStart = zForward ? maxIZ : minIZ;
    const zStep = zForward ? -1 : 1;

    const maxMouthCuts = activeBoomPress && edgeSpeed < 2.5 ? 10 : MAX_MOUTH_CUTS_PER_STEP;
    // Solid steel plates NEVER allow soft dirt to phase through them: keep full steel-clear budget
    // regardless of speed or boom direction so the boundary between below/steel/above stays crisp.
    const maxShellGrades = fullBladeBulldoze ? MAX_PUSH_VOXELS_PER_STEP : MAX_STEEL_CLEAR_PER_STEP;
    const maxColLayers = MAX_PUSH_LAYERS_PER_COLUMN;

    let mouthCuts = 0;
    let shellGrades = 0;
    let cutHardnessSum = 0;
    let clodBatchStarted = false;
    let clodCount = 0;
    let lowCursor = 0;

    let minCutX = this.world.width;
    let maxCutX = -1;
    let minCutY = this.world.height;
    let maxCutY = -1;
    let minCutZ = this.world.depth;
    let maxCutZ = -1;

    for (
      let ix = xStart;
      (xForward ? ix >= minIX : ix <= maxIX) &&
      (mouthCuts < maxMouthCuts || shellGrades < maxShellGrades);
      ix += xStep
    ) {
      const dx = ix + 0.5 - b.hingeWorldX;
      for (
        let iz = zStart;
        (zForward ? iz >= minIZ : iz <= maxIZ) &&
        (mouthCuts < maxMouthCuts || shellGrades < maxShellGrades);
        iz += zStep
      ) {
        const topY = this.world.getSurfaceY(ix, iz);
        if (topY < 1 || topY < this.solidAabbMinY) {
          continue;
        }
        const dz = iz + 0.5 - b.hingeWorldZ;
        const x0 = dx * this.bFwd.x + dz * this.bFwd.z;
        const y0 = dx * this.bUp.x + dz * this.bUp.z;
        const z0 = dx * this.bRight.x + dz * this.bRight.z;

        // Compute exact vertical interval `dy` where column `(ix+0.5, y+0.5, iz+0.5)` lies inside the 3D OBB.
        this.slabScratch.min = Number.NEGATIVE_INFINITY;
        this.slabScratch.max = Number.POSITIVE_INFINITY;
        if (
          !this.intersectSlab(x0, this.bFwd.y, BOX_MIN_X, BOX_MAX_X) ||
          !this.intersectSlab(y0, this.bUp.y, BOX_MIN_Y, BOX_MAX_Y) ||
          !this.intersectSlab(z0, this.bRight.y, -BOX_HALF_Z, BOX_HALF_Z)
        ) {
          continue;
        }

        const yLo = Math.max(1, Math.ceil(b.hingeWorldY + this.slabScratch.min - 0.5));
        const yHi = Math.min(topY, Math.floor(b.hingeWorldY + this.slabScratch.max - 0.5));
        if (yLo > yHi) {
          continue;
        }

        let colMoved = 0;
        for (let y = yHi; y >= yLo && colMoved < maxColLayers; y -= 1) {
          const mat = this.world.get(ix, y, iz);
          if (mat === MaterialId.Empty || MATERIALS[mat].phase === "liquid") {
            continue;
          }
          const spec = MATERIALS[mat];
          // Unyielding stone/bedrock cannot be carved (hydraulic auxContacts lifts the nose instead).
          if (spec.hardness >= UNYIELDING_HARDNESS || spec.hardness >= 0.85) {
            break;
          }

          const dy = y + 0.5 - b.hingeWorldY;
          const bX = x0 + dy * this.bFwd.y;
          const bY = y0 + dy * this.bUp.y;
          const bZ = z0 + dy * this.bRight.y;

          const inHollow = isInHollowCavity(bX, bY, bZ);
          const inSteel = isInSteelShell(bX, bY, bZ);
          const inCuttingEdge =
            bX >= CUTTING_LIP_MIN_X &&
            bX <= BOX_MAX_X &&
            bY >= MOUTH_MIN_Y &&
            bY <= SHELL_FLOOR_TOP_Y &&
            Math.abs(bZ) < CHEEK_INNER_HALF_Z;

          const inOpenMouth =
            mouthCanIngest &&
            b.cargoCount < holdLimit &&
            colMoved < MAX_LAYERS_PER_COLUMN &&
            (inHollow || inCuttingEdge);
          // Only the actual solid steel plates (floor/teeth, back wall/spill guard, side cheeks)
          // and any cargo pile already resting inside the scoop displace dirt — the empty hollow
          // interior lets dirt physically enter right up to the steel walls with zero invisible barrier!
          const inClosedShell = !inOpenMouth && (inSteel || loader.hasCargoAt(bX, bY, bZ));

          if (inOpenMouth) {
            if (mouthCuts >= maxMouthCuts) {
              // If the voxel is ALSO intersecting solid steel (cutting lip), fall through to shell clearing
              // so dirt never stays phasing through the steel lip when mouthCuts hits its per-tick budget!
              if (!inSteel || shellGrades >= maxShellGrades) {
                continue;
              }
            }
          } else if (inClosedShell) {
            if (shellGrades >= maxShellGrades) {
              continue;
            }
          } else {
            continue;
          }

          const handleAsOpenMouth = inOpenMouth && mouthCuts < maxMouthCuts;
          const shade = this.world.getShade(ix, y, iz);
          let moved = false;

          if (handleAsOpenMouth) {
            // Genuine open-mouth cutting: voxels already deep inside the hollow cavity scoop
            // directly into cargo, while the leading cutting lip & outer cheeks shear a natural
            // fraction off as tumbling bow-wave clods!
            if (b.cargoCount < holdLimit) {
              const deepInterior =
                bX < FRONT_CLOD_ZONE_MIN_X && Math.abs(bZ) <= CHEEK_INNER_HALF_Z - 1.0;
              const centralMouth = Math.abs(bZ) <= CHEEK_INNER_HALF_Z - 1.5 && bY <= 5.2;
              const captureChance = deepInterior ? 100 : centralMouth ? 88 : 56;
              if (captureChance >= 100 || this.world.nextInt(100) < captureChance) {
                moved = loader.pushCargo(mat, shade, bZ);
              }
            }

            // Sheared lip dirt fills nearby low hollows right beneath the cutting edge.
            if (!moved && lowCount > 0 && bY <= SHELL_FLOOR_TOP_Y + 0.8) {
              const filled = this.tryFillLowPocket(lowCount, lowCursor, targetGradeY, mat, shade);
              if (filled >= 0) {
                lowCursor = filled;
                moved = true;
              }
            }
          } else {
            // Solid steel floor/teeth, angled back wall/spill guard, side cheeks, or full cargo pile:
            // NEVER vacuums into cargo! Compacts loose snow/sand, fills nearby low hollows flush
            // with grade, or physically chain-pushes soil forward into an emergent rolling granular pile.
            if (
              (activeBoomPress || vHeelDown > 0.8) &&
              !inSteel &&
              this.world.compactVoxel(ix, y, iz)
            ) {
              shellGrades += 1;
              colMoved += 1;
              cutHardnessSum += spec.hardness * 0.5;
              continue;
            }
            if (lowCount > 0) {
              const filled = this.tryFillLowPocket(lowCount, lowCursor, targetGradeY, mat, shade);
              if (filled >= 0) {
                lowCursor = filled;
                moved = true;
              }
            }
            if (!moved && avgHoriz >= MIN_CLOD_TRANSLATION_SPEED) {
              moved = this.tryCellularChainPush(
                loader,
                ix,
                y,
                iz,
                pushDirX,
                pushDirZ,
                targetGradeY,
                !fullBladeBulldoze,
                mat,
                shade,
              );
            }
          }

          // Launch physical bow-wave clods for active forward mouth carving, or occasional
          // low ground-hugging tumble clods while actively driving (never from stationary boom-drop).
          const maxShellClods = forwardPushing ? 4 : Math.abs(loader.speed) > 1.2 ? 1 : 0;
          if (
            !moved &&
            avgHoriz >= MIN_CLOD_TRANSLATION_SPEED &&
            (handleAsOpenMouth || clodCount < maxShellClods)
          ) {
            const shiftDist = handleAsOpenMouth ? 3.5 : 2.2;
            const spawnX = clamp(Math.round(ix + pushDirX * shiftDist), 0, this.world.width - 1);
            const spawnZ = clamp(Math.round(iz + pushDirZ * shiftDist), 0, this.world.depth - 1);
            const spawnSurface = this.world.getSurfaceY(spawnX, spawnZ);
            // Keep clod spawns tight to the actual cut elevation (never teleporting up a tall mound or raised heel).
            const launchY = Math.min(
              this.world.height - 1,
              Math.max(y + 1, Math.min(spawnSurface + 1, y + 2)),
            );

            if (!clodBatchStarted) {
              clodBatchStarted = true;
              const launchSpeed = handleAsOpenMouth
                ? Math.max(7, Math.min(24, avgHoriz * 0.3 + 5.5))
                : Math.max(2.0, Math.min(6.5, avgHoriz * 0.14 + 1.5));
              const cfg = this.batchConfigScratch;
              cfg.contactX = b.edgeWorldX;
              cfg.contactY = clamp(contactGroundY, 1, this.world.height - 2);
              cfg.contactZ = b.edgeWorldZ;
              cfg.dirX = pushDirX;
              cfg.dirZ = pushDirZ;
              cfg.backSpeedMin = launchSpeed * 0.45;
              cfg.backSpeedMax = launchSpeed;
              cfg.liftSpeedMin = handleAsOpenMouth ? 3.0 : 0.4;
              cfg.liftSpeedMax = handleAsOpenMouth ? 8.0 : 1.8;
              cfg.lateralSpread = handleAsOpenMouth ? 4.5 : 2.0;
              cfg.rearOffsetMin = 0.3;
              cfg.rearOffsetMax = handleAsOpenMouth ? 1.8 : 0.9;
              cfg.liftOffsetMin = 0.1;
              cfg.liftOffsetMax = handleAsOpenMouth ? 0.8 : 0.3;
              cfg.escapeRadius = 0.8;
              cfg.dustSizeMin = 0.45;
              cfg.dustSizeMax = 1.0;
              cfg.dustAgeMin = 10;
              cfg.dustAgeMax = 20;
              cfg.maxDustCount = handleAsOpenMouth ? 4 : 2;
              cfg.clodBounceChance = handleAsOpenMouth ? 0.14 : 0.05;
              cfg.ejectaBounceChance = handleAsOpenMouth ? 0.12 : 0.04;
              this.world.beginDirectionalDebrisBatch(cfg);
            }
            if (this.world.addDirectionalDebrisVoxel(spawnX, launchY, spawnZ, mat, shade)) {
              clodCount += 1;
              moved = true;
            }
          }

          // Strict solid-steel anti-penetration: if a diggable voxel still intersects the solid
          // steel floor/lip/back/cheeks (e.g. slow movement, underground slice, or full heap),
          // scoop it if it belongs to the active open mouth with remaining capacity, otherwise
          // displace it cleanly UP ONTO the top of the steel floor / outside the shell so dirt
          // NEVER phases through the black steel plates!
          if (!moved && inSteel) {
            if (handleAsOpenMouth && b.cargoCount < holdLimit) {
              moved = loader.pushCargo(mat, shade, bZ);
            }
            if (!moved) {
              moved = this.displaceOutOfSteelShell(
                loader,
                ix,
                y,
                iz,
                bX,
                bZ,
                spillLimit,
                backDragging,
                mat,
                shade,
              );
            }
          }

          if (moved) {
            this.world.set(ix, y, iz, MaterialId.Empty);
            colMoved += 1;
            if (handleAsOpenMouth) {
              mouthCuts += 1;
              cutHardnessSum += spec.hardness;
            } else {
              shellGrades += 1;
              cutHardnessSum += spec.hardness * 0.7;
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

    // Back-drag & finish-grading fill: when carrying dirt across low depressions with a level or
    // slightly downward floor, allow a gentle dribble to level ruts flush with the scraping blade.
    let fillAdded = 0;
    if (
      lowCount > 0 &&
      b.cargoCount > 0 &&
      b.worldPitch <= 0.08 &&
      (backDragging || (forwardCutting && b.worldPitch <= 0.02))
    ) {
      const maxFill = Math.min(6, b.cargoCount, lowCount);
      for (let i = 0; i < maxFill; i += 1) {
        const tx = this.edgeLowX[i] ?? 0;
        const tz = this.edgeLowZ[i] ?? 0;
        const ty = this.edgeLowY[i] ?? 0;
        if (ty >= targetGradeY) continue;
        if (!loader.popCargo(this.cargoScratch)) break;
        if (
          this.world.placeDebrisVoxel(
            tx,
            ty,
            tz,
            this.cargoScratch.material,
            this.cargoScratch.shade,
          )
        ) {
          this.edgeLowY[i] = ty + 1;
          fillAdded += 1;
        } else {
          loader.pushCargo(
            this.cargoScratch.material,
            this.cargoScratch.shade,
            this.cargoScratch.localZ,
          );
          break;
        }
      }
    }

    if (clodBatchStarted && clodCount > 0) {
      this.world.flushDirectionalDebrisBatch(this.flushStatsScratch);
    }
    if (maxCutX >= minCutX) {
      this.world.collapseOverhangsInBounds(
        minCutX - 1,
        maxCutX + 1,
        Math.max(1, minCutY - 1),
        maxCutY + 2,
        minCutZ - 1,
        maxCutZ + 1,
      );
    }

    // Apply physical digging/plowing resistance back onto the heavy loader chassis only once
    // displaced volume exceeds the hydrostatic breakout threshold.
    const excessHardness = cutHardnessSum - PUSH_FREE_HARDNESS;
    if (excessHardness > 0) {
      loader.applyBucketResistance(
        clamp(excessHardness * CARVE_DRAG_PER_HARDNESS, 0, MAX_CARVE_DRAG),
      );
    }

    return mouthCuts + shellGrades + fillAdded > 0;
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

  /** Scan low terrain pockets right beneath the active blade line for grading/leveling fill. */
  private collectLowPockets(
    loader: SkidSteer,
    backDragging: boolean,
    targetGradeY: number,
  ): number {
    const b = loader.bucket;
    const edgeLowest = b.edgeWorldY < b.heelWorldY - 1.5;
    const scanBX = edgeLowest
      ? SKID_STEER_BUCKET_DEPTH + (backDragging ? -1.5 : 1.5)
      : backDragging
        ? -1.5
        : SKID_STEER_BUCKET_DEPTH + 1.5;
    const halfW = Math.floor(SKID_STEER_BUCKET_WIDTH * 0.46);
    let lowCount = 0;

    for (let row = 0; row < 2 && lowCount < this.edgeLowX.length; row += 1) {
      const bx = scanBX + (backDragging ? -row * 2 : row * 2);
      for (let lz = -halfW; lz <= halfW && lowCount < this.edgeLowX.length; lz += 2) {
        const wx =
          b.hingeWorldX +
          bx * this.bFwd.x +
          SKID_STEER_BUCKET_BOTTOM_OFFSET * this.bUp.x +
          lz * this.bRight.x;
        const wz =
          b.hingeWorldZ +
          bx * this.bFwd.z +
          SKID_STEER_BUCKET_BOTTOM_OFFSET * this.bUp.z +
          lz * this.bRight.z;
        const ix = Math.floor(wx);
        const iz = Math.floor(wz);
        if (!this.world.inBounds(ix, 0, iz)) continue;
        const topY = this.world.getSurfaceY(ix, iz);
        // Only treat genuine nearby ruts/hollows right under the scraping blade (within 4 voxels)
        // as grading pockets — never teleport dirt down to terrain far below a raised boom!
        if (
          topY >= 0 &&
          topY >= targetGradeY - 4 &&
          topY + 1 < targetGradeY &&
          topY + 1 < this.world.height
        ) {
          this.edgeLowX[lowCount] = ix;
          this.edgeLowZ[lowCount] = iz;
          this.edgeLowY[lowCount] = topY + 1;
          lowCount += 1;
        }
      }
    }
    return lowCount;
  }

  /** Test whether voxel center `(x + 0.5, y + 0.5, z + 0.5)` intersects solid steel or carried cargo. */
  private isInsideSolidBucket(loader: SkidSteer, x: number, y: number, z: number): boolean {
    const b = loader.bucket;
    const rdx = x + 0.5 - b.hingeWorldX;
    const rdy = y + 0.5 - b.hingeWorldY;
    const rdz = z + 0.5 - b.hingeWorldZ;
    const candBX = rdx * this.bFwd.x + rdy * this.bFwd.y + rdz * this.bFwd.z;
    const candBY = rdx * this.bUp.x + rdy * this.bUp.y + rdz * this.bUp.z;
    const candBZ = rdx * this.bRight.x + rdy * this.bRight.y + rdz * this.bRight.z;
    return isInSteelShell(candBX, candBY, candBZ) || loader.hasCargoAt(candBX, candBY, candBZ);
  }

  /**
   * True when `(x, y, z)` intersects solid steel/cargo OR sits behind the overhanging back wall
   * so Rankine upward shear inside the hollow cavity never teleports dirt onto the rear coupler.
   */
  private isInvalidShearTarget(loader: SkidSteer, x: number, y: number, z: number): boolean {
    const b = loader.bucket;
    const rdx = x + 0.5 - b.hingeWorldX;
    const rdy = y + 0.5 - b.hingeWorldY;
    const rdz = z + 0.5 - b.hingeWorldZ;
    const candBX = rdx * this.bFwd.x + rdy * this.bFwd.y + rdz * this.bFwd.z;
    const candBY = rdx * this.bUp.x + rdy * this.bUp.y + rdz * this.bUp.z;
    const candBZ = rdx * this.bRight.x + rdy * this.bRight.y + rdz * this.bRight.z;
    if (isInSteelShell(candBX, candBY, candBZ) || loader.hasCargoAt(candBX, candBY, candBZ)) {
      return true;
    }
    return (
      Math.abs(candBZ) <= BOX_HALF_Z &&
      candBY >= BOX_MIN_Y &&
      candBY <= BOX_MAX_Y + 2.0 &&
      candBX >= -12.0 &&
      candBX <= backWallInnerX(candBY)
    );
  }

  /**
   * True 3D cellular granular chain-push + Rankine passive upward shear:
   * 1. Steps along `(pushDirX, pushDirZ)` past the steel bucket face and traces the contiguous
   *    chain of soft soil voxels ahead at height `y` (up to `MAX_PUSH_CHAIN_LEN`).
   * 2. If an empty cell is found ahead, shoves the entire granular chain 1 step forward in place,
   *    preserving exact stratigraphy/shades and waking Earthy's native 3D gravity & angle-of-repose
   *    slumping (`VoxelDebrisSystem`) on every moved voxel!
   * 3. When horizontal friction (`MAX_PUSH_CHAIN_LEN`) or bedrock resists further sliding, passive
   *    earth pressure shears the compressed voxel upward onto the crest directly in front of the
   *    blade, where native 3D repose slumping cascades it forward into a rolling granular pile.
   *
   * Zero artificial side-teleporting: dirt stays directly in front of the blade and only widens
   * naturally via Earthy's own 3D gravity & angle-of-repose avalanching.
   */
  private tryCellularChainPush(
    loader: SkidSteer,
    ix: number,
    y: number,
    iz: number,
    pushDirX: number,
    pushDirZ: number,
    targetGradeY: number,
    backDragging: boolean,
    mat: MaterialId,
    shade: number,
  ): boolean {
    // 1. Walk along the push ray until exiting the solid steel shell (or carried cargo pile).
    let startDist = 1;
    let fx = ix;
    let fz = iz;
    let foundOutside = false;
    for (let step = 1; step <= 22; step += 1) {
      const cx = Math.round(ix + pushDirX * step);
      const cz = Math.round(iz + pushDirZ * step);
      if (cx === fx && cz === fz) continue;
      fx = cx;
      fz = cz;
      if (!this.world.inBounds(fx, y, fz)) {
        return false;
      }
      if (!this.isInsideSolidBucket(loader, fx, y, fz)) {
        startDist = step;
        foundOutside = true;
        break;
      }
    }
    if (!foundOutside) {
      return false;
    }

    // 2. Back-dragging in reverse: keep scraped dirt flat right behind the blade into low ground.
    if (backDragging) {
      const maxRidgeY = Math.min(this.world.height - 1, Math.max(y, targetGradeY) + 1);
      const rightX = -pushDirZ;
      const rightZ = pushDirX;
      const startOffset = this.world.nextInt(3);
      for (let dist = 0; dist <= 3; dist += 1) {
        for (let s = 0; s < 3; s += 1) {
          const lat = ((startOffset + s) % 3) - 1;
          const tx = Math.round(fx + pushDirX * dist + rightX * lat * 1.4);
          const tz = Math.round(fz + pushDirZ * dist + rightZ * lat * 1.4);
          if (!this.world.inBounds(tx, 1, tz)) continue;
          const topY = this.world.getSurfaceY(tx, tz);
          const placeY = Math.max(1, topY + 1);
          if (
            placeY <= maxRidgeY &&
            !this.isInsideSolidBucket(loader, tx, placeY, tz) &&
            this.world.placeDebrisVoxel(tx, placeY, tz, mat, shade)
          ) {
            return true;
          }
        }
      }
      return false;
    }

    // 3. Forward cellular chain-push at height `y`: trace contiguous soft voxels ahead along `pushDir`.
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
      if (!this.world.inBounds(nx, y, nz)) {
        break;
      }
      const cellMat = this.world.get(nx, y, nz);
      if (cellMat === MaterialId.Empty) {
        emptyX = nx;
        emptyZ = nz;
        foundEmpty = true;
        break;
      }
      const cellSpec = MATERIALS[cellMat];
      // Unyielding rock/stone or liquid stops horizontal chain sliding -> fall through to upward shear.
      if (
        cellSpec.phase === "liquid" ||
        cellSpec.hardness >= UNYIELDING_HARDNESS ||
        cellSpec.hardness >= 0.85
      ) {
        break;
      }
      if (chainLen >= MAX_PUSH_CHAIN_LEN) {
        break;
      }
      this.chainX[chainLen] = nx;
      this.chainZ[chainLen] = nz;
      chainLen += 1;
    }

    if (foundEmpty) {
      // If the front of the pushed chain just reached a ditch/drop-off, let the leading voxel
      // fall directly onto the supporting floor below so pushed dirt naturally fills hollows!
      const frontDropY = Math.min(y, Math.max(1, this.world.getSurfaceY(emptyX, emptyZ) + 1));
      // Shift the entire contiguous chain 1 cell forward from front to back, waking every shifted
      // voxel in Earthy's native 3D gravity & angle-of-repose slumping queue!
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

    // 4. Rankine passive earth pressure upward shear: horizontal chain exceeded friction or hit
    //    bedrock, so compressed soil heaves UP onto the face/crest directly ahead of the blade!
    //    Angled dozer blades build tall cohesive piles (+11); level-grading buckets keep a low ridge (+2).
    const heapAllowance = loader.bucket.worldPitch < -0.25 ? 11 : 2;
    const maxHeapY = Math.min(this.world.height - 2, Math.max(targetGradeY, y) + heapAllowance);
    let bestX = -1;
    let bestZ = -1;
    let bestY = maxHeapY + 1;
    let bestScore = Number.POSITIVE_INFINITY;
    let lastX = -1;
    let lastZ = -1;

    const distPenalty = loader.bucket.worldPitch < -0.25 ? 0.25 : 0.12;
    for (let dist = 0; dist <= 6; dist += 1) {
      const tx = Math.round(fx + pushDirX * dist);
      const tz = Math.round(fz + pushDirZ * dist);
      if (tx === lastX && tz === lastZ) continue;
      lastX = tx;
      lastZ = tz;
      if (!this.world.inBounds(tx, 1, tz)) continue;
      const topY = this.world.getSurfaceY(tx, tz);
      const placeY = Math.max(y + 1, topY + 1);
      if (placeY > maxHeapY) continue;
      if (this.isInvalidShearTarget(loader, tx, placeY, tz)) continue;
      const score = placeY + dist * distPenalty;
      if (score < bestScore) {
        bestScore = score;
        bestX = tx;
        bestZ = tz;
        bestY = placeY;
      }
    }

    if (bestX >= 0) {
      return this.world.placeDebrisVoxel(bestX, bestY, bestZ, mat, shade);
    }
    return false;
  }

  /**
   * Displace a diggable voxel currently intersecting the solid steel shell cleanly outside the
   * steel plate along its true geometric escape direction:
   * - Horizontal/digging floor plate (`bUp.y >= 0.55`): pushes the voxel UP onto the top of the
   *   steel floor / overburden column inside the open cavity (never onto tall cheek rims!).
   * - Vertical side cheek plates, angled back wall, or steeply tipped vertical blade (`bUp.y < 0.55`):
   *   pushes the voxel HORIZONTALLY outward along the plate normal at cut grade (`py <= y + 2`)
   *   so dirt never teleports up to the top of the cheeks or raised rear heel!
   */
  private displaceOutOfSteelShell(
    loader: SkidSteer,
    ix: number,
    y: number,
    iz: number,
    bX: number,
    bZ: number,
    holdLimit: number,
    backDragging: boolean,
    mat: MaterialId,
    shade: number,
  ): boolean {
    const onLeftCheek = bZ <= -CHEEK_INNER_HALF_Z;
    const onRightCheek = bZ >= CHEEK_INNER_HALF_Z;
    const onBackWall = bX <= 2.4;
    const ownTopY = this.world.getSurfaceY(ix, iz);
    const onFullCuttingLip = bX >= CUTTING_LIP_MIN_X && loader.bucket.cargoCount >= holdLimit;
    const isFloorPlate =
      !onLeftCheek && !onRightCheek && !onBackWall && !onFullCuttingLip && this.bUp.y >= 0.55;

    // 1. Horizontal/digging floor plate: lift displaced dirt cleanly UP onto the top of the
    //    steel floor plate (or the top of the overburden mound directly above the floor), while
    //    never vaulting high over carried cargo inside the bucket!
    if (isFloorPlate) {
      const b = loader.bucket;
      let bestX = -1;
      let bestY = this.world.height;
      let bestZ = -1;
      let bestScore = Number.POSITIVE_INFINITY;

      for (let i = 0; i < FLOOR_DISPLACE_OFFSETS.length; i += 1) {
        const off = FLOOR_DISPLACE_OFFSETS[i];
        if (!off) continue;
        // Offsets are sorted by ascending distPenalty; once `y + 1 + distPenalty >= bestScore`,
        // no remaining candidate can beat `bestScore`.
        if (y + 1 + off.distPenalty >= bestScore) {
          break;
        }
        const tx = ix + off.ox;
        if (tx < 0 || tx >= this.world.width) continue;
        const tz = iz + off.oz;
        if (tz < 0 || tz >= this.world.depth) continue;
        const colTop = this.world.getSurfaceY(tx, tz);
        // Climb through contiguous world dirt sitting on top of the floor (e.g. buried in a
        // deep mound), but stop immediately if hitting carried cargo so we never vault over cargo!
        const scoreCapPy = Number.isFinite(bestScore)
          ? Math.floor(bestScore - off.distPenalty)
          : y + 16;
        const maxPy = Math.min(
          this.world.height - 1,
          Math.max(y + 3, colTop + 1),
          y + 16,
          scoreCapPy,
        );
        if (maxPy < y + 1) continue;
        const rdx = tx + 0.5 - b.hingeWorldX;
        const rdz = tz + 0.5 - b.hingeWorldZ;
        const baseBX = rdx * this.bFwd.x + rdz * this.bFwd.z;
        const baseBY = rdx * this.bUp.x + rdz * this.bUp.z;
        const baseBZ = rdx * this.bRight.x + rdz * this.bRight.z;
        for (let py = y + 1; py <= maxPy; py += 1) {
          if (this.world.get(tx, py, tz) !== MaterialId.Empty) continue;
          const rdy = py + 0.5 - b.hingeWorldY;
          const candBX = baseBX + rdy * this.bFwd.y;
          const candBY = baseBY + rdy * this.bUp.y;
          const candBZ = baseBZ + rdy * this.bRight.y;
          if (isInSteelShell(candBX, candBY, candBZ)) continue;
          if (loader.hasCargoAt(candBX, candBY, candBZ)) break;
          // Verify the candidate lies over the open cavity/front, NOT perched on top of the
          // tall side cheek plates or behind the rear spill guard.
          if (Math.abs(candBZ) >= CHEEK_INNER_HALF_Z && candBY > 2.5) continue;
          if (candBX <= backWallInnerX(candBY)) continue;

          // Require genuine world soil or the actual steel plate directly underneath (never
          // stacking world voxels on top of the carried cargo pile!).
          const belowMat = py > 0 ? this.world.get(tx, py - 1, tz) : MaterialId.Stone;
          const belowIsSteel =
            py > 0 &&
            isInSteelShell(candBX - this.bFwd.y, candBY - this.bUp.y, candBZ - this.bRight.y);
          if (belowMat === MaterialId.Empty && !belowIsSteel) continue;

          const score = py + off.distPenalty;
          if (score < bestScore) {
            bestScore = score;
            bestX = tx;
            bestY = py;
            bestZ = tz;
          }
          break;
        }
      }

      if (bestX >= 0) {
        return this.world.placeDebrisVoxel(bestX, bestY, bestZ, mat, shade);
      }
      // Fall through to horizontal forward/outward push if the cavity right above is occupied by cargo!
    }

    // 2. Vertical side cheek plates, angled back wall, or steeply pitched vertical blade:
    //    push strictly HORIZONTALLY along the local outward plate normal at ground grade.
    //    When bulldozing forward with a steeply angled blade (`bUp.y < 0.72`), keep cheek spoil
    //    moving forward with the cohesive pile rather than spilling it laterally.
    let dirX = 0;
    let dirZ = 0;
    const steepDozerPush = !backDragging && this.bUp.y < 0.72;
    if (onLeftCheek && !steepDozerPush) {
      dirX = -this.bRight.x;
      dirZ = -this.bRight.z;
    } else if (onRightCheek && !steepDozerPush) {
      dirX = this.bRight.x;
      dirZ = this.bRight.z;
    } else if (backDragging) {
      dirX = -Math.cos(loader.chassis.heading);
      dirZ = -Math.sin(loader.chassis.heading);
    } else {
      dirX = Math.cos(loader.chassis.heading);
      dirZ = Math.sin(loader.chassis.heading);
    }
    const dirLen = Math.hypot(dirX, dirZ);
    if (dirLen > 1e-4) {
      dirX /= dirLen;
      dirZ /= dirLen;
    } else {
      dirX = 1;
      dirZ = 0;
    }

    const allowDeepHeap = this.bUp.y >= 0.55 && !backDragging && ownTopY > y + 3;
    const maxGradeY = Math.min(this.world.height - 1, y + (allowDeepHeap ? 14 : 2));
    let lastX = ix;
    let lastZ = iz;
    let bestHorizX = -1;
    let bestHorizY = maxGradeY + 1;
    let bestHorizZ = -1;
    for (let step = 1; step <= 6; step += 1) {
      const tx = Math.round(ix + dirX * step);
      const tz = Math.round(iz + dirZ * step);
      if (tx === lastX && tz === lastZ) continue;
      lastX = tx;
      lastZ = tz;
      if (!this.world.inBounds(tx, 1, tz)) continue;
      const topY = this.world.getSurfaceY(tx, tz);
      const placeY = Math.max(1, topY + 1);
      if (placeY > maxGradeY) continue;
      if (this.isInsideSolidBucket(loader, tx, placeY, tz)) continue;
      if (
        !backDragging &&
        !onLeftCheek &&
        !onRightCheek &&
        this.isInvalidShearTarget(loader, tx, placeY, tz)
      ) {
        continue;
      }
      if (placeY < bestHorizY) {
        bestHorizX = tx;
        bestHorizY = placeY;
        bestHorizZ = tz;
        if (placeY <= y + 1) break;
      }
    }
    if (bestHorizX >= 0) {
      return this.world.placeDebrisVoxel(bestHorizX, bestHorizY, bestHorizZ, mat, shade);
    }
    return false;
  }

  /**
   * Measure world soil resting strictly ABOVE the steel bucket floor (`overburdenLoad`) vs solid
   * subsoil directly BENEATH the floor (`subsoilCols`). When both are present, the dirt squeezes
   * the bucket between above and below, physically anchoring the skid-steer and weighting the nose.
   */
  private updateOverburdenAndAnchor(
    loader: SkidSteer,
    command: SkidSteerCommand,
    hasActiveMotion: boolean,
    mutated: boolean,
    poseUnchanged: boolean,
  ): void {
    const b = loader.bucket;
    // Gravity overburden presses down and squeezes the bucket most strongly when the floor is
    // shallow enough to carry vertical load (100% in digging poses, tapering off on steep dozer blades).
    const floorCarryFactor = clamp((this.bUp.y - 0.5) / 0.35, 0, 1);
    if (floorCarryFactor <= 1e-4) {
      b.overburdenLoad = 0;
      b.anchorLoad = 0;
      this.hasOverburdenSnapshot = true;
      return;
    }

    if (!this.hasOverburdenSnapshot || hasActiveMotion || mutated || !poseUnchanged) {
      const minIX = Math.max(0, this.solidAabbMinX);
      const maxIX = Math.min(this.world.width - 1, this.solidAabbMaxX);
      const minIZ = Math.max(0, this.solidAabbMinZ);
      const maxIZ = Math.min(this.world.depth - 1, this.solidAabbMaxZ);

      const stride = 2;
      const areaWeight = stride * stride;
      let overburdenVoxels = 0;
      let subsoilCols = 0;

      for (let ix = minIX; ix <= maxIX; ix += stride) {
        const dx = ix + 0.5 - b.hingeWorldX;
        for (let iz = minIZ; iz <= maxIZ; iz += stride) {
          const dz = iz + 0.5 - b.hingeWorldZ;
          const x0 = dx * this.bFwd.x + dz * this.bFwd.z;
          const y0 = dx * this.bUp.x + dz * this.bUp.z;
          const z0 = dx * this.bRight.x + dz * this.bRight.z;

          // Solve world Y of the steel floor top (`bY = SHELL_FLOOR_TOP_Y`) at column `(ix, iz)`.
          const dyFloorTop = (SHELL_FLOOR_TOP_Y - y0) / this.bUp.y;
          const bXAtFloor = x0 + dyFloorTop * this.bFwd.y;
          const bZAtFloor = z0 + dyFloorTop * this.bRight.y;
          if (
            bXAtFloor < 1.5 ||
            bXAtFloor > SHELL_FLOOR_MAX_X ||
            Math.abs(bZAtFloor) > BOX_HALF_Z
          ) {
            continue;
          }

          const floorTopWorldY = b.hingeWorldY + dyFloorTop;
          const floorBotWorldY = floorTopWorldY - (SHELL_FLOOR_TOP_Y - BOX_MIN_Y) / this.bUp.y;

          // 1. Count world soil strictly ABOVE the steel floor (hollow cavity + mound heaped on top).
          const topY = this.world.getSurfaceY(ix, iz);
          const startAboveY = Math.max(0, Math.ceil(floorTopWorldY - 0.5));
          const endAboveY = Math.min(topY, Math.floor(floorTopWorldY + 18));
          if (endAboveY >= startAboveY) {
            let colAbove = 0;
            for (let py = startAboveY; py <= endAboveY; py += 1) {
              const mat = this.world.get(ix, py, iz);
              if (mat !== MaterialId.Empty && MATERIALS[mat].phase !== "liquid") {
                colAbove += 1;
              }
            }
            overburdenVoxels += colAbove * areaWeight;
          }

          // 2. Check for solid subsoil directly BENEATH the steel floor underside.
          const rawProbeY = clamp(Math.floor(floorBotWorldY), 0, this.world.height - 1);
          const minBelowY = Math.max(0, rawProbeY - 2);
          if (topY >= minBelowY) {
            const probeBelowY = Math.min(topY, rawProbeY);
            for (let py = probeBelowY; py >= minBelowY; py -= 1) {
              const mat = this.world.get(ix, py, iz);
              if (mat !== MaterialId.Empty && MATERIALS[mat].phase !== "liquid") {
                subsoilCols += areaWeight;
                break;
              }
            }
          }
        }
      }

      const overburdenLoad =
        clamp(overburdenVoxels / OVERBURDEN_FULL_VOXELS, 0, 1) * floorCarryFactor;
      const subsoilRatio = clamp(subsoilCols / ANCHOR_FULL_SUBSOIL_COLS, 0, 1);
      const anchorLoad =
        clamp(overburdenVoxels / ANCHOR_FULL_VOXELS, 0, 1) * subsoilRatio * floorCarryFactor;

      b.overburdenLoad = overburdenLoad;
      b.anchorLoad = anchorLoad;
      this.hasOverburdenSnapshot = true;
    }

    // When sandwiched between heavy overburden above and subsoil below, physically anchor the
    // skid-steer's forward drive and yaw (pulling straight back out feels milder extraction drag).
    const anchorLoad = b.anchorLoad;
    if (anchorLoad > 0.04) {
      const pullingBack = command.throttle < -0.05;
      // Scale clamping drag progressively: light digs stay nimble, while plunging deep under
      // hundreds of voxels of overburden squeezes and anchors the machine firmly in place.
      const deepAnchor = anchorLoad * anchorLoad;
      const linearDrag = pullingBack
        ? clamp(anchorLoad * 0.08, 0, 0.08)
        : clamp(anchorLoad * 0.22 + deepAnchor * 0.4, 0, 0.62);
      const yawDrag = pullingBack
        ? clamp(anchorLoad * 0.16, 0, 0.16)
        : clamp(anchorLoad * 0.2 + deepAnchor * 0.34, 0, 0.54);
      loader.applyBucketResistance(linearDrag, yawDrag);
    }
  }

  /** Try placing one shaved/displaced voxel into a collected low pocket strictly below `targetGradeY`. */
  private tryFillLowPocket(
    lowCount: number,
    lowCursor: number,
    targetGradeY: number,
    mat: MaterialId,
    shade: number,
  ): number {
    for (let tries = 0; tries < lowCount; tries += 1) {
      const slot = (lowCursor + tries) % lowCount;
      const tx = this.edgeLowX[slot] ?? 0;
      const tz = this.edgeLowZ[slot] ?? 0;
      const ty = this.edgeLowY[slot] ?? 0;
      if (ty >= targetGradeY || this.world.getSurfaceY(tx, tz) + 1 >= targetGradeY) {
        continue;
      }
      if (this.world.placeDebrisVoxel(tx, ty, tz, mat, shade)) {
        this.edgeLowY[slot] = ty + 1;
        return (slot + 1) % lowCount;
      }
    }
    return -1;
  }
}
