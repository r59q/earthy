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
>;

/** Bucket 3D OBB bounds in bucket-local voxels (origin = quick-tach hinge, +X = floor -> teeth, +Y = floor normal). */
const BOX_MIN_X = -0.8;
const BOX_MAX_X = SKID_STEER_BUCKET_DEPTH + 3.6;
const BOX_MIN_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET - 0.35;
const BOX_MAX_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 10.6;
const BOX_HALF_Z = SKID_STEER_BUCKET_WIDTH * 0.5;
const BOX_CENTER_X = (BOX_MIN_X + BOX_MAX_X) * 0.5;
const BOX_CENTER_Y = (BOX_MIN_Y + BOX_MAX_Y) * 0.5;
const BOX_HALF_X = (BOX_MAX_X - BOX_MIN_X) * 0.5;
const BOX_HALF_Y = (BOX_MAX_Y - BOX_MIN_Y) * 0.5;

/** Open front cutting mouth bounds in bucket-local voxels (strictly front throat above the solid steel floor). */
const MOUTH_MIN_X = 7.5;
const MOUTH_CURL_MIN_X = 9.0;
const MOUTH_MIN_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 0.05;
const MOUTH_MAX_Y = 7.0;
const MOUTH_INNER_HALF_Z = BOX_HALF_Z - 1.0;

/** Closed exterior steel shell bounds (floor plate underside & back wall — never vacuums into cargo). */
const SHELL_FLOOR_TOP_Y = SKID_STEER_BUCKET_BOTTOM_OFFSET + 1.8;
const SHELL_BACK_MAX_X = 2.4;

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
/** Per-tick excavation & pushing budgets separating open cutting-mouth carving from cellular bulldozer pushing. */
const MAX_MOUTH_CUTS_PER_STEP = 44;
const MAX_PUSH_VOXELS_PER_STEP = 160;
const MAX_BACKDRAG_VOXELS_PER_STEP = 28;
/** Maximum horizontal voxel chain length shoved as a cohesive granular block before passive upward shear. */
const MAX_PUSH_CHAIN_LEN = 16;
/** Minimum horizontal travel speed (voxels/s) required to eject bow-wave / scraped clods ahead of the bucket. */
const MIN_CLOD_TRANSLATION_SPEED = 1.8;
/** Maximum vertical layers shaved off a single column per tick during carving vs full-blade pushing. */
const MAX_LAYERS_PER_COLUMN = 3;
const MAX_PUSH_LAYERS_PER_COLUMN = 12;
/** Minimum bucket edge/heel speed (voxels/s) required to actively excavate or scrape terrain. */
const MIN_CONTACT_MOTION = 0.9;
/** Carving drag scale per unit of excavated material hardness in a single tick. */
const CARVE_DRAG_PER_HARDNESS = 0.008;
const MAX_CARVE_DRAG = 0.14;

/**
 * Exact front boundary `bX` of the steel bucket profile at height `bY` (matching
 * `skidSteerBucketGeometry()`): `18.6` along the floor & forged teeth, tapering cleanly across
 * the beveled cheek lip to `13.2` along the side cheek plates — eliminating both the invisible
 * phantom gap ahead of a downward-tilted bucket and any dirt clipping back inside the bucket.
 */
function bucketFrontProfileX(bY: number): number {
  if (bY <= -1.2) {
    return BOX_MAX_X;
  }
  if (bY <= 1.8) {
    const t = (bY + 1.2) / 3.0;
    return BOX_MAX_X - t * (BOX_MAX_X - 13.2);
  }
  return 13.2;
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

  private prevEdgeX = Number.NaN;
  private prevEdgeY = Number.NaN;
  private prevEdgeZ = Number.NaN;
  private prevHeelX = Number.NaN;
  private prevHeelY = Number.NaN;
  private prevHeelZ = Number.NaN;

  readonly onStep: SkidSteerTerrainHandler = (loader, command, dt) =>
    this.update(loader, command, dt);

  constructor(world: SkidSteerTerrainWorld) {
    this.world = world;
  }

  update(loader: SkidSteer, command: SkidSteerCommand, dt: number): boolean {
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

    // 2. 3D geometric cutting-mouth carving and closed-shell grading/bulldozing.
    if (
      this.carveAndGrade3D(
        loader,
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

    this.world.beginDirectionalDebrisBatch({
      contactX: b.edgeWorldX,
      contactY: clamp(b.edgeWorldY, 1, this.world.height - 2),
      contactZ: b.edgeWorldZ,
      dirX,
      dirZ,
      backSpeedMin: pourSpeed * 0.3,
      backSpeedMax: pourSpeed,
      liftSpeedMin: clamp(vEdgeY * 0.25 - 6, -14, -1),
      liftSpeedMax: clamp(vEdgeY * 0.25 - 1, -10, 2),
      lateralSpread: 1.5,
      rearOffsetMin: 0.15,
      rearOffsetMax: 1.1,
      liftOffsetMin: -0.6,
      liftOffsetMax: 0.3,
      escapeRadius: 0.8,
      dustSizeMin: 0.55,
      dustSizeMax: 1.15,
      dustAgeMin: 12,
      dustAgeMax: 24,
      maxDustCount: 4,
      clodBounceChance: 0.1,
      ejectaBounceChance: 0.08,
    });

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
      this.world.flushDirectionalDebrisBatch();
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
    vEdgeX: number,
    vEdgeY: number,
    vEdgeZ: number,
    vHeelX: number,
    vHeelY: number,
    vHeelZ: number,
  ): boolean {
    const b = loader.bucket;
    const edgeSpeed = Math.hypot(vEdgeX, vEdgeY, vEdgeZ);
    const heelSpeed = Math.hypot(vHeelX, vHeelY, vHeelZ);
    const activeBoomPress = (command.boom ?? 0) < -0.1;
    const activeCurlInput = (command.bucketTilt ?? 0) > 0.1;

    // Require genuine physical motion (or downward hydraulic press) to disturb terrain.
    if (edgeSpeed < MIN_CONTACT_MOTION && heelSpeed < MIN_CONTACT_MOTION && !activeBoomPress) {
      return false;
    }

    // Decompose cutting-edge velocity into the bucket's own frame.
    const vMouthFwd = vEdgeX * this.bFwd.x + vEdgeY * this.bFwd.y + vEdgeZ * this.bFwd.z;
    const vMouthUp = vEdgeX * this.bUp.x + vEdgeY * this.bUp.y + vEdgeZ * this.bUp.z;
    const vHeelDown = -(vHeelX * this.bUp.x + vHeelY * this.bUp.y + vHeelZ * this.bUp.z);

    // Determine whether the open front cutting edge is physically feeding material into the scoop:
    // 1) Forward cutting: vehicle driving forward with bucket within a scoopable pitch window
    //    (steeply downward-tipped buckets act as a dozer/scraper blade rather than filling & spilling).
    const forwardCutting =
      loader.speed > 1.2 &&
      vMouthFwd > 1.0 &&
      b.worldPitch >= MIN_FORWARD_SLICE_PITCH &&
      b.worldPitch < MAX_FORWARD_SLICE_PITCH;
    // 2) Breakout curl: teeth actively sweeping upward through material engaged at the front lip
    //    (requires actual upward tooth velocity so holding curl at the mechanical stop does nothing).
    const curlingIntoMaterial =
      activeCurlInput &&
      vMouthUp > 1.2 &&
      b.worldPitch >= MIN_FORWARD_SLICE_PITCH &&
      b.worldPitch < 0.68;
    const mouthCanIngest = forwardCutting || curlingIntoMaterial;
    const backDragging = vMouthFwd < -0.8 || loader.speed < -0.2;
    const forwardPushing = loader.speed > 1.2 && !backDragging;
    const fullBladeBulldoze = forwardPushing && (!mouthCanIngest || b.cargoCount >= holdLimit);

    // Actual lowest ground-contact elevation of the bucket (never a raised heel high in the air!).
    const contactGroundY = Math.min(b.edgeWorldY, b.heelWorldY);
    // Collect low depressions near the leading scraping edge so shaved bumps fill hollows smoothly.
    const targetGradeY = Math.floor(contactGroundY);
    const lowCount = this.collectLowPockets(loader, backDragging, targetGradeY);

    // Compute exact horizontal world AABB enclosing the 3D rotated bucket OBB.
    const wCX = b.hingeWorldX + BOX_CENTER_X * this.bFwd.x + BOX_CENTER_Y * this.bUp.x;
    const wCZ = b.hingeWorldZ + BOX_CENTER_X * this.bFwd.z + BOX_CENTER_Y * this.bUp.z;
    const extX =
      Math.abs(this.bFwd.x) * BOX_HALF_X +
      Math.abs(this.bUp.x) * BOX_HALF_Y +
      Math.abs(this.bRight.x) * BOX_HALF_Z;
    const extZ =
      Math.abs(this.bFwd.z) * BOX_HALF_X +
      Math.abs(this.bUp.z) * BOX_HALF_Y +
      Math.abs(this.bRight.z) * BOX_HALF_Z;

    const minIX = Math.max(0, Math.floor(wCX - extX));
    const maxIX = Math.min(this.world.width - 1, Math.floor(wCX + extX));
    const minIZ = Math.max(0, Math.floor(wCZ - extZ));
    const maxIZ = Math.min(this.world.depth - 1, Math.floor(wCZ + extZ));

    // Sweep columns front-to-back along the bucket's forward direction so teeth carve the leading face first.
    const xForward = this.bFwd.x >= 0;
    const zForward = this.bFwd.z >= 0;
    const xStart = xForward ? maxIX : minIX;
    const xStep = xForward ? -1 : 1;
    const zStart = zForward ? maxIZ : minIZ;
    const zStep = zForward ? -1 : 1;

    const mouthMinX = forwardCutting ? MOUTH_MIN_X : MOUTH_CURL_MIN_X;
    const maxMouthCuts = activeBoomPress && edgeSpeed < 2.5 ? 10 : MAX_MOUTH_CUTS_PER_STEP;
    const maxShellGrades =
      activeBoomPress && heelSpeed < 2.5
        ? 10
        : fullBladeBulldoze
          ? MAX_PUSH_VOXELS_PER_STEP
          : MAX_BACKDRAG_VOXELS_PER_STEP;
    const maxColLayers = fullBladeBulldoze ? MAX_PUSH_LAYERS_PER_COLUMN : MAX_LAYERS_PER_COLUMN;

    // Dominant horizontal push direction for tumbled carved clods & scraped spoil.
    const avgVx = (vEdgeX + vHeelX) * 0.5;
    const avgVz = (vEdgeZ + vHeelZ) * 0.5;
    const avgHoriz = Math.hypot(avgVx, avgVz);
    const pushDirX = avgHoriz > 0.5 ? avgVx / avgHoriz : Math.cos(loader.chassis.heading);
    const pushDirZ = avgHoriz > 0.5 ? avgVz / avgHoriz : Math.sin(loader.chassis.heading);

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
        if (topY < 1) {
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

        const stopY = Math.max(yLo, yHi - maxColLayers + 1);
        for (let y = yHi; y >= stopY; y -= 1) {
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
          const frontLimitX = bucketFrontProfileX(bY);
          if (bX > frontLimitX) {
            continue;
          }

          const inOpenMouth =
            mouthCanIngest &&
            bX >= mouthMinX &&
            bX <= frontLimitX &&
            bY >= MOUTH_MIN_Y &&
            bY <= MOUTH_MAX_Y &&
            Math.abs(bZ) <= MOUTH_INNER_HALF_Z;

          const inClosedShell =
            !inOpenMouth &&
            ((forwardPushing && !mouthCanIngest) ||
              bY <= SHELL_FLOOR_TOP_Y ||
              bX <= SHELL_BACK_MAX_X ||
              backDragging ||
              activeBoomPress ||
              vHeelDown > 0.6);

          if (inOpenMouth) {
            if (mouthCuts >= maxMouthCuts) {
              continue;
            }
          } else if (inClosedShell) {
            if (shellGrades >= maxShellGrades) {
              continue;
            }
          } else {
            continue;
          }

          const shade = this.world.getShade(ix, y, iz);
          let moved = false;

          if (inOpenMouth) {
            // Genuine open-mouth cutting: feed central throat voxels into cargo up to gravity holdLimit,
            // while shearing a natural fraction off the teeth & outer cheek edges as tumbling clods!
            if (b.cargoCount < holdLimit) {
              const centralMouth = Math.abs(bZ) <= MOUTH_INNER_HALF_Z - 1.5 && bY <= 5.2;
              const captureChance = centralMouth ? 84 : 52;
              if (this.world.nextInt(100) < captureChance) {
                moved = loader.pushCargo(mat, shade, bZ);
              }
            }

            // Overflow or sheared edge dirt fills nearby low hollows under the cutting lip or
            // gets bulldozed forward into a rolling mound ahead of the bucket when full.
            if (!moved && lowCount > 0 && bY <= SHELL_FLOOR_TOP_Y + 0.8) {
              const filled = this.tryFillLowPocket(lowCount, lowCursor, targetGradeY, mat, shade);
              if (filled >= 0) {
                lowCursor = filled;
                moved = true;
              }
            }
            if (!moved && b.cargoCount >= holdLimit && avgHoriz >= MIN_CLOD_TRANSLATION_SPEED) {
              moved = this.tryCellularChainPush(
                loader,
                ix,
                y,
                iz,
                pushDirX,
                pushDirZ,
                targetGradeY,
                false,
                mat,
                shade,
              );
            }
          } else {
            // Closed steel underside / rear heel / back wall / downward dozer blade / reverse back-drag:
            // NEVER vacuums into cargo! Compacts loose snow/sand, fills nearby low hollows flush
            // with grade, or physically chain-pushes soil forward into an emergent rolling granular pile.
            if ((activeBoomPress || vHeelDown > 0.8) && this.world.compactVoxel(ix, y, iz)) {
              shellGrades += 1;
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
            (inOpenMouth || clodCount < maxShellClods)
          ) {
            const shiftDist = inOpenMouth ? 3.5 : 2.2;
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
              const launchSpeed = inOpenMouth
                ? Math.max(7, Math.min(24, avgHoriz * 0.3 + 5.5))
                : Math.max(2.0, Math.min(6.5, avgHoriz * 0.14 + 1.5));
              this.world.beginDirectionalDebrisBatch({
                contactX: b.edgeWorldX,
                contactY: clamp(contactGroundY, 1, this.world.height - 2),
                contactZ: b.edgeWorldZ,
                dirX: pushDirX,
                dirZ: pushDirZ,
                backSpeedMin: launchSpeed * 0.45,
                backSpeedMax: launchSpeed,
                liftSpeedMin: inOpenMouth ? 3.0 : 0.4,
                liftSpeedMax: inOpenMouth ? 8.0 : 1.8,
                lateralSpread: inOpenMouth ? 4.5 : 2.0,
                rearOffsetMin: 0.3,
                rearOffsetMax: inOpenMouth ? 1.8 : 0.9,
                liftOffsetMin: 0.1,
                liftOffsetMax: inOpenMouth ? 0.8 : 0.3,
                escapeRadius: 0.8,
                dustSizeMin: 0.45,
                dustSizeMax: 1.0,
                dustAgeMin: 10,
                dustAgeMax: 20,
                maxDustCount: inOpenMouth ? 4 : 2,
                clodBounceChance: inOpenMouth ? 0.14 : 0.05,
                ejectaBounceChance: inOpenMouth ? 0.12 : 0.04,
              });
            }
            if (this.world.addDirectionalDebrisVoxel(spawnX, launchY, spawnZ, mat, shade)) {
              clodCount += 1;
              moved = true;
            }
          }

          if (moved) {
            this.world.set(ix, y, iz, MaterialId.Empty);
            if (inOpenMouth) {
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
      this.world.flushDirectionalDebrisBatch();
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

    // Apply physical digging/plowing resistance back onto the loader chassis proportional to cut hardness.
    if (cutHardnessSum > 0) {
      loader.applyBucketResistance(
        clamp(cutHardnessSum * CARVE_DRAG_PER_HARDNESS, 0, MAX_CARVE_DRAG),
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

    for (let lz = -halfW; lz <= halfW && lowCount < this.edgeLowX.length; lz += 2) {
      const wx =
        b.hingeWorldX +
        scanBX * this.bFwd.x +
        SKID_STEER_BUCKET_BOTTOM_OFFSET * this.bUp.x +
        lz * this.bRight.x;
      const wz =
        b.hingeWorldZ +
        scanBX * this.bFwd.z +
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
    return lowCount;
  }

  /** Test whether voxel center `(x + 0.5, y + 0.5, z + 0.5)` lies inside the sloped 3D steel bucket. */
  private isInsideSteelBucket(loader: SkidSteer, x: number, y: number, z: number): boolean {
    const b = loader.bucket;
    const rdx = x + 0.5 - b.hingeWorldX;
    const rdy = y + 0.5 - b.hingeWorldY;
    const rdz = z + 0.5 - b.hingeWorldZ;
    const candBX = rdx * this.bFwd.x + rdy * this.bFwd.y + rdz * this.bFwd.z;
    const candBY = rdx * this.bUp.x + rdy * this.bUp.y + rdz * this.bUp.z;
    const candBZ = rdx * this.bRight.x + rdy * this.bRight.y + rdz * this.bRight.z;
    return (
      candBX >= BOX_MIN_X &&
      candBX <= bucketFrontProfileX(candBY) + 0.2 &&
      candBY >= BOX_MIN_Y &&
      candBY <= BOX_MAX_Y &&
      Math.abs(candBZ) <= BOX_HALF_Z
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
    // 1. Walk along the push ray until exiting the solid steel bucket profile.
    let startDist = 1;
    let fx = ix;
    let fz = iz;
    let foundOutside = false;
    for (let step = 1; step <= 18; step += 1) {
      const cx = Math.round(ix + pushDirX * step);
      const cz = Math.round(iz + pushDirZ * step);
      if (cx === fx && cz === fz) continue;
      fx = cx;
      fz = cz;
      if (!this.world.inBounds(fx, y, fz)) {
        return false;
      }
      if (!this.isInsideSteelBucket(loader, fx, y, fz)) {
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
            !this.isInsideSteelBucket(loader, tx, placeY, tz) &&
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
    //    Earthy's native 3D granular slumping then avalanches the steepened crest forward!
    const maxHeapY = Math.min(this.world.height - 2, Math.max(targetGradeY, y) + 11);
    let bestX = -1;
    let bestZ = -1;
    let bestY = maxHeapY + 1;
    let bestScore = Number.POSITIVE_INFINITY;
    let lastX = -1;
    let lastZ = -1;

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
      if (this.isInsideSteelBucket(loader, tx, placeY, tz)) continue;
      const score = placeY + dist * 0.45;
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
