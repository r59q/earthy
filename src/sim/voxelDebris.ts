import type { Boulder3D } from "./boulder3d.ts";
import { CARDINAL_PERMS, DIAGONAL_PERMS, PERM_INDICES } from "./directions.ts";
import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import {
  createIdentityQuat,
  integrateQuaternion,
  type MutableQuat,
  type MutableVec3,
  rotateVectorByQuaternion,
} from "./quat.ts";
import {
  type BallisticLaunchResult,
  type BallisticSweepResult,
  CLOD_BOUNCE_PROFILE,
  CLOD_LAUNCH_PROFILE,
  commitBallisticStep,
  computeBallisticLaunch,
  type ExcavationBatchContext,
  type RadialDirectionResult,
  reflectBallisticBounce,
  SPRAY_BOUNCE_PROFILE,
  SPRAY_LAUNCH_PROFILE,
  sweepBallisticParticle,
} from "./voxelBallistics.ts";
import {
  CLOD_MAX_VOXELS,
  ClodPool,
  DustPool,
  EjectaPool,
  MAX_VOXEL_CLODS,
  MAX_VOXEL_DUST,
  MAX_VOXEL_EJECTA,
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
} from "./voxelDebrisPools.ts";
import type { VoxelGridReadonly } from "./voxelTypes.ts";

export {
  CLOD_MAX_VOXELS,
  MAX_VOXEL_CLODS,
  MAX_VOXEL_DUST,
  MAX_VOXEL_EJECTA,
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
};

export const MAX_DEBRIS_QUEUE = 16384;

const CLOD_BUCKET_COUNT = 4096;
const CLOD_BUCKET_MASK = CLOD_BUCKET_COUNT - 1;

const EJECTA_GRAVITY = 175;
const EJECTA_AIR_DRAG = 0.32;
const EJECTA_MAX_AGE = 260;
const CLOD_AIR_DRAG = 0.16;
const CLOD_MAX_AGE = 280;
const DUST_GRAVITY = 42;
const DUST_AIR_DRAG = 2.4;

const MIN_SPRAY_BOUNCE_SPEED = 22;
const MIN_SPRAY_BOUNCE_SPEED_SQ = MIN_SPRAY_BOUNCE_SPEED * MIN_SPRAY_BOUNCE_SPEED;
const MIN_CLOD_BOUNCE_SPEED = 20;
const MIN_CLOD_BOUNCE_SPEED_SQ = MIN_CLOD_BOUNCE_SPEED * MIN_CLOD_BOUNCE_SPEED;
const CLOD_SHATTER_SPEED = 46;
const CLOD_SHATTER_SPEED_SQ = CLOD_SHATTER_SPEED * CLOD_SHATTER_SPEED;

const FLAG_DEBRIS = 1;
const FLAG_QUEUED = 2;

/** Configuration for a directional ballistic debris launch batch (e.g., accelerating tire roost). */
export interface DirectionalDebrisBatchConfig {
  readonly contactX: number;
  readonly contactY: number;
  readonly contactZ: number;
  /** Unit horizontal launch direction X (e.g., opposite driven wheel direction). */
  readonly dirX: number;
  /** Unit horizontal launch direction Z (e.g., opposite driven wheel direction). */
  readonly dirZ: number;
  readonly backSpeedMin: number;
  readonly backSpeedMax: number;
  readonly liftSpeedMin: number;
  readonly liftSpeedMax: number;
  /** Half-width of symmetric lateral velocity spread perpendicular to `(dirX, dirZ)`. */
  readonly lateralSpread: number;
  readonly rearOffsetMin: number;
  readonly rearOffsetMax: number;
  readonly liftOffsetMin: number;
  readonly liftOffsetMax: number;
  readonly escapeRadius: number;
  readonly dustSizeMin: number;
  readonly dustSizeMax: number;
  readonly dustAgeMin: number;
  readonly dustAgeMax: number;
  readonly maxDustCount: number;
  readonly clodBounceChance: number;
  readonly ejectaBounceChance: number;
}

/** Mutable summary filled by {@link VoxelDebrisSystem.flushDirectionalBatch}. */
export interface DirectionalDebrisFlushStats {
  launchedClods: number;
  launchedClodVoxels: number;
  launchedEjecta: number;
  dustEmitted: number;
}

type MutableDirectionalBatchConfig = {
  -readonly [K in keyof DirectionalDebrisBatchConfig]: DirectionalDebrisBatchConfig[K];
};

interface ClodCentroidScratch {
  cx: number;
  cy: number;
  cz: number;
  avgHardness: number;
  maxRadius: number;
}

/** Host grid contract implemented by {@link VoxelWorld} so debris updates stay chunk-synchronized. */
export interface VoxelDebrisHost extends VoxelGridReadonly {
  readonly size: number;
  readonly boulder: Boulder3D | null;
  getSurfaceY?(x: number, z: number): number;
  isBlockedBySolid?(x: number, y: number, z: number): boolean;
  nextBit(): number;
  nextInt(maxExclusive: number): number;
  nextFloat(): number;
  placeDebrisVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): boolean;
  moveDebrisVoxel(sx: number, sy: number, sz: number, tx: number, ty: number, tz: number): void;
  clearDebrisVoxel(x: number, y: number, z: number): void;
  wasUpdatedThisTick(x: number, y: number, z: number): boolean;
}

/**
 * Build a precomputed 3D local deposit search table sorted by proximity and
 * preferring upward/horizontal packing so multi-voxel clods always seat cleanly.
 */
function buildDepositOffsets3D(): Int8Array {
  const entries: Array<{ dx: number; dy: number; dz: number; score: number }> = [];
  for (let dy = -1; dy <= 3; dy += 1) {
    for (let dz = -2; dz <= 2; dz += 1) {
      for (let dx = -2; dx <= 2; dx += 1) {
        const horizSq = dx * dx + dz * dz;
        if (horizSq > 5) {
          continue;
        }
        const yPenalty = dy < 0 ? 4.5 : dy * 1.35;
        entries.push({ dx, dy, dz, score: horizSq + yPenalty * yPenalty });
      }
    }
  }
  entries.sort((a, b) => a.score - b.score || a.dy - b.dy || a.dz - b.dz || a.dx - b.dx);
  const out = new Int8Array(entries.length * 3);
  let cursor = 0;
  for (const e of entries) {
    out[cursor++] = e.dx;
    out[cursor++] = e.dy;
    out[cursor++] = e.dz;
  }
  return out;
}

const DEPOSIT_OFFSETS_3D = buildDepositOffsets3D();

/**
 * Zero-allocation, deterministic 3D debris engine managing:
 * - Single-voxel 360° ballistic sprays (`MAX_VOXEL_EJECTA`)
 * - Tumbling multi-voxel 3D clods/fragments (`MAX_VOXEL_CLODS` × up to 8 voxels each)
 * - Short-lived fine dust/splash bursts (`MAX_VOXEL_DUST`)
 * - 3D angle-of-repose rim slumping with guaranteed zero floating disconnected voxels
 */
/**
 * Lazy 4096-entry paged byte flag store so huge Drive worlds allocate 0 bytes when
 * no rim-slumping debris is active, while keeping O(1) bit lookups and fast reset.
 */
class PagedByteFlags {
  private static readonly PAGE_SHIFT = 12;
  private static readonly PAGE_SIZE = 1 << PagedByteFlags.PAGE_SHIFT;
  private static readonly PAGE_MASK = PagedByteFlags.PAGE_SIZE - 1;

  private readonly pages: (Uint8Array | undefined)[];
  private readonly dirtyPages: number[] = [];

  constructor(size: number) {
    const pageCount = Math.ceil(Math.max(1, size) / PagedByteFlags.PAGE_SIZE);
    this.pages = new Array<Uint8Array | undefined>(pageCount).fill(undefined);
  }

  get(idx: number): number {
    const page = this.pages[idx >>> PagedByteFlags.PAGE_SHIFT];
    return page ? (page[idx & PagedByteFlags.PAGE_MASK] ?? 0) : 0;
  }

  set(idx: number, value: number): void {
    const pageIdx = idx >>> PagedByteFlags.PAGE_SHIFT;
    let page = this.pages[pageIdx];
    if (!page) {
      if (value === 0) {
        return;
      }
      page = new Uint8Array(PagedByteFlags.PAGE_SIZE);
      this.pages[pageIdx] = page;
      this.dirtyPages.push(pageIdx);
    }
    page[idx & PagedByteFlags.PAGE_MASK] = value;
  }

  clear(): void {
    for (let i = 0; i < this.dirtyPages.length; i += 1) {
      const pageIdx = this.dirtyPages[i];
      if (pageIdx !== undefined) {
        this.pages[pageIdx] = undefined;
      }
    }
    this.dirtyPages.length = 0;
  }
}

export class VoxelDebrisSystem {
  private readonly ejectaPool: EjectaPool;
  private readonly clodPool: ClodPool;
  private readonly dustPool: DustPool;

  // Pre-allocated epoch-stamped open-addressed table for zero-alloc 2x2x2 spatial clod grouping.
  private readonly clodBucketKey = new Int32Array(CLOD_BUCKET_COUNT);
  private readonly clodBucketSlot = new Int32Array(CLOD_BUCKET_COUNT);
  private readonly clodBucketStamp = new Uint32Array(CLOD_BUCKET_COUNT);
  private batchEpoch = 0;
  private batchClodStart = 0;
  private dirBatchDirectEjecta = 0;
  private dirBatchDustEmitted = 0;
  private readonly dirBatch: MutableDirectionalBatchConfig = {
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    dirX: 1,
    dirZ: 0,
    backSpeedMin: 0,
    backSpeedMax: 0,
    liftSpeedMin: 0,
    liftSpeedMax: 0,
    lateralSpread: 0,
    rearOffsetMin: 0,
    rearOffsetMax: 0,
    liftOffsetMin: 0,
    liftOffsetMax: 0,
    escapeRadius: 1,
    dustSizeMin: 0.2,
    dustSizeMax: 0.4,
    dustAgeMin: 12,
    dustAgeMax: 20,
    maxDustCount: 0,
    clodBounceChance: 0,
    ejectaBounceChance: 0,
  };
  private readonly batch: ExcavationBatchContext = {
    originX: 0,
    originY: 0,
    originZ: 0,
    surfaceY: 0,
    craterRadius: 1,
    speed: 0,
    boulderRadius: 0,
    maxRange: 0,
    minY: 0,
  };

  // Pre-allocated scratch holders for zero-allocation ballistic and quaternion math.
  private readonly radialScratch: RadialDirectionResult = { x: 1, z: 0, horizDist: 0 };
  private readonly centroidScratch: ClodCentroidScratch = {
    cx: 0,
    cy: 0,
    cz: 0,
    avgHardness: 0,
    maxRadius: 0.75,
  };
  private readonly launchScratch: BallisticLaunchResult = {
    spawnX: 0,
    spawnY: 0,
    spawnZ: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    dirX: 1,
    dirZ: 0,
  };
  private readonly sweepScratch: BallisticSweepResult = {
    outcome: "airborne",
    x: 0,
    y: 0,
    z: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    hitCellX: 0,
    hitCellY: 0,
    hitCellZ: 0,
  };
  private readonly rotatedOffsetScratch: MutableVec3 = { x: 0, y: 0, z: 0 };
  private readonly clodQuatScratch: MutableQuat = createIdentityQuat();
  private readonly defaultFlushStatsScratch: DirectionalDebrisFlushStats = {
    launchedClods: 0,
    launchedClodVoxels: 0,
    launchedEjecta: 0,
    dustEmitted: 0,
  };

  // Bounded queue + lazy paged per-voxel flags for 3D rim settling and overhang slumping.
  private readonly debrisQueue = new Uint32Array(MAX_DEBRIS_QUEUE);
  private readonly debrisFlags: PagedByteFlags;
  private debrisCount = 0;
  private settlingSteps = 0;
  private boundedImpactX = 0;
  private boundedImpactZ = 0;
  private boundedMaxRange = 0;
  private boundedMinY = 0;
  private depositedVoxels = 0;
  private exitedVoxels = 0;

  readonly ejectaView: ReadonlyVoxelEjectaView;
  readonly clodView: ReadonlyVoxelClodView;
  readonly dustView: ReadonlyVoxelDustView;

  constructor(
    worldSize: number,
    ejectaCapacity = MAX_VOXEL_EJECTA,
    clodCapacity = MAX_VOXEL_CLODS,
    dustCapacity = MAX_VOXEL_DUST,
  ) {
    this.ejectaPool = new EjectaPool(ejectaCapacity);
    this.clodPool = new ClodPool(clodCapacity, CLOD_MAX_VOXELS);
    this.dustPool = new DustPool(dustCapacity);
    this.debrisFlags = new PagedByteFlags(worldSize);
    this.ejectaView = this.ejectaPool.view;
    this.clodView = this.clodPool.view;
    this.dustView = this.dustPool.view;
  }

  get ejectaCount(): number {
    return this.ejectaPool.count;
  }

  get clodCount(): number {
    return this.clodPool.count;
  }

  get airborneVoxelCount(): number {
    return this.ejectaPool.count + this.clodPool.totalVoxels;
  }

  get dustCount(): number {
    return this.dustPool.count;
  }

  /** Total airborne debris voxels deposited back onto the grid since the last reset. */
  get depositedVoxelCount(): number {
    return this.depositedVoxels;
  }

  /** Total airborne debris voxels that exited world bounds or could not be deposited since the last reset. */
  get exitedVoxelCount(): number {
    return this.exitedVoxels;
  }

  get isActive(): boolean {
    return (
      this.ejectaPool.count > 0 ||
      this.clodPool.count > 0 ||
      this.dustPool.count > 0 ||
      this.debrisCount > 0
    );
  }

  reset(): void {
    this.ejectaPool.reset();
    this.clodPool.reset();
    this.dustPool.reset();
    this.debrisCount = 0;
    this.settlingSteps = 0;
    this.boundedMaxRange = 0;
    this.boundedMinY = 0;
    this.depositedVoxels = 0;
    this.exitedVoxels = 0;
    this.debrisFlags.clear();
  }

  configureBoundedImpact(
    impactX: number,
    impactZ: number,
    maxRange: number,
    minY: number,
    settlingSteps: number,
  ): void {
    this.boundedImpactX = impactX;
    this.boundedImpactZ = impactZ;
    this.boundedMaxRange = maxRange;
    this.boundedMinY = minY;
    this.settlingSteps = Math.max(this.settlingSteps, settlingSteps);
  }

  bumpSettlingSteps(minSteps: number): void {
    this.settlingSteps = Math.max(this.settlingSteps, minSteps);
  }

  enqueueDebrisCell(idx: number, markAsDebris = true): void {
    const existing = this.debrisFlags.get(idx);
    if (markAsDebris) {
      this.debrisFlags.set(idx, existing | FLAG_DEBRIS);
    }
    if ((existing & FLAG_QUEUED) !== 0 || this.debrisCount >= MAX_DEBRIS_QUEUE) {
      return;
    }
    this.debrisFlags.set(idx, this.debrisFlags.get(idx) | FLAG_QUEUED);
    this.debrisQueue[this.debrisCount++] = idx;
  }

  /**
   * Begin collecting excavated voxels from a 3D penetration substep or direct impact.
   * Nearby cohesive voxels are automatically grouped into tumbling multi-voxel clods.
   */
  beginExcavationBatch(
    originX: number,
    originY: number,
    originZ: number,
    surfaceY: number,
    craterRadius: number,
    speed: number,
    boulderRadius: number,
    maxRange = 0,
    minY = 0,
  ): void {
    this.batchEpoch = (this.batchEpoch + 1) >>> 0;
    if (this.batchEpoch === 0) {
      this.clodBucketStamp.fill(0);
      this.batchEpoch = 1;
    }
    this.batchClodStart = this.clodPool.count;
    this.batch.originX = originX;
    this.batch.originY = originY;
    this.batch.originZ = originZ;
    this.batch.surfaceY = surfaceY;
    this.batch.craterRadius = Math.max(1, craterRadius);
    this.batch.speed = speed;
    this.batch.boulderRadius = boulderRadius;
    this.batch.maxRange = maxRange;
    this.batch.minY = minY;
  }

  /** Add one excavated voxel to the active batch (grouped into a clod or launched as spray). */
  addExcavatedVoxel(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): void {
    const forceClod = this.ejectaPool.count >= this.ejectaPool.capacity * 0.72;
    const cohesion = MATERIALS[material].clodCohesion;
    const wantsClod = forceClod || (cohesion > 0 && host.nextFloat() < cohesion);

    if (wantsClod && this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return;
    }

    if (this.ejectaPool.count < this.ejectaPool.capacity) {
      this.launchSingleSpray(host, x, y, z, material, shade);
      return;
    }

    // Fallback: try clod pool if sprays saturated, otherwise deposit directly on rim so zero mass is lost.
    if (this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return;
    }
    this.depositAndAccountVoxel(
      host,
      x,
      y,
      z,
      material,
      shade,
      this.batch.maxRange,
      this.batch.minY,
    );
  }

  /** Finalize all clods assembled during the current excavation batch and launch them in 360°. */
  flushExcavationBatch(host: VoxelDebrisHost): void {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    // Iterate backwards so promoting singleton clods to sprays via swap-remove stays valid.
    for (let c = this.clodPool.count - 1; c >= this.batchClodStart; c -= 1) {
      const count = clodData.voxelCount[c] ?? 0;
      const base = c * CLOD_MAX_VOXELS;
      if (count <= 0) {
        this.clodPool.removeAt(c);
        continue;
      }

      if (count === 1 && this.ejectaPool.count < this.ejectaPool.capacity) {
        const vx = Math.floor(clodVoxels.voxelOffsetX[base] ?? 0);
        const vy = Math.floor(clodVoxels.voxelOffsetY[base] ?? 0);
        const vz = Math.floor(clodVoxels.voxelOffsetZ[base] ?? 0);
        const mat = (clodVoxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
        const shade = clodVoxels.voxelShade[base] ?? 0;
        this.clodPool.removeAt(c);
        this.launchSingleSpray(host, vx, vy, vz, mat, shade);
        continue;
      }

      this.finalizeAndLaunchClod(host, c);
    }
  }

  /**
   * Begin collecting caller-supplied displaced voxels for a directional ballistic launch
   * (such as soil thrown up and behind an accelerating tire). Does not mutate the terrain grid.
   */
  beginDirectionalBatch(config: DirectionalDebrisBatchConfig): void {
    this.batchEpoch = (this.batchEpoch + 1) >>> 0;
    if (this.batchEpoch === 0) {
      this.clodBucketStamp.fill(0);
      this.batchEpoch = 1;
    }
    this.batchClodStart = this.clodPool.count;
    this.dirBatchDirectEjecta = 0;
    this.dirBatchDustEmitted = 0;

    const dirLen = Math.hypot(config.dirX, config.dirZ);
    const dirX = dirLen > 1e-6 ? config.dirX / dirLen : 1;
    const dirZ = dirLen > 1e-6 ? config.dirZ / dirLen : 0;

    const dst = this.dirBatch;
    dst.contactX = config.contactX;
    dst.contactY = config.contactY;
    dst.contactZ = config.contactZ;
    dst.dirX = dirX;
    dst.dirZ = dirZ;
    dst.backSpeedMin = Math.max(0, config.backSpeedMin);
    dst.backSpeedMax = Math.max(dst.backSpeedMin, config.backSpeedMax);
    dst.liftSpeedMin = Math.max(0, config.liftSpeedMin);
    dst.liftSpeedMax = Math.max(dst.liftSpeedMin, config.liftSpeedMax);
    dst.lateralSpread = Math.max(0, config.lateralSpread);
    dst.rearOffsetMin = Math.max(0, config.rearOffsetMin);
    dst.rearOffsetMax = Math.max(dst.rearOffsetMin, config.rearOffsetMax);
    dst.liftOffsetMin = Math.max(0, config.liftOffsetMin);
    dst.liftOffsetMax = Math.max(dst.liftOffsetMin, config.liftOffsetMax);
    dst.escapeRadius = Math.max(0.5, config.escapeRadius);
    dst.dustSizeMin = Math.max(0.05, config.dustSizeMin);
    dst.dustSizeMax = Math.max(dst.dustSizeMin, config.dustSizeMax);
    dst.dustAgeMin = Math.max(1, Math.floor(config.dustAgeMin));
    dst.dustAgeMax = Math.max(dst.dustAgeMin, Math.floor(config.dustAgeMax));
    dst.maxDustCount = Math.max(0, Math.floor(config.maxDustCount));
    dst.clodBounceChance = clamp(config.clodBounceChance, 0, 1);
    dst.ejectaBounceChance = clamp(config.ejectaBounceChance, 0, 1);
  }

  /**
   * Attempt to accept one displaced voxel into the active directional launch batch.
   * Returns `true` when accepted into `clodPool` or `ejectaPool`, or `false` when pools are full
   * (without mutating the voxel grid so the caller keeps full ownership of unlaunched voxels).
   */
  tryAddDirectionalVoxel(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    const forceClod = this.ejectaPool.count >= this.ejectaPool.capacity * 0.72;
    const cohesion = MATERIALS[material].clodCohesion;
    const wantsClod = forceClod || (cohesion > 0 && host.nextFloat() < cohesion);

    if (wantsClod && this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return true;
    }

    if (this.ejectaPool.count < this.ejectaPool.capacity) {
      this.launchDirectionalSingleEjecta(host, x, y, z, material, shade);
      this.dirBatchDirectEjecta += 1;
      return true;
    }

    if (this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return true;
    }

    return false;
  }

  /** Finalize and launch all clods assembled during the active directional batch. */
  flushDirectionalBatch(
    host: VoxelDebrisHost,
    out: DirectionalDebrisFlushStats = this.defaultFlushStatsScratch,
  ): DirectionalDebrisFlushStats {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    let launchedClods = 0;
    let launchedClodVoxels = 0;
    let promotedEjecta = 0;

    for (let c = this.clodPool.count - 1; c >= this.batchClodStart; c -= 1) {
      const count = clodData.voxelCount[c] ?? 0;
      const base = c * CLOD_MAX_VOXELS;
      if (count <= 0) {
        this.clodPool.removeAt(c);
        continue;
      }

      if (count === 1 && this.ejectaPool.count < this.ejectaPool.capacity) {
        const vx = Math.floor(clodVoxels.voxelOffsetX[base] ?? 0);
        const vy = Math.floor(clodVoxels.voxelOffsetY[base] ?? 0);
        const vz = Math.floor(clodVoxels.voxelOffsetZ[base] ?? 0);
        const mat = (clodVoxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
        const shade = clodVoxels.voxelShade[base] ?? 0;
        this.clodPool.removeAt(c);
        this.launchDirectionalSingleEjecta(host, vx, vy, vz, mat, shade);
        promotedEjecta += 1;
        continue;
      }

      this.finalizeAndLaunchDirectionalClod(host, c);
      launchedClods += 1;
      launchedClodVoxels += count;
    }

    out.launchedClods = launchedClods;
    out.launchedClodVoxels = launchedClodVoxels;
    out.launchedEjecta = this.dirBatchDirectEjecta + promotedEjecta;
    out.dustEmitted = this.dirBatchDustEmitted;
    return out;
  }

  /** Emit a short-lived fine dust/splash particle for tactile impact feedback. */
  spawnDust(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    material: MaterialId,
    shade: number,
    size: number,
    maxAge: number,
  ): void {
    this.dustPool.spawn(x, y, z, vx, vy, vz, material, shade, size, maxAge);
  }

  /** Advance airborne dust, single-voxel sprays, tumbling multi-voxel clods, and 3D settling. */
  step(host: VoxelDebrisHost, dtSeconds: number): void {
    const dt = dtSeconds > 0 ? dtSeconds : 1 / 60;
    if (this.dustPool.count > 0) {
      this.stepDust(dt);
    }
    if (this.ejectaPool.count > 0) {
      this.stepEjecta(host, dt);
    }
    if (this.clodPool.count > 0) {
      this.stepClods(host, dt);
    }
    if (this.debrisCount > 0) {
      this.stepDebris(host);
    }
  }

  /**
   * Scan around a resting boulder's shell to ensure no adjacent rim voxel is left
   * hovering unsupported after the boulder finishes settling.
   */
  wakeUnsupportedNearBoulder(host: VoxelDebrisHost, boulder: Boulder3D): void {
    const r = boulder.radius + 1.5;
    const minX = Math.max(0, Math.floor(boulder.x - r));
    const maxX = Math.min(host.width - 1, Math.floor(boulder.x + r));
    const minY = Math.max(1, Math.floor(boulder.y - r));
    const maxY = Math.min(host.height - 1, Math.floor(boulder.y + r + 2));
    const minZ = Math.max(0, Math.floor(boulder.z - r));
    const maxZ = Math.min(host.depth - 1, Math.floor(boulder.z + r));

    for (let y = minY; y <= maxY; y += 1) {
      const yOffset = y * host.strideY;
      for (let z = minZ; z <= maxZ; z += 1) {
        const rowOffset = yOffset + z * host.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const mat = host.getCell(x, y, z);
          const spec = MATERIALS[mat];
          if (spec.phase !== "solid" || spec.hardness >= UNYIELDING_HARDNESS) {
            continue;
          }
          if (host.getCell(x, y - 1, z) === MaterialId.Empty) {
            this.enqueueDebrisCell(rowOffset + x, true);
          }
        }
      }
    }
  }

  private tryAppendToBatchClod(
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    // Group neighboring voxels into 2x2x2 spatial cells (12-bit bx/bz, 8-bit by -> up to 8192x512x8192).
    const bx = x >> 1;
    const by = y >> 1;
    const bz = z >> 1;
    const key = ((by & 0xff) << 24) | ((bz & 0xfff) << 12) | (bx & 0xfff);
    let slot =
      ((Math.imul(bx, 73856093) ^ Math.imul(by, 19349663) ^ Math.imul(bz, 83492791)) >>> 0) &
      CLOD_BUCKET_MASK;

    for (let probe = 0; probe < 16; probe += 1) {
      const stamp = this.clodBucketStamp[slot] ?? 0;
      if (stamp !== this.batchEpoch) {
        const clodIndex = this.clodPool.allocateWithFirstVoxel(
          x + 0.5,
          y + 0.5,
          z + 0.5,
          material,
          shade,
        );
        if (clodIndex < 0) {
          return false;
        }
        this.clodBucketStamp[slot] = this.batchEpoch;
        this.clodBucketKey[slot] = key;
        this.clodBucketSlot[slot] = clodIndex;
        return true;
      }

      if (this.clodBucketKey[slot] === key) {
        const clodIndex = this.clodBucketSlot[slot] ?? -1;
        if (
          clodIndex >= this.batchClodStart &&
          this.clodPool.appendVoxel(clodIndex, x + 0.5, y + 0.5, z + 0.5, material, shade)
        ) {
          return true;
        }
      }

      slot = (slot + 1) & CLOD_BUCKET_MASK;
    }

    return false;
  }

  private recenterClodVoxels(base: number, count: number): ClodCentroidScratch {
    const clodVoxels = this.clodPool.voxels;
    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    let avgHardness = 0;
    for (let k = 0; k < count; k += 1) {
      sumX += clodVoxels.voxelOffsetX[base + k] ?? 0;
      sumY += clodVoxels.voxelOffsetY[base + k] ?? 0;
      sumZ += clodVoxels.voxelOffsetZ[base + k] ?? 0;
      const mat = (clodVoxels.voxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      avgHardness += MATERIALS[mat].hardness;
    }

    const invCount = 1 / count;
    const cx = sumX * invCount;
    const cy = sumY * invCount;
    const cz = sumZ * invCount;
    avgHardness *= invCount;

    let maxRadius = 0.75;
    for (let k = 0; k < count; k += 1) {
      const lx = (clodVoxels.voxelOffsetX[base + k] ?? 0) - cx;
      const ly = (clodVoxels.voxelOffsetY[base + k] ?? 0) - cy;
      const lz = (clodVoxels.voxelOffsetZ[base + k] ?? 0) - cz;
      clodVoxels.voxelOffsetX[base + k] = lx;
      clodVoxels.voxelOffsetY[base + k] = ly;
      clodVoxels.voxelOffsetZ[base + k] = lz;
      const dist = Math.sqrt(lx * lx + ly * ly + lz * lz) + 0.45;
      if (dist > maxRadius) {
        maxRadius = dist;
      }
    }

    const out = this.centroidScratch;
    out.cx = cx;
    out.cy = cy;
    out.cz = cz;
    out.avgHardness = avgHardness;
    out.maxRadius = maxRadius;
    return out;
  }

  private finalizeAndLaunchClod(host: VoxelDebrisHost, c: number): void {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    const count = clodData.voxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const { cx, cy, cz, avgHardness, maxRadius } = this.recenterClodVoxels(base, count);

    const massFactor = Math.max(0.68, 1 - (count - 2) * 0.045);
    const mobility = Math.max(0.58, 1 - avgHardness * 0.32) * massFactor;
    const launch = computeBallisticLaunch(
      host,
      host.width,
      host.height,
      host.depth,
      this.batch,
      cx,
      cy,
      cz,
      mobility,
      false,
      EJECTA_GRAVITY,
      CLOD_LAUNCH_PROFILE,
      this.radialScratch,
      this.launchScratch,
    );

    clodData.x[c] = launch.spawnX;
    clodData.y[c] = launch.spawnY;
    clodData.z[c] = launch.spawnZ;
    clodData.previousX[c] = launch.spawnX;
    clodData.previousY[c] = launch.spawnY;
    clodData.previousZ[c] = launch.spawnZ;
    clodData.vx[c] = launch.vx;
    clodData.vy[c] = launch.vy;
    clodData.vz[c] = launch.vz;

    clodData.qx[c] = 0;
    clodData.qy[c] = 0;
    clodData.qz[c] = 0;
    clodData.qw[c] = 1;
    clodData.previousQx[c] = 0;
    clodData.previousQy[c] = 0;
    clodData.previousQz[c] = 0;
    clodData.previousQw[c] = 1;

    // Tumbling angular velocity coupled with outward motion plus organic spin jitter.
    const spinBase = 3.5 + host.nextFloat() * 7.5;
    clodData.wx[c] = launch.dirZ * spinBase + (host.nextFloat() - 0.5) * 4.5;
    clodData.wy[c] = (host.nextFloat() - 0.5) * 6.0;
    clodData.wz[c] = -launch.dirX * spinBase + (host.nextFloat() - 0.5) * 4.5;

    clodData.radius[c] = maxRadius;
    clodData.age[c] = 0;
    clodData.bounces[c] = count >= 3 ? 1 + host.nextInt(2) : 1;
    clodData.craterX[c] = this.batch.originX;
    clodData.craterZ[c] = this.batch.originZ;
    clodData.craterRadius[c] = this.batch.craterRadius + 1.5;
    clodData.surfaceY[c] = this.batch.surfaceY;
    clodData.maxRange[c] = this.batch.maxRange;
    clodData.minY[c] = this.batch.minY;

    // Emit a short-lived fine dust puff from the launch of cohesive clods.
    if (host.nextInt(2) === 0) {
      const repMat = (clodVoxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
      const repShade = clodVoxels.voxelShade[base] ?? 0;
      this.spawnDust(
        launch.spawnX,
        launch.spawnY,
        launch.spawnZ,
        launch.vx * 0.45 + (host.nextFloat() - 0.5) * 14,
        launch.vy * 0.5 + 8 + host.nextFloat() * 14,
        launch.vz * 0.45 + (host.nextFloat() - 0.5) * 14,
        repMat,
        repShade,
        0.35 + host.nextFloat() * 0.45,
        18 + host.nextInt(22),
      );
    }
  }

  private launchSingleSpray(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): void {
    const spec = MATERIALS[material];
    const hardness = spec.hardness;
    const mobility = Math.max(0.6, 1 - hardness * 0.34);
    const isSoft = spec.phase === "solid" && hardness < 0.5;
    const launch = computeBallisticLaunch(
      host,
      host.width,
      host.height,
      host.depth,
      this.batch,
      x + 0.5,
      y + 0.5,
      z + 0.5,
      mobility,
      isSoft,
      EJECTA_GRAVITY,
      SPRAY_LAUNCH_PROFILE,
      this.radialScratch,
      this.launchScratch,
    );

    this.ejectaPool.spawn(
      launch.spawnX,
      launch.spawnY,
      launch.spawnZ,
      launch.vx,
      launch.vy,
      launch.vz,
      material,
      shade,
      host.nextBit(),
      this.batch.originX,
      this.batch.originZ,
      this.batch.craterRadius + 1.5,
      this.batch.surfaceY,
      this.batch.maxRange,
      this.batch.minY,
    );

    if (host.nextInt(5) === 0) {
      this.spawnDust(
        launch.spawnX,
        launch.spawnY,
        launch.spawnZ,
        launch.vx * 0.55 + (host.nextFloat() - 0.5) * 16,
        launch.vy * 0.55 + 10 + host.nextFloat() * 14,
        launch.vz * 0.55 + (host.nextFloat() - 0.5) * 16,
        material,
        shade,
        0.25 + host.nextFloat() * 0.35,
        15 + host.nextInt(20),
      );
    }
  }

  private finalizeAndLaunchDirectionalClod(host: VoxelDebrisHost, c: number): void {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    const count = clodData.voxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const cfg = this.dirBatch;
    const { cx, cy, cz, avgHardness, maxRadius } = this.recenterClodVoxels(base, count);

    const dirX = cfg.dirX;
    const dirZ = cfg.dirZ;
    const rightX = -dirZ;
    const rightZ = dirX;
    const massFactor = Math.max(0.74, 1 - (count - 2) * 0.035);
    const mobility = Math.max(0.62, 1 - avgHardness * 0.28) * massFactor;

    const rearOffset =
      cfg.rearOffsetMin + host.nextFloat() * (cfg.rearOffsetMax - cfg.rearOffsetMin);
    const liftOffset =
      cfg.liftOffsetMin + host.nextFloat() * (cfg.liftOffsetMax - cfg.liftOffsetMin);
    const spawnX = clamp(cx + dirX * rearOffset, 0.5, host.width - 0.5);
    const spawnY = clamp(Math.max(cy, cfg.contactY) + liftOffset, 0.5, host.height - 0.5);
    const spawnZ = clamp(cz + dirZ * rearOffset, 0.5, host.depth - 0.5);

    const backSpeed =
      (cfg.backSpeedMin + host.nextFloat() * (cfg.backSpeedMax - cfg.backSpeedMin)) * mobility;
    const liftSpeed =
      (cfg.liftSpeedMin + host.nextFloat() * (cfg.liftSpeedMax - cfg.liftSpeedMin)) * mobility;
    const lateral = (host.nextFloat() - 0.5) * 2 * cfg.lateralSpread;

    const vx = dirX * backSpeed + rightX * lateral;
    const vy = liftSpeed;
    const vz = dirZ * backSpeed + rightZ * lateral;

    clodData.x[c] = spawnX;
    clodData.y[c] = spawnY;
    clodData.z[c] = spawnZ;
    clodData.previousX[c] = spawnX;
    clodData.previousY[c] = spawnY;
    clodData.previousZ[c] = spawnZ;
    clodData.vx[c] = vx;
    clodData.vy[c] = vy;
    clodData.vz[c] = vz;

    clodData.qx[c] = 0;
    clodData.qy[c] = 0;
    clodData.qz[c] = 0;
    clodData.qw[c] = 1;
    clodData.previousQx[c] = 0;
    clodData.previousQy[c] = 0;
    clodData.previousQz[c] = 0;
    clodData.previousQw[c] = 1;

    const spinBase = 4.0 + host.nextFloat() * 7.0;
    clodData.wx[c] = dirZ * spinBase + (host.nextFloat() - 0.5) * 3.5;
    clodData.wy[c] = (host.nextFloat() - 0.5) * 4.5;
    clodData.wz[c] = -dirX * spinBase + (host.nextFloat() - 0.5) * 3.5;

    clodData.radius[c] = maxRadius;
    clodData.age[c] = 0;
    clodData.bounces[c] = host.nextFloat() < cfg.clodBounceChance ? 1 : 0;
    clodData.craterX[c] = cfg.contactX;
    clodData.craterZ[c] = cfg.contactZ;
    clodData.craterRadius[c] = cfg.escapeRadius;
    clodData.surfaceY[c] = cfg.contactY;
    clodData.maxRange[c] = 0;
    clodData.minY[c] = 0;

    if (this.dirBatchDustEmitted < cfg.maxDustCount) {
      const repMat = (clodVoxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
      const repShade = clodVoxels.voxelShade[base] ?? 0;
      const dustSize = cfg.dustSizeMin + host.nextFloat() * (cfg.dustSizeMax - cfg.dustSizeMin);
      const dustAge = cfg.dustAgeMin + host.nextInt(cfg.dustAgeMax - cfg.dustAgeMin + 1);
      if (
        this.dustPool.spawn(
          spawnX,
          spawnY,
          spawnZ,
          vx * 0.45 + rightX * (host.nextFloat() - 0.5) * 6,
          vy * 0.38 + 3 + host.nextFloat() * 5,
          vz * 0.45 + rightZ * (host.nextFloat() - 0.5) * 6,
          repMat,
          repShade,
          dustSize,
          dustAge,
        )
      ) {
        this.dirBatchDustEmitted += 1;
      }
    }
  }

  private launchDirectionalSingleEjecta(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): void {
    const cfg = this.dirBatch;
    const dirX = cfg.dirX;
    const dirZ = cfg.dirZ;
    const rightX = -dirZ;
    const rightZ = dirX;
    const mobility = Math.max(0.66, 1 - MATERIALS[material].hardness * 0.3);

    const rearOffset =
      cfg.rearOffsetMin + host.nextFloat() * (cfg.rearOffsetMax - cfg.rearOffsetMin);
    const liftOffset =
      cfg.liftOffsetMin + host.nextFloat() * (cfg.liftOffsetMax - cfg.liftOffsetMin);
    const spawnX = clamp(x + 0.5 + dirX * rearOffset, 0.5, host.width - 0.5);
    const spawnY = clamp(Math.max(y + 0.5, cfg.contactY) + liftOffset, 0.5, host.height - 0.5);
    const spawnZ = clamp(z + 0.5 + dirZ * rearOffset, 0.5, host.depth - 0.5);

    const backSpeed =
      (cfg.backSpeedMin + host.nextFloat() * (cfg.backSpeedMax - cfg.backSpeedMin)) *
      mobility *
      1.06;
    const liftSpeed =
      (cfg.liftSpeedMin + host.nextFloat() * (cfg.liftSpeedMax - cfg.liftSpeedMin)) *
      mobility *
      1.04;
    const lateral = (host.nextFloat() - 0.5) * 2 * cfg.lateralSpread;

    const vx = dirX * backSpeed + rightX * lateral;
    const vy = liftSpeed;
    const vz = dirZ * backSpeed + rightZ * lateral;
    const bounces = host.nextFloat() < cfg.ejectaBounceChance ? 1 : 0;

    this.ejectaPool.spawn(
      spawnX,
      spawnY,
      spawnZ,
      vx,
      vy,
      vz,
      material,
      shade,
      bounces,
      cfg.contactX,
      cfg.contactZ,
      cfg.escapeRadius,
      cfg.contactY,
      0,
      0,
    );

    if (this.dirBatchDustEmitted < cfg.maxDustCount && host.nextInt(3) === 0) {
      const dustSize = cfg.dustSizeMin + host.nextFloat() * (cfg.dustSizeMax - cfg.dustSizeMin);
      const dustAge = cfg.dustAgeMin + host.nextInt(cfg.dustAgeMax - cfg.dustAgeMin + 1);
      if (
        this.dustPool.spawn(
          spawnX,
          spawnY,
          spawnZ,
          vx * 0.42 + rightX * (host.nextFloat() - 0.5) * 5,
          vy * 0.35 + 2.5 + host.nextFloat() * 4.5,
          vz * 0.42 + rightZ * (host.nextFloat() - 0.5) * 5,
          material,
          shade,
          dustSize,
          dustAge,
        )
      ) {
        this.dirBatchDustEmitted += 1;
      }
    }
  }

  private stepDust(dt: number): void {
    const drag = 1 / (1 + DUST_AIR_DRAG * dt);
    const d = this.dustPool.data;
    let i = 0;
    while (i < this.dustPool.count) {
      const age = (d.age[i] ?? 0) + 1;
      const maxAge = d.maxAge[i] ?? 1;
      if (age >= maxAge) {
        this.dustPool.removeAt(i);
        continue;
      }
      const x = d.x[i] ?? 0;
      const y = d.y[i] ?? 0;
      const z = d.z[i] ?? 0;
      const vx = (d.vx[i] ?? 0) * drag;
      const vy = ((d.vy[i] ?? 0) - DUST_GRAVITY * dt) * drag;
      const vz = (d.vz[i] ?? 0) * drag;

      d.previousX[i] = x;
      d.previousY[i] = y;
      d.previousZ[i] = z;
      d.x[i] = x + vx * dt;
      d.y[i] = y + vy * dt;
      d.z[i] = z + vz * dt;
      d.vx[i] = vx;
      d.vy[i] = vy;
      d.vz[i] = vz;
      d.age[i] = age;
      i += 1;
    }
  }

  private stepEjecta(host: VoxelDebrisHost, dt: number): void {
    const drag = 1 / (1 + EJECTA_AIR_DRAG * dt);
    const e = this.ejectaPool.data;
    const sweep = this.sweepScratch;
    let i = 0;
    while (i < this.ejectaPool.count) {
      const age = (e.age[i] ?? 0) + 1;
      const x = e.x[i] ?? 0;
      const y = e.y[i] ?? 0;
      const z = e.z[i] ?? 0;
      const mat = (e.material[i] ?? MaterialId.Empty) as MaterialId;
      const shade = e.shade[i] ?? 0;
      const maxRange = e.maxRange[i] ?? 0;
      const minY = e.minY[i] ?? 0;

      if (age > EJECTA_MAX_AGE) {
        this.depositAndAccountVoxel(
          host,
          Math.floor(x),
          Math.floor(y),
          Math.floor(z),
          mat,
          shade,
          maxRange,
          minY,
        );
        this.ejectaPool.removeAt(i);
        continue;
      }

      e.previousX[i] = x;
      e.previousY[i] = y;
      e.previousZ[i] = z;

      let bounces = e.bounces[i] ?? 0;
      const outcome = sweepBallisticParticle(host, e, i, dt, drag, EJECTA_GRAVITY, 2, sweep);

      if (outcome === "out_of_bounds") {
        this.exitedVoxels += 1;
        this.ejectaPool.removeAt(i);
        continue;
      }

      if (outcome === "hit_floor") {
        if (minY <= 0) {
          this.depositAndAccountVoxel(
            host,
            Math.floor(sweep.x),
            0,
            Math.floor(sweep.z),
            mat,
            shade,
            maxRange,
            minY,
          );
        } else {
          this.exitedVoxels += 1;
        }
        this.ejectaPool.removeAt(i);
        continue;
      }

      if (outcome === "hit_solid") {
        const speedSq = sweep.vx * sweep.vx + sweep.vy * sweep.vy + sweep.vz * sweep.vz;
        if (bounces > 0 && speedSq > MIN_SPRAY_BOUNCE_SPEED_SQ) {
          // Landing bounce & scatter across 3D azimuth.
          reflectBallisticBounce(host, sweep, SPRAY_BOUNCE_PROFILE);
          bounces -= 1;
          if (host.nextInt(3) === 0) {
            this.spawnDust(
              sweep.x,
              sweep.y,
              sweep.z,
              (host.nextFloat() - 0.5) * 12,
              6 + host.nextFloat() * 10,
              (host.nextFloat() - 0.5) * 12,
              mat,
              shade,
              0.25,
              14 + host.nextInt(12),
            );
          }
        } else {
          this.depositAndAccountVoxel(
            host,
            Math.floor(sweep.x),
            Math.floor(sweep.y),
            Math.floor(sweep.z),
            mat,
            shade,
            maxRange,
            minY,
          );
          this.ejectaPool.removeAt(i);
          continue;
        }
      }

      commitBallisticStep(e, i, sweep, bounces, age);
      i += 1;
    }
  }

  private stepClods(host: VoxelDebrisHost, dt: number): void {
    const drag = 1 / (1 + CLOD_AIR_DRAG * dt);
    const c = this.clodPool.data;
    const voxels = this.clodPool.voxels;
    const sweep = this.sweepScratch;
    let i = 0;
    while (i < this.clodPool.count) {
      const age = (c.age[i] ?? 0) + 1;
      const x = c.x[i] ?? 0;
      const y = c.y[i] ?? 0;
      const z = c.z[i] ?? 0;
      const maxRange = c.maxRange[i] ?? 0;
      const minY = c.minY[i] ?? 0;

      if (age > CLOD_MAX_AGE) {
        this.depositClod(host, i, x, y, z, maxRange, minY);
        this.clodPool.removeAt(i);
        continue;
      }

      c.previousX[i] = x;
      c.previousY[i] = y;
      c.previousZ[i] = z;
      c.previousQx[i] = c.qx[i] ?? 0;
      c.previousQy[i] = c.qy[i] ?? 0;
      c.previousQz[i] = c.qz[i] ?? 0;
      c.previousQw[i] = c.qw[i] ?? 1;

      this.integrateClodOrientation(i, dt);

      let bounces = c.bounces[i] ?? 0;
      const outcome = sweepBallisticParticle(host, c, i, dt, drag, EJECTA_GRAVITY, 2.5, sweep);

      if (outcome === "out_of_bounds") {
        this.exitedVoxels += c.voxelCount[i] ?? 0;
        this.clodPool.removeAt(i);
        continue;
      }

      if (outcome === "hit_floor") {
        if (minY <= 0) {
          this.depositClod(host, i, sweep.x, 0.5, sweep.z, maxRange, minY);
        } else {
          this.exitedVoxels += c.voxelCount[i] ?? 0;
        }
        this.clodPool.removeAt(i);
        continue;
      }

      if (outcome === "hit_solid") {
        const speedSq = sweep.vx * sweep.vx + sweep.vy * sweep.vy + sweep.vz * sweep.vz;
        const count = c.voxelCount[i] ?? 0;

        if (
          bounces > 0 &&
          speedSq > CLOD_SHATTER_SPEED_SQ &&
          count >= 3 &&
          this.ejectaPool.count + count <= this.ejectaPool.capacity
        ) {
          // High-energy landing shatters the clod into core deposit + bouncing sprays + dust burst!
          this.shatterClod(
            host,
            i,
            sweep.x,
            sweep.y,
            sweep.z,
            sweep.vx,
            sweep.vy,
            sweep.vz,
            maxRange,
            minY,
          );
          this.clodPool.removeAt(i);
          continue;
        }

        if (bounces > 0 && speedSq > MIN_CLOD_BOUNCE_SPEED_SQ) {
          // Tumbling heavy clod bounce with scatter and fresh spin.
          reflectBallisticBounce(host, sweep, CLOD_BOUNCE_PROFILE);
          c.wx[i] = (host.nextFloat() - 0.5) * 11;
          c.wy[i] = (host.nextFloat() - 0.5) * 8;
          c.wz[i] = (host.nextFloat() - 0.5) * 11;
          bounces -= 1;

          const base = i * CLOD_MAX_VOXELS;
          const repMat = (voxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
          const repShade = voxels.voxelShade[base] ?? 0;
          this.spawnDust(
            sweep.x,
            sweep.y,
            sweep.z,
            (host.nextFloat() - 0.5) * 14,
            8 + host.nextFloat() * 12,
            (host.nextFloat() - 0.5) * 14,
            repMat,
            repShade,
            0.4,
            16 + host.nextInt(16),
          );
        } else {
          this.depositClod(host, i, sweep.x, sweep.y, sweep.z, maxRange, minY);
          this.clodPool.removeAt(i);
          continue;
        }
      }

      commitBallisticStep(c, i, sweep, bounces, age);
      i += 1;
    }
  }

  private integrateClodOrientation(c: number, dt: number): void {
    const data = this.clodPool.data;
    const wx = (data.wx[c] ?? 0) * 0.992;
    const wy = (data.wy[c] ?? 0) * 0.992;
    const wz = (data.wz[c] ?? 0) * 0.992;
    data.wx[c] = wx;
    data.wy[c] = wy;
    data.wz[c] = wz;

    const q = integrateQuaternion(
      data.qx[c] ?? 0,
      data.qy[c] ?? 0,
      data.qz[c] ?? 0,
      data.qw[c] ?? 1,
      wx,
      wy,
      wz,
      dt,
      this.clodQuatScratch,
    );
    data.qx[c] = q.qx;
    data.qy[c] = q.qy;
    data.qz[c] = q.qz;
    data.qw[c] = q.qw;
  }

  private shatterClod(
    host: VoxelDebrisHost,
    c: number,
    px: number,
    py: number,
    pz: number,
    vx: number,
    vy: number,
    vz: number,
    maxRange: number,
    minY: number,
  ): void {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    const count = clodData.voxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const qx = clodData.qx[c] ?? 0;
    const qy = clodData.qy[c] ?? 0;
    const qz = clodData.qz[c] ?? 0;
    const qw = clodData.qw[c] ?? 1;
    const craterX = clodData.craterX[c] ?? 0;
    const craterZ = clodData.craterZ[c] ?? 0;
    const craterRadius = clodData.craterRadius[c] ?? 0;
    const surfaceY = clodData.surfaceY[c] ?? 0;

    // Deposit roughly half the clod as the shattered core and scatter the rest as bouncing sprays.
    const coreKeep = Math.max(1, Math.floor(count / 2));
    for (let k = 0; k < count; k += 1) {
      const lx = clodVoxels.voxelOffsetX[base + k] ?? 0;
      const ly = clodVoxels.voxelOffsetY[base + k] ?? 0;
      const lz = clodVoxels.voxelOffsetZ[base + k] ?? 0;
      const mat = (clodVoxels.voxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      const shade = clodVoxels.voxelShade[base + k] ?? 0;

      const rot = rotateVectorByQuaternion(qx, qy, qz, qw, lx, ly, lz, this.rotatedOffsetScratch);
      const wx = px + rot.x;
      const wy = py + rot.y;
      const wz = pz + rot.z;

      if (k < coreKeep) {
        this.depositAndAccountVoxel(
          host,
          Math.floor(wx),
          Math.floor(wy),
          Math.floor(wz),
          mat,
          shade,
          maxRange,
          minY,
        );
      } else {
        const theta = host.nextFloat() * Math.PI * 2;
        const scatter = 8 + host.nextFloat() * 16;
        const sx = clamp(wx, 0.5, host.width - 0.5);
        const sy = clamp(wy, 0.5, host.height - 0.5);
        const sz = clamp(wz, 0.5, host.depth - 0.5);
        const spawned = this.ejectaPool.spawn(
          sx,
          sy,
          sz,
          vx * 0.38 + Math.cos(theta) * scatter,
          Math.abs(vy) * 0.24 + 8 + host.nextFloat() * 14,
          vz * 0.38 + Math.sin(theta) * scatter,
          mat,
          shade,
          0,
          craterX,
          craterZ,
          craterRadius,
          surfaceY,
          maxRange,
          minY,
        );
        if (!spawned) {
          this.depositAndAccountVoxel(
            host,
            Math.floor(sx),
            Math.floor(sy),
            Math.floor(sz),
            mat,
            shade,
            maxRange,
            minY,
          );
        }
      }
    }

    const repMat = (clodVoxels.voxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
    const repShade = clodVoxels.voxelShade[base] ?? 0;
    for (let d = 0; d < 2; d += 1) {
      this.spawnDust(
        px,
        py,
        pz,
        (host.nextFloat() - 0.5) * 18,
        10 + host.nextFloat() * 14,
        (host.nextFloat() - 0.5) * 18,
        repMat,
        repShade,
        0.45,
        18 + host.nextInt(16),
      );
    }
  }

  private depositClod(
    host: VoxelDebrisHost,
    c: number,
    px: number,
    py: number,
    pz: number,
    maxRange: number,
    minY: number,
  ): void {
    const clodData = this.clodPool.data;
    const clodVoxels = this.clodPool.voxels;
    const count = clodData.voxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const qx = clodData.qx[c] ?? 0;
    const qy = clodData.qy[c] ?? 0;
    const qz = clodData.qz[c] ?? 0;
    const qw = clodData.qw[c] ?? 1;

    for (let k = 0; k < count; k += 1) {
      const lx = clodVoxels.voxelOffsetX[base + k] ?? 0;
      const ly = clodVoxels.voxelOffsetY[base + k] ?? 0;
      const lz = clodVoxels.voxelOffsetZ[base + k] ?? 0;
      const mat = (clodVoxels.voxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      const shade = clodVoxels.voxelShade[base + k] ?? 0;

      // Rotate local clod offset by current tumbling quaternion so landed chunks keep 3D orientation.
      const rot = rotateVectorByQuaternion(qx, qy, qz, qw, lx, ly, lz, this.rotatedOffsetScratch);

      this.depositAndAccountVoxel(
        host,
        Math.floor(px + rot.x),
        Math.floor(py + rot.y),
        Math.floor(pz + rot.z),
        mat,
        shade,
        maxRange,
        minY,
      );
    }
  }

  private depositAndAccountVoxel(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
    maxRange: number,
    minY: number,
  ): void {
    if (this.depositVoxel(host, x, y, z, material, shade, maxRange, minY)) {
      this.depositedVoxels += 1;
    } else {
      this.exitedVoxels += 1;
    }
  }

  private depositVoxel(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    material: MaterialId,
    shade: number,
    maxRange: number,
    minY: number,
  ): boolean {
    let startX = clamp(x, 0, host.width - 1);
    const startY = clamp(y, 0, host.height - 1);
    let startZ = clamp(z, 0, host.depth - 1);

    // If landing right over or inside the boulder volume, deflect outward past the boulder rim.
    const rock = host.boulder;
    if (rock && rock.state !== "exited") {
      const inVerticalShadow = startY + 0.5 >= rock.y - rock.radius;
      if (inVerticalShadow) {
        const ox = startX + 0.5 - rock.x;
        const oz = startZ + 0.5 - rock.z;
        const horizDistSq = ox * ox + oz * oz;
        const deflectThresh = rock.radius + 1.1;
        if (horizDistSq < deflectThresh * deflectThresh) {
          const pushR = rock.radius + 1.35;
          let dx: number;
          let dz: number;
          if (horizDistSq > 0.01) {
            const invDist = 1 / Math.sqrt(horizDistSq);
            dx = ox * invDist;
            dz = oz * invDist;
          } else {
            const theta = host.nextFloat() * Math.PI * 2;
            dx = Math.cos(theta);
            dz = Math.sin(theta);
          }
          startX = clamp(Math.round(rock.x + dx * pushR), 0, host.width - 1);
          startZ = clamp(Math.round(rock.z + dz * pushR), 0, host.depth - 1);
        }
      }
    }

    // Search precomputed 3D neighborhood shell for a valid empty voxel outside the boulder.
    for (let k = 0; k < DEPOSIT_OFFSETS_3D.length; k += 3) {
      const tx = startX + (DEPOSIT_OFFSETS_3D[k] ?? 0);
      const ty = startY + (DEPOSIT_OFFSETS_3D[k + 1] ?? 0);
      const tz = startZ + (DEPOSIT_OFFSETS_3D[k + 2] ?? 0);
      if (this.tryCommitDeposit(host, tx, ty, tz, material, shade, maxRange, minY)) {
        return true;
      }
    }

    // Last resort: scan upward from startY + 1 to find the lowest open pocket in the column.
    for (let ty = startY + 1; ty < host.height; ty += 1) {
      if (this.tryCommitDeposit(host, startX, ty, startZ, material, shade, maxRange, minY)) {
        return true;
      }
    }
    return false;
  }

  private tryCommitDeposit(
    host: VoxelDebrisHost,
    tx: number,
    ty: number,
    tz: number,
    material: MaterialId,
    shade: number,
    maxRange: number,
    minY: number,
  ): boolean {
    if (!host.inBounds(tx, ty, tz)) {
      return false;
    }
    if (maxRange > 0) {
      const limit = maxRange + 0.5;
      const dx = tx - this.boundedImpactX;
      const dz = tz - this.boundedImpactZ;
      if (dx * dx + dz * dz > limit * limit || ty < minY) {
        return false;
      }
    }
    if (host.getCell(tx, ty, tz) !== MaterialId.Empty) {
      return false;
    }
    if (this.isBlockedByRigidBody(host, tx, ty, tz)) {
      return false;
    }

    if (!host.placeDebrisVoxel(tx, ty, tz, material, shade)) {
      return false;
    }
    // Only immobile solids need the solid-debris slumping queue; powders and liquids settle
    // directly through the cellular automata stepper.
    if (MATERIALS[material].phase === "solid") {
      this.enqueueDebrisCell(host.indexOf(tx, ty, tz), true);
      this.settlingSteps = Math.max(this.settlingSteps, 120);
    }
    return true;
  }

  private isBlockedByBoulder(host: VoxelDebrisHost, x: number, y: number, z: number): boolean {
    const rock = host.boulder;
    return rock !== null && rock.state !== "exited" && rock.containsCell(x, y, z, 0.2);
  }

  private isBlockedByRigidBody(host: VoxelDebrisHost, x: number, y: number, z: number): boolean {
    return this.isBlockedByBoulder(host, x, y, z) || host.isBlockedBySolid?.(x, y, z) === true;
  }

  private stepDebris(host: VoxelDebrisHost): void {
    const strideY = host.strideY;
    const strideZ = host.strideZ;
    const allowSlumping = this.settlingSteps > 0;

    // Take snapshot of current queue length so newly woken neighbors are processed on the next tick
    // without distorting the pass, while still keeping them in the compacted queue.
    const initialCount = this.debrisCount;
    let moved = false;
    let unsupportedRemaining = 0;

    // Clear queued flag for items being popped from the front; we will write surviving items in-place.
    let writeCount = 0;
    for (let i = 0; i < initialCount; i += 1) {
      const idx = this.debrisQueue[i] ?? 0;
      this.debrisFlags.set(idx, this.debrisFlags.get(idx) & ~FLAG_QUEUED);

      const y = Math.floor(idx / strideY);
      const rem = idx - y * strideY;
      const z = Math.floor(rem / strideZ);
      const x = rem - z * strideZ;

      const mat = host.getCell(x, y, z);
      if (MATERIALS[mat].phase !== "solid") {
        this.debrisFlags.set(idx, 0);
        continue;
      }

      if (host.wasUpdatedThisTick(x, y, z)) {
        this.keepInQueue(idx, writeCount);
        writeCount += 1;
        continue;
      }

      if (y === 0) {
        // Seated on bedrock floor y = 0: fully supported.
        continue;
      }

      const belowY = y - 1;
      const belowIdx = idx - strideY;
      const belowEmpty = host.getCell(x, belowY, z) === MaterialId.Empty;

      // 1. Unsupported voxel: ALWAYS fall straight down (or roll off the boulder shoulder).
      if (belowEmpty) {
        if (this.boundedMaxRange > 0 && y <= this.boundedMinY) {
          host.clearDebrisVoxel(x, y, z);
          this.exitedVoxels += 1;
          this.debrisFlags.set(idx, 0);
          this.wakeAboveAfterMove(host, x, y, z);
          moved = true;
          continue;
        }

        const blockedByBoulder = this.isBlockedByBoulder(host, x, belowY, z);
        const blockedBySolid = !blockedByBoulder && host.isBlockedBySolid?.(x, belowY, z) === true;
        if (!blockedByBoulder && !blockedBySolid) {
          this.relocateDebris(host, x, y, z, idx, x, belowY, z, belowIdx);
          this.keepInQueue(belowIdx, writeCount);
          writeCount += 1;
          moved = true;
          unsupportedRemaining += 1;
          continue;
        }

        if (blockedBySolid) {
          // Empty air below is occupied by an external rigid solid (e.g. loader steel bucket):
          // slide naturally down-slope off the steel plate, or rest solidly on top until it moves.
          if (this.trySlumpSlope3D(host, x, y, z, idx, belowY, mat, writeCount) === 1) {
            writeCount += 1;
            moved = true;
            unsupportedRemaining += 1;
            continue;
          }
          this.keepInQueue(idx, writeCount);
          writeCount += 1;
          unsupportedRemaining += 1;
          continue;
        }

        // Empty air below is occupied by the boulder sphere: slide radially off the boulder shoulder.
        if (this.trySlideOffBoulder(host, x, y, z, idx, writeCount)) {
          writeCount += 1;
          moved = true;
          unsupportedRemaining += 1;
          continue;
        }

        // If boulder is still moving, keep retrying; once boulder is landed, this voxel is
        // stably wedged against the boulder flank and solid crater wall.
        if (host.boulder && host.boulder.state !== "landed") {
          this.keepInQueue(idx, writeCount);
          writeCount += 1;
          unsupportedRemaining += 1;
        }
        continue;
      }

      // 2. Supported directly below: slump across 3D cardinal & diagonal slopes for natural repose.
      if (!allowSlumping) {
        continue;
      }

      const slumpState = this.trySlumpSlope3D(host, x, y, z, idx, belowY, mat, writeCount);
      if (slumpState === 1) {
        writeCount += 1;
        moved = true;
      } else if (this.ejectaPool.count > 0 || this.clodPool.count > 0) {
        // Keep active rim cells warm while ejecta are still landing nearby.
        this.keepInQueue(idx, writeCount);
        writeCount += 1;
      }
    }

    // Compact any newly woken cells appended after `initialCount` during this pass.
    for (let i = initialCount; i < this.debrisCount; i += 1) {
      const idx = this.debrisQueue[i] ?? 0;
      this.debrisQueue[writeCount++] = idx;
      const y = Math.floor(idx / strideY);
      if (y > 0) {
        const rem = idx - y * strideY;
        const z = Math.floor(rem / strideZ);
        const x = rem - z * strideZ;
        if (host.getCell(x, y - 1, z) === MaterialId.Empty) {
          unsupportedRemaining += 1;
        }
      }
    }

    if (this.settlingSteps > 0) {
      this.settlingSteps -= 1;
    }

    if (moved || unsupportedRemaining > 0 || this.ejectaPool.count > 0 || this.clodPool.count > 0) {
      this.debrisCount = writeCount;
    } else {
      // Clear queued bits cleanly when going quiescent.
      for (let i = 0; i < writeCount; i += 1) {
        const idx = this.debrisQueue[i] ?? 0;
        this.debrisFlags.set(idx, this.debrisFlags.get(idx) & ~FLAG_QUEUED);
      }
      this.debrisCount = 0;
    }
  }

  private keepInQueue(idx: number, writePos: number): void {
    this.debrisQueue[writePos] = idx;
    this.debrisFlags.set(idx, this.debrisFlags.get(idx) | FLAG_QUEUED);
  }

  private relocateDebris(
    host: VoxelDebrisHost,
    sx: number,
    sy: number,
    sz: number,
    sourceIdx: number,
    tx: number,
    ty: number,
    tz: number,
    targetIdx: number,
  ): void {
    host.moveDebrisVoxel(sx, sy, sz, tx, ty, tz);
    this.debrisFlags.set(sourceIdx, 0);
    this.debrisFlags.set(targetIdx, this.debrisFlags.get(targetIdx) | FLAG_DEBRIS);
    this.wakeAboveAfterMove(host, sx, sy, sz);
  }

  private wakeAboveAfterMove(host: VoxelDebrisHost, x: number, y: number, z: number): void {
    const aboveY = y + 1;
    if (aboveY >= host.height) {
      return;
    }

    // Directly above the vacated cell: ANY yieldable solid is now unsupported and MUST wake!
    const directMat = host.getCell(x, aboveY, z);
    const directSpec = MATERIALS[directMat];
    if (directSpec.phase === "solid" && directSpec.hardness < UNYIELDING_HARDNESS) {
      this.enqueueDebrisCell(host.indexOf(x, aboveY, z), true);
    }

    // Upper cardinal neighbors: wake if they are already rim debris so mounds slump cohesively.
    this.wakeDebrisIfMarked(host, x + 1, aboveY, z);
    this.wakeDebrisIfMarked(host, x - 1, aboveY, z);
    this.wakeDebrisIfMarked(host, x, aboveY, z + 1);
    this.wakeDebrisIfMarked(host, x, aboveY, z - 1);
  }

  private wakeDebrisIfMarked(host: VoxelDebrisHost, x: number, y: number, z: number): void {
    if (!host.inBounds(x, y, z)) {
      return;
    }
    const nIdx = host.indexOf(x, y, z);
    if ((this.debrisFlags.get(nIdx) & FLAG_DEBRIS) !== 0) {
      this.enqueueDebrisCell(nIdx, true);
    }
  }

  private trySlideOffBoulder(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    idx: number,
    writePos: number,
  ): boolean {
    const rock = host.boulder;
    if (!rock) {
      return false;
    }
    const ox = x + 0.5 - rock.x;
    const oz = z + 0.5 - rock.z;
    const prefDx = ox > 0.1 ? 1 : ox < -0.1 ? -1 : host.nextBit() === 0 ? -1 : 1;
    const prefDz = oz > 0.1 ? 1 : oz < -0.1 ? -1 : host.nextBit() === 0 ? -1 : 1;

    // Try diagonal-down, cardinal-down, then horizontal step outward away from the boulder axis.
    if (this.trySlideCandidate(host, x, y, z, idx, x + prefDx, y - 1, z + prefDz, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x + prefDx, y - 1, z, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x, y - 1, z + prefDz, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x + prefDx, y, z + prefDz, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x + prefDx, y, z, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x, y, z + prefDz, writePos)) {
      return true;
    }
    if (this.trySlideCandidate(host, x, y, z, idx, x - prefDx, y - 1, z + prefDz, writePos)) {
      return true;
    }
    return this.trySlideCandidate(host, x, y, z, idx, x + prefDx, y - 1, z - prefDz, writePos);
  }

  private trySlideCandidate(
    host: VoxelDebrisHost,
    sx: number,
    sy: number,
    sz: number,
    sourceIdx: number,
    tx: number,
    ty: number,
    tz: number,
    writePos: number,
  ): boolean {
    if (!host.inBounds(tx, ty, tz)) {
      return false;
    }
    if (host.getCell(tx, ty, tz) !== MaterialId.Empty) {
      return false;
    }
    if (this.isBlockedByRigidBody(host, tx, ty, tz)) {
      return false;
    }
    const targetIdx = host.indexOf(tx, ty, tz);
    this.relocateDebris(host, sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx);
    this.keepInQueue(targetIdx, writePos);
    return true;
  }

  /**
   * Attempt to slump a supported solid debris voxel down a cardinal or diagonal 3D slope.
   * Returns `1` if moved, `2` if an open slope existed but the random slump roll held, or `0` if fully boxed in.
   */
  private trySlumpSlope3D(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    idx: number,
    belowY: number,
    material: MaterialId,
    writePos: number,
  ): 0 | 1 | 2 {
    const baseChance = MATERIALS[material].slumpChance;
    let hasOpenSlope = false;

    // 1. Cardinal slopes (±X, ±Z) in uniformly random order.
    const cardinalBase = host.nextInt(PERM_INDICES.length) * 8;
    for (let k = 0; k < 8; k += 2) {
      const dx = CARDINAL_PERMS[cardinalBase + k] ?? 0;
      const dz = CARDINAL_PERMS[cardinalBase + k + 1] ?? 0;
      const tx = x + dx;
      const tz = z + dz;
      if (!this.canSlumpTo(host, tx, belowY, tz)) {
        continue;
      }
      hasOpenSlope = true;
      const targetIdx = host.indexOf(tx, belowY, tz);
      const steepDrop = belowY > 0 && host.getCell(tx, belowY - 1, tz) === MaterialId.Empty;
      if (steepDrop || host.nextFloat() < baseChance) {
        this.relocateDebris(host, x, y, z, idx, tx, belowY, tz, targetIdx);
        this.keepInQueue(targetIdx, writePos);
        return 1;
      }
    }

    // 2. Diagonal slopes (±X, ±Z) for natural 3D conical rim skirts.
    const diagBase = host.nextInt(PERM_INDICES.length) * 8;
    for (let k = 0; k < 8; k += 2) {
      const dx = DIAGONAL_PERMS[diagBase + k] ?? 0;
      const dz = DIAGONAL_PERMS[diagBase + k + 1] ?? 0;
      const tx = x + dx;
      const tz = z + dz;
      if (!this.canSlumpTo(host, tx, belowY, tz)) {
        continue;
      }
      // Avoid squeezing diagonally through two solid adjacent walls at the same height.
      const sideAOpen = host.inBounds(tx, y, z) && host.getCell(tx, y, z) === MaterialId.Empty;
      const sideBOpen = host.inBounds(x, y, tz) && host.getCell(x, y, tz) === MaterialId.Empty;
      if (!sideAOpen && !sideBOpen) {
        continue;
      }
      hasOpenSlope = true;
      const targetIdx = host.indexOf(tx, belowY, tz);
      const steepDrop = belowY > 0 && host.getCell(tx, belowY - 1, tz) === MaterialId.Empty;
      if (steepDrop || host.nextFloat() < baseChance * 0.72) {
        this.relocateDebris(host, x, y, z, idx, tx, belowY, tz, targetIdx);
        this.keepInQueue(targetIdx, writePos);
        return 1;
      }
    }

    return hasOpenSlope ? 2 : 0;
  }

  private canSlumpTo(host: VoxelDebrisHost, tx: number, ty: number, tz: number): boolean {
    if (!host.inBounds(tx, ty, tz)) {
      return false;
    }
    if (this.boundedMaxRange > 0) {
      const limit = this.boundedMaxRange + 0.5;
      const dx = tx - this.boundedImpactX;
      const dz = tz - this.boundedImpactZ;
      if (dx * dx + dz * dz > limit * limit || ty < this.boundedMinY) {
        return false;
      }
    }
    if (host.getCell(tx, ty, tz) !== MaterialId.Empty) {
      return false;
    }
    return !this.isBlockedByRigidBody(host, tx, ty, tz);
  }
}
