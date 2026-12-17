import type { Boulder3D } from "./boulder3d.ts";
import { MATERIALS, MaterialId } from "./materials.ts";

/** Pre-allocated pool capacities sized for cubic O(r^3) 3D crater volumes. */
export const MAX_VOXEL_EJECTA = 8192;
export const MAX_VOXEL_CLODS = 2048;
export const CLOD_MAX_VOXELS = 8;
export const MAX_VOXEL_DUST = 2048;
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
const MIN_CLOD_BOUNCE_SPEED = 20;
const CLOD_SHATTER_SPEED = 46;

const FLAG_DEBRIS = 1;
const FLAG_QUEUED = 2;

/** Read-only view of active single-voxel 3D ballistic sprays for downstream 3D renderers. */
export interface ReadonlyVoxelEjectaView {
  readonly count: number;
  readonly capacity: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly vx: Readonly<Float32Array>;
  readonly vy: Readonly<Float32Array>;
  readonly vz: Readonly<Float32Array>;
  readonly material: Readonly<Uint8Array>;
  readonly shade: Readonly<Uint8Array>;
}

/** Read-only view of active tumbling multi-voxel 3D clods/fragments for downstream 3D renderers. */
export interface ReadonlyVoxelClodView {
  readonly count: number;
  readonly capacity: number;
  readonly maxVoxelsPerClod: number;
  readonly totalVoxels: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly vx: Readonly<Float32Array>;
  readonly vy: Readonly<Float32Array>;
  readonly vz: Readonly<Float32Array>;
  readonly qx: Readonly<Float32Array>;
  readonly qy: Readonly<Float32Array>;
  readonly qz: Readonly<Float32Array>;
  readonly qw: Readonly<Float32Array>;
  readonly previousQx: Readonly<Float32Array>;
  readonly previousQy: Readonly<Float32Array>;
  readonly previousQz: Readonly<Float32Array>;
  readonly previousQw: Readonly<Float32Array>;
  readonly radius: Readonly<Float32Array>;
  readonly voxelCount: Readonly<Uint8Array>;
  /** Indexed at `clodIndex * maxVoxelsPerClod + k` for `0 <= k < voxelCount[clodIndex]`. */
  readonly voxelOffsetX: Readonly<Float32Array>;
  readonly voxelOffsetY: Readonly<Float32Array>;
  readonly voxelOffsetZ: Readonly<Float32Array>;
  readonly voxelMaterial: Readonly<Uint8Array>;
  readonly voxelShade: Readonly<Uint8Array>;
}

/** Read-only view of short-lived fine dust/splash particles for downstream 3D renderers. */
export interface ReadonlyVoxelDustView {
  readonly count: number;
  readonly capacity: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly size: Readonly<Float32Array>;
  readonly age: Readonly<Uint16Array>;
  readonly maxAge: Readonly<Uint16Array>;
  readonly material: Readonly<Uint8Array>;
  readonly shade: Readonly<Uint8Array>;
}

/** Host grid contract implemented by {@link VoxelWorld} so debris updates stay chunk-synchronized. */
export interface VoxelDebrisHost {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly size: number;
  readonly cells: Uint8Array;
  readonly shades: Uint8Array;
  readonly boulder: Boulder3D | null;
  inBounds(x: number, y: number, z: number): boolean;
  indexOf(x: number, y: number, z: number): number;
  nextBit(): number;
  nextInt(maxExclusive: number): number;
  nextFloat(): number;
  placeDebrisVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): boolean;
  moveDebrisVoxel(
    sx: number,
    sy: number,
    sz: number,
    sourceIdx: number,
    tx: number,
    ty: number,
    tz: number,
    targetIdx: number,
  ): void;
  clearDebrisVoxel(x: number, y: number, z: number, idx: number): void;
  wasUpdatedThisTick(idx: number): boolean;
}

const PERM_INDICES: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 1, 3, 2],
  [0, 2, 1, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [0, 3, 2, 1],
  [1, 0, 2, 3],
  [1, 0, 3, 2],
  [1, 2, 0, 3],
  [1, 2, 3, 0],
  [1, 3, 0, 2],
  [1, 3, 2, 0],
  [2, 0, 1, 3],
  [2, 0, 3, 1],
  [2, 1, 0, 3],
  [2, 1, 3, 0],
  [2, 3, 0, 1],
  [2, 3, 1, 0],
  [3, 0, 1, 2],
  [3, 0, 2, 1],
  [3, 1, 0, 2],
  [3, 1, 2, 0],
  [3, 2, 0, 1],
  [3, 2, 1, 0],
];

function buildOffsetPermutations(
  offsets: readonly (readonly [dx: number, dz: number])[],
): Int8Array {
  const table = new Int8Array(PERM_INDICES.length * 8);
  let cursor = 0;
  for (const perm of PERM_INDICES) {
    for (const dirIndex of perm) {
      const offset = offsets[dirIndex];
      table[cursor++] = offset?.[0] ?? 0;
      table[cursor++] = offset?.[1] ?? 0;
    }
  }
  return table;
}

const CARDINAL_PERMS = buildOffsetPermutations([
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
]);

const DIAGONAL_PERMS = buildOffsetPermutations([
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
]);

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

function clodCohesionChance(material: MaterialId): number {
  switch (material) {
    case MaterialId.Clay:
      return 0.84;
    case MaterialId.Earth:
      return 0.74;
    case MaterialId.Grass:
      return 0.66;
    case MaterialId.Stone:
      return 0.78;
    case MaterialId.Sand:
      return 0.18;
    default:
      return 0;
  }
}

function slopeSlumpChance(material: MaterialId): number {
  switch (material) {
    case MaterialId.Clay:
      return 0.48;
    case MaterialId.Earth:
      return 0.68;
    case MaterialId.Grass:
      return 0.74;
    default:
      return 0.62;
  }
}

/**
 * Zero-allocation, deterministic 3D debris engine managing:
 * - Single-voxel 360° ballistic sprays (`MAX_VOXEL_EJECTA`)
 * - Tumbling multi-voxel 3D clods/fragments (`MAX_VOXEL_CLODS` × up to 8 voxels each)
 * - Short-lived fine dust/splash bursts (`MAX_VOXEL_DUST`)
 * - 3D angle-of-repose rim slumping with guaranteed zero floating disconnected voxels
 */
export class VoxelDebrisSystem {
  // Single-voxel airborne ejecta pool.
  private readonly ejectaX = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaY = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaZ = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaPrevX = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaPrevY = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaPrevZ = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaVx = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaVy = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaVz = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaMaterial = new Uint8Array(MAX_VOXEL_EJECTA);
  private readonly ejectaShade = new Uint8Array(MAX_VOXEL_EJECTA);
  private readonly ejectaAge = new Uint16Array(MAX_VOXEL_EJECTA);
  private readonly ejectaBounces = new Uint8Array(MAX_VOXEL_EJECTA);
  private readonly ejectaCraterX = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaCraterZ = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaCraterRadius = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaSurfaceY = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaMaxRange = new Float32Array(MAX_VOXEL_EJECTA);
  private readonly ejectaMinY = new Int16Array(MAX_VOXEL_EJECTA);
  private activeEjecta = 0;

  // Multi-voxel tumbling clods/fragments pool.
  private readonly clodX = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodY = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodZ = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevX = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevY = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevZ = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodVx = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodVy = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodVz = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodQx = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodQy = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodQz = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodQw = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevQx = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevQy = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevQz = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodPrevQw = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodWx = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodWy = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodWz = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodRadius = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodVoxelCount = new Uint8Array(MAX_VOXEL_CLODS);
  private readonly clodAge = new Uint16Array(MAX_VOXEL_CLODS);
  private readonly clodBounces = new Uint8Array(MAX_VOXEL_CLODS);
  private readonly clodCraterX = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodCraterZ = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodCraterRadius = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodSurfaceY = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodMaxRange = new Float32Array(MAX_VOXEL_CLODS);
  private readonly clodMinY = new Int16Array(MAX_VOXEL_CLODS);
  private readonly clodVoxelOffsetX = new Float32Array(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
  private readonly clodVoxelOffsetY = new Float32Array(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
  private readonly clodVoxelOffsetZ = new Float32Array(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
  private readonly clodVoxelMaterial = new Uint8Array(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
  private readonly clodVoxelShade = new Uint8Array(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
  private activeClods = 0;
  private activeClodVoxels = 0;

  // Short-lived fine dust/splash particles pool (non-mass-bearing visual/tactile bursts).
  private readonly dustX = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustY = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustZ = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustPrevX = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustPrevY = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustPrevZ = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustVx = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustVy = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustVz = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustSize = new Float32Array(MAX_VOXEL_DUST);
  private readonly dustAge = new Uint16Array(MAX_VOXEL_DUST);
  private readonly dustMaxAge = new Uint16Array(MAX_VOXEL_DUST);
  private readonly dustMaterial = new Uint8Array(MAX_VOXEL_DUST);
  private readonly dustShade = new Uint8Array(MAX_VOXEL_DUST);
  private activeDust = 0;

  // Pre-allocated epoch-stamped open-addressed table for zero-alloc 2x2x2 spatial clod grouping.
  private readonly clodBucketKey = new Int32Array(CLOD_BUCKET_COUNT);
  private readonly clodBucketSlot = new Int32Array(CLOD_BUCKET_COUNT);
  private readonly clodBucketStamp = new Uint32Array(CLOD_BUCKET_COUNT);
  private batchEpoch = 0;
  private batchClodStart = 0;
  private batchOriginX = 0;
  private batchOriginY = 0;
  private batchOriginZ = 0;
  private batchSurfaceY = 0;
  private batchCraterRadius = 1;
  private batchSpeed = 0;
  private batchMaxRange = 0;
  private batchMinY = 0;
  private batchBoulderRadius = 0;

  // Bounded queue + per-voxel flags for 3D rim settling and overhang slumping.
  private readonly debrisQueue = new Uint32Array(MAX_DEBRIS_QUEUE);
  private readonly debrisFlags: Uint8Array;
  private debrisCount = 0;
  private settlingSteps = 0;
  private boundedImpactX = 0;
  private boundedImpactZ = 0;
  private boundedMaxRange = 0;
  private boundedMinY = 0;

  readonly ejectaView: ReadonlyVoxelEjectaView;
  readonly clodView: ReadonlyVoxelClodView;
  readonly dustView: ReadonlyVoxelDustView;

  constructor(worldSize: number) {
    this.debrisFlags = new Uint8Array(worldSize);

    const self = this;
    this.ejectaView = {
      get count() {
        return self.activeEjecta;
      },
      capacity: MAX_VOXEL_EJECTA,
      x: this.ejectaX,
      y: this.ejectaY,
      z: this.ejectaZ,
      previousX: this.ejectaPrevX,
      previousY: this.ejectaPrevY,
      previousZ: this.ejectaPrevZ,
      vx: this.ejectaVx,
      vy: this.ejectaVy,
      vz: this.ejectaVz,
      material: this.ejectaMaterial,
      shade: this.ejectaShade,
    };

    this.clodView = {
      get count() {
        return self.activeClods;
      },
      capacity: MAX_VOXEL_CLODS,
      maxVoxelsPerClod: CLOD_MAX_VOXELS,
      get totalVoxels() {
        return self.activeClodVoxels;
      },
      x: this.clodX,
      y: this.clodY,
      z: this.clodZ,
      previousX: this.clodPrevX,
      previousY: this.clodPrevY,
      previousZ: this.clodPrevZ,
      vx: this.clodVx,
      vy: this.clodVy,
      vz: this.clodVz,
      qx: this.clodQx,
      qy: this.clodQy,
      qz: this.clodQz,
      qw: this.clodQw,
      previousQx: this.clodPrevQx,
      previousQy: this.clodPrevQy,
      previousQz: this.clodPrevQz,
      previousQw: this.clodPrevQw,
      radius: this.clodRadius,
      voxelCount: this.clodVoxelCount,
      voxelOffsetX: this.clodVoxelOffsetX,
      voxelOffsetY: this.clodVoxelOffsetY,
      voxelOffsetZ: this.clodVoxelOffsetZ,
      voxelMaterial: this.clodVoxelMaterial,
      voxelShade: this.clodVoxelShade,
    };

    this.dustView = {
      get count() {
        return self.activeDust;
      },
      capacity: MAX_VOXEL_DUST,
      x: this.dustX,
      y: this.dustY,
      z: this.dustZ,
      previousX: this.dustPrevX,
      previousY: this.dustPrevY,
      previousZ: this.dustPrevZ,
      size: this.dustSize,
      age: this.dustAge,
      maxAge: this.dustMaxAge,
      material: this.dustMaterial,
      shade: this.dustShade,
    };
  }

  get ejectaCount(): number {
    return this.activeEjecta;
  }

  get clodCount(): number {
    return this.activeClods;
  }

  get clodVoxelCountTotal(): number {
    return this.activeClodVoxels;
  }

  get airborneVoxelCount(): number {
    return this.activeEjecta + this.activeClodVoxels;
  }

  get dustCount(): number {
    return this.activeDust;
  }

  get queuedDebrisCount(): number {
    return this.debrisCount;
  }

  get isActive(): boolean {
    return (
      this.activeEjecta > 0 || this.activeClods > 0 || this.activeDust > 0 || this.debrisCount > 0
    );
  }

  reset(): void {
    this.activeEjecta = 0;
    this.activeClods = 0;
    this.activeClodVoxels = 0;
    this.activeDust = 0;
    this.debrisCount = 0;
    this.settlingSteps = 0;
    this.boundedMaxRange = 0;
    this.boundedMinY = 0;
    this.debrisFlags.fill(0);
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
    const existing = this.debrisFlags[idx] ?? 0;
    if (markAsDebris) {
      this.debrisFlags[idx] = existing | FLAG_DEBRIS;
    }
    if ((existing & FLAG_QUEUED) !== 0 || this.debrisCount >= MAX_DEBRIS_QUEUE) {
      return;
    }
    this.debrisFlags[idx] = (this.debrisFlags[idx] ?? 0) | FLAG_QUEUED;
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
    this.batchClodStart = this.activeClods;
    this.batchOriginX = originX;
    this.batchOriginY = originY;
    this.batchOriginZ = originZ;
    this.batchSurfaceY = surfaceY;
    this.batchCraterRadius = Math.max(1, craterRadius);
    this.batchSpeed = speed;
    this.batchBoulderRadius = boulderRadius;
    this.batchMaxRange = maxRange;
    this.batchMinY = minY;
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
    const forceClod = this.activeEjecta >= MAX_VOXEL_EJECTA * 0.72;
    const cohesion = clodCohesionChance(material);
    const wantsClod = forceClod || (cohesion > 0 && host.nextFloat() < cohesion);

    if (wantsClod && this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return;
    }

    if (this.activeEjecta < MAX_VOXEL_EJECTA) {
      this.launchSingleSpray(host, x, y, z, material, shade);
      return;
    }

    // Fallback: try clod pool if sprays saturated, otherwise deposit directly on rim so zero mass is lost.
    if (this.tryAppendToBatchClod(x, y, z, material, shade)) {
      return;
    }
    this.depositVoxel(host, x, y, z, material, shade, this.batchMaxRange, this.batchMinY);
  }

  /** Finalize all clods assembled during the current excavation batch and launch them in 360°. */
  flushExcavationBatch(host: VoxelDebrisHost): void {
    // Iterate backwards so promoting singleton clods to sprays via swap-remove stays valid.
    for (let c = this.activeClods - 1; c >= this.batchClodStart; c -= 1) {
      const count = this.clodVoxelCount[c] ?? 0;
      const base = c * CLOD_MAX_VOXELS;
      if (count <= 0) {
        this.removeClodAt(c);
        continue;
      }

      if (count === 1 && this.activeEjecta < MAX_VOXEL_EJECTA) {
        const vx = Math.floor(this.clodVoxelOffsetX[base] ?? 0);
        const vy = Math.floor(this.clodVoxelOffsetY[base] ?? 0);
        const vz = Math.floor(this.clodVoxelOffsetZ[base] ?? 0);
        const mat = (this.clodVoxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
        const shade = this.clodVoxelShade[base] ?? 0;
        this.removeClodAt(c);
        this.launchSingleSpray(host, vx, vy, vz, mat, shade);
        continue;
      }

      this.finalizeAndLaunchClod(host, c);
    }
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
    if (this.activeDust >= MAX_VOXEL_DUST) {
      return;
    }
    const i = this.activeDust++;
    this.dustX[i] = x;
    this.dustY[i] = y;
    this.dustZ[i] = z;
    this.dustPrevX[i] = x;
    this.dustPrevY[i] = y;
    this.dustPrevZ[i] = z;
    this.dustVx[i] = vx;
    this.dustVy[i] = vy;
    this.dustVz[i] = vz;
    this.dustSize[i] = size;
    this.dustAge[i] = 0;
    this.dustMaxAge[i] = maxAge;
    this.dustMaterial[i] = material;
    this.dustShade[i] = shade;
  }

  /** Advance airborne dust, single-voxel sprays, tumbling multi-voxel clods, and 3D settling. */
  step(host: VoxelDebrisHost, dtSeconds: number): void {
    const dt = dtSeconds > 0 ? dtSeconds : 1 / 60;
    if (this.activeDust > 0) {
      this.stepDust(dt);
    }
    if (this.activeEjecta > 0) {
      this.stepEjecta(host, dt);
    }
    if (this.activeClods > 0) {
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
          const idx = rowOffset + x;
          const mat = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (mat === MaterialId.Empty || mat === MaterialId.Stone) {
            continue;
          }
          if (host.cells[idx - host.strideY] === MaterialId.Empty) {
            this.enqueueDebrisCell(idx, true);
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
    // Group neighboring voxels into 2x2x2 spatial cells.
    const bx = x >> 1;
    const by = y >> 1;
    const bz = z >> 1;
    const key = ((by & 0x3ff) << 20) | ((bz & 0x3ff) << 10) | (bx & 0x3ff);
    let slot =
      ((Math.imul(bx, 73856093) ^ Math.imul(by, 19349663) ^ Math.imul(bz, 83492791)) >>> 0) &
      CLOD_BUCKET_MASK;

    for (let probe = 0; probe < 16; probe += 1) {
      const stamp = this.clodBucketStamp[slot] ?? 0;
      if (stamp !== this.batchEpoch) {
        if (this.activeClods >= MAX_VOXEL_CLODS) {
          return false;
        }
        const clodIndex = this.activeClods++;
        this.clodBucketStamp[slot] = this.batchEpoch;
        this.clodBucketKey[slot] = key;
        this.clodBucketSlot[slot] = clodIndex;
        this.clodVoxelCount[clodIndex] = 1;
        const base = clodIndex * CLOD_MAX_VOXELS;
        this.clodVoxelOffsetX[base] = x + 0.5;
        this.clodVoxelOffsetY[base] = y + 0.5;
        this.clodVoxelOffsetZ[base] = z + 0.5;
        this.clodVoxelMaterial[base] = material;
        this.clodVoxelShade[base] = shade;
        this.activeClodVoxels += 1;
        return true;
      }

      if (this.clodBucketKey[slot] === key) {
        const clodIndex = this.clodBucketSlot[slot] ?? -1;
        if (clodIndex >= this.batchClodStart) {
          const count = this.clodVoxelCount[clodIndex] ?? 0;
          if (count < CLOD_MAX_VOXELS) {
            const base = clodIndex * CLOD_MAX_VOXELS + count;
            this.clodVoxelOffsetX[base] = x + 0.5;
            this.clodVoxelOffsetY[base] = y + 0.5;
            this.clodVoxelOffsetZ[base] = z + 0.5;
            this.clodVoxelMaterial[base] = material;
            this.clodVoxelShade[base] = shade;
            this.clodVoxelCount[clodIndex] = count + 1;
            this.activeClodVoxels += 1;
            return true;
          }
        }
      }

      slot = (slot + 1) & CLOD_BUCKET_MASK;
    }

    return false;
  }

  private finalizeAndLaunchClod(host: VoxelDebrisHost, c: number): void {
    const count = this.clodVoxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;

    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    let avgHardness = 0;
    for (let k = 0; k < count; k += 1) {
      sumX += this.clodVoxelOffsetX[base + k] ?? 0;
      sumY += this.clodVoxelOffsetY[base + k] ?? 0;
      sumZ += this.clodVoxelOffsetZ[base + k] ?? 0;
      const mat = (this.clodVoxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      avgHardness += MATERIALS[mat].hardness;
    }

    const invCount = 1 / count;
    const cx = sumX * invCount;
    const cy = sumY * invCount;
    const cz = sumZ * invCount;
    avgHardness *= invCount;

    let maxRadius = 0.75;
    for (let k = 0; k < count; k += 1) {
      const lx = (this.clodVoxelOffsetX[base + k] ?? 0) - cx;
      const ly = (this.clodVoxelOffsetY[base + k] ?? 0) - cy;
      const lz = (this.clodVoxelOffsetZ[base + k] ?? 0) - cz;
      this.clodVoxelOffsetX[base + k] = lx;
      this.clodVoxelOffsetY[base + k] = ly;
      this.clodVoxelOffsetZ[base + k] = lz;
      const dist = Math.hypot(lx, ly, lz) + 0.45;
      if (dist > maxRadius) {
        maxRadius = dist;
      }
    }

    const dir = this.computeRadialDirection(host, cx, cz);
    const dirX = dir.x;
    const dirZ = dir.z;
    const horizDist = dir.horizDist;

    // Squeeze deeply buried core clods outward past the boulder's shoulder so they visibly erupt.
    let spawnX = cx;
    let spawnY = cy;
    let spawnZ = cz;
    const br = this.batchBoulderRadius;
    if (br > 0) {
      const lat = horizDist / Math.max(1, br);
      if (lat < 0.75) {
        const push = br * (0.78 + host.nextFloat() * 0.36);
        spawnX = this.batchOriginX + dirX * push;
        spawnZ = this.batchOriginZ + dirZ * push;
      }
      spawnY = Math.max(cy, this.batchOriginY + br * (0.15 + host.nextFloat() * 0.45));
    }

    let vx: number;
    let vy: number;
    let vz: number;

    if (this.batchMaxRange > 0) {
      // Bounded direct impact: craft 360° arcs that clear the rim and land within `2 * radius`.
      const rimOffset = Math.max(1.2, this.batchCraterRadius * 0.48);
      const targetDist = Math.min(
        this.batchMaxRange - 0.75,
        Math.max(
          1.4,
          rimOffset + horizDist * 0.35 + host.nextFloat() * this.batchCraterRadius * 0.65,
        ),
      );
      const flightTime = Math.max(
        0.2,
        Math.min(0.46, 0.18 + this.batchCraterRadius * 0.022 + host.nextFloat() * 0.1),
      );
      const horizSpeed = targetDist / flightTime;
      vx = dirX * horizSpeed;
      vz = dirZ * horizSpeed;
      vy = 0.5 * EJECTA_GRAVITY * flightTime + 8 + host.nextFloat() * 24;
    } else {
      // Boulder crash: heavy clods arc outward across 360° onto the surrounding rim mounds.
      const massFactor = Math.max(0.68, 1 - (count - 2) * 0.045);
      const mobility = Math.max(0.58, 1 - avgHardness * 0.32) * massFactor;
      const speedScale = Math.min(1.25, Math.max(0.75, this.batchSpeed / 65));
      const latRatio = Math.min(1.5, horizDist / Math.max(1, this.batchCraterRadius));
      const depthBoost = Math.max(0, (this.batchSurfaceY - this.batchOriginY) * 1.15);

      const horizSpeed = (16 + latRatio * 14 + host.nextFloat() * 18) * speedScale * mobility;
      vx = dirX * horizSpeed;
      vz = dirZ * horizSpeed;
      vy =
        (36 + depthBoost + (1 - Math.min(0.6, latRatio * 0.35)) * 18 + host.nextFloat() * 24) *
        speedScale *
        mobility;
    }

    // Clamp spawn inside world bounds horizontally so edge impacts stay valid.
    spawnX = Math.max(0.5, Math.min(host.width - 0.5, spawnX));
    spawnZ = Math.max(0.5, Math.min(host.depth - 0.5, spawnZ));
    spawnY = Math.max(0.5, Math.min(host.height - 0.5, spawnY));

    this.clodX[c] = spawnX;
    this.clodY[c] = spawnY;
    this.clodZ[c] = spawnZ;
    this.clodPrevX[c] = spawnX;
    this.clodPrevY[c] = spawnY;
    this.clodPrevZ[c] = spawnZ;
    this.clodVx[c] = vx;
    this.clodVy[c] = vy;
    this.clodVz[c] = vz;

    this.clodQx[c] = 0;
    this.clodQy[c] = 0;
    this.clodQz[c] = 0;
    this.clodQw[c] = 1;
    this.clodPrevQx[c] = 0;
    this.clodPrevQy[c] = 0;
    this.clodPrevQz[c] = 0;
    this.clodPrevQw[c] = 1;

    // Tumbling angular velocity coupled with outward motion plus organic spin jitter.
    const spinBase = 3.5 + host.nextFloat() * 7.5;
    this.clodWx[c] = dirZ * spinBase + (host.nextFloat() - 0.5) * 4.5;
    this.clodWy[c] = (host.nextFloat() - 0.5) * 6.0;
    this.clodWz[c] = -dirX * spinBase + (host.nextFloat() - 0.5) * 4.5;

    this.clodRadius[c] = maxRadius;
    this.clodAge[c] = 0;
    this.clodBounces[c] = count >= 3 ? 1 + host.nextInt(2) : 1;
    this.clodCraterX[c] = this.batchOriginX;
    this.clodCraterZ[c] = this.batchOriginZ;
    this.clodCraterRadius[c] = this.batchCraterRadius + 1.5;
    this.clodSurfaceY[c] = this.batchSurfaceY;
    this.clodMaxRange[c] = this.batchMaxRange;
    this.clodMinY[c] = this.batchMinY;

    // Emit a short-lived fine dust puff from the launch of cohesive clods.
    if (host.nextInt(2) === 0) {
      const repMat = (this.clodVoxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
      const repShade = this.clodVoxelShade[base] ?? 0;
      this.spawnDust(
        spawnX,
        spawnY,
        spawnZ,
        vx * 0.45 + (host.nextFloat() - 0.5) * 14,
        vy * 0.5 + 8 + host.nextFloat() * 14,
        vz * 0.45 + (host.nextFloat() - 0.5) * 14,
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
    const cx = x + 0.5;
    const cy = y + 0.5;
    const cz = z + 0.5;
    const dir = this.computeRadialDirection(host, cx, cz);
    const dirX = dir.x;
    const dirZ = dir.z;
    const horizDist = dir.horizDist;

    let spawnX = cx;
    let spawnY = cy;
    let spawnZ = cz;
    const br = this.batchBoulderRadius;
    if (br > 0) {
      const lat = horizDist / Math.max(1, br);
      if (lat < 0.7) {
        const push = br * (0.72 + host.nextFloat() * 0.4);
        spawnX = this.batchOriginX + dirX * push;
        spawnZ = this.batchOriginZ + dirZ * push;
      }
      spawnY = Math.max(cy, this.batchOriginY + br * (0.1 + host.nextFloat() * 0.5));
    }

    let vx: number;
    let vy: number;
    let vz: number;

    if (this.batchMaxRange > 0) {
      const rimOffset = Math.max(1.2, this.batchCraterRadius * 0.45);
      const targetDist = Math.min(
        this.batchMaxRange - 0.5,
        Math.max(
          1.3,
          rimOffset + horizDist * 0.4 + host.nextFloat() * this.batchCraterRadius * 0.78,
        ),
      );
      const flightTime = Math.max(
        0.18,
        Math.min(0.45, 0.16 + this.batchCraterRadius * 0.024 + host.nextFloat() * 0.1),
      );
      const horizSpeed = targetDist / flightTime;
      vx = dirX * horizSpeed;
      vz = dirZ * horizSpeed;
      vy = 0.5 * EJECTA_GRAVITY * flightTime + 10 + host.nextFloat() * 30;
    } else {
      const hardness = MATERIALS[material].hardness;
      const mobility = Math.max(0.6, 1 - hardness * 0.34);
      const speedScale = Math.min(1.25, Math.max(0.75, this.batchSpeed / 65));
      const isSoft = material === MaterialId.Grass || material === MaterialId.Earth;
      const burst = isSoft && host.nextInt(6) === 0 ? 1.22 : 1.0;
      const latRatio = Math.min(1.5, horizDist / Math.max(1, this.batchCraterRadius));
      const depthBoost = Math.max(0, (this.batchSurfaceY - this.batchOriginY) * 1.15);

      const horizSpeed =
        (20 + latRatio * 18 + host.nextFloat() * 24) * speedScale * mobility * burst;
      vx = dirX * horizSpeed;
      vz = dirZ * horizSpeed;
      vy =
        (42 + depthBoost + (1 - Math.min(0.65, latRatio * 0.4)) * 24 + host.nextFloat() * 30) *
        speedScale *
        mobility *
        burst;
    }

    spawnX = Math.max(0.5, Math.min(host.width - 0.5, spawnX));
    spawnZ = Math.max(0.5, Math.min(host.depth - 0.5, spawnZ));
    spawnY = Math.max(0.5, Math.min(host.height - 0.5, spawnY));

    this.spawnEjecta(
      spawnX,
      spawnY,
      spawnZ,
      vx,
      vy,
      vz,
      material,
      shade,
      host.nextBit(),
      this.batchOriginX,
      this.batchOriginZ,
      this.batchCraterRadius + 1.5,
      this.batchSurfaceY,
      this.batchMaxRange,
      this.batchMinY,
    );

    if (host.nextInt(5) === 0) {
      this.spawnDust(
        spawnX,
        spawnY,
        spawnZ,
        vx * 0.55 + (host.nextFloat() - 0.5) * 16,
        vy * 0.55 + 10 + host.nextFloat() * 14,
        vz * 0.55 + (host.nextFloat() - 0.5) * 16,
        material,
        shade,
        0.25 + host.nextFloat() * 0.35,
        15 + host.nextInt(20),
      );
    }
  }

  // Scratch return holder for computeRadialDirection (zero allocation).
  private readonly radialScratch = { x: 1, z: 0, horizDist: 0 };

  private computeRadialDirection(
    host: VoxelDebrisHost,
    cx: number,
    cz: number,
  ): { x: number; z: number; horizDist: number } {
    const ox = cx - this.batchOriginX;
    const oz = cz - this.batchOriginZ;
    const horizDist = Math.hypot(ox, oz);

    let angle: number;
    if (horizDist > 0.15) {
      angle = Math.atan2(oz, ox) + (host.nextFloat() - 0.5) * 0.45;
    } else {
      // Near the center axis: spread evenly across 360°, biasing inward if right against a world edge.
      let biasX = 0;
      let biasZ = 0;
      if (this.batchOriginX < 1.5) biasX = 1;
      else if (this.batchOriginX > host.width - 1.5) biasX = -1;
      if (this.batchOriginZ < 1.5) biasZ = 1;
      else if (this.batchOriginZ > host.depth - 1.5) biasZ = -1;

      if (biasX !== 0 || biasZ !== 0) {
        angle = Math.atan2(biasZ, biasX) + (host.nextFloat() - 0.5) * 1.1;
      } else {
        angle = host.nextFloat() * Math.PI * 2;
      }
    }

    this.radialScratch.x = Math.cos(angle);
    this.radialScratch.z = Math.sin(angle);
    this.radialScratch.horizDist = horizDist;
    return this.radialScratch;
  }

  private spawnEjecta(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    material: MaterialId,
    shade: number,
    bounces: number,
    craterX: number,
    craterZ: number,
    craterRadius: number,
    surfaceY: number,
    maxRange: number,
    minY: number,
  ): boolean {
    if (this.activeEjecta >= MAX_VOXEL_EJECTA) {
      return false;
    }
    const i = this.activeEjecta++;
    this.ejectaX[i] = x;
    this.ejectaY[i] = y;
    this.ejectaZ[i] = z;
    this.ejectaPrevX[i] = x;
    this.ejectaPrevY[i] = y;
    this.ejectaPrevZ[i] = z;
    this.ejectaVx[i] = vx;
    this.ejectaVy[i] = vy;
    this.ejectaVz[i] = vz;
    this.ejectaMaterial[i] = material;
    this.ejectaShade[i] = shade;
    this.ejectaAge[i] = 0;
    this.ejectaBounces[i] = bounces;
    this.ejectaCraterX[i] = craterX;
    this.ejectaCraterZ[i] = craterZ;
    this.ejectaCraterRadius[i] = craterRadius;
    this.ejectaSurfaceY[i] = surfaceY;
    this.ejectaMaxRange[i] = maxRange;
    this.ejectaMinY[i] = minY;
    return true;
  }

  private removeEjectaAt(index: number): void {
    const last = this.activeEjecta - 1;
    if (index !== last) {
      this.ejectaX[index] = this.ejectaX[last] ?? 0;
      this.ejectaY[index] = this.ejectaY[last] ?? 0;
      this.ejectaZ[index] = this.ejectaZ[last] ?? 0;
      this.ejectaPrevX[index] = this.ejectaPrevX[last] ?? 0;
      this.ejectaPrevY[index] = this.ejectaPrevY[last] ?? 0;
      this.ejectaPrevZ[index] = this.ejectaPrevZ[last] ?? 0;
      this.ejectaVx[index] = this.ejectaVx[last] ?? 0;
      this.ejectaVy[index] = this.ejectaVy[last] ?? 0;
      this.ejectaVz[index] = this.ejectaVz[last] ?? 0;
      this.ejectaMaterial[index] = this.ejectaMaterial[last] ?? 0;
      this.ejectaShade[index] = this.ejectaShade[last] ?? 0;
      this.ejectaAge[index] = this.ejectaAge[last] ?? 0;
      this.ejectaBounces[index] = this.ejectaBounces[last] ?? 0;
      this.ejectaCraterX[index] = this.ejectaCraterX[last] ?? 0;
      this.ejectaCraterZ[index] = this.ejectaCraterZ[last] ?? 0;
      this.ejectaCraterRadius[index] = this.ejectaCraterRadius[last] ?? 0;
      this.ejectaSurfaceY[index] = this.ejectaSurfaceY[last] ?? 0;
      this.ejectaMaxRange[index] = this.ejectaMaxRange[last] ?? 0;
      this.ejectaMinY[index] = this.ejectaMinY[last] ?? 0;
    }
    this.activeEjecta = last;
  }

  private removeClodAt(index: number): void {
    const removedCount = this.clodVoxelCount[index] ?? 0;
    this.activeClodVoxels -= removedCount;

    const last = this.activeClods - 1;
    if (index !== last) {
      this.clodX[index] = this.clodX[last] ?? 0;
      this.clodY[index] = this.clodY[last] ?? 0;
      this.clodZ[index] = this.clodZ[last] ?? 0;
      this.clodPrevX[index] = this.clodPrevX[last] ?? 0;
      this.clodPrevY[index] = this.clodPrevY[last] ?? 0;
      this.clodPrevZ[index] = this.clodPrevZ[last] ?? 0;
      this.clodVx[index] = this.clodVx[last] ?? 0;
      this.clodVy[index] = this.clodVy[last] ?? 0;
      this.clodVz[index] = this.clodVz[last] ?? 0;
      this.clodQx[index] = this.clodQx[last] ?? 0;
      this.clodQy[index] = this.clodQy[last] ?? 0;
      this.clodQz[index] = this.clodQz[last] ?? 0;
      this.clodQw[index] = this.clodQw[last] ?? 1;
      this.clodPrevQx[index] = this.clodPrevQx[last] ?? 0;
      this.clodPrevQy[index] = this.clodPrevQy[last] ?? 0;
      this.clodPrevQz[index] = this.clodPrevQz[last] ?? 0;
      this.clodPrevQw[index] = this.clodPrevQw[last] ?? 1;
      this.clodWx[index] = this.clodWx[last] ?? 0;
      this.clodWy[index] = this.clodWy[last] ?? 0;
      this.clodWz[index] = this.clodWz[last] ?? 0;
      this.clodRadius[index] = this.clodRadius[last] ?? 1;
      this.clodVoxelCount[index] = this.clodVoxelCount[last] ?? 0;
      this.clodAge[index] = this.clodAge[last] ?? 0;
      this.clodBounces[index] = this.clodBounces[last] ?? 0;
      this.clodCraterX[index] = this.clodCraterX[last] ?? 0;
      this.clodCraterZ[index] = this.clodCraterZ[last] ?? 0;
      this.clodCraterRadius[index] = this.clodCraterRadius[last] ?? 0;
      this.clodSurfaceY[index] = this.clodSurfaceY[last] ?? 0;
      this.clodMaxRange[index] = this.clodMaxRange[last] ?? 0;
      this.clodMinY[index] = this.clodMinY[last] ?? 0;

      const dstBase = index * CLOD_MAX_VOXELS;
      const srcBase = last * CLOD_MAX_VOXELS;
      for (let k = 0; k < CLOD_MAX_VOXELS; k += 1) {
        this.clodVoxelOffsetX[dstBase + k] = this.clodVoxelOffsetX[srcBase + k] ?? 0;
        this.clodVoxelOffsetY[dstBase + k] = this.clodVoxelOffsetY[srcBase + k] ?? 0;
        this.clodVoxelOffsetZ[dstBase + k] = this.clodVoxelOffsetZ[srcBase + k] ?? 0;
        this.clodVoxelMaterial[dstBase + k] = this.clodVoxelMaterial[srcBase + k] ?? 0;
        this.clodVoxelShade[dstBase + k] = this.clodVoxelShade[srcBase + k] ?? 0;
      }
    }
    this.activeClods = last;
  }

  private removeDustAt(index: number): void {
    const last = this.activeDust - 1;
    if (index !== last) {
      this.dustX[index] = this.dustX[last] ?? 0;
      this.dustY[index] = this.dustY[last] ?? 0;
      this.dustZ[index] = this.dustZ[last] ?? 0;
      this.dustPrevX[index] = this.dustPrevX[last] ?? 0;
      this.dustPrevY[index] = this.dustPrevY[last] ?? 0;
      this.dustPrevZ[index] = this.dustPrevZ[last] ?? 0;
      this.dustVx[index] = this.dustVx[last] ?? 0;
      this.dustVy[index] = this.dustVy[last] ?? 0;
      this.dustVz[index] = this.dustVz[last] ?? 0;
      this.dustSize[index] = this.dustSize[last] ?? 0;
      this.dustAge[index] = this.dustAge[last] ?? 0;
      this.dustMaxAge[index] = this.dustMaxAge[last] ?? 0;
      this.dustMaterial[index] = this.dustMaterial[last] ?? 0;
      this.dustShade[index] = this.dustShade[last] ?? 0;
    }
    this.activeDust = last;
  }

  private stepDust(dt: number): void {
    const drag = 1 / (1 + DUST_AIR_DRAG * dt);
    let i = 0;
    while (i < this.activeDust) {
      const age = (this.dustAge[i] ?? 0) + 1;
      const maxAge = this.dustMaxAge[i] ?? 1;
      if (age >= maxAge) {
        this.removeDustAt(i);
        continue;
      }
      const x = this.dustX[i] ?? 0;
      const y = this.dustY[i] ?? 0;
      const z = this.dustZ[i] ?? 0;
      const vx = (this.dustVx[i] ?? 0) * drag;
      const vy = ((this.dustVy[i] ?? 0) - DUST_GRAVITY * dt) * drag;
      const vz = (this.dustVz[i] ?? 0) * drag;

      this.dustPrevX[i] = x;
      this.dustPrevY[i] = y;
      this.dustPrevZ[i] = z;
      this.dustX[i] = x + vx * dt;
      this.dustY[i] = y + vy * dt;
      this.dustZ[i] = z + vz * dt;
      this.dustVx[i] = vx;
      this.dustVy[i] = vy;
      this.dustVz[i] = vz;
      this.dustAge[i] = age;
      i += 1;
    }
  }

  private stepEjecta(host: VoxelDebrisHost, dt: number): void {
    const drag = 1 / (1 + EJECTA_AIR_DRAG * dt);
    let i = 0;
    while (i < this.activeEjecta) {
      const age = (this.ejectaAge[i] ?? 0) + 1;
      const x = this.ejectaX[i] ?? 0;
      const y = this.ejectaY[i] ?? 0;
      const z = this.ejectaZ[i] ?? 0;
      const mat = (this.ejectaMaterial[i] ?? MaterialId.Empty) as MaterialId;
      const shade = this.ejectaShade[i] ?? 0;
      const maxRange = this.ejectaMaxRange[i] ?? 0;
      const minY = this.ejectaMinY[i] ?? 0;

      if (age > EJECTA_MAX_AGE) {
        this.depositVoxel(
          host,
          Math.floor(x),
          Math.floor(y),
          Math.floor(z),
          mat,
          shade,
          maxRange,
          minY,
        );
        this.removeEjectaAt(i);
        continue;
      }

      this.ejectaPrevX[i] = x;
      this.ejectaPrevY[i] = y;
      this.ejectaPrevZ[i] = z;

      let vx = (this.ejectaVx[i] ?? 0) * drag;
      let vy = (this.ejectaVy[i] ?? 0) - EJECTA_GRAVITY * dt;
      let vz = (this.ejectaVz[i] ?? 0) * drag;
      let bounces = this.ejectaBounces[i] ?? 0;
      const craterX = this.ejectaCraterX[i] ?? 0;
      const craterZ = this.ejectaCraterZ[i] ?? 0;
      const craterRadius = this.ejectaCraterRadius[i] ?? 0;
      const surfaceY = this.ejectaSurfaceY[i] ?? 0;

      const dx = vx * dt;
      const dy = vy * dt;
      const dz = vz * dt;
      const dist = Math.hypot(dx, dy, dz);
      const substeps = Math.min(16, Math.max(1, Math.ceil(dist / 0.75)));
      const stepX = dx / substeps;
      const stepY = dy / substeps;
      const stepZ = dz / substeps;

      let removed = false;
      let prevX = x;
      let prevY = y;
      let prevZ = z;

      for (let s = 1; s <= substeps; s += 1) {
        let nx = x + stepX * s;
        const ny = y + stepY * s;
        let nz = z + stepZ * s;

        if (maxRange > 0) {
          const rx = nx - craterX;
          const rz = nz - craterZ;
          const rDist = Math.hypot(rx, rz);
          if (rDist > maxRange) {
            const k = maxRange / rDist;
            nx = craterX + rx * k;
            nz = craterZ + rz * k;
            vx = 0;
            vz = 0;
          }
        }

        if (nx < 0 || nx >= host.width || nz < 0 || nz >= host.depth) {
          this.removeEjectaAt(i);
          removed = true;
          break;
        }

        if (ny < 0) {
          if (minY <= 0) {
            this.depositVoxel(
              host,
              Math.floor(prevX),
              0,
              Math.floor(prevZ),
              mat,
              shade,
              maxRange,
              minY,
            );
          }
          this.removeEjectaAt(i);
          removed = true;
          break;
        }

        const cellX = Math.floor(nx);
        const cellY = Math.floor(ny);
        const cellZ = Math.floor(nz);

        const horizCraterDist = Math.hypot(nx - craterX, nz - craterZ);
        const escapingCrater = vy > 0 && ny <= surfaceY + 2 && horizCraterDist <= craterRadius + 6;

        if (cellY < host.height && !escapingCrater) {
          if (maxRange > 0 && cellY < minY) {
            // Bounded direct impact over a void: drops cleanly out of local simulation.
            this.removeEjectaAt(i);
            removed = true;
            break;
          }

          const hitSolid = host.cells[host.indexOf(cellX, cellY, cellZ)] !== MaterialId.Empty;
          if (hitSolid) {
            const speed = Math.hypot(vx, vy, vz);
            if (bounces > 0 && speed > MIN_SPRAY_BOUNCE_SPEED) {
              // Landing bounce & scatter across 3D azimuth.
              const prevCellX = Math.floor(prevX);
              const prevCellY = Math.floor(prevY);
              const prevCellZ = Math.floor(prevZ);
              const restitution = 0.22 + host.nextFloat() * 0.12;
              if (cellY !== prevCellY) {
                vy = Math.abs(vy) * restitution + 5;
                vx = vx * 0.58 + (host.nextFloat() - 0.5) * 18;
                vz = vz * 0.58 + (host.nextFloat() - 0.5) * 18;
              } else if (cellX !== prevCellX) {
                vx = -vx * restitution;
                vy = Math.max(vy * 0.5, 6);
                vz = vz * 0.7 + (host.nextFloat() - 0.5) * 12;
              } else if (cellZ !== prevCellZ) {
                vz = -vz * restitution;
                vy = Math.max(vy * 0.5, 6);
                vx = vx * 0.7 + (host.nextFloat() - 0.5) * 12;
              } else {
                vy = Math.abs(vy) * restitution + 5;
              }
              bounces -= 1;
              if (host.nextInt(3) === 0) {
                this.spawnDust(
                  prevX,
                  prevY,
                  prevZ,
                  (host.nextFloat() - 0.5) * 12,
                  6 + host.nextFloat() * 10,
                  (host.nextFloat() - 0.5) * 12,
                  mat,
                  shade,
                  0.25,
                  14 + host.nextInt(12),
                );
              }
              break;
            }

            this.depositVoxel(
              host,
              Math.floor(prevX),
              Math.floor(prevY),
              Math.floor(prevZ),
              mat,
              shade,
              maxRange,
              minY,
            );
            this.removeEjectaAt(i);
            removed = true;
            break;
          }
        }

        prevX = nx;
        prevY = ny;
        prevZ = nz;
      }

      if (!removed) {
        this.ejectaX[i] = prevX;
        this.ejectaY[i] = prevY;
        this.ejectaZ[i] = prevZ;
        this.ejectaVx[i] = vx;
        this.ejectaVy[i] = vy;
        this.ejectaVz[i] = vz;
        this.ejectaBounces[i] = bounces;
        this.ejectaAge[i] = age;
        i += 1;
      }
    }
  }

  private stepClods(host: VoxelDebrisHost, dt: number): void {
    const drag = 1 / (1 + CLOD_AIR_DRAG * dt);
    let i = 0;
    while (i < this.activeClods) {
      const age = (this.clodAge[i] ?? 0) + 1;
      const x = this.clodX[i] ?? 0;
      const y = this.clodY[i] ?? 0;
      const z = this.clodZ[i] ?? 0;
      const maxRange = this.clodMaxRange[i] ?? 0;
      const minY = this.clodMinY[i] ?? 0;

      if (age > CLOD_MAX_AGE) {
        this.depositClod(host, i, x, y, z, maxRange, minY);
        this.removeClodAt(i);
        continue;
      }

      this.clodPrevX[i] = x;
      this.clodPrevY[i] = y;
      this.clodPrevZ[i] = z;
      this.clodPrevQx[i] = this.clodQx[i] ?? 0;
      this.clodPrevQy[i] = this.clodQy[i] ?? 0;
      this.clodPrevQz[i] = this.clodQz[i] ?? 0;
      this.clodPrevQw[i] = this.clodQw[i] ?? 1;

      let vx = (this.clodVx[i] ?? 0) * drag;
      let vy = (this.clodVy[i] ?? 0) - EJECTA_GRAVITY * dt;
      let vz = (this.clodVz[i] ?? 0) * drag;
      let bounces = this.clodBounces[i] ?? 0;
      const craterX = this.clodCraterX[i] ?? 0;
      const craterZ = this.clodCraterZ[i] ?? 0;
      const craterRadius = this.clodCraterRadius[i] ?? 0;
      const surfaceY = this.clodSurfaceY[i] ?? 0;

      this.integrateClodOrientation(i, dt);

      const dx = vx * dt;
      const dy = vy * dt;
      const dz = vz * dt;
      const dist = Math.hypot(dx, dy, dz);
      const substeps = Math.min(16, Math.max(1, Math.ceil(dist / 0.75)));
      const stepX = dx / substeps;
      const stepY = dy / substeps;
      const stepZ = dz / substeps;

      let removed = false;
      let prevX = x;
      let prevY = y;
      let prevZ = z;

      for (let s = 1; s <= substeps; s += 1) {
        let nx = x + stepX * s;
        const ny = y + stepY * s;
        let nz = z + stepZ * s;

        if (maxRange > 0) {
          const rx = nx - craterX;
          const rz = nz - craterZ;
          const rDist = Math.hypot(rx, rz);
          if (rDist > maxRange) {
            const k = maxRange / rDist;
            nx = craterX + rx * k;
            nz = craterZ + rz * k;
            vx = 0;
            vz = 0;
          }
        }

        if (nx < 0 || nx >= host.width || nz < 0 || nz >= host.depth) {
          this.removeClodAt(i);
          removed = true;
          break;
        }

        if (ny < 0) {
          if (minY <= 0) {
            this.depositClod(host, i, prevX, 0.5, prevZ, maxRange, minY);
          }
          this.removeClodAt(i);
          removed = true;
          break;
        }

        const cellX = Math.floor(nx);
        const cellY = Math.floor(ny);
        const cellZ = Math.floor(nz);

        const horizCraterDist = Math.hypot(nx - craterX, nz - craterZ);
        const escapingCrater =
          vy > 0 && ny <= surfaceY + 2.5 && horizCraterDist <= craterRadius + 6;

        if (cellY < host.height && !escapingCrater) {
          if (maxRange > 0 && cellY < minY) {
            this.removeClodAt(i);
            removed = true;
            break;
          }

          const hitSolid = host.cells[host.indexOf(cellX, cellY, cellZ)] !== MaterialId.Empty;
          if (hitSolid) {
            const speed = Math.hypot(vx, vy, vz);
            const count = this.clodVoxelCount[i] ?? 0;

            if (
              bounces > 0 &&
              speed > CLOD_SHATTER_SPEED &&
              count >= 3 &&
              this.activeEjecta + count <= MAX_VOXEL_EJECTA
            ) {
              // High-energy landing shatters the clod into core deposit + bouncing sprays + dust burst!
              this.shatterClod(host, i, prevX, prevY, prevZ, vx, vy, vz, maxRange, minY);
              this.removeClodAt(i);
              removed = true;
              break;
            }

            if (bounces > 0 && speed > MIN_CLOD_BOUNCE_SPEED) {
              // Tumbling heavy clod bounce with scatter and fresh spin.
              const prevCellX = Math.floor(prevX);
              const prevCellY = Math.floor(prevY);
              const prevCellZ = Math.floor(prevZ);
              const restitution = 0.2 + host.nextFloat() * 0.1;
              if (cellY !== prevCellY) {
                vy = Math.abs(vy) * restitution + 4;
                vx = vx * 0.52 + (host.nextFloat() - 0.5) * 14;
                vz = vz * 0.52 + (host.nextFloat() - 0.5) * 14;
              } else if (cellX !== prevCellX) {
                vx = -vx * restitution;
                vy = Math.max(vy * 0.45, 5);
                vz = vz * 0.65 + (host.nextFloat() - 0.5) * 10;
              } else if (cellZ !== prevCellZ) {
                vz = -vz * restitution;
                vy = Math.max(vy * 0.45, 5);
                vx = vx * 0.65 + (host.nextFloat() - 0.5) * 10;
              } else {
                vy = Math.abs(vy) * restitution + 4;
              }

              this.clodWx[i] = (host.nextFloat() - 0.5) * 11;
              this.clodWy[i] = (host.nextFloat() - 0.5) * 8;
              this.clodWz[i] = (host.nextFloat() - 0.5) * 11;
              bounces -= 1;

              const base = i * CLOD_MAX_VOXELS;
              const repMat = (this.clodVoxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
              const repShade = this.clodVoxelShade[base] ?? 0;
              this.spawnDust(
                prevX,
                prevY,
                prevZ,
                (host.nextFloat() - 0.5) * 14,
                8 + host.nextFloat() * 12,
                (host.nextFloat() - 0.5) * 14,
                repMat,
                repShade,
                0.4,
                16 + host.nextInt(16),
              );
              break;
            }

            this.depositClod(host, i, prevX, prevY, prevZ, maxRange, minY);
            this.removeClodAt(i);
            removed = true;
            break;
          }
        }

        prevX = nx;
        prevY = ny;
        prevZ = nz;
      }

      if (!removed) {
        this.clodX[i] = prevX;
        this.clodY[i] = prevY;
        this.clodZ[i] = prevZ;
        this.clodVx[i] = vx;
        this.clodVy[i] = vy;
        this.clodVz[i] = vz;
        this.clodBounces[i] = bounces;
        this.clodAge[i] = age;
        i += 1;
      }
    }
  }

  private integrateClodOrientation(c: number, dt: number): void {
    const wx = (this.clodWx[c] ?? 0) * 0.992;
    const wy = (this.clodWy[c] ?? 0) * 0.992;
    const wz = (this.clodWz[c] ?? 0) * 0.992;
    this.clodWx[c] = wx;
    this.clodWy[c] = wy;
    this.clodWz[c] = wz;

    const wMag = Math.hypot(wx, wy, wz);
    const angle = wMag * dt;
    if (angle <= 1e-6) {
      return;
    }

    const half = angle * 0.5;
    const s = Math.sin(half) / wMag;
    const dqx = wx * s;
    const dqy = wy * s;
    const dqz = wz * s;
    const dqw = Math.cos(half);

    const qx = this.clodQx[c] ?? 0;
    const qy = this.clodQy[c] ?? 0;
    const qz = this.clodQz[c] ?? 0;
    const qw = this.clodQw[c] ?? 1;

    let nx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
    let ny = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
    let nz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
    let nw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;

    const inv = 1 / Math.hypot(nx, ny, nz, nw);
    nx *= inv;
    ny *= inv;
    nz *= inv;
    nw *= inv;

    this.clodQx[c] = nx;
    this.clodQy[c] = ny;
    this.clodQz[c] = nz;
    this.clodQw[c] = nw;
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
    const count = this.clodVoxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const qx = this.clodQx[c] ?? 0;
    const qy = this.clodQy[c] ?? 0;
    const qz = this.clodQz[c] ?? 0;
    const qw = this.clodQw[c] ?? 1;
    const craterX = this.clodCraterX[c] ?? 0;
    const craterZ = this.clodCraterZ[c] ?? 0;
    const craterRadius = this.clodCraterRadius[c] ?? 0;
    const surfaceY = this.clodSurfaceY[c] ?? 0;

    // Deposit roughly half the clod as the shattered core and scatter the rest as bouncing sprays.
    const coreKeep = Math.max(1, Math.floor(count / 2));
    for (let k = 0; k < count; k += 1) {
      const lx = this.clodVoxelOffsetX[base + k] ?? 0;
      const ly = this.clodVoxelOffsetY[base + k] ?? 0;
      const lz = this.clodVoxelOffsetZ[base + k] ?? 0;
      const mat = (this.clodVoxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      const shade = this.clodVoxelShade[base + k] ?? 0;

      const tx = 2 * (qy * lz - qz * ly);
      const ty = 2 * (qz * lx - qx * lz);
      const tz = 2 * (qx * ly - qy * lx);
      const wx = px + lx + qw * tx + (qy * tz - qz * ty);
      const wy = py + ly + qw * ty + (qz * tx - qx * tz);
      const wz = pz + lz + qw * tz + (qx * ty - qy * tx);

      if (k < coreKeep) {
        this.depositVoxel(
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
        const sx = Math.max(0.5, Math.min(host.width - 0.5, wx));
        const sy = Math.max(0.5, Math.min(host.height - 0.5, wy));
        const sz = Math.max(0.5, Math.min(host.depth - 0.5, wz));
        const spawned = this.spawnEjecta(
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
          this.depositVoxel(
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

    const repMat = (this.clodVoxelMaterial[base] ?? MaterialId.Earth) as MaterialId;
    const repShade = this.clodVoxelShade[base] ?? 0;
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
    const count = this.clodVoxelCount[c] ?? 0;
    const base = c * CLOD_MAX_VOXELS;
    const qx = this.clodQx[c] ?? 0;
    const qy = this.clodQy[c] ?? 0;
    const qz = this.clodQz[c] ?? 0;
    const qw = this.clodQw[c] ?? 1;

    for (let k = 0; k < count; k += 1) {
      const lx = this.clodVoxelOffsetX[base + k] ?? 0;
      const ly = this.clodVoxelOffsetY[base + k] ?? 0;
      const lz = this.clodVoxelOffsetZ[base + k] ?? 0;
      const mat = (this.clodVoxelMaterial[base + k] ?? MaterialId.Earth) as MaterialId;
      const shade = this.clodVoxelShade[base + k] ?? 0;

      // Rotate local clod offset by current tumbling quaternion so landed chunks keep 3D orientation.
      const tx = 2 * (qy * lz - qz * ly);
      const ty = 2 * (qz * lx - qx * lz);
      const tz = 2 * (qx * ly - qy * lx);
      const rx = lx + qw * tx + (qy * tz - qz * ty);
      const ry = ly + qw * ty + (qz * tx - qx * tz);
      const rz = lz + qw * tz + (qx * ty - qy * tx);

      this.depositVoxel(
        host,
        Math.floor(px + rx),
        Math.floor(py + ry),
        Math.floor(pz + rz),
        mat,
        shade,
        maxRange,
        minY,
      );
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
  ): void {
    let startX = Math.max(0, Math.min(host.width - 1, x));
    const startY = Math.max(0, Math.min(host.height - 1, y));
    let startZ = Math.max(0, Math.min(host.depth - 1, z));

    // If landing right over or inside the boulder volume, deflect outward past the boulder rim.
    const rock = host.boulder;
    if (rock && rock.state !== "exited") {
      const ox = startX + 0.5 - rock.x;
      const oz = startZ + 0.5 - rock.z;
      const horizDist = Math.hypot(ox, oz);
      const inVerticalShadow = startY + 0.5 >= rock.y - rock.radius;
      if (inVerticalShadow && horizDist < rock.radius + 1.1) {
        const pushR = rock.radius + 1.35;
        let dx: number;
        let dz: number;
        if (horizDist > 0.1) {
          dx = ox / horizDist;
          dz = oz / horizDist;
        } else {
          const theta = host.nextFloat() * Math.PI * 2;
          dx = Math.cos(theta);
          dz = Math.sin(theta);
        }
        startX = Math.max(0, Math.min(host.width - 1, Math.round(rock.x + dx * pushR)));
        startZ = Math.max(0, Math.min(host.depth - 1, Math.round(rock.z + dz * pushR)));
      }
    }

    // Search precomputed 3D neighborhood shell for a valid empty voxel outside the boulder.
    for (let k = 0; k < DEPOSIT_OFFSETS_3D.length; k += 3) {
      const tx = startX + (DEPOSIT_OFFSETS_3D[k] ?? 0);
      const ty = startY + (DEPOSIT_OFFSETS_3D[k + 1] ?? 0);
      const tz = startZ + (DEPOSIT_OFFSETS_3D[k + 2] ?? 0);
      if (this.tryCommitDeposit(host, tx, ty, tz, material, shade, maxRange, minY)) {
        return;
      }
    }

    // Last resort: scan upward along the column so mass is never silently lost in dense rim piles.
    for (let ty = startY + 1; ty < host.height; ty += 1) {
      if (this.tryCommitDeposit(host, startX, ty, startZ, material, shade, maxRange, minY)) {
        return;
      }
    }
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
      const dist = Math.hypot(tx - this.boundedImpactX, tz - this.boundedImpactZ);
      if (dist > maxRange + 0.5 || ty < minY) {
        return false;
      }
    }
    const idx = host.indexOf(tx, ty, tz);
    if (host.cells[idx] !== MaterialId.Empty) {
      return false;
    }
    if (this.isBlockedByBoulder(host, tx, ty, tz)) {
      return false;
    }

    if (!host.placeDebrisVoxel(tx, ty, tz, material, shade)) {
      return false;
    }
    this.enqueueDebrisCell(idx, true);
    this.settlingSteps = Math.max(this.settlingSteps, 120);
    return true;
  }

  private isBlockedByBoulder(host: VoxelDebrisHost, x: number, y: number, z: number): boolean {
    const rock = host.boulder;
    return rock !== null && rock.state !== "exited" && rock.containsCell(x, y, z, 0.2);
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
      this.debrisFlags[idx] = (this.debrisFlags[idx] ?? 0) & ~FLAG_QUEUED;

      const mat = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
      if (MATERIALS[mat].phase !== "solid") {
        this.debrisFlags[idx] = 0;
        continue;
      }

      if (host.wasUpdatedThisTick(idx)) {
        this.keepInQueue(idx, writeCount);
        writeCount += 1;
        continue;
      }

      const y = Math.floor(idx / strideY);
      const rem = idx - y * strideY;
      const z = Math.floor(rem / strideZ);
      const x = rem - z * strideZ;

      if (y === 0) {
        // Seated on bedrock floor y = 0: fully supported.
        continue;
      }

      const belowY = y - 1;
      const belowIdx = idx - strideY;
      const belowEmpty = host.cells[belowIdx] === MaterialId.Empty;

      // 1. Unsupported voxel: ALWAYS fall straight down (or roll off the boulder shoulder).
      if (belowEmpty) {
        if (this.boundedMaxRange > 0 && y <= this.boundedMinY) {
          host.clearDebrisVoxel(x, y, z, idx);
          this.debrisFlags[idx] = 0;
          this.wakeAboveAfterMove(host, x, y, z);
          moved = true;
          continue;
        }

        if (!this.isBlockedByBoulder(host, x, belowY, z)) {
          this.relocateDebris(host, x, y, z, idx, x, belowY, z, belowIdx);
          this.keepInQueue(belowIdx, writeCount);
          writeCount += 1;
          moved = true;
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

      const movedSlope = this.trySlumpSlope3D(host, x, y, z, idx, belowY, mat, writeCount);
      if (movedSlope) {
        writeCount += 1;
        moved = true;
      } else if (this.activeEjecta > 0 || this.activeClods > 0) {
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
      if (y > 0 && host.cells[idx - strideY] === MaterialId.Empty) {
        unsupportedRemaining += 1;
      }
    }

    if (this.settlingSteps > 0) {
      this.settlingSteps -= 1;
    }

    if (moved || unsupportedRemaining > 0 || this.activeEjecta > 0 || this.activeClods > 0) {
      this.debrisCount = writeCount;
    } else {
      // Clear queued bits cleanly when going quiescent.
      for (let i = 0; i < writeCount; i += 1) {
        const idx = this.debrisQueue[i] ?? 0;
        this.debrisFlags[idx] = (this.debrisFlags[idx] ?? 0) & ~FLAG_QUEUED;
      }
      this.debrisCount = 0;
    }
  }

  private keepInQueue(idx: number, writePos: number): void {
    this.debrisQueue[writePos] = idx;
    this.debrisFlags[idx] = (this.debrisFlags[idx] ?? 0) | FLAG_QUEUED;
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
    host.moveDebrisVoxel(sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx);
    this.debrisFlags[sourceIdx] = 0;
    this.debrisFlags[targetIdx] = (this.debrisFlags[targetIdx] ?? 0) | FLAG_DEBRIS;
    this.wakeAboveAfterMove(host, sx, sy, sz);
  }

  private wakeAboveAfterMove(host: VoxelDebrisHost, x: number, y: number, z: number): void {
    const aboveY = y + 1;
    if (aboveY >= host.height) {
      return;
    }

    // Directly above the vacated cell: ANY non-Stone solid is now unsupported and MUST wake!
    const directIdx = host.indexOf(x, aboveY, z);
    const directMat = (host.cells[directIdx] ?? MaterialId.Empty) as MaterialId;
    if (
      directMat !== MaterialId.Empty &&
      directMat !== MaterialId.Stone &&
      MATERIALS[directMat].phase === "solid"
    ) {
      this.enqueueDebrisCell(directIdx, true);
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
    if (((this.debrisFlags[nIdx] ?? 0) & FLAG_DEBRIS) !== 0) {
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
    const targetIdx = host.indexOf(tx, ty, tz);
    if (host.cells[targetIdx] !== MaterialId.Empty) {
      return false;
    }
    if (this.isBlockedByBoulder(host, tx, ty, tz)) {
      return false;
    }
    this.relocateDebris(host, sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx);
    this.keepInQueue(targetIdx, writePos);
    return true;
  }

  private trySlumpSlope3D(
    host: VoxelDebrisHost,
    x: number,
    y: number,
    z: number,
    idx: number,
    belowY: number,
    material: MaterialId,
    writePos: number,
  ): boolean {
    const baseChance = slopeSlumpChance(material);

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
      const targetIdx = host.indexOf(tx, belowY, tz);
      const steepDrop = belowY > 0 && host.cells[targetIdx - host.strideY] === MaterialId.Empty;
      if (steepDrop || host.nextFloat() < baseChance) {
        this.relocateDebris(host, x, y, z, idx, tx, belowY, tz, targetIdx);
        this.keepInQueue(targetIdx, writePos);
        return true;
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
      const sideAOpen =
        host.inBounds(tx, y, z) && host.cells[host.indexOf(tx, y, z)] === MaterialId.Empty;
      const sideBOpen =
        host.inBounds(x, y, tz) && host.cells[host.indexOf(x, y, tz)] === MaterialId.Empty;
      if (!sideAOpen && !sideBOpen) {
        continue;
      }
      const targetIdx = host.indexOf(tx, belowY, tz);
      const steepDrop = belowY > 0 && host.cells[targetIdx - host.strideY] === MaterialId.Empty;
      if (steepDrop || host.nextFloat() < baseChance * 0.72) {
        this.relocateDebris(host, x, y, z, idx, tx, belowY, tz, targetIdx);
        this.keepInQueue(targetIdx, writePos);
        return true;
      }
    }

    return false;
  }

  private canSlumpTo(host: VoxelDebrisHost, tx: number, ty: number, tz: number): boolean {
    if (!host.inBounds(tx, ty, tz)) {
      return false;
    }
    if (this.boundedMaxRange > 0) {
      const dist = Math.hypot(tx - this.boundedImpactX, tz - this.boundedImpactZ);
      if (dist > this.boundedMaxRange + 0.5 || ty < this.boundedMinY) {
        return false;
      }
    }
    if (host.cells[host.indexOf(tx, ty, tz)] !== MaterialId.Empty) {
      return false;
    }
    return !this.isBlockedByBoulder(host, tx, ty, tz);
  }
}
