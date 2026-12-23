import {
  BUGGY_MAX_CLIMB_STEP,
  type Buggy,
  type WallImpactHandler,
  type WallImpactResult,
} from "./buggy.ts";
import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import { hash3D } from "./prng.ts";
import type { DirectionalDebrisFlushStats } from "./voxelDebris.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

/** Minimal structural world contract required by {@link BuggyWallImpact}. Implemented by {@link VoxelWorld}. */
export type WallImpactWorld = Pick<
  VoxelWorld,
  | "width"
  | "height"
  | "depth"
  | "initialSeed"
  | "get"
  | "getShade"
  | "getSurfaceY"
  | "set"
  | "beginDirectionalDebrisBatch"
  | "addDirectionalDebrisVoxel"
  | "flushDirectionalDebrisBatch"
  | "collapseOverhangsInBounds"
>;

/** Minimum impact speed (vx/s) to fracture zero-hardness powder; scales up linearly with material hardness. */
const BASE_FRACTURE_SPEED = 14;
/** Additional impact speed (vx/s) required per unit of material hardness (`Clay 0.78 -> ~37.4 vx/s`). */
const HARDNESS_FRACTURE_SPEED = 30;
/** Kinetic energy (`v^2` units) consumed per weighted fractured voxel (`0.25 + hardness^2`). */
const ENERGY_PER_WEIGHTED_VOXEL = 1.75;
/** Full chassis clearance height above tire bottom for wall breaches, in voxels. */
const BREACH_CORE_ROOF_HEIGHT = 24;
/** Extra organic fracture margin above roof and outside tread edges, in voxels. */
const BREACH_RIM_MARGIN = 3;
/** Maximum longitudinal depth slices scanned ahead of the leading wheels on a single micro-step. */
const MAX_SLICE_BUCKETS = 20;
const MAX_CANDIDATE_COLS = 1024;

/** Compute the minimum impact speed (vx/s) required to fracture a voxel of the given hardness. */
export function wallFractureSpeedForHardness(hardness: number): number {
  return BASE_FRACTURE_SPEED + clamp(hardness, 0, 1) * HARDNESS_FRACTURE_SPEED;
}

/**
 * Physics-driven voxel wall fracture handler for {@link Buggy}.
 *
 * When the buggy rams a vertical voxel wall (`> BUGGY_MAX_CLIMB_STEP` tall) with enough
 * momentum to overcome the wall material's fracture threshold, it shatters wall voxels
 * progressively from nearest to farthest in the impact zone, launching real 3D tumbling
 * clods, single-voxel ejecta, and dust plumes while deducting fracture work from the
 * buggy's kinetic energy (`v^2`). Unyielding materials (`Stone`, `hardness >= UNYIELDING_HARDNESS`)
 * never fracture and stop the vehicle cleanly.
 *
 * 100% DOM-free, deterministic, and zero-allocation per impact step.
 */
export class BuggyWallImpact {
  private readonly world: WallImpactWorld;
  private readonly colX = new Int32Array(MAX_CANDIDATE_COLS);
  private readonly colZ = new Int32Array(MAX_CANDIDATE_COLS);
  private readonly colBucket = new Uint8Array(MAX_CANDIDATE_COLS);
  private readonly colAbsV = new Float32Array(MAX_CANDIDATE_COLS);
  private readonly colTopY = new Int32Array(MAX_CANDIDATE_COLS);
  private readonly bucketCounts = new Int32Array(MAX_SLICE_BUCKETS);
  private readonly bucketOffsets = new Int32Array(MAX_SLICE_BUCKETS + 1);
  private readonly sortedIndices = new Int32Array(MAX_CANDIDATE_COLS);
  private readonly batchScratch = {
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    dirX: 1,
    dirZ: 0,
    backSpeedMin: 16,
    backSpeedMax: 34,
    liftSpeedMin: 12,
    liftSpeedMax: 28,
    lateralSpread: 18,
    rearOffsetMin: 0.4,
    rearOffsetMax: 2.2,
    liftOffsetMin: 0.2,
    liftOffsetMax: 1.4,
    escapeRadius: 2.5,
    dustSizeMin: 0.9,
    dustSizeMax: 2.2,
    dustAgeMin: 18,
    dustAgeMax: 42,
    maxDustCount: 48,
    clodBounceChance: 0.82,
    ejectaBounceChance: 0.65,
  };
  private readonly flushStatsScratch: DirectionalDebrisFlushStats = {
    launchedClods: 0,
    launchedClodVoxels: 0,
    launchedEjecta: 0,
    dustEmitted: 0,
  };
  private readonly result: { shatteredCount: number; remainingSpeed: number } = {
    shatteredCount: 0,
    remainingSpeed: 0,
  };

  constructor(world: WallImpactWorld) {
    this.world = world;
  }

  readonly onWallImpact: WallImpactHandler = (
    buggy: Buggy,
    nextBodyX: number,
    nextBodyZ: number,
    nextHeading: number,
  ): WallImpactResult => {
    const preSpeed = buggy.speed;
    const absSpeed = Math.abs(preSpeed);
    const out = this.result;
    out.shatteredCount = 0;
    out.remainingSpeed = preSpeed;

    if (absSpeed < BASE_FRACTURE_SPEED) {
      return out;
    }

    const travelSign = preSpeed >= 0 ? 1 : -1;
    const cos = Math.cos(nextHeading);
    const sin = Math.sin(nextHeading);
    const dirX = cos * travelSign;
    const dirZ = sin * travelSign;
    const rightX = -dirZ;
    const rightZ = dirX;

    // Reference ground plane under the leading axle so we never excavate the flat floor.
    const leadA = travelSign > 0 ? buggy.wheels[0] : buggy.wheels[2];
    const leadB = travelSign > 0 ? buggy.wheels[1] : buggy.wheels[3];
    const baseBottom = Math.min(leadA.y - leadA.radius, leadB.y - leadB.radius);
    const minBreakY = Math.max(1, Math.floor(baseBottom));
    const maxClimbTop = baseBottom + BUGGY_MAX_CLIMB_STEP;
    const coreRoofY = Math.min(
      this.world.height - 1,
      Math.ceil(baseBottom + BREACH_CORE_ROOF_HEIGHT),
    );
    const outerRoofY = Math.min(this.world.height - 1, coreRoofY + BREACH_RIM_MARGIN);

    const { wheelbase, track, wheelRadius, wheelWidth } = buggy.spec;
    const steerSweep = Math.abs(Math.sin(buggy.wheels[0].steering)) * wheelRadius * 0.6;
    const coreHalfWidth = track * 0.5 + wheelWidth * 0.5 + 1.5 + steerSweep;
    const outerHalfWidth = coreHalfWidth + BREACH_RIM_MARGIN;
    const uMin = wheelbase * 0.5 - 2;
    const reach = clamp(2 + absSpeed * 0.025, 2, 4.5);
    const uMax = wheelbase * 0.5 + wheelRadius + reach;

    const uMid = (uMin + uMax) * 0.5;
    const uHalf = (uMax - uMin) * 0.5;
    const centerX = nextBodyX + dirX * uMid;
    const centerZ = nextBodyZ + dirZ * uMid;
    const extentX = Math.abs(dirX) * uHalf + Math.abs(rightX) * outerHalfWidth + 1;
    const extentZ = Math.abs(dirZ) * uHalf + Math.abs(rightZ) * outerHalfWidth + 1;

    const minX = Math.max(0, Math.floor(centerX - extentX));
    const maxX = Math.min(this.world.width - 1, Math.floor(centerX + extentX));
    const minZ = Math.max(0, Math.floor(centerZ - extentZ));
    const maxZ = Math.min(this.world.depth - 1, Math.floor(centerZ + extentZ));

    this.bucketCounts.fill(0);
    let candidateCount = 0;

    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - nextBodyZ;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const dx = ix + 0.5 - nextBodyX;
        const u = dx * dirX + dz * dirZ;
        if (u < uMin || u > uMax) {
          continue;
        }
        const absV = Math.abs(dx * rightX + dz * rightZ);
        if (absV > outerHalfWidth) {
          continue;
        }
        const topY = this.world.getSurfaceY(ix, iz);
        if (topY < 0 || topY + 1 <= maxClimbTop) {
          continue;
        }
        if (candidateCount >= MAX_CANDIDATE_COLS) {
          continue;
        }
        const bucket = clamp(Math.floor(u - uMin), 0, MAX_SLICE_BUCKETS - 1);
        this.colX[candidateCount] = ix;
        this.colZ[candidateCount] = iz;
        this.colBucket[candidateCount] = bucket;
        this.colAbsV[candidateCount] = absV;
        this.colTopY[candidateCount] = topY;
        this.bucketCounts[bucket] = (this.bucketCounts[bucket] ?? 0) + 1;
        candidateCount += 1;
      }
    }

    if (candidateCount === 0) {
      return out;
    }

    const chipSeed = this.world.initialSeed ^ 0x5bf03635;
    let energyRemaining = absSpeed * absSpeed;
    let shatteredCount = 0;
    let batchStarted = false;
    let hitMinX = this.world.width;
    let hitMaxX = -1;
    let hitMinY = this.world.height;
    let hitMaxY = -1;
    let hitMinZ = this.world.depth;
    let hitMaxZ = -1;

    // Counting-sort candidates by slice bucket in O(candidateCount) so nearest slices shatter first.
    let runningOffset = 0;
    for (let b = 0; b < MAX_SLICE_BUCKETS; b += 1) {
      this.bucketOffsets[b] = runningOffset;
      runningOffset += this.bucketCounts[b] ?? 0;
      this.bucketCounts[b] = this.bucketOffsets[b] ?? 0;
    }
    this.bucketOffsets[MAX_SLICE_BUCKETS] = runningOffset;
    for (let c = 0; c < candidateCount; c += 1) {
      const b = this.colBucket[c] ?? 0;
      const pos = this.bucketCounts[b] ?? 0;
      this.sortedIndices[pos] = c;
      this.bucketCounts[b] = pos + 1;
    }

    // Shatter slice-by-slice from nearest contact outward so medium-speed rams punch partial
    // dents proportional to kinetic energy while high-speed rams blast clean through.
    for (let b = 0; b < MAX_SLICE_BUCKETS; b += 1) {
      const start = this.bucketOffsets[b] ?? 0;
      const end = this.bucketOffsets[b + 1] ?? 0;
      if (start === end) {
        continue;
      }
      if (energyRemaining <= 1) {
        break;
      }

      for (let s = start; s < end; s += 1) {
        const c = this.sortedIndices[s] ?? 0;
        const ix = this.colX[c] ?? 0;
        const iz = this.colZ[c] ?? 0;
        const absV = this.colAbsV[c] ?? 0;
        const topY = Math.min(this.colTopY[c] ?? 0, outerRoofY);
        const inCoreWidth = absV <= coreHalfWidth;

        for (let iy = minBreakY; iy <= topY; iy += 1) {
          const mat = this.world.get(ix, iy, iz);
          if (mat === MaterialId.Empty) {
            continue;
          }
          const spec = MATERIALS[mat];
          if (spec.phase === "liquid" || spec.hardness >= UNYIELDING_HARDNESS) {
            continue;
          }

          // Irregular organic fracture along the outer side/top rim of the breach.
          if (!inCoreWidth || iy > coreRoofY) {
            const sideNorm = inCoreWidth
              ? 0
              : (absV - coreHalfWidth) / Math.max(0.5, BREACH_RIM_MARGIN);
            const topNorm =
              iy <= coreRoofY ? 0 : (iy - coreRoofY) / Math.max(0.5, BREACH_RIM_MARGIN);
            const edgeFactor = Math.max(sideNorm, topNorm);
            const chip = hash3D(ix, iy, iz, chipSeed);
            if (chip < edgeFactor * 0.85) {
              continue;
            }
          }

          const requiredSpeed = wallFractureSpeedForHardness(spec.hardness);
          if (energyRemaining < requiredSpeed * requiredSpeed) {
            continue;
          }

          const energyCost = ENERGY_PER_WEIGHTED_VOXEL * (0.25 + spec.hardness * spec.hardness);
          if (energyRemaining < energyCost) {
            energyRemaining = 0;
            break;
          }

          if (!batchStarted) {
            const impactX = nextBodyX + dirX * (wheelbase * 0.5 + wheelRadius);
            const impactZ = nextBodyZ + dirZ * (wheelbase * 0.5 + wheelRadius);
            const cfg = this.batchScratch;
            cfg.contactX = impactX;
            cfg.contactY = baseBottom + 6;
            cfg.contactZ = impactZ;
            cfg.dirX = dirX;
            cfg.dirZ = dirZ;
            cfg.backSpeedMin = clamp(absSpeed * 0.35, 16, 52);
            cfg.backSpeedMax = clamp(absSpeed * 0.92, 34, 128);
            cfg.liftSpeedMax = clamp(22 + absSpeed * 0.28, 28, 64);
            cfg.lateralSpread = clamp(16 + absSpeed * 0.24, 18, 48);
            this.world.beginDirectionalDebrisBatch(cfg);
            batchStarted = true;
          }

          const shade = this.world.getShade(ix, iy, iz);
          if (!this.world.addDirectionalDebrisVoxel(ix, iy, iz, mat, shade)) {
            continue;
          }
          this.world.set(ix, iy, iz, MaterialId.Empty);
          energyRemaining = Math.max(0, energyRemaining - energyCost);
          shatteredCount += 1;

          if (ix < hitMinX) hitMinX = ix;
          if (ix > hitMaxX) hitMaxX = ix;
          if (iy < hitMinY) hitMinY = iy;
          if (iy > hitMaxY) hitMaxY = iy;
          if (iz < hitMinZ) hitMinZ = iz;
          if (iz > hitMaxZ) hitMaxZ = iz;
        }
      }
    }

    if (batchStarted) {
      this.world.flushDirectionalDebrisBatch(this.flushStatsScratch);
    }

    if (shatteredCount > 0) {
      this.world.collapseOverhangsInBounds(
        hitMinX - 1,
        hitMaxX + 1,
        Math.max(1, hitMinY),
        Math.min(this.world.height - 1, hitMaxY + 4),
        hitMinZ - 1,
        hitMaxZ + 1,
      );
      out.shatteredCount = shatteredCount;
      out.remainingSpeed = travelSign * Math.sqrt(Math.max(0, energyRemaining));
    }

    return out;
  };
}
