import {
  BUGGY_MAX_CLIMB_STEP,
  type Buggy,
  type BuggyWheel,
  type RollingContactHandler,
} from "./buggy.ts";
import { isCompactableMaterial, isLoosePowder, MATERIALS, MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import {
  createTireDirtLaunchScratch,
  isSoilMaterial,
  launchTireDirt,
  type TireDirtLaunchScratch,
  type TireDirtTarget,
} from "./tireDirt.ts";
import type { DirectionalDebrisFlushStats } from "./voxelDebris.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

/** Minimal structural world contract required by {@link WheelTracks}. Implemented by {@link VoxelWorld}. */
export type WheelTracksWorld = TireDirtTarget &
  Pick<
    VoxelWorld,
    | "strideY"
    | "get"
    | "getShade"
    | "getSurfaceY"
    | "set"
    | "compactVoxel"
    | "placeDebrisVoxel"
    | "nextInt"
  >;

interface MutableDisplacedSoilVoxel {
  x: number;
  y: number;
  z: number;
  material: MaterialId;
  shade: number;
}

const RIDGE_HEIGHT = 2;
/** Taller flanking berm allowance for loose granular sand pushed out of deep wheel ruts. */
const SAND_RIDGE_HEIGHT = 6;
/** Maximum vertical layers of loose powder (e.g. Sand) a single contact substep may carve per column. */
const MAX_LOOSE_POWDER_LAYERS_PER_STEP = 3;
/** Max mound layers pooled directly ahead of a locked skidding tire (< BUGGY_MAX_CLIMB_STEP so it never acts as a wall). */
const PLOW_MOUND_HEIGHT = 4;
/** Leading-face sweep offsets from `contact.halfLength` where previously piled soil is bulldozed forward. */
const PLOW_SWEEP_MIN_OFFSET = -0.5;
const PLOW_SWEEP_MAX_OFFSET = 1.6;
/** Front bow-wave placement offsets from `contact.halfLength` (strictly ahead of sweep strip, hugging the front tire face). */
const PLOW_PLACE_MIN_OFFSET = 2;
const PLOW_PLACE_DEPTH = 5;
// In drivetrain acceleration units. At nominal load, 100 above threshold
// works one tread-width of loose ground per voxel of travel.
const ROLLING_YIELD_FORCE = 15;
const FORCE_PER_LAYER = 100;
const SLIP_MULTIPLIER = 3;
const BASE_THROW_CHANCE = 0.125;
const MAX_THROW_CHANCE = 0.85;
const POWDER_SLIP_THROW_RATE = 0.25;
const COMPACTION_RATE = 5.0;
const COMPACTION_HIGH_RESISTANCE_THRESHOLD = 0.5;
const COMPACTION_SHEAR_BOOST = 0.65;
const COMPACTION_SLIP_BOOST = 0.25;
/** Minimum buggy speed (vx/s) required for the underbody/axles to scrape and plow firm soil. */
const UNDERBODY_SCRAPE_MIN_SPEED = 5.0;
/** Minimum buggy speed (vx/s) required for the underbody/axles to plow loose sand crests. */
const UNDERBODY_SAND_SCRAPE_MIN_SPEED = 1.5;
/** Rate scaling how quickly a moving skidplate/axle shaves soft contacting soil per voxel of intrusion. */
const UNDERBODY_SCRAPE_RATE = 0.42;
/** Extra underbody plowing rate multiplier on loose non-compactable sand. */
const UNDERBODY_SAND_SCRAPE_BOOST = 3.8;
/** Maximum underbody contacting columns considered a concentrated small-area crest for static weight crush. */
const UNDERBODY_SMALL_CREST_CELLS = 110;
/** Minimum underbody contact fraction of a broad flat crown (above which static crushing yields to genuine high-centering). */
const UNDERBODY_BROAD_CROWN_CONTACT = 0.65;
/** Fraction of scraped underbody soil launched as low clods/ejecta/dust rather than pushed aside. */
const UNDERBODY_DEBRIS_CHANCE = 0.24;
/** Maximum underbody scrape voxels launched into ballistic debris per substep. */
const UNDERBODY_MAX_DEBRIS_PER_STEP = 28;
/** Tire-face crest chewing rate (1/s) against thin unconfined soft dirt crests directly blocking a driven tire. */
const TIRE_CREST_CHEW_RATE = 24;

/** Expected displaced volume on firm/compactable ground, shared by the supporting cells. */
function tireWork(wheel: BuggyWheel, dt: number): number {
  // Rolling below the soil's shear threshold leaves the surface intact.
  // Excess spin scrubs the same patch even when the hub is stationary.
  const shearForce = Math.max(wheel.driveForce, wheel.brakeForce);
  const rolling = Math.abs(wheel.rollingSpeed) * Math.max(0, shearForce - ROLLING_YIELD_FORCE);
  const scrubbing = wheel.slip * wheel.radius * wheel.driveForce;
  const load = Math.min(1.5, wheel.load);
  return ((rolling + SLIP_MULTIPLIER * scrubbing) * dt * wheel.width * load) / FORCE_PER_LAYER;
}

/**
 * Target Bekker pressure-sinkage depth (in voxels below original surface) for a moving or
 * impacting wheel/track in loose non-compactable powder (e.g. dry Sand):
 * - Coasting under vehicle weight sinks visibly (~2 voxels).
 * - Powered driving, heavy tracked weight, braking, or drifting plows deep trenches (~3–5 voxels).
 * - Hitting a sand bump or landing from a jump buries deeply through crests (~5–7 voxels).
 */
function loosePowderTargetSinkDepth(
  wheel: BuggyWheel,
  buggy: Buggy,
  absLatSpeed: number,
  isLockedSkid: boolean,
): number {
  const absRoll = Math.abs(wheel.rollingSpeed);
  const downImpact = Math.max(0, -buggy.suspension.vy - 8);
  if (absRoll < 0.35 && wheel.slip <= 0 && absLatSpeed < 0.5 && downImpact <= 0) {
    return 0;
  }
  const load = clamp(wheel.load, 0.25, 2.8);
  const bumpComp = Math.max(0, wheel.compression);
  const shearForce = Math.max(wheel.driveForce, wheel.brakeForce);
  const crushBonus = (buggy.spec.groundCrushScale - 1) * 0.95;

  let depth = 1.25 + 0.45 * Math.min(1.8, load) + crushBonus;
  if (shearForce > 10) {
    depth += clamp((shearForce - 10) / 34, 0, 2.1);
  }
  if (isLockedSkid) {
    depth += 1.25;
  }
  if (bumpComp > 0.14) {
    depth += clamp(bumpComp * 0.85 * (0.7 + 0.3 * load), 0, 2.6);
  }
  if (downImpact > 0) {
    depth += clamp(downImpact * 0.08, 0, 2.4);
  }
  if (absLatSpeed > 1.1) {
    depth += clamp((absLatSpeed - 1.1) / 11, 0, 1.65);
  }
  // Dynamic high-speed sand planing: at flat-out racing speeds (> 95 vx/s), brief contact dwell
  // lets tires plane slightly higher across sand dips instead of trenching sheer cliffs at seams,
  // while normal driving, braking, wheelspin, and the heavy skid-steer sink deeply into soft sand.
  if (!isLockedSkid && absRoll > 95) {
    depth -= clamp((absRoll - 95) / 60, 0, 1) * 2.5;
    return clamp(Math.round(depth), 1, 5);
  }
  return clamp(Math.round(depth), 2, 5);
}

/**
 * Additional per-substep loose-powder excavation volume driven by active wheelspin/scrubbing
 * or locked skidding so spinning tires keep digging progressively beyond nominal rolling sinkage.
 */
function loosePowderSlipWork(
  wheel: BuggyWheel,
  buggy: Buggy,
  absLatSpeed: number,
  dt: number,
): number {
  const scrubbing = wheel.slip * wheel.radius * (48 + wheel.driveForce * 2.9) * SLIP_MULTIPLIER;
  const lateralScrub = Math.max(0, absLatSpeed - 3.8) * 42;
  const load = clamp(wheel.load, 0.25, 2.4) * (1 + (buggy.spec.groundCrushScale - 1) * 0.5);
  return ((scrubbing + lateralScrub) * dt * wheel.width * load) / FORCE_PER_LAYER;
}

/** Normalized compaction pressure delivered per contact cell during `dt` from tire load and travel. */
function tireCompactionWork(wheel: BuggyWheel, dt: number): number {
  const motion = Math.abs(wheel.rollingSpeed) + wheel.slip * wheel.radius * 1.4;
  if (motion <= 0.1) {
    return 0;
  }
  const load = Math.min(1.6, Math.max(0.2, wheel.load));
  const patchLength = Math.max(1, wheel.contact.halfLength * 2);
  return (motion * dt * load) / patchLength;
}

/** Per-cell probability of advancing a compactable material by one stage during this sample. */
function compactionChanceForCell(
  wheel: BuggyWheel,
  compactionWork: number,
  resistance: number,
): number {
  const softness = Math.max(0, 1 - resistance);
  if (softness <= 0 || compactionWork <= 0) {
    return 0;
  }
  let rate = compactionWork * softness * softness * softness * COMPACTION_RATE;
  if (resistance >= COMPACTION_HIGH_RESISTANCE_THRESHOLD) {
    const shearForce = Math.max(wheel.driveForce, wheel.brakeForce);
    const shearBoost =
      1 +
      (shearForce / FORCE_PER_LAYER) * COMPACTION_SHEAR_BOOST +
      wheel.slip * COMPACTION_SLIP_BOOST;
    rate *= shearBoost;
  }
  return rate;
}

/** One course's original shoulder heights, shared across axles, passes and respawns. */
export class WheelTracks {
  private readonly world: WheelTracksWorld;
  private readonly surface: Int16Array;
  private readonly loosePool: MutableDisplacedSoilVoxel[] = [];
  private looseCount = 0;
  private readonly wheelStateScratch = {
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    contactMaterial: MaterialId.Empty as MaterialId,
    grounded: false,
    wheelRadius: 0.6,
    wheelHeading: 0,
    speed: 0,
    acceleration: 0,
  };
  private readonly launchRequestScratch = {
    wheel: this.wheelStateScratch,
    throttle: 0,
    brake: 0,
    displaced: this.loosePool,
    displacedCount: 0,
  };
  private readonly launchResultScratch: TireDirtLaunchScratch = createTireDirtLaunchScratch();
  private readonly underbodyBatchScratch = {
    contactX: 0,
    contactY: 0,
    contactZ: 0,
    dirX: 1,
    dirZ: 0,
    backSpeedMin: 4,
    backSpeedMax: 14,
    liftSpeedMin: 5,
    liftSpeedMax: 16,
    lateralSpread: 12,
    rearOffsetMin: 0.2,
    rearOffsetMax: 1.8,
    liftOffsetMin: 0.15,
    liftOffsetMax: 0.85,
    escapeRadius: 1.6,
    dustSizeMin: 0.35,
    dustSizeMax: 0.9,
    dustAgeMin: 12,
    dustAgeMax: 24,
    maxDustCount: 6,
    clodBounceChance: 0.35,
    ejectaBounceChance: 0.25,
  };
  private readonly underbodyFlushScratch: DirectionalDebrisFlushStats = {
    launchedClods: 0,
    launchedClodVoxels: 0,
    launchedEjecta: 0,
    dustEmitted: 0,
  };

  constructor(world: WheelTracksWorld) {
    this.world = world;
    this.surface = new Int16Array(world.strideY);
    for (let z = 0; z < world.depth; z++) {
      const rowOffset = z * world.width;
      for (let x = 0; x < world.width; x++) {
        this.surface[rowOffset + x] = world.getSurfaceY(x, z);
      }
    }
  }

  private pushLoose(x: number, y: number, z: number, material: MaterialId, shade: number): void {
    const idx = this.looseCount;
    let slot = this.loosePool[idx];
    if (!slot) {
      slot = { x, y, z, material, shade };
      this.loosePool[idx] = slot;
    } else {
      slot.x = x;
      slot.y = y;
      slot.z = z;
      slot.material = material;
      slot.shade = shade;
    }
    this.looseCount = idx + 1;
  }

  readonly onRoll: RollingContactHandler = (buggy, command, acceleration, sampleDt) => {
    let changed = false;
    const cosH = Math.cos(buggy.chassis.heading);
    const sinH = Math.sin(buggy.chassis.heading);
    const bodyVx = buggy.suspension.vx;
    const bodyVz = buggy.suspension.vz;
    const bodyWy = buggy.suspension.wy;
    for (const wheel of buggy.wheels) {
      if (!wheel.grounded) continue;
      const patch = wheel.contact;
      const workPerCell = tireWork(wheel, sampleDt) / patch.count;
      const compactionWork = tireCompactionWork(wheel, sampleDt);
      const hasLoosePowder = patch.looseFraction > 0;
      const isLockedSkid =
        wheel.locked &&
        wheel.brakeForce > ROLLING_YIELD_FORCE &&
        Math.abs(wheel.rollingSpeed) > 0.5;
      let latVel = 0;
      let absLatSpeed = 0;
      let looseTargetSink = 0;
      let looseSlipWorkPerCell = 0;
      let patchMinY = Number.POSITIVE_INFINITY;
      if (hasLoosePowder) {
        const rx = wheel.forward * cosH - wheel.right * sinH;
        const rz = wheel.forward * sinH + wheel.right * cosH;
        const vHubX = bodyVx + bodyWy * rz;
        const vHubZ = bodyVz - bodyWy * rx;
        latVel = vHubX * patch.rightX + vHubZ * patch.rightZ;
        absLatSpeed = Math.abs(latVel);
        looseTargetSink = loosePowderTargetSinkDepth(wheel, buggy, absLatSpeed, isLockedSkid);
        looseSlipWorkPerCell =
          loosePowderSlipWork(wheel, buggy, absLatSpeed, sampleDt) / patch.count;
        for (let i = 0; i < patch.count; i += 1) {
          const cy = patch.cellY[i] ?? Number.POSITIVE_INFINITY;
          if (cy < patchMinY) patchMinY = cy;
        }
      }
      const hasCellWork =
        workPerCell > 0 || looseTargetSink > 0 || looseSlipWorkPerCell > 0 || compactionWork > 0;
      if (hasCellWork || isLockedSkid) {
        const travelSign = wheel.rollingSpeed >= 0 ? 1 : -1;
        const slidePreferredSide: -1 | 1 | undefined =
          absLatSpeed > 1.8 ? (latVel > 0 ? 1 : -1) : undefined;
        const absRoll = Math.abs(wheel.rollingSpeed);
        const bumpComp = Math.max(0, wheel.compression);
        if (isLockedSkid && this.dragFrontPile(wheel, travelSign)) {
          changed = true;
        }
        this.looseCount = 0;
        if (hasCellWork) {
          for (let i = 0; i < patch.count; i++) {
            const cachedMaterial = (patch.cellMaterial[i] ?? MaterialId.Empty) as MaterialId;
            if (!isSoilMaterial(cachedMaterial)) continue;
            const x = patch.cellX[i] ?? -1;
            const top = patch.cellY[i] ?? -1;
            const z = patch.cellZ[i] ?? -1;
            if (top + 1 < this.world.height && this.world.get(x, top + 1, z) !== MaterialId.Empty)
              continue;
            // At most the exposed voxel can yield for firm soils; loose sand sinks symmetrically
            // to its Bekker pressure-sinkage depth and crushes crests cleanly under bump load.
            const material = this.world.get(x, top, z);
            if (!isSoilMaterial(material)) continue;
            const spec = MATERIALS[material];
            if (isLoosePowder(material)) {
              const originalY = this.surface[z * this.world.width + x] ?? top;
              const crestExtra = top > patchMinY ? 1 : 0;
              const targetY = originalY - (looseTargetSink + crestExtra);
              const sinkNeeded = Math.max(0, top - targetY);
              const extraWork = Math.max(workPerCell, looseSlipWorkPerCell) * (1 - spec.hardness);
              let remainingWork = sinkNeeded + (sinkNeeded > 0 ? 0 : extraWork);
              let curY = top;
              let layersCut = 0;
              const looseThrowChance = clamp(
                0.03 +
                  wheel.slip * POWDER_SLIP_THROW_RATE +
                  clamp(absRoll / 300, 0, 0.04) +
                  bumpComp * 0.05 +
                  clamp(absLatSpeed / 35, 0, 0.16),
                0.03,
                MAX_THROW_CHANCE,
              );
              while (
                remainingWork > 0 &&
                layersCut < MAX_LOOSE_POWDER_LAYERS_PER_STEP &&
                curY >= 0
              ) {
                const curMat = this.world.get(x, curY, z);
                if (!isLoosePowder(curMat)) break;
                const cutThisLayer = remainingWork >= 1 || this.world.nextFloat() < remainingWork;
                if (!cutThisLayer) break;
                const shade = this.world.getShade(x, curY, z);
                if (isLockedSkid) {
                  if (
                    !this.pushAhead(wheel, x, z, curMat, shade, travelSign) &&
                    !this.pushFrontShoulder(wheel, x, z, curMat, shade, travelSign) &&
                    !this.pushAside(
                      wheel,
                      x,
                      z,
                      curMat,
                      shade,
                      SAND_RIDGE_HEIGHT,
                      patch.halfWidth + 8,
                      slidePreferredSide,
                    )
                  ) {
                    this.pushLoose(x, curY, z, curMat, shade);
                  }
                } else {
                  const throwToDebris = this.world.nextFloat() < looseThrowChance;
                  if (
                    throwToDebris ||
                    !this.pushAside(
                      wheel,
                      x,
                      z,
                      curMat,
                      shade,
                      SAND_RIDGE_HEIGHT,
                      patch.halfWidth + 8,
                      slidePreferredSide,
                    )
                  ) {
                    this.pushLoose(x, curY, z, curMat, shade);
                  }
                }
                this.world.set(x, curY, z, MaterialId.Empty);
                remainingWork = Math.max(0, remainingWork - 1);
                curY -= 1;
                layersCut += 1;
                changed = true;
              }
              continue;
            }
            const excavated =
              workPerCell > 0 && this.world.nextFloat() < workPerCell * (1 - spec.hardness);
            if (!excavated) {
              if (isCompactableMaterial(material) && compactionWork > 0) {
                const compactChance = compactionChanceForCell(
                  wheel,
                  compactionWork,
                  spec.compactionResistance ?? 0.5,
                );
                if (compactChance > 0 && this.world.nextFloat() < compactChance) {
                  if (this.world.compactVoxel(x, top, z)) {
                    changed = true;
                  }
                }
              }
              continue;
            }
            const shade = this.world.getShade(x, top, z);
            if (isLockedSkid) {
              // A locked skidding tire snowplows soil ahead of the tread, spilling off the front
              // shoulders only once the leading pile fills up.
              if (
                !this.pushAhead(wheel, x, z, material, shade, travelSign) &&
                !this.pushFrontShoulder(wheel, x, z, material, shade, travelSign) &&
                !this.pushAside(wheel, x, z, material, shade)
              ) {
                this.pushLoose(x, top, z, material, shade);
              }
            } else {
              const throwToDebris =
                spec.phase === "powder" && wheel.slip > 0
                  ? this.world.nextFloat() <
                    Math.min(
                      MAX_THROW_CHANCE,
                      BASE_THROW_CHANCE + wheel.slip * POWDER_SLIP_THROW_RATE,
                    )
                  : this.world.nextInt(8) === 0;
              if (throwToDebris || !this.pushAside(wheel, x, z, material, shade)) {
                this.pushLoose(x, top, z, material, shade);
              }
            }
            this.world.set(x, top, z, MaterialId.Empty);
            // Compact newly exposed loose powder beneath the cut so tire ruts press down a firm base.
            if (top > 0 && compactionWork > 0) {
              const underMat = this.world.get(x, top - 1, z);
              const underSpec = MATERIALS[underMat];
              if (isCompactableMaterial(underMat) && underSpec.phase === "powder") {
                const compactChance = compactionChanceForCell(
                  wheel,
                  compactionWork,
                  underSpec.compactionResistance ?? 0.5,
                );
                if (compactChance > 0 && this.world.nextFloat() < compactChance) {
                  this.world.compactVoxel(x, top - 1, z);
                }
              }
            }
            changed = true;
          }
          if (this.looseCount > 0) {
            const ws = this.wheelStateScratch;
            ws.contactX = wheel.x;
            ws.contactY = wheel.y - wheel.radius;
            ws.contactZ = wheel.z;
            ws.contactMaterial = wheel.material;
            ws.grounded = wheel.grounded;
            ws.wheelRadius = wheel.radius;
            ws.wheelHeading = buggy.chassis.heading + wheel.steering;
            ws.speed = buggy.speed;
            ws.acceleration = acceleration;

            const req = this.launchRequestScratch;
            req.throttle = command.throttle;
            req.brake = command.brake;
            req.displacedCount = this.looseCount;

            const result = launchTireDirt(this.world, req, this.launchResultScratch);
            for (let u = 0; u < result.unlaunched.length; u += 1) {
              const voxel = result.unlaunched[u];
              if (!voxel) continue;
              const looseVoxel = isLoosePowder(voxel.material);
              const ridgeH = looseVoxel ? SAND_RIDGE_HEIGHT : RIDGE_HEIGHT;
              const latReach = looseVoxel ? patch.halfWidth + 5 : patch.halfWidth + 2;
              const placed = isLockedSkid
                ? this.pushAhead(
                    wheel,
                    voxel.x,
                    voxel.z,
                    voxel.material,
                    voxel.shade,
                    travelSign,
                  ) ||
                  this.pushFrontShoulder(
                    wheel,
                    voxel.x,
                    voxel.z,
                    voxel.material,
                    voxel.shade,
                    travelSign,
                  ) ||
                  this.pushAside(
                    wheel,
                    voxel.x,
                    voxel.z,
                    voxel.material,
                    voxel.shade,
                    ridgeH,
                    latReach,
                    looseVoxel ? slidePreferredSide : undefined,
                  )
                : this.pushAside(
                    wheel,
                    voxel.x,
                    voxel.z,
                    voxel.material,
                    voxel.shade,
                    ridgeH,
                    latReach,
                    looseVoxel ? slidePreferredSide : undefined,
                  );
              if (!placed) {
                // A single exposed cut leaves its exact slot free even at the world ceiling.
                this.world.placeDebrisVoxel(voxel.x, voxel.y, voxel.z, voxel.material, voxel.shade);
              }
            }
          }
        }
      }

      if (
        buggy.spec.driveMode !== "skid" &&
        !wheel.locked &&
        Math.abs(command.throttle) > 0.05 &&
        Math.abs(wheel.rollingSpeed) < 3.5 &&
        this.chewTireFaceCrest(wheel, command.throttle, sampleDt)
      ) {
        changed = true;
      }
    }

    const absBodySpeed = Math.abs(buggy.speed);
    const absThrottle = Math.abs(command.throttle);
    const hasSoftUnderbodyCrest =
      buggy.underbodyHardness < 0.7 &&
      (buggy.underbodyContact < 0.5 ||
        buggy.underbody.count < UNDERBODY_SMALL_CREST_CELLS ||
        (absThrottle > 0.05 && buggy.underbodyContact < UNDERBODY_BROAD_CROWN_CONTACT));
    if (
      buggy.underbody.count > 0 &&
      (absBodySpeed > UNDERBODY_SCRAPE_MIN_SPEED ||
        (absBodySpeed > UNDERBODY_SAND_SCRAPE_MIN_SPEED && buggy.underbodyHardness < 0.15) ||
        hasSoftUnderbodyCrest)
    ) {
      if (this.scrapeUnderbody(buggy, absThrottle, sampleDt)) {
        changed = true;
      }
    }

    return changed;
  };

  /**
   * True when `(x, top, z)` stands out as a sharp peak or narrow dirt crest (1–3 voxels thick)
   * above lower neighboring terrain, as opposed to an interior cell of a broad flat crown.
   */
  private isExposedCrestVoxel(x: number, top: number, z: number): boolean {
    const { world } = this;
    const width = world.width;
    const depth = world.depth;
    const xp1 = x + 1 < width ? world.getSurfaceY(x + 1, z) : top;
    const xn1 = x - 1 >= 0 ? world.getSurfaceY(x - 1, z) : top;
    const zp1 = z + 1 < depth ? world.getSurfaceY(x, z + 1) : top;
    const zn1 = z - 1 >= 0 ? world.getSurfaceY(x, z - 1) : top;
    if ((xp1 < top && xn1 < top) || (zp1 < top && zn1 < top)) {
      return true;
    }
    let openSides = 0;
    if (xp1 < top) openSides += 1;
    if (xn1 < top) openSides += 1;
    if (zp1 < top) openSides += 1;
    if (zn1 < top) openSides += 1;
    if (openSides >= 2) {
      return true;
    }
    const xp2 = x + 2 < width ? world.getSurfaceY(x + 2, z) : top;
    const xn2 = x - 2 >= 0 ? world.getSurfaceY(x - 2, z) : top;
    const zp2 = z + 2 < depth ? world.getSurfaceY(x, z + 2) : top;
    const zn2 = z - 2 >= 0 ? world.getSurfaceY(x, z - 2) : top;
    return (xp2 < top && xn2 < top) || (zp2 < top && zn2 < top);
  }

  /**
   * Shed a crushed crest voxel deterministically into the nearest strictly lower adjacent column
   * (`currentTop <= top - 2`), flattening the ridge into the adjacent trough while conserving mass.
   */
  private pushCrestDownSlope(
    x: number,
    top: number,
    z: number,
    preferX: number,
    preferZ: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    const { world } = this;
    const preferDx = Math.round(preferX);
    const preferDz = Math.round(preferZ);
    const startDir = world.nextInt(4);
    for (let dist = 1; dist <= 4; dist += 1) {
      if (preferDx !== 0 || preferDz !== 0) {
        const tx = x + preferDx * dist;
        const tz = z + preferDz * dist;
        if (tx >= 0 && tx < world.width && tz >= 0 && tz < world.depth) {
          const curTop = world.getSurfaceY(tx, tz);
          if (curTop >= 0 && curTop <= top - 2 && curTop + 1 < world.height) {
            const phase = MATERIALS[world.get(tx, curTop, tz)].phase;
            if (
              (phase === "solid" || phase === "powder") &&
              world.placeDebrisVoxel(tx, curTop + 1, tz, material, shade)
            ) {
              return true;
            }
          }
        }
      }
      for (let d = 0; d < 4; d += 1) {
        const dir = (startDir + d) & 3;
        const dx = dir === 0 ? 1 : dir === 1 ? -1 : 0;
        const dz = dir === 2 ? 1 : dir === 3 ? -1 : 0;
        const tx = x + dx * dist;
        const tz = z + dz * dist;
        if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;
        const curTop = world.getSurfaceY(tx, tz);
        if (curTop < 0 || curTop > top - 2 || curTop + 1 >= world.height) continue;
        const phase = MATERIALS[world.get(tx, curTop, tz)].phase;
        if (phase !== "solid" && phase !== "powder") continue;
        if (world.placeDebrisVoxel(tx, curTop + 1, tz, material, shade)) {
          return true;
        }
      }
    }
    return false;
  }

  /**
   * Chew down thin unconfined soft dirt crests directly pressing against a driven tire's leading
   * face so narrow ridges crumble under tire torque instead of deadlocking the vehicle, while
   * leaving thick solid rut banks and tall walls intact.
   */
  private chewTireFaceCrest(wheel: BuggyWheel, throttle: number, sampleDt: number): boolean {
    const { world } = this;
    const patch = wheel.contact;
    const driveSign = throttle >= 0 ? 1 : -1;
    const dirX = patch.forwardX * driveSign;
    const dirZ = patch.forwardZ * driveSign;
    const rightX = patch.rightX;
    const rightZ = patch.rightZ;
    const uMin = patch.halfLength * 0.5;
    const uMax = wheel.radius;
    const uMid = (uMin + uMax) * 0.5;
    const uHalf = (uMax - uMin) * 0.5;
    const halfWidth = patch.halfWidth;
    const centerX = wheel.x + dirX * uMid;
    const centerZ = wheel.z + dirZ * uMid;
    const extentX = Math.abs(dirX) * uHalf + Math.abs(rightX) * halfWidth + 1;
    const extentZ = Math.abs(dirZ) * uHalf + Math.abs(rightZ) * halfWidth + 1;
    const minX = Math.max(0, Math.floor(centerX - extentX));
    const maxX = Math.min(world.width - 1, Math.floor(centerX + extentX));
    const minZ = Math.max(0, Math.floor(centerZ - extentZ));
    const maxZ = Math.min(world.depth - 1, Math.floor(centerZ + extentZ));

    const minCrestTop = patch.contactY + BUGGY_MAX_CLIMB_STEP;
    const maxCrestTop = patch.contactY + BUGGY_MAX_CLIMB_STEP + 5;
    const clearThreshold = patch.contactY + BUGGY_MAX_CLIMB_STEP;
    const absThrottle = Math.abs(throttle);
    let changed = false;

    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - wheel.z;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const dx = ix + 0.5 - wheel.x;
        const u = dx * dirX + dz * dirZ;
        if (u < uMin || u > uMax) continue;
        const v = dx * rightX + dz * rightZ;
        if (Math.abs(v) > halfWidth) continue;

        const top = world.getSurfaceY(ix, iz);
        if (top < 0) continue;
        const surfaceTop = top + 1;
        if (surfaceTop <= minCrestTop || surfaceTop > maxCrestTop) continue;
        if (top + 1 < world.height && world.get(ix, top + 1, iz) !== MaterialId.Empty) continue;

        const material = world.get(ix, top, iz);
        if (!isSoilMaterial(material)) continue;
        const spec = MATERIALS[material];
        if (spec.hardness >= 0.65) continue;

        // Only chew unconfined thin crests (terrain drops back down within 1–4 voxels behind it),
        // never tunneling through thick solid rut banks or tall walls.
        let isThinCrest = false;
        const colX = ix + 0.5;
        const colZ = iz + 0.5;
        for (let dist = 1; dist <= 4; dist += 1) {
          const bx = Math.floor(colX + dirX * dist);
          const bz = Math.floor(colZ + dirZ * dist);
          if (bx === ix && bz === iz) continue;
          if (bx < 0 || bx >= world.width || bz < 0 || bz >= world.depth) {
            isThinCrest = true;
            break;
          }
          const behindTop = world.getSurfaceY(bx, bz);
          if (behindTop < 0 || behindTop + 1 <= clearThreshold) {
            isThinCrest = true;
            break;
          }
        }
        if (!isThinCrest) continue;

        const chewChance = absThrottle * sampleDt * TIRE_CREST_CHEW_RATE * (1 - spec.hardness);
        if (world.nextFloat() >= chewChance) continue;

        const shade = world.getShade(ix, top, iz);
        const sideSign = v < 0 ? -1 : 1;
        const placed = this.pushCrestDownSlope(
          ix,
          top,
          iz,
          dirX + rightX * sideSign,
          dirZ + rightZ * sideSign,
          material,
          shade,
        );
        if (placed) {
          world.set(ix, top, iz, MaterialId.Empty);
          changed = true;
        }
      }
    }

    return changed;
  }

  /**
   * Scrape, compact, crush, and plow soft soil contacting the chassis belly pan or axle housings
   * when moving over crests or resting/pushing on narrow soft ridges, conserving every voxel
   * deterministically.
   */
  private scrapeUnderbody(buggy: Buggy, absThrottle: number, sampleDt: number): boolean {
    const { world } = this;
    const ub = buggy.underbody;
    const absSpeed = Math.abs(buggy.speed);
    const travelSign = buggy.speed >= 0 ? 1 : -1;
    const cosH = Math.cos(buggy.chassis.heading);
    const sinH = Math.sin(buggy.chassis.heading);
    const rightX = -sinH;
    const rightZ = cosH;
    const bodyX = buggy.chassis.x;
    const bodyZ = buggy.chassis.z;
    const isBroadSlab =
      buggy.underbodyContact >= UNDERBODY_BROAD_CROWN_CONTACT &&
      ub.count >= UNDERBODY_SMALL_CREST_CELLS;
    const isSmallPatch = ub.count < UNDERBODY_SMALL_CREST_CELLS || buggy.underbodyContact < 0.45;
    const concentratedLoad = clamp(1 - ub.count / (UNDERBODY_SMALL_CREST_CELLS + 10), 0.25, 1);

    this.looseCount = 0;
    let changed = false;
    let avgX = 0;
    let avgY = 0;
    let avgZ = 0;

    for (let i = 0; i < ub.count; i += 1) {
      const x = ub.cellX[i] ?? -1;
      const top = ub.cellY[i] ?? -1;
      const z = ub.cellZ[i] ?? -1;
      if (top < 0 || !world.inBounds(x, top, z)) continue;
      if (top + 1 < world.height && world.get(x, top + 1, z) !== MaterialId.Empty) continue;

      const material = world.get(x, top, z);
      if (!isSoilMaterial(material)) continue;

      const spec = MATERIALS[material];
      const loosePowder = isLoosePowder(material);
      const speedEligible =
        absSpeed > UNDERBODY_SCRAPE_MIN_SPEED ||
        (loosePowder && absSpeed > UNDERBODY_SAND_SCRAPE_MIN_SPEED);

      let effectiveSpeed = absSpeed;
      let isLowSpeedCrestCrush = false;
      if (!speedEligible) {
        if (spec.hardness >= 0.7 || isBroadSlab) continue;
        const exposed = this.isExposedCrestVoxel(x, top, z);
        if (!isSmallPatch && !exposed) continue;
        const exposureBoost = exposed ? 1.55 : 1.0;
        const crestEffort = (20 * concentratedLoad + 28 * absThrottle) * exposureBoost;
        effectiveSpeed = Math.max(absSpeed, crestEffort);
        isLowSpeedCrestCrush = true;
      }

      const softness = Math.max(0, 1 - spec.hardness);
      const intrusion = clamp(ub.cellIntrusion[i] ?? 0, 0.1, 4);
      const rateBoost = loosePowder ? UNDERBODY_SAND_SCRAPE_BOOST : 1;
      const scrapeChance =
        effectiveSpeed *
        sampleDt *
        UNDERBODY_SCRAPE_RATE *
        rateBoost *
        (0.4 + 0.65 * intrusion) *
        softness;

      if (world.nextFloat() >= scrapeChance) {
        if (isCompactableMaterial(material) && spec.phase === "powder") {
          const compactChance = effectiveSpeed * sampleDt * 0.25 * softness;
          if (world.nextFloat() < compactChance && world.compactVoxel(x, top, z)) {
            changed = true;
          }
        }
        continue;
      }

      const speedFactor = clamp(effectiveSpeed / 45, 0.25, 2.2);
      const maxLayers = loosePowder && intrusion >= 1.5 ? 2 : 1;
      const v = (x + 0.5 - bodyX) * rightX + (z + 0.5 - bodyZ) * rightZ;
      const side = v < -0.25 ? -1 : v > 0.25 ? 1 : world.nextInt(2) === 0 ? -1 : 1;
      const ridgeH = loosePowder ? SAND_RIDGE_HEIGHT : RIDGE_HEIGHT;

      for (let layerIdx = 0; layerIdx < maxLayers; layerIdx += 1) {
        const curY = top - layerIdx;
        if (curY < 0) break;
        const curMat = world.get(x, curY, z);
        if (layerIdx > 0 && !isLoosePowder(curMat)) break;
        if (!isSoilMaterial(curMat)) break;

        const shade = world.getShade(x, curY, z);
        if (isLowSpeedCrestCrush) {
          // Static/low-speed crest crushing strictly flattens the ridge into lower adjacent
          // troughs (never stacking dirt higher above grade) and guarantees exact mass conservation.
          if (!this.pushCrestDownSlope(x, curY, z, rightX * side, rightZ * side, curMat, shade)) {
            if (this.looseCount < UNDERBODY_MAX_DEBRIS_PER_STEP) {
              this.pushLoose(x, curY, z, curMat, shade);
              avgX += x + 0.5;
              avgY += curY + 0.5;
              avgZ += z + 0.5;
              // Leave cell occupied until debris batch launch so no subsequent down-slope placement
              // in this loop can claim its fallback home slot.
              changed = true;
            }
            break;
          }
          world.set(x, curY, z, MaterialId.Empty);
        } else {
          const launchAsDebris =
            this.looseCount < UNDERBODY_MAX_DEBRIS_PER_STEP &&
            world.nextFloat() <
              UNDERBODY_DEBRIS_CHANCE * (loosePowder ? 1.35 : 1) * clamp(speedFactor, 0.4, 1.4);

          if (launchAsDebris) {
            this.pushLoose(x, curY, z, curMat, shade);
            avgX += x + 0.5;
            avgY += curY + 0.5;
            avgZ += z + 0.5;
            changed = true;
            continue;
          }
          if (
            !this.pushUnderbodyAside(
              bodyX,
              bodyZ,
              rightX,
              rightZ,
              buggy.spec.track,
              x,
              z,
              side,
              curMat,
              shade,
              ridgeH,
            ) &&
            !this.pushCrestDownSlope(x, curY, z, rightX * side, rightZ * side, curMat, shade)
          ) {
            if (this.looseCount < UNDERBODY_MAX_DEBRIS_PER_STEP) {
              this.pushLoose(x, curY, z, curMat, shade);
              avgX += x + 0.5;
              avgY += curY + 0.5;
              avgZ += z + 0.5;
              changed = true;
              continue;
            }
            // No room beside the ridge or in debris budget: leave intact to preserve conservation.
            break;
          }
          world.set(x, curY, z, MaterialId.Empty);
        }
        if (curY > 0) {
          const underMat = world.get(x, curY - 1, z);
          const underSpec = MATERIALS[underMat];
          if (isCompactableMaterial(underMat) && underSpec.phase === "powder") {
            if (world.nextFloat() < 0.45 * (1 - (underSpec.compactionResistance ?? 0.5))) {
              world.compactVoxel(x, curY - 1, z);
            }
          }
        }
        changed = true;
      }
    }

    if (this.looseCount > 0) {
      const invCount = 1 / this.looseCount;
      const cfg = this.underbodyBatchScratch;
      cfg.contactX = avgX * invCount;
      cfg.contactY = avgY * invCount;
      cfg.contactZ = avgZ * invCount;
      cfg.dirX = -cosH * travelSign;
      cfg.dirZ = -sinH * travelSign;
      cfg.backSpeedMin = clamp(absSpeed * 0.16, 4, 20);
      cfg.backSpeedMax = clamp(absSpeed * 0.42, 10, 42);
      cfg.liftSpeedMin = clamp(4 + absSpeed * 0.08, 4, 14);
      cfg.liftSpeedMax = clamp(9 + absSpeed * 0.16, 9, 24);
      cfg.lateralSpread = clamp(8 + absSpeed * 0.15, 8, 24);
      cfg.maxDustCount = clamp(Math.ceil(this.looseCount * 0.35), 1, 6);
      world.beginDirectionalDebrisBatch(cfg);

      for (let i = 0; i < this.looseCount; i += 1) {
        const voxel = this.loosePool[i];
        if (!voxel) continue;
        if (
          world.addDirectionalDebrisVoxel(voxel.x, voxel.y, voxel.z, voxel.material, voxel.shade)
        ) {
          world.set(voxel.x, voxel.y, voxel.z, MaterialId.Empty);
          if (voxel.y > 0) {
            const underMat = world.get(voxel.x, voxel.y - 1, voxel.z);
            const underSpec = MATERIALS[underMat];
            if (isCompactableMaterial(underMat) && underSpec.phase === "powder") {
              if (world.nextFloat() < 0.45 * (1 - (underSpec.compactionResistance ?? 0.5))) {
                world.compactVoxel(voxel.x, voxel.y - 1, voxel.z);
              }
            }
          }
        }
      }
      world.flushDirectionalDebrisBatch(this.underbodyFlushScratch);
    }

    return changed;
  }

  private pushUnderbodyAside(
    bodyX: number,
    bodyZ: number,
    rightX: number,
    rightZ: number,
    trackWidth: number,
    x: number,
    z: number,
    side: -1 | 1,
    material: MaterialId,
    shade: number,
    maxRidgeHeight = RIDGE_HEIGHT,
  ): boolean {
    const { world } = this;
    const v = (x + 0.5 - bodyX) * rightX + (z + 0.5 - bodyZ) * rightZ;
    const minTargetV = trackWidth * 0.22;
    const maxTargetV = trackWidth * 0.34;
    let bestLayer = maxRidgeHeight + 1;
    let bestTx = -1;
    let bestTy = 0;
    let bestTz = 0;
    for (let dist = minTargetV; dist <= maxTargetV; dist += 1) {
      const offset = side * dist - v;
      const tx = x + Math.round(offset * rightX);
      const tz = z + Math.round(offset * rightZ);
      if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;
      const ground = this.surface[tz * world.width + tx] ?? -1;
      if (ground < 0) continue;
      const currentTop = world.getSurfaceY(tx, tz);
      if (currentTop < 0) continue;
      const ty = currentTop + 1;
      if (ty >= world.height) continue;
      const neededLayer = ty > ground + 1 ? ty - ground : 1;
      if (neededLayer >= bestLayer) continue;
      const supportPhase = MATERIALS[world.get(tx, currentTop, tz)].phase;
      if (supportPhase !== "solid" && supportPhase !== "powder") continue;
      if (neededLayer === 1) {
        if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
        continue;
      }
      bestLayer = neededLayer;
      bestTx = tx;
      bestTy = ty;
      bestTz = tz;
    }
    return bestTx >= 0 ? world.placeDebrisVoxel(bestTx, bestTy, bestTz, material, shade) : false;
  }

  /**
   * Sweep previously piled soil sitting right at the leading edge of a locked sliding tire
   * and carry it forward into the advancing bow-wave mound.
   */
  private dragFrontPile(wheel: BuggyWheel, travelSign: number): boolean {
    const { world } = this;
    const { forwardX, forwardZ, rightX, rightZ, halfLength, halfWidth } = wheel.contact;
    const dragX = forwardX * travelSign;
    const dragZ = forwardZ * travelSign;
    const uMin = halfLength + PLOW_SWEEP_MIN_OFFSET;
    const uMax = halfLength + PLOW_SWEEP_MAX_OFFSET;
    const uMid = (uMin + uMax) * 0.5;
    const uHalf = (uMax - uMin) * 0.5;
    const vHalf = halfWidth + 0.5;

    const centerX = wheel.x + dragX * uMid;
    const centerZ = wheel.z + dragZ * uMid;
    const extentX = Math.abs(dragX) * uHalf + Math.abs(rightX) * vHalf + 1;
    const extentZ = Math.abs(dragZ) * uHalf + Math.abs(rightZ) * vHalf + 1;
    const minX = Math.max(0, Math.floor(centerX - extentX));
    const maxX = Math.min(world.width - 1, Math.floor(centerX + extentX));
    const minZ = Math.max(0, Math.floor(centerZ - extentZ));
    const maxZ = Math.min(world.depth - 1, Math.floor(centerZ + extentZ));

    let moved = false;
    for (let iz = minZ; iz <= maxZ; iz += 1) {
      const dz = iz + 0.5 - wheel.z;
      const rowOffset = iz * world.width;
      for (let ix = minX; ix <= maxX; ix += 1) {
        const dx = ix + 0.5 - wheel.x;
        const u = dx * dragX + dz * dragZ;
        if (u < uMin || u > uMax) continue;
        const v = dx * rightX + dz * rightZ;
        if (Math.abs(v) > vHalf) continue;

        const originalY = this.surface[rowOffset + ix] ?? -1;
        if (originalY < 0) continue;
        let top = world.getSurfaceY(ix, iz);
        while (top > originalY) {
          const mat = world.get(ix, top, iz);
          if (!isSoilMaterial(mat)) break;
          const shade = world.getShade(ix, top, iz);
          if (
            this.pushAhead(wheel, ix, iz, mat, shade, travelSign) ||
            this.pushFrontShoulder(wheel, ix, iz, mat, shade, travelSign)
          ) {
            world.set(ix, top, iz, MaterialId.Empty);
            moved = true;
            top -= 1;
          } else {
            break;
          }
        }
      }
    }
    return moved;
  }

  /** Pool dragged soil into a rounded bow-wave mound directly ahead of a locked skidding tire. */
  private pushAhead(
    wheel: BuggyWheel,
    x: number,
    z: number,
    material: MaterialId,
    shade: number,
    travelSign: number,
  ): boolean {
    const { world } = this;
    const { forwardX, forwardZ, rightX, rightZ, halfLength, halfWidth } = wheel.contact;
    const dragX = forwardX * travelSign;
    const dragZ = forwardZ * travelSign;
    const v = (x + 0.5 - wheel.x) * rightX + (z + 0.5 - wheel.z) * rightZ;
    const vPref = v < -0.35 ? -1 : v > 0.35 ? 1 : world.nextInt(2) === 0 ? -1 : 1;
    const uStart = Math.ceil(halfLength + PLOW_PLACE_MIN_OFFSET);
    const uEnd = uStart + PLOW_PLACE_DEPTH;
    const uPeak = uStart + 1.5;
    const maxAbsV1 = Math.max(1, halfWidth + 0.75);
    const baseV = clamp(v, -maxAbsV1, maxAbsV1);
    const maxStep = Math.ceil(maxAbsV1 * 2);

    let bestLayer = PLOW_MOUND_HEIGHT + 1;
    let bestTx = -1;
    let bestTy = 0;
    let bestTz = 0;

    for (let du = uStart; du <= uEnd; du += 1) {
      // Taper height down toward the leading toe of the pile so it slopes organically to ground.
      const distFromPeak = Math.abs(du - uPeak);
      const colMaxLayer = Math.max(1, Math.round(PLOW_MOUND_HEIGHT - distFromPeak * 0.7));

      for (let step = 0; step <= maxStep; step += 1) {
        const dv = step === 0 ? 0 : (step & 1 ? 1 : -1) * Math.ceil(step / 2) * vPref;
        const targetV = baseV + dv;
        const absV = Math.abs(targetV);
        if (absV > maxAbsV1) continue;
        // Taper mound width with height so dragged soil forms a rounded plow pile.
        const widthMaxLayer =
          absV <= 1
            ? PLOW_MOUND_HEIGHT
            : Math.min(PLOW_MOUND_HEIGHT, 1 + Math.floor((halfWidth + 0.75 - absV) / 0.85));
        const maxLayer = Math.min(colMaxLayer, widthMaxLayer);
        if (maxLayer < 1) continue;

        const tx = Math.floor(wheel.x + dragX * du + rightX * targetV);
        const tz = Math.floor(wheel.z + dragZ * du + rightZ * targetV);
        if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;

        const originalY = this.surface[tz * world.width + tx] ?? -1;
        if (originalY < 0) continue;
        const currentTop = world.getSurfaceY(tx, tz);
        if (currentTop < 0) continue;
        const ty = currentTop + 1;
        if (ty >= world.height) continue;
        const neededLayer = ty > originalY + 1 ? ty - originalY : 1;
        if (neededLayer > maxLayer || neededLayer >= bestLayer) continue;
        const supportPhase = MATERIALS[world.get(tx, currentTop, tz)].phase;
        if (supportPhase !== "solid" && supportPhase !== "powder") continue;
        if (neededLayer === 1) {
          if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
          continue;
        }
        bestLayer = neededLayer;
        bestTx = tx;
        bestTy = ty;
        bestTz = tz;
      }
    }
    return bestTx >= 0 ? world.placeDebrisVoxel(bestTx, bestTy, bestTz, material, shade) : false;
  }

  /** Spill overflow from a full front plow pile around the front-left / front-right corners of the tire. */
  private pushFrontShoulder(
    wheel: BuggyWheel,
    x: number,
    z: number,
    material: MaterialId,
    shade: number,
    travelSign: number,
  ): boolean {
    const { world } = this;
    const { forwardX, forwardZ, rightX, rightZ, halfLength, halfWidth } = wheel.contact;
    const dragX = forwardX * travelSign;
    const dragZ = forwardZ * travelSign;
    const v = (x + 0.5 - wheel.x) * rightX + (z + 0.5 - wheel.z) * rightZ;
    const side = v < -0.35 ? -1 : v > 0.35 ? 1 : world.nextInt(2) === 0 ? -1 : 1;
    const uStart = Math.ceil(halfLength + 1);
    const uEnd = uStart + PLOW_PLACE_DEPTH;

    let bestLayer = RIDGE_HEIGHT + 1;
    let bestTx = -1;
    let bestTy = 0;
    let bestTz = 0;

    for (let d = 1; d <= 3; d += 1) {
      const targetV = side * (halfWidth + d);
      for (let du = uStart; du <= uEnd; du += 1) {
        const tx = Math.floor(wheel.x + dragX * du + rightX * targetV);
        const tz = Math.floor(wheel.z + dragZ * du + rightZ * targetV);
        if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;
        const originalY = this.surface[tz * world.width + tx] ?? -1;
        if (originalY < 0) continue;
        const currentTop = world.getSurfaceY(tx, tz);
        if (currentTop < 0) continue;
        const ty = currentTop + 1;
        if (ty >= world.height) continue;
        const neededLayer = ty > originalY + 1 ? ty - originalY : 1;
        if (neededLayer >= bestLayer) continue;
        const supportPhase = MATERIALS[world.get(tx, currentTop, tz)].phase;
        if (supportPhase !== "solid" && supportPhase !== "powder") continue;
        if (neededLayer === 1) {
          if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
          continue;
        }
        bestLayer = neededLayer;
        bestTx = tx;
        bestTy = ty;
        bestTz = tz;
      }
    }
    return bestTx >= 0 ? world.placeDebrisVoxel(bestTx, bestTy, bestTz, material, shade) : false;
  }

  private pushAside(
    wheel: BuggyWheel,
    x: number,
    z: number,
    material: MaterialId,
    shade: number,
    maxRidgeHeight = RIDGE_HEIGHT,
    maxLateralDist = wheel.contact.halfWidth + 2,
    preferredSide?: -1 | 1,
  ): boolean {
    const { world } = this;
    const { rightX, rightZ, halfWidth } = wheel.contact;
    const v = (x + 0.5 - wheel.x) * rightX + (z + 0.5 - wheel.z) * rightZ;
    const side = preferredSide ?? (v < 0 ? -1 : 1);
    const loose = isLoosePowder(material);
    const startD = loose && maxLateralDist >= 2 ? 2 : 1;
    // Build ridges just beyond the tread onto the actual current surface, filling one layer at a time.
    // Query each candidate column once and select the lowest needed layer (early-exiting on layer 1).
    let bestLayer = maxRidgeHeight + 1;
    let bestTx = -1;
    let bestTy = 0;
    let bestTz = 0;

    for (let d = startD; d <= maxLateralDist; d++) {
      const offset = side * (halfWidth + d) - v;
      const tx = x + Math.round(offset * rightX);
      const tz = z + Math.round(offset * rightZ);
      if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;
      const ground = this.surface[tz * world.width + tx] ?? -1;
      if (ground < 0) continue;
      const currentTop = world.getSurfaceY(tx, tz);
      if (currentTop < 0) continue;
      const ty = currentTop + 1;
      if (ty >= world.height) continue;
      const neededLayer = ty > ground + 1 ? ty - ground : 1;
      if (neededLayer >= bestLayer) continue;
      if (!isSoilMaterial(world.get(tx, currentTop, tz))) continue;
      if (neededLayer === 1) {
        if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
        continue;
      }
      bestLayer = neededLayer;
      bestTx = tx;
      bestTy = ty;
      bestTz = tz;
    }

    if (bestTx < 0 && startD > 1) {
      const offset = side * (halfWidth + 1) - v;
      const tx = x + Math.round(offset * rightX);
      const tz = z + Math.round(offset * rightZ);
      if (tx >= 0 && tx < world.width && tz >= 0 && tz < world.depth) {
        const ground = this.surface[tz * world.width + tx] ?? -1;
        if (ground >= 0) {
          const currentTop = world.getSurfaceY(tx, tz);
          if (currentTop >= 0) {
            const ty = currentTop + 1;
            const neededLayer = ty > ground + 1 ? ty - ground : 1;
            if (
              ty < world.height &&
              neededLayer < bestLayer &&
              isSoilMaterial(world.get(tx, currentTop, tz))
            ) {
              if (neededLayer === 1) {
                if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
              } else {
                bestLayer = neededLayer;
                bestTx = tx;
                bestTy = ty;
                bestTz = tz;
              }
            }
          }
        }
      }
    }

    return bestTx >= 0 ? world.placeDebrisVoxel(bestTx, bestTy, bestTz, material, shade) : false;
  }
}
