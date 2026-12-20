import type { BuggyWheel, RollingContactHandler } from "./buggy.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import {
  createTireDirtWheelState,
  type DisplacedSoilVoxel,
  isSoilMaterial,
  launchTireDirt,
} from "./tireDirt.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

const RIDGE_HEIGHT = 2;
// In drivetrain acceleration units. At nominal load, 100 above threshold
// works one tread-width of loose ground per voxel of travel.
const ROLLING_YIELD_FORCE = 15;
const FORCE_PER_LAYER = 100;
const SLIP_MULTIPLIER = 3;
const BASE_THROW_CHANCE = 0.125;
const MAX_THROW_CHANCE = 0.85;
const POWDER_SLIP_THROW_RATE = 0.25;

/** Expected displaced volume on soft ground, shared by the supporting cells. */
function tireWork(wheel: BuggyWheel, dt: number): number {
  // Rolling below the soil's shear threshold leaves the surface intact.
  // Excess spin scrubs the same patch even when the hub is stationary.
  const shearForce = Math.max(wheel.driveForce, wheel.brakeForce);
  const rolling = Math.abs(wheel.rollingSpeed) * Math.max(0, shearForce - ROLLING_YIELD_FORCE);
  const scrubbing = wheel.slip * wheel.radius * wheel.driveForce;
  const load = Math.min(1.5, wheel.load);
  return ((rolling + SLIP_MULTIPLIER * scrubbing) * dt * wheel.width * load) / FORCE_PER_LAYER;
}

/** One course's original shoulder heights, shared across axles, passes and respawns. */
export class WheelTracks {
  private readonly world: VoxelWorld;
  private readonly surface: Int32Array;
  private readonly loose: DisplacedSoilVoxel[] = [];

  constructor(world: VoxelWorld) {
    this.world = world;
    this.surface = new Int32Array(world.strideY);
    for (let z = 0; z < world.depth; z++) {
      for (let x = 0; x < world.width; x++) {
        this.surface[z * world.width + x] = world.getSurfaceY(x, z);
      }
    }
  }

  readonly onRoll: RollingContactHandler = (buggy, command, acceleration, sampleDt) => {
    let changed = false;
    for (const wheel of buggy.wheels) {
      if (!wheel.grounded) continue;
      const patch = wheel.contact;
      const workPerCell = tireWork(wheel, sampleDt) / patch.count;
      if (workPerCell <= 0) continue;
      this.loose.length = 0;
      for (let i = 0; i < patch.count; i++) {
        const x = patch.cellX[i] ?? -1;
        const top = patch.cellY[i] ?? -1;
        const z = patch.cellZ[i] ?? -1;
        if (top + 1 < this.world.height && this.world.get(x, top + 1, z) !== MaterialId.Empty)
          continue;
        // At most the exposed voxel can yield before the next contact refresh.
        // Seeded rounding lets even a fraction of a voxel contribute.
        const material = this.world.get(x, top, z);
        if (!isSoilMaterial(material)) continue;
        const spec = MATERIALS[material];
        const chance = workPerCell * (1 - spec.hardness);
        if (this.world.nextFloat() >= chance) continue;
        const shade = this.world.getShade(x, top, z);
        const throwToDebris =
          spec.phase === "powder" && wheel.slip > 0
            ? this.world.nextFloat() <
              Math.min(MAX_THROW_CHANCE, BASE_THROW_CHANCE + wheel.slip * POWDER_SLIP_THROW_RATE)
            : this.world.nextInt(8) === 0;
        if (throwToDebris || !this.pushAside(wheel, x, z, material, shade)) {
          this.loose.push({ x, y: top, z, material, shade });
        }
        this.world.set(x, top, z, MaterialId.Empty);
        changed = true;
      }
      if (!this.loose.length) continue;

      const result = launchTireDirt(this.world, {
        wheel: createTireDirtWheelState(buggy, wheel, acceleration),
        throttle: command.throttle,
        brake: command.brake,
        displaced: this.loose,
      });
      for (const { x, y, z, material, shade } of result.unlaunched) {
        if (!this.pushAside(wheel, x, z, material, shade)) {
          // A single exposed cut leaves its exact slot free even at the world ceiling.
          this.world.placeDebrisVoxel(x, y, z, material, shade);
        }
      }
    }
    return changed;
  };

  private pushAside(
    wheel: BuggyWheel,
    x: number,
    z: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    const { world } = this;
    const { rightX, rightZ, halfWidth } = wheel.contact;
    const v = (x + 0.5 - wheel.x) * rightX + (z + 0.5 - wheel.z) * rightZ;
    const side = v < 0 ? -1 : 1;
    // Build low ridges just beyond the tread, filling one layer at a time.
    for (let layer = 1; layer <= RIDGE_HEIGHT; layer++) {
      for (let d = 1; d <= halfWidth + 2; d++) {
        const offset = side * (halfWidth + d) - v;
        const tx = x + Math.round(offset * rightX);
        const tz = z + Math.round(offset * rightZ);
        if (tx < 0 || tx >= world.width || tz < 0 || tz >= world.depth) continue;
        const ground = this.surface[tz * world.width + tx] ?? -1;
        const ty = ground + layer;
        if (ground < 0 || !isSoilMaterial(world.get(tx, ty - 1, tz))) continue;
        if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
      }
    }
    return false;
  }
}
