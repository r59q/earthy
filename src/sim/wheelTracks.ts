import type { BuggyWheel, RollingContactHandler } from "./buggy.ts";
import { MaterialId } from "./materials.ts";
import { createTireDirtWheelState, type DisplacedSoilVoxel, launchTireDirt } from "./tireDirt.ts";
import type { VoxelWorld } from "./voxelWorld.ts";

// A tenth of the tire diameter cuts through the turf without trenching the course.
const RUT_DEPTH = 2;
const RIDGE_HEIGHT = 2;

function isYieldingGround(material: MaterialId): boolean {
  return (
    material === MaterialId.Grass || material === MaterialId.Earth || material === MaterialId.Sand
  );
}

/** One course's original surface, shared across axles, passes and respawns. */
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

  readonly onRoll: RollingContactHandler = (buggy, command, acceleration) => {
    let changed = false;
    for (const wheel of buggy.wheels) {
      if (!wheel.grounded) continue;
      this.loose.length = 0;
      const patch = wheel.contact;
      for (let i = 0; i < patch.count; i++) {
        const x = patch.cellX[i] ?? -1;
        const top = patch.cellY[i] ?? -1;
        const z = patch.cellZ[i] ?? -1;
        if (top + 1 < this.world.height && this.world.get(x, top + 1, z) !== MaterialId.Empty)
          continue;
        const floor = Math.max(0, (this.surface[z * this.world.width + x] ?? 0) - RUT_DEPTH);
        for (let y = top; y > floor; y--) {
          const material = this.world.get(x, y, z);
          if (!isYieldingGround(material)) break;
          const shade = this.world.getShade(x, y, z);
          // Most soil is pressed sideways. Only loose grains ride the tread
          // into the existing throttle-dependent launch and settling system.
          if (this.world.nextInt(8) === 0 || !this.pushAside(wheel, x, z, material, shade)) {
            this.loose.push({ x, y, z, material, shade });
          }
          this.world.set(x, y, z, MaterialId.Empty);
          changed = true;
        }
      }
      if (!this.loose.length) continue;

      const result = launchTireDirt(this.world, {
        wheel: createTireDirtWheelState(buggy, wheel, acceleration),
        throttle: command.throttle,
        brake: command.brake,
        displaced: this.loose,
      });
      for (const { x, z, material, shade } of result.unlaunched) {
        if (!this.pushAside(wheel, x, z, material, shade)) {
          // The shoulder can run out of room. Pack returned grains back onto
          // the cut floor, without leaving a gap where another grain launched.
          this.world.placeDebrisVoxel(x, this.world.getSurfaceY(x, z) + 1, z, material, shade);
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
        if (ground < 0 || !isYieldingGround(world.get(tx, ty - 1, tz))) continue;
        if (world.placeDebrisVoxel(tx, ty, tz, material, shade)) return true;
      }
    }
    return false;
  }
}
