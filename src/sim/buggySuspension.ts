import type { Buggy, BuggyWheel } from "./buggy.ts";
import { clamp } from "./math.ts";

export const SUSPENSION_GRAVITY = 180;
const GRAVITY = SUSPENSION_GRAVITY;
const MAX_TILT_RISE = 4;
const MAX_BELLY_SINK = 1;
export const MAX_BUMP = 4;
export const MAX_DROOP = 4;
export const PATCH_FLAT_HALF_LENGTH = 2.5;

/** Angular spring at the antenna base, in chassis-local radians. */
class WhipJoint {
  angle = 0;
  private velocity = 0;

  step(force: number, dt: number): void {
    this.velocity += (force - 92 * this.angle - 4.5 * this.velocity) * dt;
    this.angle = clamp(this.angle + this.velocity * dt, -0.75, 0.75);
  }
}

/**
 * Four preloaded spring/damper links support one rigid frame. Use the vertical
 * rise at the front and right mounts as pitch and bank coordinates so the
 * spring forces and both moments can all be integrated in voxel units.
 */
export class BuggySuspension {
  readonly antennaForward = new WhipJoint();
  readonly antennaRight = new WhipJoint();
  /** Normalized share of static vehicle weight currently carried by underbody contact in `[0, 1]`. */
  bellyLoad = 0;
  private verticalSpeed = 0;
  private pitchSpeed = 0;
  private bankSpeed = 0;
  private nose = 0;
  private right = 0;

  mountRise(wheel: BuggyWheel): number {
    return Math.sign(wheel.forward) * this.nose + Math.sign(wheel.right) * this.right;
  }

  /** Vertical chassis plane offset at normalized `(forward, right)` coordinates in `[-1, 1]`. */
  planeRise(forwardNorm: number, rightNorm: number): number {
    return forwardNorm * this.nose + rightNorm * this.right;
  }

  /** Spawn at rest on the supporting plane, including previously cut ruts. */
  place(buggy: Buggy, rideHeight: number): void {
    const [fl, fr, rl, rr] = buggy.wheels;
    let sum = 0;
    let count = 0;
    for (const wheel of buggy.wheels) {
      if (wheel.grounded) {
        sum += wheel.contact.contactY;
        count++;
      }
    }
    if (count) buggy.chassis.y = sum / count + rideHeight;
    if (count === 4) {
      this.nose = (fl.y + fr.y - rl.y - rr.y) / 4;
      this.right = (fr.y + rr.y - fl.y - rl.y) / 4;
    }
    if (buggy.underbodyContact >= 0.5 && buggy.underbodyFloor > buggy.chassis.y) {
      buggy.chassis.y = buggy.underbodyFloor;
      const k = buggy.tuning.stiffness * 110;
      let lift = 0;
      for (const wheel of buggy.wheels) {
        if (!wheel.grounded) continue;
        const rest = wheel.contact.contactY + rideHeight - this.mountRise(wheel);
        const force = Math.max(0, GRAVITY + k * (rest - buggy.chassis.y));
        wheel.load = force / GRAVITY;
        lift += force;
      }
      this.bellyLoad = clamp(1 - lift / (4 * GRAVITY), 0, 1);
    } else {
      this.bellyLoad = 0;
    }
    this.pose(buggy);
  }

  step(
    buggy: Buggy,
    rideHeight: number,
    acceleration: number,
    cornering: number,
    dt: number,
  ): void {
    const { chassis, tuning, underbodyFloor, underbodyContact } = buggy;
    const k = tuning.stiffness * 110;
    const damping = 2 * Math.sqrt(k) * tuning.damping;
    // Keep the semi-implicit integrator stable even at the lowest game tick rates.
    const steps = Math.ceil(dt * 120);
    const h = dt / steps;
    let lastBellyLoad = 0;
    for (let i = 0; i < steps; i++) {
      let lift = 0;
      let pitch = 0;
      let bank = 0;
      let bumpStop = Number.NEGATIVE_INFINITY;
      for (const wheel of buggy.wheels) {
        if (!wheel.grounded) continue;
        const front = Math.sign(wheel.forward);
        const side = Math.sign(wheel.right);
        const rest = wheel.contact.contactY + rideHeight - this.mountRise(wheel);
        bumpStop = Math.max(bumpStop, rest - MAX_BUMP);
        const velocity = this.verticalSpeed + front * this.pitchSpeed + side * this.bankSpeed;
        const force = Math.max(0, GRAVITY + k * (rest - chassis.y) - damping * velocity);
        wheel.load = force / GRAVITY;
        lift += force;
        pitch += front * force;
        bank += side * force;
      }

      let bellyForce = 0;
      if (underbodyContact > 0 && chassis.y < underbodyFloor) {
        const penetration = underbodyFloor - chassis.y;
        bellyForce = Math.max(
          0,
          4 * underbodyContact * (k * 2.2 * penetration - damping * 1.4 * this.verticalSpeed),
        );
      }

      this.verticalSpeed += ((lift + bellyForce) / 4 - GRAVITY) * h;
      chassis.y += this.verticalSpeed * h;
      const bellyStop =
        underbodyContact >= 0.5 ? underbodyFloor - MAX_BELLY_SINK : Number.NEGATIVE_INFINITY;
      const floor = Math.max(bumpStop, bellyStop);
      if (chassis.y < floor) {
        chassis.y = floor;
        this.verticalSpeed = Math.max(0, this.verticalSpeed);
        if (bellyStop >= bumpStop) {
          bellyForce = Math.max(bellyForce, Math.max(0, 4 * GRAVITY - lift));
        }
      }
      lastBellyLoad = clamp(bellyForce / (4 * GRAVITY), 0, 1);

      // Acceleration squats the rear. A right turn loads the left tires.
      const bellyTiltDamp = lastBellyLoad * damping * 0.5;
      this.pitchSpeed += (pitch / 4 + 0.95 * acceleration - bellyTiltDamp * this.pitchSpeed) * h;
      this.bankSpeed += (bank / 4 + 1.65 * cornering - bellyTiltDamp * this.bankSpeed) * h;
      this.nose = clamp(this.nose + this.pitchSpeed * h, -MAX_TILT_RISE, MAX_TILT_RISE);
      this.right = clamp(this.right + this.bankSpeed * h, -MAX_TILT_RISE, MAX_TILT_RISE);
      if (Math.abs(this.nose) === MAX_TILT_RISE) this.pitchSpeed = 0;
      if (Math.abs(this.right) === MAX_TILT_RISE) this.bankSpeed = 0;

      this.antennaForward.step(-0.4 * acceleration - 0.22 * buggy.speed - this.pitchSpeed, h);
      this.antennaRight.step(-0.65 * cornering - this.bankSpeed, h);
    }
    this.bellyLoad = lastBellyLoad;
    this.pose(buggy);
  }

  private pose({ chassis, wheels, tuning }: Buggy): void {
    chassis.pitch = Math.atan2(this.nose, wheels[0].forward);
    chassis.bank = Math.atan2(this.right, wheels[1].right);
    for (const wheel of wheels) {
      // Preserve nominal rolling radius. Load widens the flat chord of rubber
      // at the ground, changing both tread deformation and terrain samples.
      wheel.flatLength = wheel.grounded
        ? clamp(PATCH_FLAT_HALF_LENGTH * Math.sqrt(wheel.load / tuning.pressure), 1.5, 4.5)
        : 0;
    }
  }
}
