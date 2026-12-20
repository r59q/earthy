import type { BuggyTuning } from "./buggyTuning.ts";
import { clamp } from "./math.ts";

/** Maximum front-wheel steering lock in radians (±30°). */
export const MAX_WHEEL_STEER = Math.PI / 6;
/** Steering column radians per radian of front-wheel lock (1.5 turns lock-to-lock). */
export const STEERING_RATIO = 9;
/** Mechanical lock limit of the steering column in radians (±270°). */
export const MAX_COLUMN_ANGLE = MAX_WHEEL_STEER * STEERING_RATIO;

const DEG_TO_RAD = Math.PI / 180;
/** Brief spin-up and reversal ramp time for the steering wheel/column, in seconds. */
const COLUMN_RAMP_SECONDS = 0.015;
const SETTLE_EPSILON = 1e-6;

/**
 * Physical steering column and steering gear linking driver input to the front wheels.
 * Turning left or right rotates the steering column smoothly up to the configured angular
 * speed (`tuning.steeringSpeed`, in °/s) with brief rotational inertia, and releasing input
 * smoothly unwinds the column back to center. Front-wheel steering angle is mechanically
 * coupled to `columnAngle` through `STEERING_RATIO`.
 */
export class BuggySteering {
  /** Signed steering column rotation in radians (`+` clockwise / right, `-` counter-clockwise / left). */
  columnAngle = 0;
  /** Signed steering column angular velocity in radians per second. */
  columnVelocity = 0;

  /** Front-wheel steering angle derived from the steering column through the steering gear, in radians. */
  get wheelAngle(): number {
    return this.columnAngle / STEERING_RATIO;
  }

  /** Normalized steering lock in `[-1, 1]`. */
  get normalized(): number {
    return this.columnAngle / MAX_COLUMN_ANGLE;
  }

  /**
   * Advance the steering column toward the commanded target lock over `dt` seconds
   * and return the resulting front-wheel steering angle in radians.
   */
  step(steerInput: number, tuning: BuggyTuning, dt: number): number {
    const input = Number.isFinite(steerInput) ? clamp(steerInput, -1, 1) : 0;
    if (!Number.isFinite(dt) || dt <= 0) {
      return this.wheelAngle;
    }

    const maxSpeed = tuning.steeringSpeed * DEG_TO_RAD;
    const accel = maxSpeed / COLUMN_RAMP_SECONDS;
    const target = input * MAX_COLUMN_ANGLE;
    // Substep at 120 Hz so coarse ticks behave smoothly and converge accurately.
    const steps = Math.max(1, Math.ceil(dt * 120));
    const h = dt / steps;
    const maxVelDelta = accel * h;

    for (let i = 0; i < steps; i++) {
      const error = target - this.columnAngle;
      if (Math.abs(error) <= SETTLE_EPSILON && Math.abs(this.columnVelocity) <= maxVelDelta) {
        this.columnAngle = target;
        this.columnVelocity = 0;
        break;
      }

      // Exact discrete-time braking speed (v^2 / (2a) + 0.5*v*h = |error|) so arrival never overshoots.
      const brakeSpeed = Math.min(
        0.5 * (-maxVelDelta + Math.sqrt(maxVelDelta * maxVelDelta + 8 * accel * Math.abs(error))),
        Math.abs(error) / h,
      );
      const desiredVelocity = Math.sign(error) * Math.min(maxSpeed, brakeSpeed);
      this.columnVelocity += clamp(
        desiredVelocity - this.columnVelocity,
        -maxVelDelta,
        maxVelDelta,
      );
      this.columnVelocity = clamp(this.columnVelocity, -maxSpeed, maxSpeed);

      const nextAngle = this.columnAngle + this.columnVelocity * h;
      const crossedTarget =
        ((error > 0 && nextAngle >= target) || (error < 0 && nextAngle <= target)) &&
        Math.abs(this.columnVelocity) <= maxVelDelta + 1e-9;
      if (crossedTarget) {
        this.columnAngle = target;
        this.columnVelocity = 0;
        break;
      }

      this.columnAngle = clamp(nextAngle, -MAX_COLUMN_ANGLE, MAX_COLUMN_ANGLE);
      if (
        (this.columnAngle === MAX_COLUMN_ANGLE && this.columnVelocity > 0) ||
        (this.columnAngle === -MAX_COLUMN_ANGLE && this.columnVelocity < 0)
      ) {
        this.columnVelocity = 0;
      }
    }

    return this.wheelAngle;
  }
}
