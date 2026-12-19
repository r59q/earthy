import type { BuggyTuning } from "./buggyTuning.ts";
import { clamp } from "./math.ts";

const IDLE_RPM = 950;
export const REDLINE = 6500;
const RATIOS = [3.2, 2.32, 1.73, 1.32];
const REVERSE_RATIO = 2.85;
// The course runs at arcade scale. Map wheel rad/s to engine RPM and geared
// torque (N·m) to acceleration (vx/s²) independently of the visual model.
const RPM_PER_RADIAN_PER_SECOND = 550;
const ACCELERATION_PER_NM = 0.2;
const TRACTION_LIMIT = 135;
const NM_RPM_PER_HP = 7121;

interface DrivenWheel {
  readonly grip: number;
  readonly load: number;
  readonly grounded: boolean;
  spin: number;
  slip: number;
  driveForce: number;
}

/** One differential carrier. The two half-shafts can turn at different speeds. */
export class DriveAxle {
  private readonly left: DrivenWheel;
  private readonly right: DrivenWheel;

  constructor(left: DrivenWheel, right: DrivenWheel) {
    this.left = left;
    this.right = right;
  }

  get spin(): number {
    return (this.left.spin + this.right.spin) / 2;
  }

  drive(demand: number, tuning: BuggyTuning, minLoad = 0.85): number {
    const left = this.transmit(this.left, demand, tuning.friction, minLoad);
    const right = this.transmit(this.right, demand, tuning.friction, minLoad);
    // An open diff delivers equal torque, limited by the weaker patch.
    // Limited slip lets the better supported tire use more of its share.
    const shared = Math.min(left, right);
    this.left.driveForce = shared + tuning.differential * (left - shared);
    this.right.driveForce = shared + tuning.differential * (right - shared);
    return (this.left.driveForce + this.right.driveForce) / 2;
  }

  private transmit(wheel: DrivenWheel, demand: number, friction: number, minLoad: number): number {
    const grip = wheel.grip * friction;
    // Limit sharp load dips from single voxel steps while letting high-centered wheels unload.
    const capacity = TRACTION_LIMIT * grip * clamp(wheel.load, minLoad, 1.4);
    // Excess demand spins the tread faster than the hub travels.
    wheel.slip = wheel.grounded ? Math.max(0, demand - capacity) * 0.035 : 0;
    return Math.min(capacity, demand * Math.sqrt(grip));
  }
}

/** Automatic four-speed with a short torque cut, shift hysteresis and reverse. */
export class BuggyDrivetrain {
  readonly front: DriveAxle;
  readonly rear: DriveAxle;
  gear = 1;
  rpm = IDLE_RPM;
  torque = 0;
  power = 0;
  private shiftTime = 0;

  constructor(wheels: readonly [DrivenWheel, DrivenWheel, DrivenWheel, DrivenWheel]) {
    this.front = new DriveAxle(wheels[0], wheels[1]);
    this.rear = new DriveAxle(wheels[2], wheels[3]);
  }

  private get ratio(): number {
    return this.gear < 0 ? REVERSE_RATIO : (RATIOS[this.gear - 1] ?? 1);
  }

  step(throttle: number, roadSpin: number, tuning: BuggyTuning, dt: number, bellyLoad = 0): number {
    const shaft = Math.abs(this.front.spin + this.rear.spin) * 0.5 * RPM_PER_RADIAN_PER_SECOND;
    // Gate shifts on road speed so wheelspin cannot repeatedly up- and downshift.
    const coupledRpm = Math.abs(roadSpin) * RPM_PER_RADIAN_PER_SECOND * this.ratio;
    this.shiftTime = Math.max(0, this.shiftTime - dt);
    if (throttle < 0) {
      this.gear = -1;
      this.shiftTime = 0;
    } else if (this.gear < 0) {
      if (throttle > 0) this.gear = 1;
    } else if (this.shiftTime === 0) {
      if (coupledRpm > 5400 && this.gear < RATIOS.length) {
        this.gear++;
        this.shiftTime = 0.13;
      } else if (coupledRpm < 3000 && this.gear > 1) {
        this.gear--;
        this.shiftTime = 0.1;
      }
    }

    const target = clamp(shaft * this.ratio, IDLE_RPM + 1100 * Math.abs(throttle), REDLINE);
    this.rpm += (target - this.rpm) * (1 - Math.exp(-14 * dt));
    // Broad midrange torque peak and a horsepower ceiling at high revs.
    const curve = 1.14 - 0.36 * ((this.rpm - 3600) / 2700) ** 2;
    const peak = tuning.horsepower * NM_RPM_PER_HP;
    const load = Math.abs(throttle) * (this.shiftTime > 0 ? 0.35 : 1);
    this.torque = load * Math.min((peak / 5600) * curve, peak / this.rpm);
    this.power = (this.torque * this.rpm) / NM_RPM_PER_HP;
    const demand = this.torque * this.ratio * ACCELERATION_PER_NM;
    const minLoad = 0.85 * (1 - clamp(bellyLoad, 0, 1));
    const thrust =
      (this.front.drive(demand, tuning, minLoad) + this.rear.drive(demand, tuning, minLoad)) / 2;
    return Math.sign(throttle) * thrust;
  }
}
