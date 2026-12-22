import type { BuggyTuning } from "./buggyTuning.ts";
import { clamp } from "./math.ts";

const IDLE_RPM = 950;
export const REDLINE = 6500;
const RATIOS = [3.2, 2.2, 1.55, 1.12, 0.82];
const REVERSE_RATIO = 2.85;
// The course runs at arcade scale. Map wheel rad/s to engine RPM and geared
// torque (N·m) to acceleration (vx/s²) independently of the visual model.
const RPM_PER_RADIAN_PER_SECOND = 320;
const SLIP_RPM_PER_RADIAN_PER_SECOND = 550;
const ACCELERATION_PER_NM = 0.21;
const TRACTION_LIMIT = 140;
const SLIP_PER_EXCESS_DEMAND = 0.035;
const NM_RPM_PER_HP = 7121;
// Airborne wheel inertia and driveline coupling constants.
const AIR_WHEEL_BEARING_DRAG = 0.35;
const AIR_WHEEL_ENGINE_BRAKE = 2.8;
const AIR_WHEEL_ACCEL_PER_NM = 0.085;
const AIR_WHEEL_BRAKE_DECEL = 45;

export type DriveLayout = "4wd" | "rwd" | "fwd";

interface DrivenWheel {
  readonly grip: number;
  readonly load: number;
  readonly grounded: boolean;
  spin: number;
  slip: number;
  roll: number;
  rollingSpeed: number;
  driveForce: number;
}

/** One differential carrier. The two half-shafts can turn at different speeds. */
export class DriveAxle {
  readonly left: DrivenWheel;
  readonly right: DrivenWheel;
  driven: boolean;

  constructor(left: DrivenWheel, right: DrivenWheel, driven = true) {
    this.left = left;
    this.right = right;
    this.driven = driven;
  }

  get spin(): number {
    return (this.left.spin + this.right.spin) / 2;
  }

  drive(demand: number, tuning: BuggyTuning, minLoad = 0.85): number {
    if (!this.driven) {
      this.left.driveForce = 0;
      this.right.driveForce = 0;
      this.left.slip = 0;
      this.right.slip = 0;
      return 0;
    }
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
    wheel.slip = wheel.grounded ? Math.max(0, demand - capacity) * SLIP_PER_EXCESS_DEMAND : 0;
    return Math.min(capacity, demand * Math.sqrt(grip));
  }
}

/** Automatic five-speed with clutch coupling, 2WD/4WD axle selection, shift hysteresis and reverse. */
export class BuggyDrivetrain {
  readonly front: DriveAxle;
  readonly rear: DriveAxle;
  gear = 1;
  rpm = IDLE_RPM;
  torque = 0;
  power = 0;
  /** Clutch engagement in `[0, 1]` (`1` = fully engaged, `0` = disengaged/freewheeling). */
  clutch = 1;
  private layout: DriveLayout = "4wd";
  private shiftTime = 0;
  private readonly drivenScratch = {
    groundedCount: 0,
    groundedMeanSpin: 0,
    allMeanSpin: 0,
  };

  constructor(
    wheels: readonly [DrivenWheel, DrivenWheel, DrivenWheel, DrivenWheel],
    driveLayout: DriveLayout = "4wd",
  ) {
    this.front = new DriveAxle(wheels[0], wheels[1], driveLayout !== "rwd");
    this.rear = new DriveAxle(wheels[2], wheels[3], driveLayout !== "fwd");
    this.layout = driveLayout;
  }

  get driveLayout(): DriveLayout {
    return this.layout;
  }

  set driveLayout(layout: DriveLayout) {
    this.layout = layout;
    this.front.driven = layout !== "rwd";
    this.rear.driven = layout !== "fwd";
  }

  private get ratio(): number {
    return this.gear < 0 ? REVERSE_RATIO : (RATIOS[this.gear - 1] ?? 1);
  }

  private get effectiveClutch(): number {
    return clamp(this.clutch, 0, 1) * (this.shiftTime > 0 ? 0.35 : 1);
  }

  private sampleDrivenState(): {
    readonly groundedCount: number;
    readonly groundedMeanSpin: number;
    readonly allMeanSpin: number;
  } {
    let groundedCount = 0;
    let groundedSpinSum = 0;
    let allSpinSum = 0;
    let wheelCount = 0;
    if (this.front.driven) {
      const fl = this.front.left;
      const fr = this.front.right;
      if (fl.grounded) {
        groundedCount += 1;
        groundedSpinSum += fl.spin;
      }
      if (fr.grounded) {
        groundedCount += 1;
        groundedSpinSum += fr.spin;
      }
      allSpinSum += fl.spin + fr.spin;
      wheelCount += 2;
    }
    if (this.rear.driven) {
      const rl = this.rear.left;
      const rr = this.rear.right;
      if (rl.grounded) {
        groundedCount += 1;
        groundedSpinSum += rl.spin;
      }
      if (rr.grounded) {
        groundedCount += 1;
        groundedSpinSum += rr.spin;
      }
      allSpinSum += rl.spin + rr.spin;
      wheelCount += 2;
    }
    const out = this.drivenScratch;
    out.groundedCount = groundedCount;
    out.groundedMeanSpin = groundedCount > 0 ? groundedSpinSum / groundedCount : 0;
    out.allMeanSpin = wheelCount > 0 ? allSpinSum / wheelCount : 0;
    return out;
  }

  step(throttle: number, roadSpin: number, tuning: BuggyTuning, dt: number, bellyLoad = 0): number {
    const absRoadSpin = Math.abs(roadSpin);
    const {
      groundedCount: drivenGrounded,
      groundedMeanSpin,
      allMeanSpin,
    } = this.sampleDrivenState();
    // Gate shifts on grounded road speed so wheelspin or airborne revs cannot gear-hunt.
    const coupledRpm = absRoadSpin * RPM_PER_RADIAN_PER_SECOND * this.ratio;
    this.shiftTime = Math.max(0, this.shiftTime - dt);
    const clutchEngagement = clamp(this.clutch, 0, 1);

    if (throttle < 0) {
      this.gear = -1;
      this.shiftTime = 0;
    } else if (this.gear < 0) {
      if (throttle > 0) this.gear = 1;
    } else if (this.shiftTime === 0 && drivenGrounded > 0 && clutchEngagement > 0.25) {
      if (coupledRpm > 5400 && this.gear < RATIOS.length) {
        this.gear++;
        this.shiftTime = 0.13;
      } else if (coupledRpm < 3000 && this.gear > 1) {
        this.gear--;
        this.shiftTime = 0.1;
      }
    }

    const freeRevTarget = IDLE_RPM + (REDLINE - IDLE_RPM) * Math.abs(throttle);
    let shaftRpm: number;
    if (drivenGrounded > 0) {
      const slipSpin = Math.max(0, Math.abs(groundedMeanSpin) - absRoadSpin);
      const shaft =
        absRoadSpin * RPM_PER_RADIAN_PER_SECOND + slipSpin * SLIP_RPM_PER_RADIAN_PER_SECOND;
      shaftRpm = shaft * this.ratio;
    } else {
      // Airborne driven wheels remain mechanically tied to the engine through the gearbox and clutch.
      shaftRpm = Math.abs(allMeanSpin) * RPM_PER_RADIAN_PER_SECOND * this.ratio;
    }

    const engagedTarget = clamp(shaftRpm, IDLE_RPM + 1100 * Math.abs(throttle), REDLINE);
    const target = freeRevTarget + (engagedTarget - freeRevTarget) * clutchEngagement;
    this.rpm += (target - this.rpm) * (1 - Math.exp(-14 * dt));

    // Broad midrange torque peak and a horsepower ceiling at high revs.
    const curve = 1.14 - 0.36 * ((this.rpm - 3600) / 2700) ** 2;
    const peak = tuning.horsepower * NM_RPM_PER_HP;
    const load = Math.abs(throttle) * (this.shiftTime > 0 ? 0.35 : 1);
    this.torque = load * Math.min((peak / 5600) * curve, peak / this.rpm);
    this.power = (this.torque * this.rpm) / NM_RPM_PER_HP;

    const demand = this.torque * this.ratio * ACCELERATION_PER_NM * clutchEngagement;
    const minLoad = 0.85 * (1 - clamp(bellyLoad, 0, 1));
    const thrust =
      (this.front.drive(demand, tuning, minLoad) + this.rear.drive(demand, tuning, minLoad)) / 2;
    return Math.sign(throttle) * thrust;
  }

  /**
   * Integrate rotational inertia, engine/clutch drive, engine braking, and hydraulic/handbrake
   * wheel brakes for any wheel currently off the ground.
   */
  stepAirborneWheels(throttle: number, brake: number, dt: number, handbrake = 0): void {
    const fl = this.front.left;
    const fr = this.front.right;
    const rl = this.rear.left;
    const rr = this.rear.right;
    if (fl.grounded && fr.grounded && rl.grounded && rr.grounded) {
      return;
    }
    const ratio = this.ratio;
    const effectiveClutch = this.effectiveClutch;
    const gearDir = this.gear < 0 ? -1 : 1;
    const maxGearSpin = REDLINE / (RPM_PER_RADIAN_PER_SECOND * ratio);
    const idleGearSpin = IDLE_RPM / (RPM_PER_RADIAN_PER_SECOND * ratio);
    const bearingDecay = Math.exp(-AIR_WHEEL_BEARING_DRAG * dt);
    const engineBrakeBlend =
      effectiveClutch > 0 ? 1 - Math.exp(-AIR_WHEEL_ENGINE_BRAKE * effectiveClutch * dt) : 0;
    const engineAccel = this.torque * ratio * AIR_WHEEL_ACCEL_PER_NM * effectiveClutch;

    const frontBrakeDecel = AIR_WHEEL_BRAKE_DECEL * brake * dt;
    const rearBrake = Math.max(brake, handbrake);
    const rearBrakeDecel = AIR_WHEEL_BRAKE_DECEL * rearBrake * dt;

    if (!fl.grounded) {
      this.stepSingleAirborneWheel(
        fl,
        this.front.driven,
        throttle,
        brake,
        frontBrakeDecel,
        effectiveClutch,
        gearDir,
        maxGearSpin,
        idleGearSpin,
        bearingDecay,
        engineBrakeBlend,
        engineAccel,
        dt,
      );
    }
    if (!fr.grounded) {
      this.stepSingleAirborneWheel(
        fr,
        this.front.driven,
        throttle,
        brake,
        frontBrakeDecel,
        effectiveClutch,
        gearDir,
        maxGearSpin,
        idleGearSpin,
        bearingDecay,
        engineBrakeBlend,
        engineAccel,
        dt,
      );
    }
    if (!rl.grounded) {
      this.stepSingleAirborneWheel(
        rl,
        this.rear.driven,
        throttle,
        rearBrake,
        rearBrakeDecel,
        effectiveClutch,
        gearDir,
        maxGearSpin,
        idleGearSpin,
        bearingDecay,
        engineBrakeBlend,
        engineAccel,
        dt,
      );
    }
    if (!rr.grounded) {
      this.stepSingleAirborneWheel(
        rr,
        this.rear.driven,
        throttle,
        rearBrake,
        rearBrakeDecel,
        effectiveClutch,
        gearDir,
        maxGearSpin,
        idleGearSpin,
        bearingDecay,
        engineBrakeBlend,
        engineAccel,
        dt,
      );
    }
  }

  private stepSingleAirborneWheel(
    wheel: DrivenWheel,
    driven: boolean,
    throttle: number,
    axleBrake: number,
    brakeDecel: number,
    effectiveClutch: number,
    gearDir: number,
    maxGearSpin: number,
    idleGearSpin: number,
    bearingDecay: number,
    engineBrakeBlend: number,
    engineAccel: number,
    dt: number,
  ): void {
    wheel.rollingSpeed = 0;
    let spin = wheel.spin * bearingDecay;

    if (driven && effectiveClutch > 0) {
      if (Math.abs(throttle) > 1e-3 && axleBrake < 0.99) {
        const driveDir = throttle < 0 ? -1 : 1;
        const targetSpin = driveDir * maxGearSpin;
        if (driveDir > 0) {
          spin = spin < targetSpin ? Math.min(targetSpin, spin + engineAccel * dt) : spin;
        } else {
          spin = spin > targetSpin ? Math.max(targetSpin, spin - engineAccel * dt) : spin;
        }
      } else if (engineBrakeBlend > 0) {
        // Engine compression slows coasting driven wheels toward idle spin when clutch is engaged.
        const targetSpin =
          Math.sign(spin) === gearDir && Math.abs(spin) > idleGearSpin ? gearDir * idleGearSpin : 0;
        spin += (targetSpin - spin) * engineBrakeBlend;
      }
    }

    if (brakeDecel > 0) {
      spin = Math.abs(spin) <= brakeDecel ? 0 : spin - Math.sign(spin) * brakeDecel;
    }

    if (Math.abs(spin) < 1e-4) {
      spin = 0;
    }
    wheel.spin = spin;
    wheel.roll += spin * dt;
  }
}
