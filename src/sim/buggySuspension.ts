import type { Buggy, BuggyWheel } from "./buggy.ts";
import { clamp } from "./math.ts";
import { integrateQuaternion, normalizeQuaternion, rotateVectorByQuaternion } from "./quat.ts";

export const SUSPENSION_GRAVITY = 106;
const REFERENCE_GRAVITY = 180;
export const MAX_PITCH_RISE = 18;
/** Minimum `up.y` (`cos(tilt)`) for tire treads to maintain rolling ground contact (~72° tilt). */
export const ROLL_WHEEL_GROUND_MIN_COS = 0.3;
/** Tilt range over which tire tread support & lateral grip taper smoothly onto the sidewall. */
const TREAD_SUPPORT_FULL_UP_Y = 0.58;
const TREAD_GRIP_FULL_UP_Y = 0.72;

export const MAX_BUMP = 4;
export const MAX_DROOP = 4;
export const PATCH_FLAT_HALF_LENGTH = 2.5;

const MASS = 4;
const INV_MASS = 1 / MASS;
/** Center of mass offset below chassis geometric origin in local Y (~13.1vx / 0.66m above ground). */
export const CG_LOCAL_Y = -5.2;
/** Principal moments of inertia (for `MASS = 4`) about local `(X roll, Y yaw, Z pitch)`. */
const INV_INERTIA_X = 1 / (MASS * 13.5 * 13.5);
const INV_INERTIA_Y = 1 / (MASS * 22.0 * 22.0);
const INV_INERTIA_Z = 1 / (MASS * 25.0 * 25.0);

/** Bypass-shock compression valving engages on fast downward impacts (jump landings) while keeping low-speed settling critically damped. */
const FAST_BUMP_VELOCITY = 10;
const FAST_BUMP_DAMPING_SCALE = 0.48;
/** Inboard coilover mounts paired with sway-bar roll control keep cornering planted while preserving mogul articulation. */
const ROLL_SPRING_RATIO = 0.85;
const ROLL_DAMPING_RATIO = Math.sqrt(ROLL_SPRING_RATIO);
const MAX_BELLY_SINK = 1;
const AIR_ANGULAR_DAMPING = 0.35;
const AIR_PITCH_DAMPING = 2.2;
const PARTIAL_AIR_PITCH_DAMPING = 8.0;
const TREAD_EDGE_MAX_SHIFT = 3.2;

/** Peak lateral tire friction coefficient (times material `tireGrip * tuning.friction`). */
const TIRE_LATERAL_MU = 1.6;
/** Slight rear-axle lateral bias while rolling gives natural understeer stability before breaking traction. */
const REAR_ROLLING_LAT_BIAS = 1.15;
/** Kinetic sliding friction ratio of a locked tire relative to peak rolling lateral grip (friction circle). */
const HANDBRAKE_KINETIC_MU_SCALE = 0.45;
/** Cornering slip-angle response rate (1/s) calibrated for full 3D inverse inertia. */
const TIRE_CORNERING_RATE = 78;

/** Rigid-body hull contact restitution and stabilization constants. */
const HULL_RESTITUTION = 0.26;
const HULL_BOUNCE_MIN_SPEED = 14;
const HULL_SLOP = 0.08;
const HULL_BAUMGARTE = 0.22;
const HULL_MAX_BIAS = 12;
const HULL_SOLVER_ITERATIONS = 2;
const BUMP_STOP_POS_ITERATIONS = 3;
const BUMP_STOP_MAX_POS_ANGLE = 0.12;

/** Self-righting rock latches only once fully stopped/settled on side or roof, releasing once upright past the tipping crest. */
const RIGHTING_LATCH_UP_Y = 0.35;
const RIGHTING_RELEASE_UP_Y = 0.68;
const RIGHTING_MAX_LINEAR_SPEED = 4;
const RIGHTING_MAX_ANGULAR_SPEED = 0.45;
const RIGHTING_TORQUE_ACCEL = 12.5;
const RIGHTING_MAX_ROLL_RATE = 3.0;

export interface HullContactPoint {
  readonly localX: number;
  readonly localY: number;
  readonly localZ: number;
  readonly friction: number;
  /** Outward side-normal sign (`-1` left sidewall, `+1` right sidewall, `0` always-active chassis/cage). */
  readonly sideNormalZ: -1 | 0 | 1;
}

/**
 * Rigid 3D chassis roll-cage, nose/tail, and outer tire-sidewall contact points in chassis-local
 * voxel coordinates (`+X` forward, `+Y` up, `+Z` right), matching `chassisGeometry`.
 */
export const HULL_CONTACT_POINTS: readonly HullContactPoint[] = [
  // Roll-cage roof corners
  { localX: 9.5, localY: 21.2, localZ: -12.2, friction: 0.52, sideNormalZ: 0 },
  { localX: 9.5, localY: 21.2, localZ: 12.2, friction: 0.52, sideNormalZ: 0 },
  { localX: -14.5, localY: 21.2, localZ: -12.2, friction: 0.52, sideNormalZ: 0 },
  { localX: -14.5, localY: 21.2, localZ: 12.2, friction: 0.52, sideNormalZ: 0 },
  // Front hood/bumper & rear deck corners
  { localX: 30.5, localY: 2.5, localZ: -7.5, friction: 0.58, sideNormalZ: 0 },
  { localX: 30.5, localY: 2.5, localZ: 7.5, friction: 0.58, sideNormalZ: 0 },
  { localX: -31.5, localY: 4.5, localZ: -7.5, friction: 0.58, sideNormalZ: 0 },
  { localX: -31.5, localY: 4.5, localZ: 7.5, friction: 0.58, sideNormalZ: 0 },
  // Upper outer tire sidewall shoulders
  { localX: 25.0, localY: 1.5, localZ: -20.5, friction: 0.42, sideNormalZ: -1 },
  { localX: 25.0, localY: 1.5, localZ: 20.5, friction: 0.42, sideNormalZ: 1 },
  { localX: -25.0, localY: 1.5, localZ: -20.5, friction: 0.42, sideNormalZ: -1 },
  { localX: -25.0, localY: 1.5, localZ: 20.5, friction: 0.42, sideNormalZ: 1 },
  // Outer tire hub rims (stay clear of ground and rut walls while upright, support side rest cleanly)
  { localX: 25.0, localY: -8.5, localZ: -20.5, friction: 0.42, sideNormalZ: -1 },
  { localX: 25.0, localY: -8.5, localZ: 20.5, friction: 0.42, sideNormalZ: 1 },
  { localX: -25.0, localY: -8.5, localZ: -20.5, friction: 0.42, sideNormalZ: -1 },
  { localX: -25.0, localY: -8.5, localZ: 20.5, friction: 0.42, sideNormalZ: 1 },
];

export interface AuxGroundContact {
  localX: number;
  localY: number;
  localZ: number;
  groundY: number;
  active: boolean;
  stiffnessScale: number;
  friction: number;
}

export interface SuspensionStepInput {
  readonly rideHeight: number;
  /** Net longitudinal acceleration along the horizontal chassis forward axis (vx/s²). */
  readonly longitudinalAccel: number;
  /** Applied longitudinal acceleration from drive/brake for chassis squat/dive (vx/s²). */
  readonly pitchAccel: number;
  /** Driver steering input in `[-1, 1]` (used only for settled tipped self-righting). */
  readonly steerInput: number;
  /** Optional handbrake demand in `[0, 1]`. */
  readonly handbrake: number;
  /** Optional target yaw rate in rad/s (`+` right) for differential skid-steer belt turning. */
  readonly skidYawRateTarget?: number | undefined;
}

export interface SuspensionStepResult {
  /** World-space horizontal displacement X accumulated across the step. */
  dx: number;
  /** World-space horizontal displacement Z accumulated across the step. */
  dz: number;
  /** Change in heading accumulated across the step (radians). */
  dHeading: number;
  /** Signed forward speed along horizontal chassis heading (voxels/s). */
  forwardSpeed: number;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

function normalizedWheelLoad(force: number, gravity: number): number {
  if (force <= 0 || gravity <= 0) {
    return 0;
  }
  const unloadScale = Math.min(1, force / (gravity * 0.35));
  return Math.max(0, 1 + (force - gravity) / REFERENCE_GRAVITY) * unloadScale;
}

/** Build unit quaternion for Euler `Ry(-heading) * Rz(pitch) * Rx(-bank)` ("YZX" order). */
export function eulerToBuggyQuat(
  heading: number,
  pitch: number,
  bank: number,
  out: { qx: number; qy: number; qz: number; qw: number },
): void {
  const cy = Math.cos(-heading * 0.5);
  const sy = Math.sin(-heading * 0.5);
  const cz = Math.cos(pitch * 0.5);
  const sz = Math.sin(pitch * 0.5);
  const cx = Math.cos(-bank * 0.5);
  const sx = Math.sin(-bank * 0.5);
  // q = qY * qZ * qX
  const yzX = -sy * sz;
  const yzY = sy * cz;
  const yzZ = cy * sz;
  const yzW = cy * cz;
  out.qx = yzW * sx + yzX * cx;
  out.qy = yzY * cx + yzZ * sx;
  out.qz = yzZ * cx - yzY * sx;
  out.qw = yzW * cx - yzX * sx;
  normalizeQuaternion(out.qx, out.qy, out.qz, out.qw, out);
}

/** Angular spring at the antenna base, in chassis-local radians. */
class WhipJoint {
  angle = 0;
  private velocity = 0;

  get isSettled(): boolean {
    return Math.abs(this.angle) < 1e-4 && Math.abs(this.velocity) < 1e-3;
  }

  step(force: number, dt: number): void {
    this.velocity += (force - 92 * this.angle - 4.5 * this.velocity) * dt;
    this.angle = clamp(this.angle + this.velocity * dt, -0.75, 0.75);
  }
}

/**
 * Unified 3D rigid-body chassis and four-wheel suspension/tire physics solver.
 * Integrates true 3D CG velocity `(vx, vy, vz)`, 3D angular velocity `(wx, wy, wz)`,
 * unit orientation quaternion, grip-limited lateral tire forces, and impulse-based
 * roll-cage/hull terrain collisions with Coulomb friction.
 */
export class BuggySuspension {
  readonly antennaForward = new WhipJoint();
  readonly antennaRight = new WhipJoint();
  /** Normalized share of static vehicle weight currently carried by underbody contact in `[0, 1]`. */
  bellyLoad = 0;
  /** Normalized share of static vehicle weight currently carried by roll-cage/hull contact in `[0, 1]`. */
  hullLoad = 0;
  /** Normalized share of static vehicle weight currently carried by auxiliary hydraulic contacts (e.g. loader scoop) in `[0, 1]`. */
  auxLoad = 0;
  /** Optional downward overburden / cargo weight applied at a chassis-local point (multiples of `MASS * gravity`). */
  readonly auxDownLoad = {
    localX: 0,
    localY: 0,
    localZ: 0,
    weightRatio: 0,
  };
  /** Optional auxiliary rigid-body ground contacts (e.g. skid-steer front scoop cutting edge). */
  readonly auxContacts: readonly [AuxGroundContact, AuxGroundContact] = [
    {
      localX: 0,
      localY: 0,
      localZ: 0,
      groundY: Number.NEGATIVE_INFINITY,
      active: false,
      stiffnessScale: 2.2,
      friction: 0.35,
    },
    {
      localX: 0,
      localY: 0,
      localZ: 0,
      groundY: Number.NEGATIVE_INFINITY,
      active: false,
      stiffnessScale: 2.2,
      friction: 0.35,
    },
  ];

  /** World-space CG linear velocity in voxels/s. */
  vx = 0;
  vy = 0;
  vz = 0;
  /** World-space angular velocity in rad/s. */
  wx = 0;
  wy = 0;
  wz = 0;
  /** Unit chassis orientation quaternion (`Ry(-heading) * Rz(pitch) * Rx(-bank)`). */
  qx = 0;
  qy = 0;
  qz = 0;
  qw = 1;

  private rideHeight = 0;
  private halfWheelbase = 25;
  private halfTrack = 16.6667;
  private invInertiaX = INV_INERTIA_X;
  private invInertiaY = INV_INERTIA_Y;
  private invInertiaZ = INV_INERTIA_Z;
  private lastHeading = 0;
  private selfRighting = false;

  // Zero-allocation scratch vectors updated on every substep.
  private readonly fwd = { x: 1, y: 0, z: 0 };
  private readonly up = { x: 0, y: 1, z: 0 };
  private readonly right = { x: 0, y: 0, z: 1 };
  private readonly tmpVec = { x: 0, y: 0, z: 0 };
  private readonly wheelNormalForce = new Float32Array(4);
  private readonly wheelRx = new Float32Array(4);
  private readonly wheelRy = new Float32Array(4);
  private readonly wheelRz = new Float32Array(4);
  private readonly wheelComp = new Float32Array(4);
  private readonly wheelBumpPen = new Float32Array(4);
  private readonly stepOut: SuspensionStepResult = {
    dx: 0,
    dz: 0,
    dHeading: 0,
    forwardSpeed: 0,
  };

  /** Current world-space chassis up Y component (`cos(pitch) * cos(bank)`). */
  get upY(): number {
    return this.up.y;
  }

  /** Current world-space chassis forward Y component (`sin(pitch)`). */
  get forwardY(): number {
    return this.fwd.y;
  }

  /** Current front-axle vertical pitch rise in voxels (`halfWheelbase * fwd.y`). */
  get pitchRise(): number {
    return this.halfWheelbase * this.fwd.y;
  }

  /** Refresh cached basis vectors `(fwd, up, right)` from the current quaternion. */
  private refreshBasis(): void {
    rotateVectorByQuaternion(this.qx, this.qy, this.qz, this.qw, 1, 0, 0, this.fwd);
    rotateVectorByQuaternion(this.qx, this.qy, this.qz, this.qw, 0, 1, 0, this.up);
    rotateVectorByQuaternion(this.qx, this.qy, this.qz, this.qw, 0, 0, 1, this.right);
  }

  /** Sync quaternion & horizontal velocity when external code sets heading or forward speed directly. */
  setForwardSpeed(speed: number, heading: number): void {
    const cosH = Math.cos(heading);
    const sinH = Math.sin(heading);
    this.vx = speed * cosH;
    this.vz = speed * sinH;
    if (speed === 0) {
      this.wy = 0;
    }
  }

  /** Project world horizontal velocity onto the given axis (e.g. after wall sliding/blocking). */
  projectHorizontalVelocity(axisX: number, axisZ: number): void {
    const dot = this.vx * axisX + this.vz * axisZ;
    this.vx = dot * axisX;
    this.vz = dot * axisZ;
  }

  /** Zero horizontal velocity (e.g. dead stop on solid wall impact). */
  stopHorizontalVelocity(): void {
    this.vx = 0;
    this.vz = 0;
    this.wy = 0;
  }

  /**
   * Vertical offset of a wheel's rest contact bottom relative to `chassis.y - rideHeight`.
   * Matches `fwd.y * forward + right.y * wheel.right + rideHeight * (1 - up.y)`.
   */
  mountRise(wheel: BuggyWheel): number {
    return (
      wheel.forward * this.fwd.y + wheel.right * this.right.y + this.rideHeight * (1 - this.up.y)
    );
  }

  /** Vertical chassis plane offset at normalized `(forward, right)` coordinates in `[-1, 1]`. */
  planeRise(forwardNorm: number, rightNorm: number): number {
    return (
      forwardNorm * this.halfWheelbase * this.fwd.y + rightNorm * this.halfTrack * this.right.y
    );
  }

  /** Transform chassis-local point `(lx, ly, lz)` into world offset from chassis origin. */
  rotateLocalToWorld(
    lx: number,
    ly: number,
    lz: number,
    out: { x: number; y: number; z: number },
  ): void {
    out.x = this.fwd.x * lx + this.up.x * ly + this.right.x * lz;
    out.y = this.fwd.y * lx + this.up.y * ly + this.right.y * lz;
    out.z = this.fwd.z * lx + this.up.z * ly + this.right.z * lz;
  }

  /** Sync per-vehicle roll/pitch rotational inertia from `buggy.spec.rollPitchInertiaScale`. */
  private syncInertia(buggy: Buggy): void {
    const scale = Math.max(0.25, buggy.spec.rollPitchInertiaScale);
    this.invInertiaX = INV_INERTIA_X / scale;
    this.invInertiaY = INV_INERTIA_Y;
    this.invInertiaZ = INV_INERTIA_Z / scale;
  }

  /** Spawn at rest on the supporting plane, including previously cut ruts. */
  place(buggy: Buggy, rideHeight: number): void {
    this.syncInertia(buggy);
    this.rideHeight = rideHeight;
    this.halfWheelbase = Math.abs(buggy.wheels[0].forward) || 25;
    this.halfTrack = Math.abs(buggy.wheels[1].right) || 16.6667;
    this.vx = 0;
    this.vy = 0;
    this.vz = 0;
    this.wx = 0;
    this.wy = 0;
    this.wz = 0;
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
    let pitch = 0;
    let bank = 0;
    if (count === 4) {
      const nose = clamp((fl.y + fr.y - rl.y - rr.y) / 4, -MAX_PITCH_RISE, MAX_PITCH_RISE);
      pitch = Math.atan2(nose, this.halfWheelbase);
      bank = Math.atan2((fr.y + rr.y - fl.y - rl.y) / 4, this.halfTrack);
    }
    eulerToBuggyQuat(buggy.chassis.heading, pitch, bank, this);
    this.refreshBasis();
    this.lastHeading = buggy.chassis.heading;

    if (buggy.underbodyContact >= 0.5 && buggy.underbodyFloor > buggy.chassis.y) {
      buggy.chassis.y = buggy.underbodyFloor;
      const gravity = SUSPENSION_GRAVITY * buggy.tuning.gravity;
      const k = buggy.tuning.stiffness * 110 * buggy.spec.springScale;
      let lift = 0;
      for (const wheel of buggy.wheels) {
        if (!wheel.grounded) continue;
        const rest = wheel.contact.contactY + rideHeight - this.mountRise(wheel);
        const force = Math.max(0, gravity + k * (rest - buggy.chassis.y));
        wheel.load = normalizedWheelLoad(force, gravity);
        lift += force;
      }
      this.bellyLoad = clamp(1 - lift / (MASS * gravity), 0, 1);
    } else {
      this.bellyLoad = 0;
    }
    this.hullLoad = 0;
    this.selfRighting = false;
    this.pose(buggy);
  }

  /** Apply world-space angular impulse `(jx, jy, jz)` through the rotated 3D inverse inertia tensor. */
  private applyAngularImpulse(tx: number, ty: number, tz: number): void {
    const lx = (tx * this.fwd.x + ty * this.fwd.y + tz * this.fwd.z) * this.invInertiaX;
    const ly = (tx * this.up.x + ty * this.up.y + tz * this.up.z) * this.invInertiaY;
    const lz = (tx * this.right.x + ty * this.right.y + tz * this.right.z) * this.invInertiaZ;
    this.wx += this.fwd.x * lx + this.up.x * ly + this.right.x * lz;
    this.wy += this.fwd.y * lx + this.up.y * ly + this.right.y * lz;
    this.wz += this.fwd.z * lx + this.up.z * ly + this.right.z * lz;
  }

  /** Compute `dot(v, I_world^-1 * v)` for effective mass calculations (zero allocation). */
  private invInertiaQuadratic(vx: number, vy: number, vz: number): number {
    const lx = vx * this.fwd.x + vy * this.fwd.y + vz * this.fwd.z;
    const ly = vx * this.up.x + vy * this.up.y + vz * this.up.z;
    const lz = vx * this.right.x + vy * this.right.y + vz * this.right.z;
    return lx * lx * this.invInertiaX + ly * ly * this.invInertiaY + lz * lz * this.invInertiaZ;
  }

  /** Extract horizontal forward unit vector `(cosH, sinH)` cleanly even when pitched/rolled. */
  private readHeading(fallbackHeading: number): number {
    const horizLen = Math.hypot(this.fwd.x, this.fwd.z);
    if (horizLen > 1e-4) {
      return Math.atan2(this.fwd.z, this.fwd.x);
    }
    return fallbackHeading;
  }

  step(buggy: Buggy, input: SuspensionStepInput, dt: number): SuspensionStepResult {
    this.syncInertia(buggy);
    const { chassis, tuning, underbodyFloor, underbodyContact, hullGroundY } = buggy;
    this.rideHeight = input.rideHeight;
    this.halfWheelbase = Math.abs(buggy.wheels[0].forward) || 25;
    this.halfTrack = Math.abs(buggy.wheels[1].right) || 16.6667;

    // Resync quaternion if external caller mutated heading/pitch/bank directly.
    this.refreshBasis();
    const curHeading = this.readHeading(this.lastHeading);
    if (Math.abs(chassis.heading - curHeading) > 1e-5) {
      eulerToBuggyQuat(chassis.heading, chassis.pitch, chassis.bank, this);
      this.refreshBasis();
    }

    const gravity = SUSPENSION_GRAVITY * tuning.gravity;
    const gravityRatio = gravity / REFERENCE_GRAVITY;
    const k = tuning.stiffness * 110 * buggy.spec.springScale;
    const damping = 2 * Math.sqrt(k) * tuning.damping * buggy.spec.dampingScale;
    const steps = Math.max(1, Math.ceil(dt * 180));
    const h = dt / steps;

    let totalDx = 0;
    let totalDz = 0;
    const startHeading = this.readHeading(chassis.heading);
    let lastBellyLoad = 0;
    let lastHullLoad = 0;
    let lastAuxLoad = 0;

    // Track CG vertical position smoothly through the substeps.
    let cgY = chassis.y + this.up.y * CG_LOCAL_Y;

    for (let s = 0; s < steps; s += 1) {
      const heading = this.readHeading(this.lastHeading);
      this.lastHeading = heading;
      const cosH = Math.cos(heading);
      const sinH = Math.sin(heading);

      // 1. Longitudinal drive/braking acceleration along horizontal heading (applied before lateral
      //    tire impulses; vertical gravity is integrated with wheel lift in step 2 so static rest is exact).
      if (input.longitudinalAccel !== 0) {
        const prevForward = this.vx * cosH + this.vz * sinH;
        const nextForward = prevForward + input.longitudinalAccel * h;
        const deltaForward = nextForward - prevForward;
        this.vx += deltaForward * cosH;
        this.vz += deltaForward * sinH;
      }

      // 2. Four-wheel suspension spring/damper forces (accumulated symmetrically from the
      //    same velocity snapshot so straight driving never introduces left/right asymmetry).
      let groundedCount = 0;
      let compSum = 0;
      let frontCompSum = 0;
      let frontCount = 0;
      let rearCompSum = 0;
      let rearCount = 0;
      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        if (!wheel?.grounded) {
          this.wheelNormalForce[i] = 0;
          this.wheelComp[i] = 0;
          continue;
        }
        groundedCount += 1;
        const restY =
          cgY -
          this.up.y * CG_LOCAL_Y +
          wheel.forward * this.fwd.y +
          wheel.right * this.right.y -
          this.rideHeight * this.up.y;
        const comp = wheel.contact.contactY - restY;
        this.wheelComp[i] = comp;
        compSum += comp;
        if (i < 2) {
          frontCompSum += comp;
          frontCount += 1;
        } else {
          rearCompSum += comp;
          rearCount += 1;
        }
      }
      const meanComp = groundedCount > 0 ? compSum / groundedCount : 0;
      const frontAvg = frontCount > 0 ? frontCompSum / frontCount : meanComp;
      const rearAvg = rearCount > 0 ? rearCompSum / rearCount : meanComp;

      // Bank angle for smooth outer-tread contact shift as tire leans.
      const bank = Math.atan2(this.right.y, this.up.y);
      const absBank = Math.abs(bank);
      const treadShift =
        absBank > 0.05
          ? -Math.sign(bank) * smoothstep(0.05, 0.55, absBank) * TREAD_EDGE_MAX_SHIFT
          : 0;

      let totalWheelLift = 0;
      let springJy = 0;
      let springTx = 0;
      let springTz = 0;
      let totalLatAccel = 0;

      const localWxPre = this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z;
      const localWzPre = this.wx * this.right.x + this.wy * this.right.y + this.wz * this.right.z;
      // Pitch-plane up vector perpendicular to `fwd`: matches chassis `up` identically when unbanked
      // (so driving up/down slopes injects zero fake damper load), without falsely coupling sideways
      // drift velocity into vertical heave during banked turns.
      const fwdHoriz = Math.hypot(this.fwd.x, this.fwd.z);
      const vCgUp =
        fwdHoriz > 1e-4
          ? this.vy * fwdHoriz -
            (this.vx * this.fwd.x + this.vz * this.fwd.z) * (this.fwd.y / fwdHoriz)
          : this.vx * this.up.x + this.vy * this.up.y + this.vz * this.up.z;
      // Smoothly taper tread spring support onto sidewall/hull contact as tilt approaches 72°.
      const treadSupportScale = smoothstep(
        ROLL_WHEEL_GROUND_MIN_COS,
        TREAD_SUPPORT_FULL_UP_Y,
        this.up.y,
      );

      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        if (!wheel?.grounded) continue;
        const comp = this.wheelComp[i] ?? 0;
        // Keep full heave & pitch stiffness while softening only left-right roll differential
        // to match the inboard coilover geometry (~0.65 * halfTrack).
        const axleAvg = i < 2 ? frontAvg : rearAvg;
        const rollDiff = comp - axleAvg;
        const effComp = clamp(axleAvg + rollDiff * ROLL_SPRING_RATIO, -MAX_DROOP, MAX_BUMP);

        // Contact point relative to CG in world space.
        const localContactZ = wheel.right + treadShift;
        const localContactY = -(this.rideHeight - clamp(comp, -MAX_DROOP, MAX_BUMP));
        this.rotateLocalToWorld(
          wheel.forward,
          localContactY - CG_LOCAL_Y,
          localContactZ,
          this.tmpVec,
        );
        const rx = this.tmpVec.x;
        const ry = this.tmpVec.y;
        const rz = this.tmpVec.z;
        this.wheelRx[i] = rx;
        this.wheelRy[i] = ry;
        this.wheelRz[i] = rz;

        // Heading-invariant strut velocity: heave/pitch along chassis `up`, paired with the
        // true world +Y roll moment arm `(-rz, 0, rx) · fwd` so banking never pumps upward
        // damper energy into `vy` and catapults the vehicle into the air.
        const vHeavePitch = vCgUp + localWzPre * wheel.forward;
        const armRoll = -rz * this.fwd.x + rx * this.fwd.z;
        const vRoll = localWxPre * armRoll;
        const vContactY = vHeavePitch + vRoll * ROLL_DAMPING_RATIO;
        const loose = wheel.contact.looseFraction;
        // Loose granular sand cushions positive bump compression deeply and dissipates downward
        // impact energy instead of rebounding sharply like packed dirt or stone.
        const sandStiffnessScale =
          loose > 0 ? (effComp > 0 ? 1 - loose * 0.14 : 1 - loose * 0.04) : 1;
        const sandDampScale = loose > 0 ? (vContactY < 0 ? 1 + loose * 0.14 : 1 + loose * 0.05) : 1;
        const bumpBlend = vContactY < 0 ? clamp(-vContactY / FAST_BUMP_VELOCITY, 0, 1) : 0;
        const bypassReduction = bumpBlend * (1 - FAST_BUMP_DAMPING_SCALE) * (1 - loose * 0.4);
        const wheelDamp = damping * (1 - bypassReduction) * sandDampScale;
        const force =
          Math.max(0, gravity + k * sandStiffnessScale * effComp - wheelDamp * vContactY) *
          treadSupportScale;
        this.wheelNormalForce[i] = force;
        wheel.load = normalizedWheelLoad(force, gravity);
        totalWheelLift += force;

        // Accumulate vertical spring impulse symmetrically: r x (0, jn, 0) = (-rz * jn, 0, rx * jn).
        const jSpring = force * h;
        springJy += jSpring;
        springTx += -rz * jSpring;
        springTz += rx * jSpring;
      }

      this.vy += springJy * INV_MASS - gravity * h;
      if (springTx !== 0 || springTz !== 0) {
        this.applyAngularImpulse(springTx, 0, springTz);
      }

      // One-sided velocity bump-stop impulse ONLY if compressed past MAX_BUMP: cancels closing
      // velocity strictly along the chassis strut `up` axis symmetrically across active corners so
      // riding parallel to steep downhill slopes (`v · up ≈ 0`) never fires a false vertical impulse.
      const stopChassisY = cgY - this.up.y * CG_LOCAL_Y;
      const localWxNow = this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z;
      const localWzNow = this.wx * this.right.x + this.wy * this.right.y + this.wz * this.right.z;
      const vCgUpStop = this.vx * this.up.x + this.vy * this.up.y + this.vz * this.up.z;
      let activeStopCount = 0;
      const invUpYStop = 1 / Math.max(0.25, this.up.y);
      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        if (!wheel?.grounded) {
          this.wheelBumpPen[i] = 0;
          continue;
        }
        const maxLocalHubY = -(this.rideHeight - wheel.radius) + MAX_BUMP;
        const localHubY =
          (wheel.x - buggy.chassis.x) * this.up.x +
          (wheel.contact.contactY + wheel.radius - stopChassisY) * this.up.y +
          (wheel.z - buggy.chassis.z) * this.up.z;
        const bumpPen = Math.max(
          (this.wheelComp[i] ?? 0) - MAX_BUMP,
          (localHubY - maxLocalHubY) * invUpYStop,
        );
        this.wheelBumpPen[i] = bumpPen;
        if (bumpPen > 0) activeStopCount += 1;
      }
      if (activeStopCount > 0 && treadSupportScale > 0) {
        const stopShare = 1 / activeStopCount;
        let stopJ = 0;
        let stopLocalTx = 0;
        let stopLocalTz = 0;
        for (let i = 0; i < 4; i += 1) {
          const bumpPen = this.wheelBumpPen[i] ?? 0;
          if (bumpPen <= 0) continue;
          const wheel = buggy.wheels[i];
          if (!wheel) continue;
          const vCloseUp = vCgUpStop + localWzNow * wheel.forward - localWxNow * wheel.right;
          const invMassUp =
            INV_MASS +
            wheel.right * wheel.right * this.invInertiaX +
            wheel.forward * wheel.forward * this.invInertiaZ;
          const jStop = Math.max(0, -vCloseUp / invMassUp) * treadSupportScale * stopShare;
          if (jStop > 0) {
            stopJ += jStop;
            stopLocalTx += -wheel.right * jStop;
            stopLocalTz += wheel.forward * jStop;
          }
        }
        if (stopJ > 0) {
          this.vx += stopJ * INV_MASS * this.up.x;
          this.vy += stopJ * INV_MASS * this.up.y;
          this.vz += stopJ * INV_MASS * this.up.z;
          const dLocalWx = stopLocalTx * this.invInertiaX;
          const dLocalWz = stopLocalTz * this.invInertiaZ;
          this.wx += this.fwd.x * dLocalWx + this.right.x * dLocalWz;
          this.wy += this.fwd.y * dLocalWx + this.right.y * dLocalWz;
          this.wz += this.fwd.z * dLocalWx + this.right.z * dLocalWz;
        }
      }

      // 3. Real grip-limited lateral tire friction forces (accumulated symmetrically from the
      //    same velocity snapshot so straight driving stays dead-straight with zero drift).
      const baseCompliance = clamp(TIRE_CORNERING_RATE * h, 0, 0.85);
      const sidewallGripScale = smoothstep(
        ROLL_WHEEL_GROUND_MIN_COS,
        TREAD_GRIP_FULL_UP_Y,
        this.up.y,
      );
      const localWxLat = this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z;
      const localWyLat = this.wx * this.up.x + this.wy * this.up.y + this.wz * this.up.z;
      const cgFwdVel = this.vx * cosH + this.vz * sinH;
      const cgRightVel = this.vx * -sinH + this.vz * cosH;
      // Count locked sliding tires at reduced Jacobi share so handbrake turns sharpen front bite,
      // while counting airborne/unloaded wheels at full share so lifting wheels never flips a
      // stiffness switch onto the remaining grounded tires.
      let latWheelShare = 0;
      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        latWheelShare +=
          wheel?.locked && input.skidYawRateTarget === undefined ? HANDBRAKE_KINETIC_MU_SCALE : 1;
      }
      const latMassShare = Math.max(1, latWheelShare * 0.5);
      let latJx = 0;
      let latJz = 0;
      let latTx = 0;
      let latTy = 0;
      let latTz = 0;
      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        const fNormal = this.wheelNormalForce[i] ?? 0;
        if (!wheel?.grounded || fNormal <= 0 || sidewallGripScale <= 0) continue;

        const rx = this.wheelRx[i] ?? 0;
        const ry = this.wheelRy[i] ?? 0;
        const rz = this.wheelRz[i] ?? 0;

        const wheelHeading = heading + wheel.steering;
        const tRightX = -Math.sin(wheelHeading);
        const tRightZ = Math.cos(wheelHeading);

        // Effective inverse mass along lateral direction t = (tRightX, 0, tRightZ), including
        // full 3D roll/pitch inertia `(rcX, rcY, rcZ)` so lateral forces never inject excess roll.
        // r x t = (ry * tRightZ, rz * tRightX - rx * tRightZ, -ry * tRightX)
        const rcX = ry * tRightZ;
        const rcY = rz * tRightX - rx * tRightZ;
        const rcZ = -ry * tRightX;

        // Tire contact-patch lateral velocity from CG horizontal velocity, chassis-local yaw
        // about `up`, and 3D roll/pitch motion at the contact patch (`w_rp · (r × t)`).
        // During differential skid-turning, relax yaw-resisting scrub so opposing belts can pivot cleanly.
        const skidYawScale =
          input.skidYawRateTarget !== undefined && Math.abs(input.skidYawRateTarget) > 0.05
            ? 0.2
            : 1;
        const patchFwd = cgFwdVel + localWyLat * wheel.right * skidYawScale;
        const patchRight = cgRightVel - localWyLat * wheel.forward * skidYawScale;
        const vLatBase =
          patchFwd * -Math.sin(wheel.steering) + patchRight * Math.cos(wheel.steering);
        // Suspension links keep contact patches planted during small upright body roll; once
        // the chassis leans hard onto the outer tires, full rigid-body roll motion relieves
        // tire lateral slip so leaning never pumps runaway barrel-roll torque.
        const rollRelief = smoothstep(0.06, 0.28, absBank);
        const vLatRoll =
          rollRelief > 0
            ? localWxLat * (this.fwd.x * rcX + this.fwd.y * rcY + this.fwd.z * rcZ) * rollRelief
            : 0;
        const vLatWithRoll = vLatBase + vLatRoll;
        const vLatPatch = Math.sign(vLatWithRoll) === Math.sign(vLatBase) ? vLatWithRoll : 0;
        const invMassLat = (INV_MASS + this.invInertiaQuadratic(rcX, rcY, rcZ)) * latMassShare;

        const tireGrip = wheel.grip * tuning.friction * sidewallGripScale;
        const isRear = i >= 2;
        const lockedSlide = wheel.locked && input.skidYawRateTarget === undefined;
        // Braking weight transfer loads the front tires, sharpening turn-in bite.
        const loadRatio = fNormal / Math.max(1, gravity);
        const loadCompliance = clamp(loadRatio, 0.35, 1.85);
        // Pneumatic tire load sensitivity: linear grip through normal cornering & braking weight
        // transfer (<= 3.0g), tapering smoothly on extreme jump-landing compression spikes.
        const effectiveNormal =
          loadRatio <= 3.0
            ? fNormal
            : gravity * (3.0 + (loadRatio - 3.0) / (1 + 0.6 * (loadRatio - 3.0)));
        let maxLatImpulse: number;
        let rawLatImpulse: number;
        const sandCorneringScale = 1 - wheel.contact.looseFraction * 0.32;
        if (lockedSlide) {
          // Real Coulomb friction circle for a locked sliding tire:
          // - At high forward speed, longitudinal braking consumes most of the friction circle so
          //   the rear naturally steps out into a rally handbrake turn.
          // - As the car rotates sideways and forward speed drops, full kinetic sliding friction
          //   shifts into the lateral/yaw direction, arresting sideways slide and spin with real weight.
          const vSlip = Math.hypot(patchFwd, patchRight);
          const latFrictionShare = vSlip > 1e-4 ? clamp(Math.abs(vLatPatch) / vSlip, 0, 1) : 1;
          const kineticMu = TIRE_LATERAL_MU * HANDBRAKE_KINETIC_MU_SCALE;
          maxLatImpulse = effectiveNormal * h * tireGrip * kineticMu * latFrictionShare;
          rawLatImpulse =
            (-vLatPatch * baseCompliance * loadCompliance * sandCorneringScale) / invMassLat;
        } else {
          const rollBias =
            isRear && input.skidYawRateTarget === undefined ? REAR_ROLLING_LAT_BIAS : 1;
          maxLatImpulse = effectiveNormal * h * tireGrip * TIRE_LATERAL_MU * rollBias;
          rawLatImpulse =
            (-vLatPatch * baseCompliance * loadCompliance * rollBias * sandCorneringScale) /
            invMassLat;
        }
        const jLat = clamp(rawLatImpulse, -maxLatImpulse, maxLatImpulse);

        if (jLat !== 0) {
          latJx += jLat * tRightX;
          latJz += jLat * tRightZ;
          latTx += rcX * jLat;
          latTy += rcY * jLat;
          latTz += rcZ * jLat;
          totalLatAccel += (jLat / (MASS * h)) * (tRightX * -sinH + tRightZ * cosH);
        }
      }
      if (latJx !== 0 || latJz !== 0) {
        this.vx += latJx * INV_MASS;
        this.vz += latJz * INV_MASS;
        this.applyAngularImpulse(latTx, latTy, latTz);
      }

      // Differential skid-steer yaw drive (counter-rotating tracks pivot cleanly in place or on the move).
      if (input.skidYawRateTarget !== undefined && groundedCount >= 2 && this.up.y > 0.5) {
        const curLocalWy = this.wx * this.up.x + this.wy * this.up.y + this.wz * this.up.z;
        // Note: right-hand rule around +Y means positive `heading` increase corresponds to negative `wy`.
        const desiredLocalWy = -input.skidYawRateTarget;
        const yawErr = desiredLocalWy - curLocalWy;
        const yawRateLimit = (Math.abs(desiredLocalWy) > Math.abs(curLocalWy) ? 10 : 14) * h;
        const dYaw = clamp(yawErr, -yawRateLimit, yawRateLimit) * (groundedCount / 4);
        this.wx += this.up.x * dYaw;
        this.wy += this.up.y * dYaw;
        this.wz += this.up.z * dYaw;
      }

      // 4. Longitudinal squat/dive pitch torque (acceleration squats rear, braking dives nose).
      //    Always act about true chassis `right` through the 3D inertia tensor with no angle switches.
      if (input.pitchAccel !== 0 && groundedCount > 0) {
        const pitchTorqueLocalZ =
          0.95 * gravityRatio * input.pitchAccel * this.halfWheelbase * MASS;
        const jPitch = pitchTorqueLocalZ * h;
        this.applyAngularImpulse(
          this.right.x * jPitch,
          this.right.y * jPitch,
          this.right.z * jPitch,
        );
      }

      // 5. Underbody belly support when high-centered upright.
      //    Light or narrow grazes on soft soil fail in bearing shear rather than holding up the
      //    entire vehicle, while broad crowns across deep ruts or hard stone firmly support the
      //    chassis and unload tires.
      let bellyForce = 0;
      const bodyYNow = cgY - this.up.y * CG_LOCAL_Y;
      const bellyHardness = clamp(buggy.underbodyHardness, 0, 1);
      const horizSpeedNow = Math.hypot(this.vx, this.vz);
      const softSpeedYield =
        bellyHardness < 0.9 ? 1 / (1 + horizSpeedNow * 0.014 * (1 - bellyHardness)) : 1;
      const hardBearing = smoothstep(0.5, 0.85, bellyHardness);
      const softAreaStrength = smoothstep(0.18, 0.72, underbodyContact);
      const areaBearingScale = softAreaStrength + (1 - softAreaStrength) * hardBearing;
      if (underbodyContact > 0 && bodyYNow < underbodyFloor && this.up.y > 0.35) {
        const penetration = underbodyFloor - bodyYNow;
        const engage = smoothstep(0, 1.35, penetration) * (0.45 + 0.55 * underbodyContact);
        const hardnessScale =
          bellyHardness < 0.15 ? 0.22 + (0.27 / 0.15) * bellyHardness : 0.4 + 0.6 * bellyHardness;
        bellyForce = Math.max(
          0,
          MASS *
            underbodyContact *
            gravityRatio *
            hardnessScale *
            areaBearingScale *
            softSpeedYield *
            engage *
            (k * 2.2 * penetration - damping * 1.2 * this.vy),
        );
        this.vy += bellyForce * INV_MASS * h;
      }
      if (underbodyContact >= 0.5 && this.up.y > 0.35) {
        const softCrestSink =
          (1 - hardBearing) * (1 - smoothstep(0.5, 0.8, underbodyContact)) * 2.5;
        const sinkAllowance =
          MAX_BELLY_SINK + softCrestSink + (1 - bellyHardness) * clamp(horizSpeedNow / 40, 0, 1.5);
        const bellyStop = underbodyFloor - sinkAllowance;
        if (bodyYNow < bellyStop) {
          cgY = bellyStop + this.up.y * CG_LOCAL_Y;
          this.vy = Math.max(0, this.vy);
          bellyForce = Math.max(
            bellyForce,
            Math.max(0, MASS * gravity - totalWheelLift) * areaBearingScale * softSpeedYield,
          );
        }
      }
      lastBellyLoad = clamp(bellyForce / (MASS * gravity), 0, 1);

      // 5.4 Downward overburden / cargo weight applied at an articulated attachment (e.g. dirt
      //     resting on top of a buried skid-steer bucket anchors the front tracks firmly down).
      if (this.auxDownLoad.weightRatio > 1e-4) {
        this.rotateLocalToWorld(
          this.auxDownLoad.localX,
          this.auxDownLoad.localY - CG_LOCAL_Y,
          this.auxDownLoad.localZ,
          this.tmpVec,
        );
        const jDown = -clamp(this.auxDownLoad.weightRatio, 0, 0.8) * MASS * gravity * h;
        this.vy += jDown * INV_MASS;
        this.applyAngularImpulse(-this.tmpVec.z * jDown, 0, this.tmpVec.x * jDown);
      }

      // 5.5 Effective-mass sequential impulse solver for auxiliary hydraulic ground contacts
      //     (e.g. skid-steer loader scoop pressing against ground or an elevated ramp to lift the
      //     front nose smoothly with zero explicit-Euler chatter or positional teleportation).
      let auxImpulseSum = 0;
      const [aux0, aux1] = this.auxContacts;
      const hasActiveAux =
        (aux0.active && aux0.stiffnessScale > 0 && Number.isFinite(aux0.groundY)) ||
        (aux1.active && aux1.stiffnessScale > 0 && Number.isFinite(aux1.groundY));
      if (hasActiveAux) {
        for (let iter = 0; iter < 3; iter += 1) {
          let iterImpulse = 0;
          for (let a = 0; a < this.auxContacts.length; a += 1) {
            const pt = this.auxContacts[a];
            if (!pt?.active || pt.stiffnessScale <= 0 || !Number.isFinite(pt.groundY)) continue;
            this.rotateLocalToWorld(pt.localX, pt.localY - CG_LOCAL_Y, pt.localZ, this.tmpVec);
            const rx = this.tmpVec.x;
            const ry = this.tmpVec.y;
            const rz = this.tmpVec.z;
            const pen = pt.groundY - (cgY + ry);
            if (pen <= 0) continue;
            const vPy = this.vy + (this.wz * rx - this.wx * rz);
            const invMassN = INV_MASS + this.invInertiaQuadratic(-rz, 0, rx);
            const compliance = clamp(pt.stiffnessScale, 0, 1);
            const bias = Math.min(pen * 14 * compliance, 22 * compliance);
            const jn = Math.max(0, (bias - vPy) / invMassN) * compliance;
            if (jn <= 0) continue;
            iterImpulse += jn;
            auxImpulseSum += jn;
            this.vy += jn * INV_MASS;
            this.applyAngularImpulse(-rz * jn, 0, rx * jn);
          }
          if (iterImpulse === 0) break;
        }
      }
      lastAuxLoad = auxImpulseSum > 0 ? clamp(auxImpulseSum / (MASS * gravity * h), 0, 1) : 0;

      // 6. Continuous 3D rigid-body roll-cage / chassis / tire-sidewall impulse solver with Coulomb
      //    friction (always active with smooth sidewall normal gating — never snaps on mid-roll).
      const hullPoints = buggy.hullPoints;
      let hullImpulseSum = 0;
      for (let iter = 0; iter < HULL_SOLVER_ITERATIONS; iter += 1) {
        let iterImpulse = 0;
        for (let p = 0; p < hullPoints.length; p += 1) {
          const groundY = hullGroundY[p] ?? Number.NEGATIVE_INFINITY;
          if (!Number.isFinite(groundY)) continue;
          const pt = hullPoints[p];
          if (!pt) continue;
          let contactWeight = 1;
          if (pt.sideNormalZ !== 0) {
            const downDot = -pt.sideNormalZ * this.right.y;
            if (downDot <= 0.25) continue;
            contactWeight = smoothstep(0.25, 0.65, downDot);
          }

          this.rotateLocalToWorld(pt.localX, pt.localY - CG_LOCAL_Y, pt.localZ, this.tmpVec);
          const rx = this.tmpVec.x;
          const ry = this.tmpVec.y;
          const rz = this.tmpVec.z;
          const pen = groundY - (cgY + ry);
          if (pen <= 0) continue;

          // Normal impulse along world +Y.
          const vPy = this.vy + (this.wz * rx - this.wx * rz);
          const invMassN = INV_MASS + this.invInertiaQuadratic(-rz, 0, rx);
          const restitution = iter === 0 && -vPy > HULL_BOUNCE_MIN_SPEED ? HULL_RESTITUTION : 0;
          const bias =
            pen > HULL_SLOP ? Math.min(HULL_MAX_BIAS, (HULL_BAUMGARTE * (pen - HULL_SLOP)) / h) : 0;
          const jn = Math.max(0, (-(1 + restitution) * vPy + bias) / invMassN) * contactWeight;
          if (jn <= 0) continue;

          iterImpulse += jn;
          hullImpulseSum += jn;
          this.vy += jn * INV_MASS;
          this.applyAngularImpulse(-rz * jn, 0, rx * jn);

          // Coulomb tangential friction impulse in XZ plane (drives realistic tumbling & yaw spin!).
          const vPx = this.vx + (this.wy * rz - this.wz * ry);
          const vPz = this.vz + (this.wx * ry - this.wy * rx);
          const vTan = Math.hypot(vPx, vPz);
          if (vTan > 1e-4) {
            const tx = vPx / vTan;
            const tz = vPz / vTan;
            const rcX = ry * tz;
            const rcY = rz * tx - rx * tz;
            const rcZ = -ry * tx;
            const invMassT = INV_MASS + this.invInertiaQuadratic(rcX, rcY, rcZ);
            const jt = -Math.min(vTan / invMassT, pt.friction * jn);
            this.vx += jt * tx * INV_MASS;
            this.vz += jt * tz * INV_MASS;
            this.applyAngularImpulse(rcX * jt, rcY * jt, rcZ * jt);
          }
        }
        if (iterImpulse === 0) break;
      }
      lastHullLoad = hullImpulseSum > 0 ? clamp(hullImpulseSum / (MASS * gravity * h), 0, 1) : 0;

      // 7. Smooth aerodynamic & partial-air pitch damping (zero artificial drag when all 4 wheels are planted).
      if (groundedCount < 4 || lastBellyLoad > 0) {
        const localWx = this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z;
        const localWy = this.wx * this.up.x + this.wy * this.up.y + this.wz * this.up.z;
        const localWz = this.wx * this.right.x + this.wy * this.right.y + this.wz * this.right.z;

        const airFraction = (4 - groundedCount) * 0.25;
        const airRollYawDamp = AIR_ANGULAR_DAMPING * airFraction;
        const uprightBlend = smoothstep(0.55, 0.85, this.up.y);
        const airPitchDamp =
          groundedCount === 0
            ? AIR_PITCH_DAMPING
            : groundedCount < 4
              ? PARTIAL_AIR_PITCH_DAMPING * airFraction * uprightBlend
              : 0;
        const bellyDamp = lastBellyLoad * damping * 0.4;
        const rollYawDecay = Math.exp(-(airRollYawDamp + bellyDamp) * h);
        const dWx = localWx * rollYawDecay;
        const dWy = localWy * rollYawDecay;
        const dWz = localWz * Math.exp(-(airPitchDamp + bellyDamp) * h);
        this.wx = this.fwd.x * dWx + this.up.x * dWy + this.right.x * dWz;
        this.wy = this.fwd.y * dWx + this.up.y * dWy + this.right.y * dWz;
        this.wz = this.fwd.z * dWx + this.up.z * dWy + this.right.z * dWz;
      }

      // Gentle self-righting rock latches ONLY once fully settled at rest on side/roof,
      // and releases as soon as the buggy clears the tipping crest or steer is released.
      if (input.steerInput === 0 || this.up.y >= RIGHTING_RELEASE_UP_Y) {
        this.selfRighting = false;
      } else if (
        !this.selfRighting &&
        this.up.y < RIGHTING_LATCH_UP_Y &&
        lastHullLoad > 0.1 &&
        Math.hypot(this.vx, this.vy, this.vz) < RIGHTING_MAX_LINEAR_SPEED &&
        Math.hypot(this.wx, this.wy, this.wz) < RIGHTING_MAX_ANGULAR_SPEED
      ) {
        this.selfRighting = true;
      }
      if (this.selfRighting && (lastHullLoad > 0 || groundedCount > 0)) {
        const localRollRate = this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z;
        const targetRate = input.steerInput * RIGHTING_MAX_ROLL_RATE;
        if (Math.sign(targetRate) * localRollRate < Math.abs(targetRate)) {
          const rockDelta = input.steerInput * RIGHTING_TORQUE_ACCEL * tuning.gravity * h;
          this.wx += this.fwd.x * rockDelta;
          this.wy += this.fwd.y * rockDelta;
          this.wz += this.fwd.z * rockDelta;
        }
      }

      // 8. Integrate CG position and 3D orientation quaternion (with exact small-angle path so
      //    micro-oscillations settle smoothly all the way to zero without deadband freezing).
      cgY += this.vy * h;
      totalDx += this.vx * h;
      totalDz += this.vz * h;
      const wMag = Math.hypot(this.wx, this.wy, this.wz);
      if (wMag * h > 1e-6) {
        integrateQuaternion(this.qx, this.qy, this.qz, this.qw, this.wx, this.wy, this.wz, h, this);
      } else if (wMag > 0) {
        const halfH = 0.5 * h;
        const dqx = this.wx * halfH;
        const dqy = this.wy * halfH;
        const dqz = this.wz * halfH;
        const qx = this.qx;
        const qy = this.qy;
        const qz = this.qz;
        const qw = this.qw;
        normalizeQuaternion(
          qx + dqx * qw + dqy * qz - dqz * qy,
          qy - dqx * qz + dqy * qw + dqz * qx,
          qz + dqx * qy - dqy * qx + dqz * qw,
          qw - dqx * qx - dqy * qy - dqz * qz,
          this,
        );
      }
      this.refreshBasis();
      if (this.up.y > ROLL_WHEEL_GROUND_MIN_COS) {
        cgY = this.projectBumpStops(buggy, cgY, BUMP_STOP_POS_ITERATIONS);
      }

      // Whip antenna reacts to live chassis acceleration & angular velocities.
      const pitchSpeed = this.wx * this.right.x + this.wy * this.right.y + this.wz * this.right.z;
      const rollSpeed = -(this.wx * this.fwd.x + this.wy * this.fwd.y + this.wz * this.fwd.z);
      const fwdSpeedNow = this.vx * cosH + this.vz * sinH;
      this.antennaForward.step(
        -0.4 * input.pitchAccel - 0.22 * fwdSpeedNow - pitchSpeed * this.halfWheelbase,
        h,
      );
      this.antennaRight.step(-0.65 * totalLatAccel - rollSpeed * this.halfTrack, h);
    }

    chassis.y = cgY - this.up.y * CG_LOCAL_Y;
    this.bellyLoad = lastBellyLoad;
    this.hullLoad = lastHullLoad;
    this.auxLoad = lastAuxLoad;
    this.pose(buggy);

    const endHeading = this.readHeading(chassis.heading);
    let dHeading = endHeading - startHeading;
    while (dHeading > Math.PI) dHeading -= Math.PI * 2;
    while (dHeading <= -Math.PI) dHeading += Math.PI * 2;

    const out = this.stepOut;
    out.dx = totalDx;
    out.dz = totalDz;
    out.dHeading = dHeading;
    out.forwardSpeed = this.vx * Math.cos(endHeading) + this.vz * Math.sin(endHeading);
    return out;
  }

  /**
   * Enforce hard mechanical suspension bump stops directly on the chassis pose after horizontal
   * terrain contact updates so wheels and solid axles never clip into the chassis body on steep
   * hill climbs, hard landings, or abrupt bumps.
   */
  enforceBumpStops(buggy: Buggy, rideHeight: number): boolean {
    if (this.up.y <= ROLL_WHEEL_GROUND_MIN_COS) {
      return false;
    }
    this.syncInertia(buggy);
    this.rideHeight = rideHeight;
    let needsProjection = false;
    const baseX = buggy.chassis.x;
    const baseY = buggy.chassis.y;
    const baseZ = buggy.chassis.z;
    for (let i = 0; i < 4; i += 1) {
      const wheel = buggy.wheels[i];
      if (!wheel?.grounded) continue;
      const maxLocalHubY = -(rideHeight - wheel.radius) + MAX_BUMP;
      const localHubY =
        (wheel.x - baseX) * this.up.x +
        (wheel.contact.contactY + wheel.radius - baseY) * this.up.y +
        (wheel.z - baseZ) * this.up.z;
      const restY =
        baseY +
        wheel.forward * this.fwd.y +
        wheel.right * this.right.y -
        this.rideHeight * this.up.y;
      if (localHubY > maxLocalHubY + 1e-4 || wheel.contact.contactY - restY > MAX_BUMP + 1e-4) {
        needsProjection = true;
        break;
      }
    }
    if (!needsProjection) {
      return false;
    }

    let cgY = baseY + this.up.y * CG_LOCAL_Y;
    cgY = this.projectBumpStops(buggy, cgY, BUMP_STOP_POS_ITERATIONS + 1);
    buggy.chassis.y = cgY - this.up.y * CG_LOCAL_Y;
    this.pose(buggy);

    const restBottom = buggy.chassis.y - rideHeight;
    for (let i = 0; i < 4; i += 1) {
      const wheel = buggy.wheels[i];
      if (!wheel?.grounded) continue;
      const mountBottom = restBottom + this.mountRise(wheel);
      wheel.compression = clamp(wheel.contact.contactY - mountBottom, -MAX_DROOP, MAX_BUMP);
    }
    return true;
  }

  /** Split-impulse positional projection keeping every grounded wheel strictly within `MAX_BUMP`. */
  private projectBumpStops(buggy: Buggy, startCgY: number, iterations: number): number {
    let cgY = startCgY;
    const baseX = buggy.chassis.x;
    const baseZ = buggy.chassis.z;
    const localContactY = -(this.rideHeight - MAX_BUMP) - CG_LOCAL_Y;
    const posIters = iterations + 2;
    for (let iter = 0; iter < posIters; iter += 1) {
      let maxPen = 0;
      let activeCount = 0;
      let sumCgY = 0;
      let sumWx = 0;
      let sumWy = 0;
      let sumWz = 0;
      const chassisY = cgY - this.up.y * CG_LOCAL_Y;
      for (let i = 0; i < 4; i += 1) {
        const wheel = buggy.wheels[i];
        if (!wheel?.grounded) continue;
        const maxLocalHubY = -(this.rideHeight - wheel.radius) + MAX_BUMP;
        const localHubY =
          (wheel.x - baseX) * this.up.x +
          (wheel.contact.contactY + wheel.radius - chassisY) * this.up.y +
          (wheel.z - baseZ) * this.up.z;
        const restY =
          chassisY +
          wheel.forward * this.fwd.y +
          wheel.right * this.right.y -
          this.rideHeight * this.up.y;
        const bumpPen = Math.max(
          (localHubY - maxLocalHubY) / Math.max(0.25, this.up.y),
          wheel.contact.contactY - restY - MAX_BUMP,
        );
        if (bumpPen <= 1e-4) continue;
        if (bumpPen > maxPen) maxPen = bumpPen;
        activeCount += 1;

        this.rotateLocalToWorld(wheel.forward, localContactY, wheel.right, this.tmpVec);
        const rx = this.tmpVec.x;
        const rz = this.tmpVec.z;
        const invMassN = INV_MASS + this.invInertiaQuadratic(-rz, 0, rx);
        const pStop = bumpPen / invMassN;

        sumCgY += pStop * INV_MASS;

        // World angular displacement: I_world^-1 * (-rz * pStop, 0, rx * pStop).
        const tx = -rz * pStop;
        const tz = rx * pStop;
        const lx = (tx * this.fwd.x + tz * this.fwd.z) * this.invInertiaX;
        const ly = (tx * this.up.x + tz * this.up.z) * this.invInertiaY;
        const lz = (tx * this.right.x + tz * this.right.z) * this.invInertiaZ;
        sumWx += this.fwd.x * lx + this.up.x * ly + this.right.x * lz;
        sumWy += this.fwd.y * lx + this.up.y * ly + this.right.y * lz;
        sumWz += this.fwd.z * lx + this.up.z * ly + this.right.z * lz;
      }
      if (activeCount === 0) {
        break;
      }
      const scale = 1 / activeCount;
      cgY += sumCgY * scale;
      let dWx = sumWx * scale;
      let dWy = sumWy * scale;
      let dWz = sumWz * scale;
      const dMag = Math.hypot(dWx, dWy, dWz);
      if (dMag > BUMP_STOP_MAX_POS_ANGLE) {
        const s = BUMP_STOP_MAX_POS_ANGLE / dMag;
        dWx *= s;
        dWy *= s;
        dWz *= s;
      }
      if (dMag > 1e-6) {
        integrateQuaternion(this.qx, this.qy, this.qz, this.qw, dWx, dWy, dWz, 1, this);
        this.refreshBasis();
      }
      if (maxPen <= 1e-3) {
        break;
      }
    }
    return cgY;
  }

  private pose({ chassis, wheels, tuning }: Buggy): void {
    const heading = this.readHeading(this.lastHeading);
    this.lastHeading = heading;
    chassis.heading = heading;
    chassis.pitch = Math.asin(clamp(this.fwd.y, -1, 1));
    chassis.bank = Math.atan2(this.right.y, this.up.y);
    chassis.qx = this.qx;
    chassis.qy = this.qy;
    chassis.qz = this.qz;
    chassis.qw = this.qw;
    for (const wheel of wheels) {
      // Preserve nominal rolling radius. Load widens the flat chord of rubber
      // at the ground, changing both tread deformation and terrain samples.
      wheel.flatLength = wheel.grounded
        ? clamp(PATCH_FLAT_HALF_LENGTH * Math.sqrt(wheel.load / tuning.pressure), 1.5, 4.5)
        : 0;
    }
  }
}
