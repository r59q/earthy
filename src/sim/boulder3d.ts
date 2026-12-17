import { MaterialId } from "./materials.ts";

/** Minimal read-only 3D voxel grid surface required for open-air sphere collision checks. */
export interface VoxelGridReadonly {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly cells: Uint8Array;
  indexOf(x: number, y: number, z: number): number;
}

/** Initial conditions for a 3D boulder drop, in right-handed Y-up voxel grid units and seconds. */
export interface Boulder3DSpawn {
  /** Center x in voxel units (voxel `i` spans `[i, i + 1)`). */
  readonly x: number;
  /** Center y in voxel units; `y = 0` is the floor and gravity acts in `-Y`. */
  readonly y: number;
  /** Center z in voxel units. */
  readonly z: number;
  /** Sphere radius in voxels. */
  readonly radius: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly vz?: number;
  /** Initial angular velocity in radians per second around world X, Y, Z axes. */
  readonly wx?: number;
  readonly wy?: number;
  readonly wz?: number;
  /** Optional initial orientation quaternion (normalized automatically). */
  readonly qx?: number;
  readonly qy?: number;
  readonly qz?: number;
  readonly qw?: number;
}

export interface Boulder3DTuning {
  /** Downward acceleration magnitude in voxels per second squared (acts in `-Y`). */
  readonly gravity: number;
  /** Terminal linear speed in voxels per second; also bounds substep work per tick. */
  readonly maxSpeed: number;
  /** Maximum angular speed in radians per second. */
  readonly maxAngularSpeed: number;
  /** Passive angular damping rate in air (`1 / s`). */
  readonly angularDamping: number;
  /** Normal restitution coefficient (`[0, 1)`) on unyielding surface contact. */
  readonly restitution: number;
}

/** First terrain contact of a 3D boulder drop, in voxel world coordinates. */
export interface Boulder3DImpact {
  /** Centroid of the struck terrain voxels overlapped by the boulder sphere. */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Struck, in-bounds, occupied voxel nearest to the contact centroid. */
  readonly cellX: number;
  readonly cellY: number;
  readonly cellZ: number;
  /** Outward unit contact normal pointing from terrain toward the boulder center. */
  readonly normalX: number;
  readonly normalY: number;
  readonly normalZ: number;
  /** Boulder center at first flush surface contact. */
  readonly centerX: number;
  readonly centerY: number;
  readonly centerZ: number;
  /** Boulder radius in voxels. */
  readonly radius: number;
  /** Linear speed at contact in voxels per second. */
  readonly speed: number;
  /**
   * Suggested crater radius scale in voxels: `radius` scaled by contact speed
   * relative to terminal speed, ranging from `radius` up to `2 * radius`.
   */
  readonly scale: number;
  /** Number of fixed steps taken since the drop began, including the impact step. */
  readonly step: number;
}

export type Boulder3DState = "falling" | "crashing" | "landed" | "exited";

/** Reusable mutable transform written by {@link Boulder3D.interpolate} with zero allocations. */
export interface Boulder3DTransform {
  x: number;
  y: number;
  z: number;
  qx: number;
  qy: number;
  qz: number;
  qw: number;
  radius: number;
}

/**
 * Reusable penetration feedback populated by a {@link Boulder3DPenetrationHandler}
 * on each crashing substep (zero heap allocation).
 */
export interface Boulder3DPenetrationResult {
  /** True when an unyielding material (e.g., Stone bedrock) blocks the boulder core. */
  blocked: boolean;
  /** Weighted hardness sum of voxels excavated on this substep (`>= 0`). */
  excavatedHardness: number;
  /** Asymmetric soil resistance acceleration direction (world-space) for slope/strata deflection. */
  resistX: number;
  resistY: number;
  resistZ: number;
  /** Rotational torque vector from asymmetric contact/strata resistance. */
  torqueX: number;
  torqueY: number;
  torqueZ: number;
  /** Outward unit contact normal when `blocked` is true. */
  normalX: number;
  normalY: number;
  normalZ: number;
}

/**
 * Callback invoked per penetration substep when terrain can yield to the 3D boulder.
 * Populate `out` with excavated hardness, asymmetric soil resistance/torque, or
 * set `out.blocked = true` if unyielding bedrock blocks the core sphere.
 */
export type Boulder3DPenetrationHandler = (
  x: number,
  y: number,
  z: number,
  radius: number,
  vx: number,
  vy: number,
  vz: number,
  out: Boulder3DPenetrationResult,
) => void;

export const DEFAULT_BOULDER3D_TUNING: Boulder3DTuning = {
  gravity: 110,
  maxSpeed: 220,
  maxAngularSpeed: 18,
  angularDamping: 0.35,
  restitution: 0.18,
};

/** Maximum sweep distance per substep so single-voxel layers never tunnel. */
const MAX_SUBSTEP_VOXELS = 0.5;
/** Hard cap on substeps per tick for bounded work even under large `dt`. */
const MAX_SUBSTEPS = 256;
/** Bisection passes used to seat the boulder flush against a struck surface. */
const CONTACT_REFINEMENTS = 5;
/** Minimum linear speed to continue actively crashing through yieldable ground. */
const MIN_CRASH_SPEED = 11;
/** Minimum resulting normal rebound speed to hop after hitting unyielding ground. */
const MIN_REBOUND_SPEED = 5.5;
/** Minimum tangential speed on an angled slope to keep rolling before settling. */
const MIN_ROLL_SPEED = 4.5;
/** Hard cap on sequential rebound/roll hops so settling always finishes cleanly. */
const MAX_REBOUNDS = 3;
/** Coulomb contact friction coefficient for rolling/tumble torque on surface contact. */
const CONTACT_FRICTION = 0.55;
/** Momentum loss coefficient per unit excavated hardness normalized by sphere volume (`r^3`). */
const PENETRATION_DRAG_3D = 12.0;
/** Static bearing resistance countering gravity during active terrain penetration. */
const BEARING_RESISTANCE_3D = 148;
/** Lateral deflection coupling from asymmetric strata resistance during penetration. */
const PENETRATION_DEFLECTION_GAIN = 28;
/** Rotational torque coupling from asymmetric strata/rim contact during penetration. */
const PENETRATION_TORQUE_GAIN = 14;
/** Angular damping rate while plowing through soil (`1 / s`). */
const SOIL_ANGULAR_DAMPING = 4.2;

/**
 * A coherent 3D spherical boulder rigid body moving under `-Y` gravity through a
 * 3D {@link VoxelGridReadonly}.
 *
 * Tracks 3D position, linear velocity, unit-quaternion orientation, angular velocity,
 * and previous-step transform state for smooth `FixedTimestepLoop` `alpha` interpolation.
 *
 * Sweeps in substeps no longer than half a voxel (and at most half the radius) with
 * bisection contact refinement so thin single-voxel layers never tunnel. Out-of-bounds
 * space is treated as open air so exiting an empty or cleared world transitions cleanly
 * to `"exited"` without a spurious impact.
 *
 * 100% DOM-free, zero per-step heap allocations, and strictly deterministic.
 */
export class Boulder3D {
  readonly tuning: Boulder3DTuning;

  private spawn: Boulder3DSpawn;
  private posX = 0;
  private posY = 0;
  private posZ = 0;
  private prevPosX = 0;
  private prevPosY = 0;
  private prevPosZ = 0;

  private velX = 0;
  private velY = 0;
  private velZ = 0;

  private quatX = 0;
  private quatY = 0;
  private quatZ = 0;
  private quatW = 1;
  private prevQuatX = 0;
  private prevQuatY = 0;
  private prevQuatZ = 0;
  private prevQuatW = 1;

  private angVelX = 0;
  private angVelY = 0;
  private angVelZ = 0;

  private size = 1;
  private currentState: Boulder3DState = "falling";
  private firstImpact: Boulder3DImpact | null = null;
  private steps = 0;
  private reboundCount = 0;

  private readonly penResult: Boulder3DPenetrationResult = {
    blocked: false,
    excavatedHardness: 0,
    resistX: 0,
    resistY: 0,
    resistZ: 0,
    torqueX: 0,
    torqueY: 0,
    torqueZ: 0,
    normalX: 0,
    normalY: 1,
    normalZ: 0,
  };

  // Scratch scalars populated by computeContact() to keep hot contact paths allocation-free.
  private contactX = 0;
  private contactY = 0;
  private contactZ = 0;
  private contactCellX = 0;
  private contactCellY = 0;
  private contactCellZ = 0;
  private contactNormalX = 0;
  private contactNormalY = 1;
  private contactNormalZ = 0;

  constructor(spawn: Boulder3DSpawn, tuning: Partial<Boulder3DTuning> = {}) {
    const gravity = tuning.gravity ?? DEFAULT_BOULDER3D_TUNING.gravity;
    const maxSpeed = tuning.maxSpeed ?? DEFAULT_BOULDER3D_TUNING.maxSpeed;
    const maxAngularSpeed = tuning.maxAngularSpeed ?? DEFAULT_BOULDER3D_TUNING.maxAngularSpeed;
    const angularDamping = tuning.angularDamping ?? DEFAULT_BOULDER3D_TUNING.angularDamping;
    const restitution = tuning.restitution ?? DEFAULT_BOULDER3D_TUNING.restitution;

    if (
      !Number.isFinite(gravity) ||
      !(maxSpeed > 0) ||
      !Number.isFinite(maxSpeed) ||
      !(maxAngularSpeed > 0) ||
      !Number.isFinite(maxAngularSpeed) ||
      !Number.isFinite(angularDamping) ||
      angularDamping < 0 ||
      !Number.isFinite(restitution) ||
      restitution < 0 ||
      restitution >= 1
    ) {
      throw new RangeError(
        "Boulder3D tuning requires finite gravity, positive maxSpeed/maxAngularSpeed, non-negative angularDamping, and restitution in [0, 1)",
      );
    }

    this.tuning = {
      gravity,
      maxSpeed,
      maxAngularSpeed,
      angularDamping,
      restitution,
    };
    this.spawn = spawn;
    this.reset(spawn);
  }

  get x(): number {
    return this.posX;
  }

  get y(): number {
    return this.posY;
  }

  get z(): number {
    return this.posZ;
  }

  /** Center before the latest step, for render interpolation with the loop's `alpha`. */
  get previousX(): number {
    return this.prevPosX;
  }

  get previousY(): number {
    return this.prevPosY;
  }

  get previousZ(): number {
    return this.prevPosZ;
  }

  get vx(): number {
    return this.velX;
  }

  get vy(): number {
    return this.velY;
  }

  get vz(): number {
    return this.velZ;
  }

  /** Current orientation unit quaternion components `(qx, qy, qz, qw)`. */
  get qx(): number {
    return this.quatX;
  }

  get qy(): number {
    return this.quatY;
  }

  get qz(): number {
    return this.quatZ;
  }

  get qw(): number {
    return this.quatW;
  }

  /** Previous-step orientation unit quaternion for `alpha` render interpolation. */
  get previousQx(): number {
    return this.prevQuatX;
  }

  get previousQy(): number {
    return this.prevQuatY;
  }

  get previousQz(): number {
    return this.prevQuatZ;
  }

  get previousQw(): number {
    return this.prevQuatW;
  }

  /** World-space angular velocity in radians per second. */
  get wx(): number {
    return this.angVelX;
  }

  get wy(): number {
    return this.angVelY;
  }

  get wz(): number {
    return this.angVelZ;
  }

  get radius(): number {
    return this.size;
  }

  get state(): Boulder3DState {
    return this.currentState;
  }

  /** Primary surface strike of this drop, or `null` before first contact. */
  get impact(): Boulder3DImpact | null {
    return this.firstImpact;
  }

  /**
   * Write the interpolated transform for `alpha` in `[0, 1]` into `out` without allocating.
   * Uses linear interpolation for position and shortest-arc normalized linear interpolation
   * for the orientation quaternion.
   */
  interpolate(alpha: number, out: Boulder3DTransform): Boulder3DTransform {
    const t = Math.max(0, Math.min(1, alpha));
    out.x = this.prevPosX + (this.posX - this.prevPosX) * t;
    out.y = this.prevPosY + (this.posY - this.prevPosY) * t;
    out.z = this.prevPosZ + (this.posZ - this.prevPosZ) * t;

    let bx = this.quatX;
    let by = this.quatY;
    let bz = this.quatZ;
    let bw = this.quatW;
    const dot =
      this.prevQuatX * bx + this.prevQuatY * by + this.prevQuatZ * bz + this.prevQuatW * bw;
    if (dot < 0) {
      bx = -bx;
      by = -by;
      bz = -bz;
      bw = -bw;
    }
    let rx = this.prevQuatX + (bx - this.prevQuatX) * t;
    let ry = this.prevQuatY + (by - this.prevQuatY) * t;
    let rz = this.prevQuatZ + (bz - this.prevQuatZ) * t;
    let rw = this.prevQuatW + (bw - this.prevQuatW) * t;
    const len = Math.hypot(rx, ry, rz, rw);
    if (len > 1e-8) {
      const inv = 1 / len;
      rx *= inv;
      ry *= inv;
      rz *= inv;
      rw *= inv;
    } else {
      rx = 0;
      ry = 0;
      rz = 0;
      rw = 1;
    }
    out.qx = rx;
    out.qy = ry;
    out.qz = rz;
    out.qw = rw;
    out.radius = this.size;
    return out;
  }

  /** Start a fresh drop, optionally from new initial conditions. */
  reset(spawn: Boulder3DSpawn = this.spawn): void {
    if (
      !Number.isFinite(spawn.x) ||
      !Number.isFinite(spawn.y) ||
      !Number.isFinite(spawn.z) ||
      !Number.isFinite(spawn.radius) ||
      !(spawn.radius > 0)
    ) {
      throw new RangeError("Boulder3D spawn needs a finite 3D position and a positive radius");
    }
    this.spawn = spawn;
    this.posX = spawn.x;
    this.posY = spawn.y;
    this.posZ = spawn.z;
    this.prevPosX = spawn.x;
    this.prevPosY = spawn.y;
    this.prevPosZ = spawn.z;

    this.velX = spawn.vx ?? 0;
    this.velY = spawn.vy ?? 0;
    this.velZ = spawn.vz ?? 0;

    this.angVelX = spawn.wx ?? 0;
    this.angVelY = spawn.wy ?? 0;
    this.angVelZ = spawn.wz ?? 0;

    const qx = spawn.qx ?? 0;
    const qy = spawn.qy ?? 0;
    const qz = spawn.qz ?? 0;
    const qw = spawn.qw ?? 1;
    const qLen = Math.hypot(qx, qy, qz, qw);
    if (qLen > 1e-8) {
      const inv = 1 / qLen;
      this.quatX = qx * inv;
      this.quatY = qy * inv;
      this.quatZ = qz * inv;
      this.quatW = qw * inv;
    } else {
      this.quatX = 0;
      this.quatY = 0;
      this.quatZ = 0;
      this.quatW = 1;
    }
    this.prevQuatX = this.quatX;
    this.prevQuatY = this.quatY;
    this.prevQuatZ = this.quatZ;
    this.prevQuatW = this.quatW;

    this.size = spawn.radius;
    this.currentState = "falling";
    this.firstImpact = null;
    this.steps = 0;
    this.reboundCount = 0;
    this.clampSpeed();
    this.clampAngularSpeed();
  }

  /** True when voxel `(x, y, z)` center lies inside the boulder sphere (expanded by `pad`). */
  containsCell(x: number, y: number, z: number, pad = 0): boolean {
    const ox = x + 0.5 - this.posX;
    const oy = y + 0.5 - this.posY;
    const oz = z + 0.5 - this.posZ;
    const r = this.size + pad;
    return ox * ox + oy * oy + oz * oz <= r * r;
  }

  /**
   * Advance one fixed simulation step. Returns the primary {@link Boulder3DImpact}
   * only on the step where first contact occurs; every other step returns `null`.
   */
  step(
    world: VoxelGridReadonly,
    dtSeconds: number,
    onPenetrate?: Boulder3DPenetrationHandler,
  ): Boulder3DImpact | null {
    this.prevPosX = this.posX;
    this.prevPosY = this.posY;
    this.prevPosZ = this.posZ;
    this.prevQuatX = this.quatX;
    this.prevQuatY = this.quatY;
    this.prevQuatZ = this.quatZ;
    this.prevQuatW = this.quatW;

    if (this.currentState === "exited" || !(dtSeconds > 0)) {
      return null;
    }
    this.steps += 1;

    if (this.currentState === "crashing") {
      if (onPenetrate) {
        this.stepCrashing(world, dtSeconds, onPenetrate, true);
      } else {
        this.currentState = "falling";
      }
      return null;
    }

    const supportProbe = this.maxSubstepLength();
    if (this.currentState === "landed") {
      if (this.overlaps(world, this.posX, this.posY - supportProbe, this.posZ)) {
        return null;
      }
      // Support underneath was excavated: resume falling without retriggering primary impact.
      this.reboundCount = 0;
      this.currentState = "falling";
    }

    // Spawned already overlapping terrain: register contact in place.
    if (this.overlaps(world, this.posX, this.posY, this.posZ)) {
      return this.resolveContact(
        world,
        this.posX,
        this.posY,
        this.posZ,
        this.posX,
        this.posY,
        this.posZ,
        onPenetrate,
        0,
      );
    }

    // Semi-implicit Euler integration under -Y gravity.
    this.velY -= this.tuning.gravity * dtSeconds;
    this.clampSpeed();

    const dx = this.velX * dtSeconds;
    const dy = this.velY * dtSeconds;
    const dz = this.velZ * dtSeconds;
    const distance = Math.hypot(dx, dy, dz);
    const substeps = Math.min(MAX_SUBSTEPS, Math.max(1, Math.ceil(distance / supportProbe)));
    const stepX = dx / substeps;
    const stepY = dy / substeps;
    const stepZ = dz / substeps;
    const subDt = dtSeconds / substeps;

    let freeX = this.posX;
    let freeY = this.posY;
    let freeZ = this.posZ;

    for (let i = 1; i <= substeps; i += 1) {
      const nextX = this.posX + stepX * i;
      const nextY = this.posY + stepY * i;
      const nextZ = this.posZ + stepZ * i;

      if (this.overlaps(world, nextX, nextY, nextZ)) {
        // Integrate orientation up to the contact substep.
        const elapsedDt = subDt * (i - 1);
        if (elapsedDt > 0) {
          this.integrateOrientation(elapsedDt, this.tuning.angularDamping);
        }
        const remainingDt = dtSeconds - elapsedDt;
        return this.resolveContact(
          world,
          freeX,
          freeY,
          freeZ,
          nextX,
          nextY,
          nextZ,
          onPenetrate,
          remainingDt,
        );
      }

      freeX = nextX;
      freeY = nextY;
      freeZ = nextZ;
    }

    this.posX = freeX;
    this.posY = freeY;
    this.posZ = freeZ;
    this.integrateOrientation(dtSeconds, this.tuning.angularDamping);

    if (this.hasExited(world)) {
      this.currentState = "exited";
    }
    return null;
  }

  private resolveContact(
    world: VoxelGridReadonly,
    freeX: number,
    freeY: number,
    freeZ: number,
    hitX: number,
    hitY: number,
    hitZ: number,
    onPenetrate: Boulder3DPenetrationHandler | undefined,
    remainingDt: number,
  ): Boulder3DImpact | null {
    // Bisect between the last free position and first overlapping position to seat flush.
    let fx = freeX;
    let fy = freeY;
    let fz = freeZ;
    let hx = hitX;
    let hy = hitY;
    let hz = hitZ;
    if (fx !== hx || fy !== hy || fz !== hz) {
      for (let i = 0; i < CONTACT_REFINEMENTS; i += 1) {
        const mx = (fx + hx) * 0.5;
        const my = (fy + hy) * 0.5;
        const mz = (fz + hz) * 0.5;
        if (this.overlaps(world, mx, my, mz)) {
          hx = mx;
          hy = my;
          hz = mz;
        } else {
          fx = mx;
          fy = my;
          fz = mz;
        }
      }
    }

    this.computeContact(world, hx, hy, hz);
    const impactVx = this.velX;
    const impactVy = this.velY;
    const impactVz = this.velZ;
    const impactSpeed = Math.hypot(impactVx, impactVy, impactVz);

    this.posX = fx;
    this.posY = fy;
    this.posZ = fz;

    let impact: Boulder3DImpact | null = null;
    if (this.firstImpact === null) {
      impact = {
        x: this.contactX,
        y: this.contactY,
        z: this.contactZ,
        cellX: this.contactCellX,
        cellY: this.contactCellY,
        cellZ: this.contactCellZ,
        normalX: this.contactNormalX,
        normalY: this.contactNormalY,
        normalZ: this.contactNormalZ,
        centerX: fx,
        centerY: fy,
        centerZ: fz,
        radius: this.size,
        speed: impactSpeed,
        scale: this.size * (1 + Math.min(1, impactSpeed / this.tuning.maxSpeed)),
        step: this.steps,
      };
      this.firstImpact = impact;
    }

    // If terrain can yield and boulder carries enough energy on first impact (or high-speed secondary hit),
    // enter progressive penetration mode.
    if (onPenetrate && impactSpeed > MIN_CRASH_SPEED && this.reboundCount === 0) {
      // Seed realistic initial contact tumble/deflection from uneven surface normal.
      this.applySurfaceTorqueCue(
        this.contactX - fx,
        this.contactY - fy,
        this.contactZ - fz,
        this.contactNormalX,
        this.contactNormalY,
        this.contactNormalZ,
        impactSpeed,
      );
      this.currentState = "crashing";
      if (remainingDt > 0) {
        this.stepCrashing(world, remainingDt, onPenetrate, false);
      }
      return impact;
    }

    // Unyielding surface or low-speed contact: apply physical bounce, slope deflection, and tumble.
    this.applyRigidContactResponse(
      this.contactX - fx,
      this.contactY - fy,
      this.contactZ - fz,
      this.contactNormalX,
      this.contactNormalY,
      this.contactNormalZ,
    );
    return impact;
  }

  private stepCrashing(
    world: VoxelGridReadonly,
    dtSeconds: number,
    onPenetrate: Boulder3DPenetrationHandler,
    applyGravity: boolean,
  ): void {
    if (applyGravity) {
      this.velY -= this.tuning.gravity * dtSeconds;
      this.clampSpeed();
    }

    const startSpeed = Math.hypot(this.velX, this.velY, this.velZ);
    const distance = startSpeed * dtSeconds;
    const maxStep = this.maxSubstepLength();
    const substeps = Math.min(MAX_SUBSTEPS, Math.max(1, Math.ceil(distance / maxStep)));
    const subDt = dtSeconds / substeps;
    const r = this.size;
    const invVolume = 1 / (r * r * r);
    const invArea = 1 / (r * r);

    for (let i = 0; i < substeps; i += 1) {
      const speed = Math.hypot(this.velX, this.velY, this.velZ);
      if (speed <= MIN_CRASH_SPEED) {
        this.finishCrash(world);
        return;
      }

      const nextX = this.posX + this.velX * subDt;
      const nextY = this.posY + this.velY * subDt;
      const nextZ = this.posZ + this.velZ * subDt;

      const pen = this.penResult;
      pen.blocked = false;
      pen.excavatedHardness = 0;
      pen.resistX = 0;
      pen.resistY = 0;
      pen.resistZ = 0;
      pen.torqueX = 0;
      pen.torqueY = 0;
      pen.torqueZ = 0;
      pen.normalX = 0;
      pen.normalY = 1;
      pen.normalZ = 0;

      onPenetrate(nextX, nextY, nextZ, r, this.velX, this.velY, this.velZ, pen);

      if (pen.blocked) {
        // Unyielding bedrock (Stone) stopped core penetration: bisect flush and apply damped rebound/tumble.
        let fx = this.posX;
        let fy = this.posY;
        let fz = this.posZ;
        let hx = nextX;
        let hy = nextY;
        let hz = nextZ;
        for (let b = 0; b < CONTACT_REFINEMENTS; b += 1) {
          const mx = (fx + hx) * 0.5;
          const my = (fy + hy) * 0.5;
          const mz = (fz + hz) * 0.5;
          if (this.overlaps(world, mx, my, mz)) {
            hx = mx;
            hy = my;
            hz = mz;
          } else {
            fx = mx;
            fy = my;
            fz = mz;
          }
        }
        this.posX = fx;
        this.posY = fy;
        this.posZ = fz;

        const nx = pen.normalX;
        const ny = pen.normalY;
        const nz = pen.normalZ;
        this.applyRigidContactResponse(-nx * r, -ny * r, -nz * r, nx, ny, nz);
        return;
      }

      this.posX = nextX;
      this.posY = nextY;
      this.posZ = nextZ;

      const hardness = pen.excavatedHardness;
      if (hardness > 0) {
        // Asymmetric lateral deflection and rotational torque from uneven soil strata.
        this.velX += pen.resistX * PENETRATION_DEFLECTION_GAIN * subDt;
        this.velZ += pen.resistZ * PENETRATION_DEFLECTION_GAIN * subDt;
        this.angVelX += pen.torqueX * PENETRATION_TORQUE_GAIN * subDt;
        this.angVelY += pen.torqueY * PENETRATION_TORQUE_GAIN * subDt;
        this.angVelZ += pen.torqueZ * PENETRATION_TORQUE_GAIN * subDt;
        this.clampAngularSpeed();

        const curSpeed = Math.hypot(this.velX, this.velY, this.velZ);
        if (curSpeed > 1e-6) {
          const dynamicLoss = hardness * invVolume * PENETRATION_DRAG_3D;
          const bearingLoss = BEARING_RESISTANCE_3D * Math.min(1.8, hardness * invArea) * subDt;
          const nextSpeed = Math.max(0, curSpeed - dynamicLoss - bearingLoss);
          if (nextSpeed <= MIN_CRASH_SPEED) {
            this.integrateOrientation(subDt, SOIL_ANGULAR_DAMPING);
            this.finishCrash(world);
            return;
          }
          const scale = nextSpeed / curSpeed;
          this.velX *= scale;
          this.velY *= scale;
          this.velZ *= scale;
        }
      }

      this.integrateOrientation(
        subDt,
        hardness > 0 ? SOIL_ANGULAR_DAMPING : this.tuning.angularDamping,
      );
    }

    if (this.hasExited(world)) {
      this.currentState = "exited";
    }
  }

  private applySurfaceTorqueCue(
    rx: number,
    ry: number,
    rz: number,
    nx: number,
    ny: number,
    nz: number,
    speed: number,
  ): void {
    // On sloped or off-center first contact, bias lateral deflection and tumble slightly along the slope.
    const slopeTilt = Math.hypot(nx, nz);
    if (slopeTilt < 0.04) {
      return;
    }
    const deflect = Math.min(18, speed * 0.16);
    this.velX += nx * deflect;
    this.velZ += nz * deflect;

    // Torque = r x n gives a natural rolling spin into the downhill slope.
    const tx = ry * nz - rz * ny;
    const ty = rz * nx - rx * nz;
    const tz = rx * ny - ry * nx;
    const spinGain = Math.min(4.5, speed / Math.max(1, this.size * 8));
    this.angVelX += tx * spinGain * 0.2;
    this.angVelY += ty * spinGain * 0.2;
    this.angVelZ += tz * spinGain * 0.2;
    this.clampAngularSpeed();
  }

  private applyRigidContactResponse(
    rx: number,
    ry: number,
    rz: number,
    nx: number,
    ny: number,
    nz: number,
  ): void {
    const vn = this.velX * nx + this.velY * ny + this.velZ * nz;
    const e = this.tuning.restitution;
    const reboundSpeed = vn < 0 ? -vn * e : 0;

    // Contact point velocity: v + w x r.
    const wxrX = this.angVelY * rz - this.angVelZ * ry;
    const wxrY = this.angVelZ * rx - this.angVelX * rz;
    const wxrZ = this.angVelX * ry - this.angVelY * rx;
    const vcX = this.velX + wxrX;
    const vcY = this.velY + wxrY;
    const vcZ = this.velZ + wxrZ;
    const vcn = vcX * nx + vcY * ny + vcZ * nz;
    const vtX = vcX - vcn * nx;
    const vtY = vcY - vcn * ny;
    const vtZ = vcZ - vcn * nz;
    const vtMag = Math.hypot(vtX, vtY, vtZ);

    const canRebound = this.reboundCount < MAX_REBOUNDS && reboundSpeed > MIN_REBOUND_SPEED;
    const canRoll =
      this.reboundCount < MAX_REBOUNDS + 1 && ny < 0.96 && vtMag > MIN_ROLL_SPEED && vn <= 0;

    if (!canRebound && !canRoll) {
      this.settleRest();
      return;
    }

    const jn = vn < 0 ? -(1 + (canRebound ? e : 0)) * vn : 0;
    this.velX += jn * nx;
    this.velY += jn * ny;
    this.velZ += jn * nz;

    // Coulomb friction impulse couples lateral slip into sphere rolling angular velocity.
    if (vtMag > 1e-5) {
      const maxFriction = CONTACT_FRICTION * Math.max(jn, 4);
      const jtMag = Math.min(vtMag * (2 / 7), maxFriction);
      const invVt = 1 / vtMag;
      const jtX = -vtX * invVt * jtMag;
      const jtY = -vtY * invVt * jtMag;
      const jtZ = -vtZ * invVt * jtMag;

      this.velX += jtX;
      this.velY += jtY;
      this.velZ += jtZ;

      const invInertia = 2.5 / (this.size * this.size);
      this.angVelX += (ry * jtZ - rz * jtY) * invInertia;
      this.angVelY += (rz * jtX - rx * jtZ) * invInertia;
      this.angVelZ += (rx * jtY - ry * jtX) * invInertia;
    }

    // Damp residual spin slightly on each contact impact.
    this.angVelX *= 0.84;
    this.angVelY *= 0.84;
    this.angVelZ *= 0.84;
    this.clampSpeed();
    this.clampAngularSpeed();

    this.reboundCount += 1;
    this.currentState = "falling";
  }

  private finishCrash(world: VoxelGridReadonly): void {
    const supportProbe = this.maxSubstepLength();
    if (this.overlaps(world, this.posX, this.posY - supportProbe, this.posZ)) {
      this.settleRest();
    } else {
      // Gently seat down onto the freshly carved crater bed without bouncing.
      this.velX *= 0.2;
      this.velY = Math.min(0, this.velY * 0.25);
      this.velZ *= 0.2;
      this.angVelX *= 0.3;
      this.angVelY *= 0.3;
      this.angVelZ *= 0.3;
      this.reboundCount = MAX_REBOUNDS;
      this.currentState = "falling";
    }
  }

  private settleRest(): void {
    this.velX = 0;
    this.velY = 0;
    this.velZ = 0;
    this.angVelX = 0;
    this.angVelY = 0;
    this.angVelZ = 0;
    this.currentState = "landed";
  }

  private computeContact(world: VoxelGridReadonly, hx: number, hy: number, hz: number): void {
    const r = this.size;
    const rSq = r * r;
    const minX = Math.max(0, Math.floor(hx - r));
    const maxX = Math.min(world.width - 1, Math.floor(hx + r));
    const minY = Math.max(0, Math.floor(hy - r));
    const maxY = Math.min(world.height - 1, Math.floor(hy + r));
    const minZ = Math.max(0, Math.floor(hz - r));
    const maxZ = Math.min(world.depth - 1, Math.floor(hz + r));

    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    let normSumX = 0;
    let normSumY = 0;
    let normSumZ = 0;
    let count = 0;

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - hy;
      const oySq = oy * oy;
      const yOffset = y * world.strideY;
      for (let z = minZ; z <= maxZ; z += 1) {
        const oz = z + 0.5 - hz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > rSq) {
          continue;
        }
        const rowOffset = yOffset + z * world.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const ox = x + 0.5 - hx;
          if (ox * ox + oyzSq <= rSq && world.cells[rowOffset + x] !== MaterialId.Empty) {
            sumX += x + 0.5;
            sumY += y + 0.5;
            sumZ += z + 0.5;
            normSumX -= ox;
            normSumY -= oy;
            normSumZ -= oz;
            count += 1;
          }
        }
      }
    }

    const cx = count > 0 ? sumX / count : hx;
    const cy = count > 0 ? sumY / count : hy - r;
    const cz = count > 0 ? sumZ / count : hz;
    this.contactX = cx;
    this.contactY = cy;
    this.contactZ = cz;

    const normLen = Math.hypot(normSumX, normSumY, normSumZ);
    if (normLen > 1e-6) {
      const inv = 1 / normLen;
      this.contactNormalX = normSumX * inv;
      this.contactNormalY = normSumY * inv;
      this.contactNormalZ = normSumZ * inv;
    } else {
      this.contactNormalX = 0;
      this.contactNormalY = 1;
      this.contactNormalZ = 0;
    }

    let bestCellX = Math.max(0, Math.min(world.width - 1, Math.floor(cx)));
    let bestCellY = Math.max(0, Math.min(world.height - 1, Math.floor(cy)));
    let bestCellZ = Math.max(0, Math.min(world.depth - 1, Math.floor(cz)));
    let bestDistSq = Number.POSITIVE_INFINITY;

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - hy;
      const oySq = oy * oy;
      const yOffset = y * world.strideY;
      for (let z = minZ; z <= maxZ; z += 1) {
        const oz = z + 0.5 - hz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > rSq) {
          continue;
        }
        const rowOffset = yOffset + z * world.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const ox = x + 0.5 - hx;
          if (ox * ox + oyzSq > rSq || world.cells[rowOffset + x] === MaterialId.Empty) {
            continue;
          }
          const dx = x + 0.5 - cx;
          const dy = y + 0.5 - cy;
          const dz = z + 0.5 - cz;
          const distSq = dx * dx + dy * dy + dz * dz;
          if (distSq < bestDistSq) {
            bestDistSq = distSq;
            bestCellX = x;
            bestCellY = y;
            bestCellZ = z;
          }
        }
      }
    }

    this.contactCellX = bestCellX;
    this.contactCellY = bestCellY;
    this.contactCellZ = bestCellZ;
  }

  /** True when any in-bounds occupied voxel center lies inside the sphere. */
  private overlaps(world: VoxelGridReadonly, cx: number, cy: number, cz: number): boolean {
    const r = this.size;
    const rSq = r * r;
    const minX = Math.max(0, Math.floor(cx - r));
    const maxX = Math.min(world.width - 1, Math.floor(cx + r));
    const minY = Math.max(0, Math.floor(cy - r));
    const maxY = Math.min(world.height - 1, Math.floor(cy + r));
    const minZ = Math.max(0, Math.floor(cz - r));
    const maxZ = Math.min(world.depth - 1, Math.floor(cz + r));

    if (minX > maxX || minY > maxY || minZ > maxZ) {
      return false;
    }

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - cy;
      const oySq = oy * oy;
      const yOffset = y * world.strideY;
      for (let z = minZ; z <= maxZ; z += 1) {
        const oz = z + 0.5 - cz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > rSq) {
          continue;
        }
        const rowOffset = yOffset + z * world.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const ox = x + 0.5 - cx;
          // Direct raw cell check: out-of-bounds space is always open air, never Stone.
          if (ox * ox + oyzSq <= rSq && world.cells[rowOffset + x] !== MaterialId.Empty) {
            return true;
          }
        }
      }
    }
    return false;
  }

  /**
   * True when the boulder has exited below (`y <= 0`) or beside (`x`, `z`) the 3D world.
   * Space above the top (`y >= height`) remains open sky so drops can start high above.
   */
  private hasExited(world: VoxelGridReadonly): boolean {
    const r = this.size;
    return (
      this.posY + r <= 0 ||
      this.posX + r <= 0 ||
      this.posX - r >= world.width ||
      this.posZ + r <= 0 ||
      this.posZ - r >= world.depth
    );
  }

  private integrateOrientation(dtSeconds: number, damping: number): void {
    const damp = 1 / (1 + damping * dtSeconds);
    this.angVelX *= damp;
    this.angVelY *= damp;
    this.angVelZ *= damp;

    const wMag = Math.hypot(this.angVelX, this.angVelY, this.angVelZ);
    const angle = wMag * dtSeconds;
    if (angle <= 1e-7) {
      return;
    }

    const half = angle * 0.5;
    const s = Math.sin(half) / wMag;
    const dqx = this.angVelX * s;
    const dqy = this.angVelY * s;
    const dqz = this.angVelZ * s;
    const dqw = Math.cos(half);

    // Left-multiply world-space delta quaternion: q' = dq * q.
    const qx = this.quatX;
    const qy = this.quatY;
    const qz = this.quatZ;
    const qw = this.quatW;

    let nx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
    let ny = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
    let nz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
    let nw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;

    const invLen = 1 / Math.hypot(nx, ny, nz, nw);
    nx *= invLen;
    ny *= invLen;
    nz *= invLen;
    nw *= invLen;

    this.quatX = nx;
    this.quatY = ny;
    this.quatZ = nz;
    this.quatW = nw;
  }

  private maxSubstepLength(): number {
    return Math.min(MAX_SUBSTEP_VOXELS, Math.max(0.1, this.size * 0.5));
  }

  private clampSpeed(): void {
    const speed = Math.hypot(this.velX, this.velY, this.velZ);
    const max = this.tuning.maxSpeed;
    if (speed > max) {
      const k = max / speed;
      this.velX *= k;
      this.velY *= k;
      this.velZ *= k;
    }
  }

  private clampAngularSpeed(): void {
    const speed = Math.hypot(this.angVelX, this.angVelY, this.angVelZ);
    const max = this.tuning.maxAngularSpeed;
    if (speed > max) {
      const k = max / speed;
      this.angVelX *= k;
      this.angVelY *= k;
      this.angVelZ *= k;
    }
  }
}
