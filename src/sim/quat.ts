/**
 * Shared DOM-free, deterministic, zero-allocation quaternion and rigid-pose math helpers
 * reused across simulation (`src/sim/`) and rendering (`src/render/`).
 */

/** Mutable 3D vector scratch target for zero-allocation math helpers. */
export interface MutableVec3 {
  x: number;
  y: number;
  z: number;
}

/** Mutable quaternion scratch target `(qx, qy, qz, qw)` for zero-allocation math helpers. */
export interface MutableQuat {
  qx: number;
  qy: number;
  qz: number;
  qw: number;
}

/** Read-only two-step rigid pose snapshot suitable for `alpha` interpolation. */
export interface PoseSnapshot {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly previousX: number;
  readonly previousY: number;
  readonly previousZ: number;
  readonly qx: number;
  readonly qy: number;
  readonly qz: number;
  readonly qw: number;
  readonly previousQx: number;
  readonly previousQy: number;
  readonly previousQz: number;
  readonly previousQw: number;
}

/** Mutable interpolated 3D position + unit-quaternion pose target. */
export interface MutablePose extends MutableQuat {
  x: number;
  y: number;
  z: number;
}

const QUAT_EPSILON = 1e-8;
const SMALL_ANGLE_EPSILON = 1e-7;
const SLERP_LINEAR_THRESHOLD = 0.9995;

/** Create a pre-allocated mutable identity quaternion scratch object. */
export function createIdentityQuat(): MutableQuat {
  return { qx: 0, qy: 0, qz: 0, qw: 1 };
}

/** Clamp interpolation `alpha` into `[0, 1]`, defaulting `undefined` or `NaN` to `1`. */
export function clampAlpha(alpha = 1): number {
  if (Number.isNaN(alpha)) {
    return 1;
  }
  if (alpha <= 0) {
    return 0;
  }
  if (alpha >= 1) {
    return 1;
  }
  return alpha;
}

/**
 * Normalize `(qx, qy, qz, qw)` into `out` with zero heap allocations.
 * Degenerate (near-zero or non-finite) inputs safely fall back to the identity quaternion.
 */
export function normalizeQuaternion<T extends MutableQuat>(
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  out: T,
): T {
  const len = Math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
  if (len > QUAT_EPSILON && Number.isFinite(len)) {
    const inv = 1 / len;
    out.qx = qx * inv;
    out.qy = qy * inv;
    out.qz = qz * inv;
    out.qw = qw * inv;
  } else {
    out.qx = 0;
    out.qy = 0;
    out.qz = 0;
    out.qw = 1;
  }
  return out;
}

/**
 * Advance orientation quaternion `(qx, qy, qz, qw)` by world-space angular velocity
 * `(wx, wy, wz)` over `dtSeconds` via left-multiplication (`q' = dq * q`) and
 * re-normalize into `out` with zero heap allocations.
 */
export function integrateQuaternion<T extends MutableQuat>(
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  wx: number,
  wy: number,
  wz: number,
  dtSeconds: number,
  out: T,
): T {
  const wMag = Math.sqrt(wx * wx + wy * wy + wz * wz);
  const angle = wMag * dtSeconds;
  if (!(Math.abs(angle) > SMALL_ANGLE_EPSILON) || !Number.isFinite(angle)) {
    return normalizeQuaternion(qx, qy, qz, qw, out);
  }

  const half = angle * 0.5;
  const s = Math.sin(half) / wMag;
  const dqx = wx * s;
  const dqy = wy * s;
  const dqz = wz * s;
  const dqw = Math.cos(half);

  const nx = dqw * qx + dqx * qw + dqy * qz - dqz * qy;
  const ny = dqw * qy - dqx * qz + dqy * qw + dqz * qx;
  const nz = dqw * qz + dqx * qy - dqy * qx + dqz * qw;
  const nw = dqw * qw - dqx * qx - dqy * qy - dqz * qz;

  return normalizeQuaternion(nx, ny, nz, nw, out);
}

/**
 * Rotate vector `(lx, ly, lz)` by unit quaternion `(qx, qy, qz, qw)` into `out`
 * with zero heap allocations.
 */
export function rotateVectorByQuaternion<T extends MutableVec3>(
  qx: number,
  qy: number,
  qz: number,
  qw: number,
  lx: number,
  ly: number,
  lz: number,
  out: T,
): T {
  const tx = 2 * (qy * lz - qz * ly);
  const ty = 2 * (qz * lx - qx * lz);
  const tz = 2 * (qx * ly - qy * lx);
  out.x = lx + qw * tx + (qy * tz - qz * ty);
  out.y = ly + qw * ty + (qz * tx - qx * tz);
  out.z = lz + qw * tz + (qx * ty - qy * tx);
  return out;
}

/**
 * Compute shortest-arc spherical linear interpolation (SLERP, with linear NLERP fast-path
 * for nearly aligned orientations) between `(ax, ay, az, aw)` and `(bx, by, bz, bw)` at
 * clamped `t` in `[0, 1]`, writing a normalized unit quaternion into `out` with zero
 * heap allocations.
 */
export function interpolateQuaternion<T extends MutableQuat>(
  ax: number,
  ay: number,
  az: number,
  aw: number,
  bx: number,
  by: number,
  bz: number,
  bw: number,
  t: number,
  out: T,
): T {
  // Normalize inputs so non-unit or degenerate quaternions never corrupt the output.
  const aLen = Math.sqrt(ax * ax + ay * ay + az * az + aw * aw);
  let nax = 0;
  let nay = 0;
  let naz = 0;
  let naw = 1;
  if (aLen > QUAT_EPSILON && Number.isFinite(aLen)) {
    const invA = 1 / aLen;
    nax = ax * invA;
    nay = ay * invA;
    naz = az * invA;
    naw = aw * invA;
  }

  const bLen = Math.sqrt(bx * bx + by * by + bz * bz + bw * bw);
  let nbx = 0;
  let nby = 0;
  let nbz = 0;
  let nbw = 1;
  if (bLen > QUAT_EPSILON && Number.isFinite(bLen)) {
    const invB = 1 / bLen;
    nbx = bx * invB;
    nby = by * invB;
    nbz = bz * invB;
    nbw = bw * invB;
  }

  const u = clampAlpha(t);
  let dot = nax * nbx + nay * nby + naz * nbz + naw * nbw;
  if (dot < 0) {
    dot = -dot;
    nbx = -nbx;
    nby = -nby;
    nbz = -nbz;
    nbw = -nbw;
  }

  let rx: number;
  let ry: number;
  let rz: number;
  let rw: number;

  if (dot >= SLERP_LINEAR_THRESHOLD) {
    rx = nax + (nbx - nax) * u;
    ry = nay + (nby - nay) * u;
    rz = naz + (nbz - naz) * u;
    rw = naw + (nbw - naw) * u;
  } else {
    const clampedDot = Math.min(dot, 1);
    const theta = Math.acos(clampedDot);
    const sinTheta = Math.sin(theta);
    const invSin = sinTheta > QUAT_EPSILON ? 1 / sinTheta : 1;
    const w0 = Math.sin((1 - u) * theta) * invSin;
    const w1 = Math.sin(u * theta) * invSin;
    rx = nax * w0 + nbx * w1;
    ry = nay * w0 + nby * w1;
    rz = naz * w0 + nbz * w1;
    rw = naw * w0 + nbw * w1;
  }

  return normalizeQuaternion(rx, ry, rz, rw, out);
}

/**
 * Interpolate a 3D rigid pose snapshot at `alpha` in `[0, 1]` using linear position
 * interpolation and shortest-arc spherical quaternion interpolation into `out` with
 * zero heap allocations.
 */
export function interpolatePose<T extends MutablePose>(
  source: PoseSnapshot,
  alpha: number | undefined,
  out: T,
): T {
  const t = clampAlpha(alpha);
  out.x = source.previousX + (source.x - source.previousX) * t;
  out.y = source.previousY + (source.y - source.previousY) * t;
  out.z = source.previousZ + (source.z - source.previousZ) * t;
  return interpolateQuaternion(
    source.previousQx,
    source.previousQy,
    source.previousQz,
    source.previousQw,
    source.qx,
    source.qy,
    source.qz,
    source.qw,
    t,
    out,
  );
}
