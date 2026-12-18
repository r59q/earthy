import { describe, expect, it } from "vitest";
import {
  clampAlpha,
  createIdentityQuat,
  integrateQuaternion,
  interpolatePose,
  interpolateQuaternion,
  normalizeQuaternion,
  type PoseSnapshot,
  rotateVectorByQuaternion,
} from "./quat.ts";

describe("quat — shared DOM-free zero-allocation quaternion and pose math", () => {
  it("clamps interpolation alpha into [0, 1] and defaults undefined or NaN to 1", () => {
    expect(clampAlpha()).toBe(1);
    expect(clampAlpha(undefined)).toBe(1);
    expect(clampAlpha(Number.NaN)).toBe(1);
    expect(clampAlpha(-0.5)).toBe(0);
    expect(clampAlpha(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(clampAlpha(0)).toBe(0);
    expect(clampAlpha(0.37)).toBeCloseTo(0.37, 8);
    expect(clampAlpha(1)).toBe(1);
    expect(clampAlpha(2.4)).toBe(1);
    expect(clampAlpha(Number.POSITIVE_INFINITY)).toBe(1);
  });

  it("normalizes quaternions in-place and falls back to identity for degenerate inputs", () => {
    const out = createIdentityQuat();
    const ref = normalizeQuaternion(0, 3, 0, 4, out);
    expect(ref).toBe(out);
    expect(out.qx).toBeCloseTo(0, 6);
    expect(out.qy).toBeCloseTo(0.6, 6);
    expect(out.qz).toBeCloseTo(0, 6);
    expect(out.qw).toBeCloseTo(0.8, 6);
    expect(Math.hypot(out.qx, out.qy, out.qz, out.qw)).toBeCloseTo(1, 6);

    normalizeQuaternion(0, 0, 0, 0, out);
    expect(out).toEqual({ qx: 0, qy: 0, qz: 0, qw: 1 });

    normalizeQuaternion(Number.NaN, 0, 0, 1, out);
    expect(out).toEqual({ qx: 0, qy: 0, qz: 0, qw: 1 });
  });

  it("integrates world-space angular velocity with left-multiplication and unit-length stability", () => {
    const q = createIdentityQuat();
    const vec = { x: 0, y: 0, z: 0 };

    // Rotate 90° around world +Y over 1 second (wy = pi/2, dt = 1) -> +X maps to -Z.
    const ref = integrateQuaternion(q.qx, q.qy, q.qz, q.qw, 0, Math.PI / 2, 0, 1, q);
    expect(ref).toBe(q);
    expect(q.qx).toBeCloseTo(0, 6);
    expect(q.qy).toBeCloseTo(Math.SQRT1_2, 6);
    expect(q.qz).toBeCloseTo(0, 6);
    expect(q.qw).toBeCloseTo(Math.SQRT1_2, 6);
    rotateVectorByQuaternion(q.qx, q.qy, q.qz, q.qw, 1, 0, 0, vec);
    expect(vec.x).toBeCloseTo(0, 6);
    expect(vec.y).toBeCloseTo(0, 6);
    expect(vec.z).toBeCloseTo(-1, 6);

    // Follow with a 90° world +X rotation (dq * q): vector currently at -Z maps to +Y.
    integrateQuaternion(q.qx, q.qy, q.qz, q.qw, Math.PI / 2, 0, 0, 1, q);
    rotateVectorByQuaternion(q.qx, q.qy, q.qz, q.qw, 1, 0, 0, vec);
    expect(vec.x).toBeCloseTo(0, 6);
    expect(vec.y).toBeCloseTo(1, 6);
    expect(vec.z).toBeCloseTo(0, 6);

    // Negligible angular velocity preserves normalized orientation without NaN.
    const before = { ...q };
    integrateQuaternion(q.qx, q.qy, q.qz, q.qw, 0, 0, 0, 1 / 60, q);
    expect(q.qx).toBeCloseTo(before.qx, 6);
    expect(q.qy).toBeCloseTo(before.qy, 6);
    expect(q.qz).toBeCloseTo(before.qz, 6);
    expect(q.qw).toBeCloseTo(before.qw, 6);

    // Many small substeps accumulate smoothly without norm drift.
    const spun = createIdentityQuat();
    const steps = 600;
    const dt = 1 / 60;
    for (let i = 0; i < steps; i += 1) {
      integrateQuaternion(spun.qx, spun.qy, spun.qz, spun.qw, 0, 0, (Math.PI * 2) / 10, dt, spun);
    }
    expect(Math.hypot(spun.qx, spun.qy, spun.qz, spun.qw)).toBeCloseTo(1, 6);
    // Full 2*pi rotation maps +X back to +X.
    rotateVectorByQuaternion(spun.qx, spun.qy, spun.qz, spun.qw, 1, 0, 0, vec);
    expect(vec.x).toBeCloseTo(1, 5);
    expect(vec.y).toBeCloseTo(0, 5);
    expect(vec.z).toBeCloseTo(0, 5);
  });

  it("rotates 3D vectors accurately by unit quaternions and reuses scratch output", () => {
    const out = { x: 0, y: 0, z: 0 };

    // Identity quaternion preserves the input vector and returns the exact scratch object.
    const ref = rotateVectorByQuaternion(0, 0, 0, 1, 1.5, -2.25, 3.75, out);
    expect(ref).toBe(out);
    expect(out.x).toBeCloseTo(1.5, 6);
    expect(out.y).toBeCloseTo(-2.25, 6);
    expect(out.z).toBeCloseTo(3.75, 6);

    // +90° around Y maps +X -> -Z.
    const s = Math.SQRT1_2;
    rotateVectorByQuaternion(0, s, 0, s, 2, 0.5, 0, out);
    expect(out.x).toBeCloseTo(0, 6);
    expect(out.y).toBeCloseTo(0.5, 6);
    expect(out.z).toBeCloseTo(-2, 6);

    // +90° around X maps +Y -> +Z.
    rotateVectorByQuaternion(s, 0, 0, s, 0, 3, 0, out);
    expect(out.x).toBeCloseTo(0, 6);
    expect(out.y).toBeCloseTo(0, 6);
    expect(out.z).toBeCloseTo(3, 6);

    // Arbitrary normalized quaternion preserves length and inverts cleanly via conjugate.
    const invLen = 1 / Math.hypot(0.3, -0.5, 0.2, 0.8);
    const qx = 0.3 * invLen;
    const qy = -0.5 * invLen;
    const qz = 0.2 * invLen;
    const qw = 0.8 * invLen;
    rotateVectorByQuaternion(qx, qy, qz, qw, 1.2, -0.7, 2.4, out);
    expect(Math.hypot(out.x, out.y, out.z)).toBeCloseTo(Math.hypot(1.2, -0.7, 2.4), 6);

    const restored = { x: 0, y: 0, z: 0 };
    rotateVectorByQuaternion(-qx, -qy, -qz, qw, out.x, out.y, out.z, restored);
    expect(restored.x).toBeCloseTo(1.2, 6);
    expect(restored.y).toBeCloseTo(-0.7, 6);
    expect(restored.z).toBeCloseTo(2.4, 6);
  });

  it("performs shortest-arc SLERP with constant angular speed, linear fast-path, and safe fallbacks", () => {
    const out = createIdentityQuat();
    const half90 = Math.SQRT1_2;

    // Endpoints at t = 0 and t = 1.
    const ref = interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 0, out);
    expect(ref).toBe(out);
    expect(out.qx).toBeCloseTo(0, 6);
    expect(out.qy).toBeCloseTo(0, 6);
    expect(out.qz).toBeCloseTo(0, 6);
    expect(out.qw).toBeCloseTo(1, 6);

    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 1, out);
    expect(out.qy).toBeCloseTo(half90, 6);
    expect(out.qw).toBeCloseTo(half90, 6);

    // Quarter-way through a 90° Y rotation must be exact 22.5° (verifies true SLERP vs NLERP).
    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 0.25, out);
    expect(out.qy).toBeCloseTo(Math.sin(Math.PI / 16), 6);
    expect(out.qw).toBeCloseTo(Math.cos(Math.PI / 16), 6);
    expect(Math.hypot(out.qx, out.qy, out.qz, out.qw)).toBeCloseTo(1, 6);

    // Midpoint of 90° around Y is exact 45°.
    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 0.5, out);
    expect(out.qy).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(out.qw).toBeCloseTo(Math.cos(Math.PI / 8), 6);

    // Opposite-sign equivalent quaternion (-q) takes shortest arc.
    interpolateQuaternion(0, 0, 0, 1, 0, -half90, 0, -half90, 0.5, out);
    expect(Math.abs(out.qy)).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(Math.abs(out.qw)).toBeCloseTo(Math.cos(Math.PI / 8), 6);
    expect(out.qy * out.qw).toBeGreaterThan(0);

    // Nearly identical quaternions take linear fast-path and stay unit-length.
    interpolateQuaternion(0, 0, 0, 1, 0.001, 0, 0, 0.9999995, 0.5, out);
    expect(out.qx).toBeCloseTo(0.0005, 5);
    expect(Math.hypot(out.qx, out.qy, out.qz, out.qw)).toBeCloseTo(1, 6);

    // Non-unit inputs are normalized before interpolation.
    interpolateQuaternion(0, 0, 0, 5, 0, 2, 0, 2, 0.5, out);
    expect(out.qy).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(out.qw).toBeCloseTo(Math.cos(Math.PI / 8), 6);

    // Degenerate zero-length inputs safely fall back to identity.
    interpolateQuaternion(0, 0, 0, 0, 0, 0, 0, 0, 0.5, out);
    expect(out).toEqual({ qx: 0, qy: 0, qz: 0, qw: 1 });
  });

  it("interpolates rigid pose snapshots in-place with clamped alpha", () => {
    const snapshot: PoseSnapshot = {
      previousX: 2,
      previousY: 10,
      previousZ: -4,
      x: 6,
      y: 2,
      z: 4,
      previousQx: 0,
      previousQy: 0,
      previousQz: 0,
      previousQw: 1,
      qx: 0,
      qy: Math.SQRT1_2,
      qz: 0,
      qw: Math.SQRT1_2,
    };
    const pose = { x: 0, y: 0, z: 0, qx: 0, qy: 0, qz: 0, qw: 1 };

    const ref = interpolatePose(snapshot, 0.5, pose);
    expect(ref).toBe(pose);
    expect(pose.x).toBeCloseTo(4, 6);
    expect(pose.y).toBeCloseTo(6, 6);
    expect(pose.z).toBeCloseTo(0, 6);
    expect(pose.qy).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(pose.qw).toBeCloseTo(Math.cos(Math.PI / 8), 6);

    // Out-of-range and undefined alpha clamp cleanly.
    interpolatePose(snapshot, -2, pose);
    expect(pose.x).toBeCloseTo(2, 6);
    expect(pose.qw).toBeCloseTo(1, 6);

    interpolatePose(snapshot, undefined, pose);
    expect(pose.x).toBeCloseTo(6, 6);
    expect(pose.qy).toBeCloseTo(Math.SQRT1_2, 6);
  });
});
