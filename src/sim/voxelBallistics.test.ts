import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import { SeededRng } from "./prng.ts";
import {
  type BallisticLaunchResult,
  type BallisticSweepGrid,
  type BallisticSweepResult,
  CLOD_BOUNCE_PROFILE,
  CLOD_LAUNCH_PROFILE,
  commitBallisticStep,
  computeBallisticLaunch,
  computeRadialDirection,
  type ExcavationBatchContext,
  reflectBallisticBounce,
  rotateVectorByQuaternion,
  SPRAY_BOUNCE_PROFILE,
  SPRAY_LAUNCH_PROFILE,
  sweepBallisticParticle,
} from "./voxelBallistics.ts";
import { EjectaPool } from "./voxelDebrisPools.ts";

function makeGrid(
  width = 32,
  height = 32,
  depth = 32,
): BallisticSweepGrid & {
  set(x: number, y: number, z: number, mat: MaterialId): void;
} {
  const cells = new Uint8Array(width * height * depth);
  const strideZ = width;
  const strideY = width * depth;
  return {
    width,
    height,
    depth,
    cells,
    indexOf(x: number, y: number, z: number): number {
      return y * strideY + z * strideZ + x;
    },
    set(x: number, y: number, z: number, mat: MaterialId): void {
      cells[y * strideY + z * strideZ + x] = mat;
    },
  };
}

function makeSweepScratch(): BallisticSweepResult {
  return {
    outcome: "airborne",
    x: 0,
    y: 0,
    z: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    hitCellX: 0,
    hitCellY: 0,
    hitCellZ: 0,
  };
}

function makeLaunchScratch(): BallisticLaunchResult {
  return {
    spawnX: 0,
    spawnY: 0,
    spawnZ: 0,
    vx: 0,
    vy: 0,
    vz: 0,
    dirX: 1,
    dirZ: 0,
  };
}

describe("voxelBallistics — shared zero-allocation quaternion and ballistic helpers", () => {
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

  it("computes radial launch directions with inward edge bias and full 360° center spread", () => {
    const rng = new SeededRng(42);
    const out = { x: 0, z: 0, horizDist: 0 };

    // Off-axis point launches outward along +X with exact horizontal distance.
    computeRadialDirection(rng, 16, 16, 32, 32, 20, 16, out);
    expect(out.horizDist).toBeCloseTo(4, 6);
    expect(Math.hypot(out.x, out.z)).toBeCloseTo(1, 6);
    expect(out.x).toBeGreaterThan(0.9);

    // On-axis strike at world corner (0.5, 0.5) biases strictly inward (+X, +Z).
    for (let i = 0; i < 20; i += 1) {
      computeRadialDirection(rng, 0.5, 0.5, 32, 32, 0.5, 0.5, out);
      expect(out.x).toBeGreaterThan(0);
      expect(out.z).toBeGreaterThan(0);
    }

    // On-axis strike at interior covers all four horizontal quadrants.
    let pp = 0;
    let pn = 0;
    let np = 0;
    let nn = 0;
    for (let i = 0; i < 64; i += 1) {
      computeRadialDirection(rng, 16, 16, 32, 32, 16, 16, out);
      if (out.x >= 0 && out.z >= 0) pp += 1;
      else if (out.x >= 0 && out.z < 0) pn += 1;
      else if (out.x < 0 && out.z >= 0) np += 1;
      else nn += 1;
    }
    expect(pp).toBeGreaterThan(0);
    expect(pn).toBeGreaterThan(0);
    expect(np).toBeGreaterThan(0);
    expect(nn).toBeGreaterThan(0);
  });

  it("computes deterministic launch trajectories for boulder pushout, bounded arcs, and bounds clamping", () => {
    const radialA = { x: 1, z: 0, horizDist: 0 };
    const radialB = { x: 1, z: 0, horizDist: 0 };
    const outA = makeLaunchScratch();
    const outB = makeLaunchScratch();

    // Boulder crash with deeply buried core voxel triggers shoulder pushout and upward lift.
    const crashBatch: ExcavationBatchContext = {
      originX: 16,
      originY: 12,
      originZ: 16,
      surfaceY: 18,
      craterRadius: 5,
      speed: 75,
      boulderRadius: 4,
      maxRange: 0,
      minY: 0,
    };
    computeBallisticLaunch(
      new SeededRng(101),
      32,
      32,
      32,
      crashBatch,
      16.2,
      11.5,
      16.1,
      0.85,
      false,
      175,
      CLOD_LAUNCH_PROFILE,
      radialA,
      outA,
    );
    computeBallisticLaunch(
      new SeededRng(101),
      32,
      32,
      32,
      crashBatch,
      16.2,
      11.5,
      16.1,
      0.85,
      false,
      175,
      CLOD_LAUNCH_PROFILE,
      radialB,
      outB,
    );
    expect(outA).toEqual(outB);
    expect(Math.hypot(outA.spawnX - 16, outA.spawnZ - 16)).toBeGreaterThanOrEqual(4 * 0.78 - 1e-4);
    expect(outA.spawnY).toBeGreaterThan(12);
    expect(outA.vy).toBeGreaterThan(20);

    // Bounded impact near world edge clamps spawn inside [0.5, dim - 0.5] and crafts a bounded arc.
    const boundedBatch: ExcavationBatchContext = {
      originX: 0.2,
      originY: 10,
      originZ: 0.2,
      surfaceY: 10,
      craterRadius: 4,
      speed: 0,
      boulderRadius: 0,
      maxRange: 8,
      minY: 2,
    };
    computeBallisticLaunch(
      new SeededRng(7),
      20,
      20,
      20,
      boundedBatch,
      0.1,
      10,
      0.1,
      1,
      true,
      175,
      SPRAY_LAUNCH_PROFILE,
      radialA,
      outA,
    );
    expect(outA.spawnX).toBeGreaterThanOrEqual(0.5);
    expect(outA.spawnY).toBeGreaterThanOrEqual(0.5);
    expect(outA.spawnZ).toBeGreaterThanOrEqual(0.5);
    expect(outA.vy).toBeGreaterThan(0);
    expect(Math.hypot(outA.vx, outA.vz)).toBeGreaterThan(0);
  });

  it("sweeps ballistic particles with maxRange clamping, bounds, floor, crater escape, and solid collisions", () => {
    const grid = makeGrid(24, 24, 24);
    const pool = new EjectaPool(8);
    const sweep = makeSweepScratch();
    const dt = 1 / 60;

    // 1. Airborne integration + commitBallisticStep writes back state.
    pool.spawn(10, 15, 10, 12, 0, -6, MaterialId.Earth, 0, 1, 10, 10, 4, 10, 0, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 175, 2, sweep)).toBe("airborne");
    expect(sweep.x).toBeCloseTo(10 + 12 * dt, 5);
    expect(sweep.y).toBeCloseTo(15 - 175 * dt * dt, 5);
    commitBallisticStep(pool.data, 0, sweep, 1, 5);
    expect(pool.data.x[0]).toBeCloseTo(sweep.x, 5);
    expect(pool.data.age[0]).toBe(5);

    // 2. maxRange clamping pins radial distance to maxRange and zeroes horizontal velocity.
    pool.reset();
    pool.spawn(14.5, 15, 10, 120, 0, 0, MaterialId.Earth, 0, 0, 10, 10, 4, 10, 5, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("airborne");
    expect(Math.hypot(sweep.x - 10, sweep.z - 10)).toBeCloseTo(5, 5);
    expect(sweep.vx).toBe(0);
    expect(sweep.vz).toBe(0);

    // 3. Horizontal out-of-bounds returns out_of_bounds.
    pool.reset();
    pool.spawn(23.8, 12, 10, 60, 0, 0, MaterialId.Earth, 0, 0, 20, 10, 3, 10, 0, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("out_of_bounds");

    // 4. Floor crossing (ny < 0) returns hit_floor with last above-floor coordinates.
    pool.reset();
    pool.spawn(10.5, 0.2, 10.5, 0, -30, 0, MaterialId.Earth, 0, 0, 10, 10, 3, 10, 0, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("hit_floor");
    expect(sweep.x).toBeCloseTo(10.5, 5);
    expect(sweep.z).toBeCloseTo(10.5, 5);

    // 5. Bounded minY drop returns out_of_bounds.
    pool.reset();
    pool.spawn(10.5, 4.1, 10.5, 0, -40, 0, MaterialId.Earth, 0, 0, 10, 10, 3, 10, 8, 4);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("out_of_bounds");

    // 6. Crater escape clearance lets ascending debris pass through crater-lip solid voxels,
    //    while descending debris strikes the solid voxel cleanly.
    grid.set(10, 11, 10, MaterialId.Earth);
    pool.reset();
    pool.spawn(10.5, 10.6, 10.5, 0, 60, 0, MaterialId.Earth, 0, 1, 10, 10, 4, 10, 0, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("airborne");

    pool.reset();
    pool.spawn(10.5, 12.2, 10.5, 0, -40, 0, MaterialId.Earth, 0, 1, 10, 10, 4, 10, 0, 0);
    expect(sweepBallisticParticle(grid, pool.data, 0, dt, 1, 0, 2, sweep)).toBe("hit_solid");
    expect(sweep.hitCellX).toBe(10);
    expect(sweep.hitCellY).toBe(11);
    expect(sweep.hitCellZ).toBe(10);
    expect(Math.floor(sweep.y)).toBe(12);
  });

  it("reflects velocities off Y-floor, X-wall, Z-wall, and same-cell impacts deterministically", () => {
    const rng = new SeededRng(2026);
    const sweep = makeSweepScratch();

    // Y-floor bounce: reverses negative vy upward with lift.
    Object.assign(sweep, {
      x: 5.5,
      y: 6.1,
      z: 5.5,
      vx: 20,
      vy: -40,
      vz: -10,
      hitCellX: 5,
      hitCellY: 5,
      hitCellZ: 5,
    });
    reflectBallisticBounce(rng, sweep, SPRAY_BOUNCE_PROFILE);
    expect(sweep.vy).toBeGreaterThan(SPRAY_BOUNCE_PROFILE.floorLift);
    expect(sweep.vy).toBeLessThan(40);

    // X-wall bounce: reverses +vx into -vx and enforces minimum upward speed.
    Object.assign(sweep, {
      x: 4.9,
      y: 6.5,
      z: 5.5,
      vx: 30,
      vy: -10,
      vz: 8,
      hitCellX: 5,
      hitCellY: 6,
      hitCellZ: 5,
    });
    reflectBallisticBounce(rng, sweep, CLOD_BOUNCE_PROFILE);
    expect(sweep.vx).toBeLessThan(0);
    expect(sweep.vy).toBe(CLOD_BOUNCE_PROFILE.wallMinUpwardSpeed);

    // Z-wall bounce: reverses -vz into +vz.
    Object.assign(sweep, {
      x: 5.5,
      y: 6.5,
      z: 6.1,
      vx: 10,
      vy: 20,
      vz: -25,
      hitCellX: 5,
      hitCellY: 6,
      hitCellZ: 5,
    });
    reflectBallisticBounce(rng, sweep, SPRAY_BOUNCE_PROFILE);
    expect(sweep.vz).toBeGreaterThan(0);
    expect(sweep.vy).toBeCloseTo(20 * SPRAY_BOUNCE_PROFILE.wallVerticalDamping, 6);

    // Same-cell fallback lifts vy upward cleanly.
    Object.assign(sweep, {
      x: 5.5,
      y: 5.5,
      z: 5.5,
      vx: 10,
      vy: -20,
      vz: 5,
      hitCellX: 5,
      hitCellY: 5,
      hitCellZ: 5,
    });
    reflectBallisticBounce(rng, sweep, CLOD_BOUNCE_PROFILE);
    expect(sweep.vy).toBeGreaterThan(CLOD_BOUNCE_PROFILE.floorLift);
  });
});
