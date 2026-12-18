import { describe, expect, it } from "vitest";
import {
  Boulder3D,
  type Boulder3DImpact,
  type Boulder3DPenetrationHandler,
  type Boulder3DTransform,
} from "./boulder3d.ts";
import { MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";

const DT = 1 / 60;

/** Create a 3D world with a solid floor occupying `y = 0 .. surfaceY` (inclusive). */
function floorWorld3D(
  width: number,
  height: number,
  depth: number,
  surfaceY: number,
  material: MaterialId = MaterialId.Earth,
): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 7);
  for (let y = 0; y <= surfaceY; y += 1) {
    for (let z = 0; z < depth; z += 1) {
      for (let x = 0; x < width; x += 1) {
        world.set(x, y, z, material);
      }
    }
  }
  return world;
}

function dropUntilImpact(
  boulder: Boulder3D,
  world: VoxelWorld,
  maxSteps = 400,
  dt = DT,
  onPenetrate?: Boulder3DPenetrationHandler,
): Boulder3DImpact | null {
  for (let i = 0; i < maxSteps; i += 1) {
    const impact = boulder.step(world, dt, onPenetrate);
    if (impact) {
      return impact;
    }
  }
  return null;
}

describe("Boulder3D", () => {
  it("falls in -Y under gravity, rotates continuously, and tracks previous transform for alpha interpolation", () => {
    const world = floorWorld3D(32, 64, 32, 10);
    const boulder = new Boulder3D({
      x: 16,
      y: 54,
      z: 16,
      radius: 3,
      wx: 1.5,
      wy: -0.6,
      wz: 0.8,
    });

    const ys: number[] = [boulder.y];
    const vys: number[] = [boulder.vy];
    const interp: Boulder3DTransform = { x: 0, y: 0, z: 0, qx: 0, qy: 0, qz: 0, qw: 1, radius: 0 };

    for (let i = 0; i < 20; i += 1) {
      const prevY = boulder.y;
      const prevQw = boulder.qw;
      expect(boulder.step(world, DT)).toBeNull();
      expect(boulder.previousY).toBe(prevY);
      expect(boulder.previousQw).toBe(prevQw);
      expect(boulder.x).toBe(16);
      expect(boulder.z).toBe(16);
      expect(boulder.radius).toBe(3);

      // Quaternion stays strictly unit-length.
      const qLen = Math.hypot(boulder.qx, boulder.qy, boulder.qz, boulder.qw);
      expect(qLen).toBeCloseTo(1, 6);

      // Interpolation at alpha = 0.5 sits cleanly midway between previous and current transform.
      boulder.interpolate(0.5, interp);
      expect(interp.y).toBeCloseTo((boulder.previousY + boulder.y) * 0.5, 6);
      expect(Math.hypot(interp.qx, interp.qy, interp.qz, interp.qw)).toBeCloseTo(1, 6);

      ys.push(boulder.y);
      vys.push(boulder.vy);
    }

    expect(boulder.state).toBe("falling");
    // Orientation actually changed due to initial angular velocity.
    expect(Math.hypot(boulder.qx, boulder.qy, boulder.qz)).toBeGreaterThan(0.1);

    for (let i = 1; i < ys.length; i += 1) {
      const prev = ys[i - 1] ?? 0;
      const curr = ys[i] ?? 0;
      expect(curr).toBeLessThan(prev);
      expect(vys[i] ?? 0).toBeLessThan(vys[i - 1] ?? 0);
      if (i >= 2) {
        expect(prev - curr).toBeGreaterThan((ys[i - 2] ?? 0) - prev);
      }
    }
  });

  it("registers first contact at the sphere extent, rebounds lightly, and settles flush without retriggering", () => {
    const world = floorWorld3D(32, 64, 32, 12);
    const boulder = new Boulder3D({ x: 16.5, y: 52, z: 16.5, radius: 4 });
    const impact = dropUntilImpact(boulder, world);

    expect(impact).not.toBeNull();
    if (!impact) return;
    expect(impact.step).toBeGreaterThan(10);
    expect(impact.cellY).toBe(12);
    expect(world.get(impact.cellX, impact.cellY, impact.cellZ)).toBe(MaterialId.Earth);
    expect(Math.abs(impact.x - 16.5)).toBeLessThan(1);
    expect(Math.abs(impact.z - 16.5)).toBeLessThan(1);
    expect(impact.y).toBeCloseTo(12.5, 5);
    expect(impact.normalY).toBeGreaterThan(0.95);
    expect(impact.speed).toBeGreaterThan(60);
    expect(impact.scale).toBeGreaterThan(4);
    expect(impact.scale).toBeLessThanOrEqual(8);

    // Physical contact feel: high-speed impact on unyielding surface produces a slight damped rebound.
    expect(boulder.vy).toBeGreaterThan(0);

    // Settle completely into landed state without retriggering impact.
    for (let i = 0; i < 120; i += 1) {
      expect(boulder.step(world, DT)).toBeNull();
    }
    expect(boulder.state).toBe("landed");
    expect(boulder.impact).toBe(impact);
    expect(boulder.vy).toBe(0);
    // Bottom of sphere rests flush above surface voxel centers at y = 12.5.
    expect(boulder.y - boulder.radius).toBeGreaterThan(12.5);
    expect(boulder.y - boulder.radius).toBeLessThan(12.6);

    const restY = boulder.y;
    for (let i = 0; i < 60; i += 1) {
      expect(boulder.step(world, DT)).toBeNull();
    }
    expect(boulder.y).toBe(restY);
    expect(boulder.previousY).toBe(restY);
  });

  it("deflects laterally and gains rotational tumble when striking an off-center 3D pillar or slope", () => {
    const world = new VoxelWorld(32, 48, 32, 7);
    // Narrow stone pillar offset in both +X and +Z under the boulder's edge.
    for (let y = 0; y <= 20; y += 1) {
      world.set(18, y, 17, MaterialId.Stone);
    }
    const boulder = new Boulder3D({ x: 15.5, y: 40, z: 15.5, radius: 4 });
    const impact = dropUntilImpact(boulder, world);

    expect(impact).not.toBeNull();
    if (!impact) return;
    expect(impact.cellX).toBe(18);
    expect(impact.cellY).toBe(20);
    expect(impact.cellZ).toBe(17);
    // Contact normal tilts away from the pillar toward (-X, +Y, -Z).
    expect(impact.normalX).toBeLessThan(-0.2);
    expect(impact.normalZ).toBeLessThan(-0.1);
    // Deflected laterally away from the pillar and imparted rotational tumble.
    expect(boulder.vx).toBeLessThan(-2);
    expect(boulder.vz).toBeLessThan(-1);
    expect(Math.hypot(boulder.wx, boulder.wy, boulder.wz)).toBeGreaterThan(0.5);
  });

  it("registers a 1-voxel thin horizontal layer crossed in a single fast step without tunneling", () => {
    const world = new VoxelWorld(24, 96, 24, 7);
    for (let z = 0; z < 24; z += 1) {
      for (let x = 0; x < 24; x += 1) {
        world.set(x, 40, z, MaterialId.Clay);
      }
    }
    const boulder = new Boulder3D(
      { x: 12, y: 60, z: 12, radius: 2, vy: -1200 },
      { maxSpeed: 1200, restitution: 0 },
    );

    // A single 1/60s step travels ~20 voxels, crossing right past y = 40.
    const impact = boulder.step(world, DT);
    expect(impact).not.toBeNull();
    expect(impact?.cellY).toBe(40);
    expect(boulder.state).toBe("landed");
    expect(boulder.y - boulder.radius).toBeGreaterThan(40);
    expect(boulder.y).toBeLessThan(44);
  });

  it("treats out-of-bounds space as open air and exits empty or cleared worlds cleanly", () => {
    // Side exit through -X in an empty world.
    const emptyWorld = new VoxelWorld(20, 24, 20, 7);
    const sideBoulder = new Boulder3D({ x: 2, y: 18, z: 10, radius: 3, vx: -30 });
    expect(dropUntilImpact(sideBoulder, emptyWorld)).toBeNull();
    expect(sideBoulder.state).toBe("exited");
    expect(sideBoulder.impact).toBeNull();
    const frozenX = sideBoulder.x;
    expect(sideBoulder.step(emptyWorld, DT)).toBeNull();
    expect(sideBoulder.x).toBe(frozenX);

    // Bottom exit through y <= 0 after clearing a populated world, starting above top sky.
    const clearedWorld = floorWorld3D(20, 24, 20, 12);
    clearedWorld.clear();
    const dropBoulder = new Boulder3D({ x: 10, y: 30, z: 10, radius: 2.5 });
    expect(dropUntilImpact(dropBoulder, clearedWorld)).toBeNull();
    expect(dropBoulder.state).toBe("exited");
    expect(dropBoulder.impact).toBeNull();
    expect(dropBoulder.y + dropBoulder.radius).toBeLessThanOrEqual(0);
  });

  it("resumes falling when support beneath a landed boulder is excavated without retriggering impact", () => {
    const world = floorWorld3D(24, 48, 24, 20, MaterialId.Earth);
    const boulder = new Boulder3D({ x: 12.5, y: 36, z: 12.5, radius: 3 }, { restitution: 0 });
    const first = dropUntilImpact(boulder, world);
    expect(first).not.toBeNull();
    expect(boulder.state).toBe("landed");
    const firstY = boulder.y;

    // Excavate a pit directly underneath the boulder down to y = 8.
    for (let y = 9; y <= 20; y += 1) {
      for (let z = 8; z <= 17; z += 1) {
        for (let x = 8; x <= 17; x += 1) {
          world.set(x, y, z, MaterialId.Empty);
        }
      }
    }

    for (let i = 0; i < 120; i += 1) {
      expect(boulder.step(world, DT)).toBeNull();
    }
    expect(boulder.state).toBe("landed");
    expect(boulder.impact).toBe(first);
    expect(boulder.y).toBeLessThan(firstY - 10);
    expect(boulder.y - boulder.radius).toBeGreaterThan(8);
  });

  it("penetrates yieldable 3D terrain and stops cleanly against intact Stone bedrock", () => {
    const world = floorWorld3D(32, 56, 32, 28, MaterialId.Earth);
    for (let y = 0; y <= 12; y += 1) {
      for (let z = 0; z < 32; z += 1) {
        for (let x = 0; x < 32; x += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }

    const boulder = new Boulder3D(
      { x: 16, y: 48, z: 16, radius: 3.5 },
      { gravity: 110, maxSpeed: 180 },
    );

    const penetrate: Boulder3DPenetrationHandler = (bx, by, bz, r, _vx, _vy, _vz, out) => {
      const rSq = r * r;
      const minX = Math.max(0, Math.floor(bx - r));
      const maxX = Math.min(world.width - 1, Math.floor(bx + r));
      const minY = Math.max(0, Math.floor(by - r));
      const maxY = Math.min(world.height - 1, Math.floor(by + r));
      const minZ = Math.max(0, Math.floor(bz - r));
      const maxZ = Math.min(world.depth - 1, Math.floor(bz + r));

      for (let y = minY; y <= maxY; y += 1) {
        for (let z = minZ; z <= maxZ; z += 1) {
          for (let x = minX; x <= maxX; x += 1) {
            const ox = x + 0.5 - bx;
            const oy = y + 0.5 - by;
            const oz = z + 0.5 - bz;
            if (ox * ox + oy * oy + oz * oz > rSq) continue;
            if (world.get(x, y, z) === MaterialId.Stone) {
              out.blocked = true;
              out.normalX = 0;
              out.normalY = 1;
              out.normalZ = 0;
              return;
            }
          }
        }
      }

      let hardness = 0;
      for (let y = minY; y <= maxY; y += 1) {
        for (let z = minZ; z <= maxZ; z += 1) {
          for (let x = minX; x <= maxX; x += 1) {
            const ox = x + 0.5 - bx;
            const oy = y + 0.5 - by;
            const oz = z + 0.5 - bz;
            if (ox * ox + oy * oy + oz * oz > rSq) continue;
            const mat = world.get(x, y, z);
            if (mat !== MaterialId.Empty) {
              world.set(x, y, z, MaterialId.Empty);
              hardness += 0.25;
            }
          }
        }
      }
      out.excavatedHardness = hardness;
    };

    let impact: Boulder3DImpact | null = null;
    for (let i = 0; i < 180; i += 1) {
      const hit = boulder.step(world, DT, penetrate);
      if (hit) impact = hit;
    }

    expect(impact?.cellY).toBe(28);
    expect(boulder.state).toBe("landed");
    expect(boulder.y).toBeLessThan((impact?.centerY ?? 0) - 8);
    expect(boulder.y - boulder.radius).toBeGreaterThan(12);
    expect(world.get(16, 12, 16)).toBe(MaterialId.Stone);
  });

  it("resets cleanly, handles overlapping spawns, rejects invalid configs, and is bit-for-bit deterministic", () => {
    expect(() => new Boulder3D({ x: 0, y: 0, z: 0, radius: 0 })).toThrow(RangeError);
    expect(() => new Boulder3D({ x: Number.NaN, y: 0, z: 0, radius: 2 })).toThrow(RangeError);
    expect(() => new Boulder3D({ x: 0, y: 0, z: 0, radius: 2 }, { maxSpeed: 0 })).toThrow(
      RangeError,
    );
    expect(() => new Boulder3D({ x: 0, y: 0, z: 0, radius: 2 }, { restitution: 1 })).toThrow(
      RangeError,
    );

    const overlapWorld = floorWorld3D(16, 16, 16, 10);
    const overlapBoulder = new Boulder3D({ x: 8, y: 8, z: 8, radius: 2 });
    const immediate = overlapBoulder.step(overlapWorld, DT);
    expect(immediate?.step).toBe(1);
    expect(immediate?.speed).toBe(0);
    expect(overlapBoulder.state).toBe("landed");

    const run = () => {
      const world = new VoxelWorld(32, 48, 32, 42);
      world.seedTerrain();
      const rock = new Boulder3D({ x: 16.2, y: 44, z: 15.8, radius: 3, vx: 3, vz: -2, wx: 1.2 });
      const trace: number[] = [];
      let impact: Boulder3DImpact | null = null;
      for (let i = 0; i < 160; i += 1) {
        const hit = rock.step(world, DT);
        if (hit) impact = hit;
        trace.push(rock.x, rock.y, rock.z, rock.qx, rock.qy, rock.qz, rock.qw);
      }
      return { trace, impact };
    };

    const a = run();
    expect(a.impact).not.toBeNull();
    expect(run()).toEqual(a);
  });

  it("seats flush via bisection on both rigid impact and blocked crashing penetration", () => {
    const world = floorWorld3D(24, 48, 24, 14, MaterialId.Stone);
    // Rigid first contact: boulder drops onto y = 14 (voxel center y = 14.5).
    const rigid = new Boulder3D({ x: 12.5, y: 30, z: 12.5, radius: 3 }, { restitution: 0 });
    const rigidImpact = dropUntilImpact(rigid, world);
    expect(rigidImpact).not.toBeNull();
    // Flush gap above voxel center 14.5 is bounded by maxSubstep / 2^5 = 0.5 / 32 = 0.015625.
    expect(rigid.y - rigid.radius).toBeGreaterThan(14.5);
    expect(rigid.y - rigid.radius).toBeLessThanOrEqual(14.5 + 0.5 / 32 + 1e-9);

    // Blocked crashing penetration: starts crashing through open air until hitting Stone at y = 14.
    const crashingWorld = floorWorld3D(24, 48, 24, 20, MaterialId.Earth);
    for (let y = 0; y <= 14; y += 1) {
      for (let z = 0; z < 24; z += 1) {
        for (let x = 0; x < 24; x += 1) {
          crashingWorld.set(x, y, z, MaterialId.Stone);
        }
      }
    }
    const crasher = new Boulder3D(
      { x: 12.5, y: 34, z: 12.5, radius: 3 },
      { gravity: 110, maxSpeed: 180, restitution: 0 },
    );
    const onPenetrate: Boulder3DPenetrationHandler = (bx, by, bz, r, _vx, _vy, _vz, out) => {
      const rSq = r * r;
      const minX = Math.max(0, Math.floor(bx - r));
      const maxX = Math.min(crashingWorld.width - 1, Math.floor(bx + r));
      const minY = Math.max(0, Math.floor(by - r));
      const maxY = Math.min(crashingWorld.height - 1, Math.floor(by + r));
      const minZ = Math.max(0, Math.floor(bz - r));
      const maxZ = Math.min(crashingWorld.depth - 1, Math.floor(bz + r));
      for (let y = minY; y <= maxY; y += 1) {
        for (let z = minZ; z <= maxZ; z += 1) {
          for (let x = minX; x <= maxX; x += 1) {
            const ox = x + 0.5 - bx;
            const oy = y + 0.5 - by;
            const oz = z + 0.5 - bz;
            if (ox * ox + oy * oy + oz * oz > rSq) continue;
            if (crashingWorld.get(x, y, z) === MaterialId.Stone) {
              out.blocked = true;
              out.normalX = 0;
              out.normalY = 1;
              out.normalZ = 0;
              return;
            }
          }
        }
      }
      for (let y = minY; y <= maxY; y += 1) {
        for (let z = minZ; z <= maxZ; z += 1) {
          for (let x = minX; x <= maxX; x += 1) {
            const ox = x + 0.5 - bx;
            const oy = y + 0.5 - by;
            const oz = z + 0.5 - bz;
            if (ox * ox + oy * oy + oz * oz > rSq) continue;
            if (crashingWorld.get(x, y, z) !== MaterialId.Empty) {
              crashingWorld.set(x, y, z, MaterialId.Empty);
              out.excavatedHardness += 0.1;
            }
          }
        }
      }
    };

    for (let i = 0; i < 120; i += 1) {
      crasher.step(crashingWorld, DT, onPenetrate);
      if (crasher.state === "landed") break;
    }
    expect(crasher.state).toBe("landed");
    expect(crasher.y - crasher.radius).toBeGreaterThan(14.5);
    expect(crasher.y - crasher.radius).toBeLessThanOrEqual(14.5 + 0.5 / 32 + 1e-9);
  });

  it("handles large submerged contact scans exceeding initial scratch hit capacity", () => {
    const world = new VoxelWorld(24, 24, 24, 11);
    for (let y = 0; y < 24; y += 1) {
      for (let z = 0; z < 24; z += 1) {
        for (let x = 0; x < 24; x += 1) {
          if (x !== 12 || y !== 12 || z !== 12) {
            world.set(x, y, z, MaterialId.Earth);
          }
        }
      }
    }
    // Radius 5 sphere encompasses ~520 occupied voxels (> 256 initial scratch capacity).
    const buried = new Boulder3D({ x: 12.2, y: 12.3, z: 11.9, radius: 5 });
    const impact = buried.step(world, DT);

    expect(impact).not.toBeNull();
    if (!impact) return;
    expect(world.get(impact.cellX, impact.cellY, impact.cellZ)).toBe(MaterialId.Earth);
    // Nearest occupied voxel to centroid (~12.19, 12.32, 11.90) is (12, 12, 11), since (12, 12, 12) is empty.
    expect(impact.cellX).toBe(12);
    expect(impact.cellY).toBe(12);
    expect(impact.cellZ).toBe(11);
    expect(Math.hypot(impact.normalX, impact.normalY, impact.normalZ)).toBeCloseTo(1, 6);
  });
});
