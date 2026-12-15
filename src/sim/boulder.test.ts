import { describe, expect, it } from "vitest";
import { Boulder, type BoulderImpact } from "./boulder.ts";
import { MaterialId } from "./materials.ts";
import { ParticleWorld } from "./world.ts";

const DT = 1 / 60;

/** World with a solid floor whose top row is `surfaceY`. */
function floorWorld(
  width: number,
  height: number,
  surfaceY: number,
  thickness = height,
): ParticleWorld {
  const world = new ParticleWorld(width, height, 7);
  for (let y = surfaceY; y < Math.min(height, surfaceY + thickness); y += 1) {
    for (let x = 0; x < width; x += 1) {
      world.set(x, y, MaterialId.Earth);
    }
  }
  return world;
}

function dropUntilImpact(
  boulder: Boulder,
  world: ParticleWorld,
  maxSteps = 600,
  dt = DT,
): BoulderImpact | null {
  for (let i = 0; i < maxSteps; i += 1) {
    const impact = boulder.step(world, dt);
    if (impact) return impact;
  }
  return null;
}

describe("Boulder", () => {
  it("falls as one body over many fixed steps and accelerates downward", () => {
    const world = floorWorld(80, 120, 100);
    const boulder = new Boulder({ x: 40, y: 10, radius: 5 });
    const positions: number[] = [boulder.y];
    const speeds: number[] = [boulder.vy];

    for (let i = 0; i < 20; i += 1) {
      expect(boulder.step(world, DT)).toBeNull();
      positions.push(boulder.y);
      speeds.push(boulder.vy);
      expect(boulder.radius).toBe(5);
      expect(boulder.x).toBe(40);
      expect(boulder.previousY).toBe(positions[i]);
    }

    expect(boulder.state).toBe("falling");
    for (let i = 1; i < positions.length; i += 1) {
      const prev = positions[i - 1] ?? 0;
      const curr = positions[i] ?? 0;
      expect(curr).toBeGreaterThan(prev);
      expect(speeds[i] ?? 0).toBeGreaterThan(speeds[i - 1] ?? 0);
      if (i >= 2) {
        // Each step covers more ground than the last.
        expect(curr - prev).toBeGreaterThan(prev - (positions[i - 2] ?? 0));
      }
    }
    // Heavy but readable: still well above the floor after a third of a second.
    expect(boulder.y + boulder.radius).toBeLessThan(100);
  });

  it("registers first contact at the boulder's extent and the actual surface", () => {
    const world = floorWorld(80, 120, 100);
    const boulder = new Boulder({ x: 40.5, y: 10, radius: 6 });
    const impact = dropUntilImpact(boulder, world);

    expect(impact).not.toBeNull();
    if (!impact) return;
    expect(impact.step).toBeGreaterThan(10);
    expect(boulder.state).toBe("landed");
    expect(boulder.impact).toBe(impact);
    expect(impact.cellY).toBe(100);
    expect(world.get(impact.cellX, impact.cellY)).toBe(MaterialId.Earth);
    expect(Math.abs(impact.x - 40.5)).toBeLessThan(1);
    expect(impact.y).toBeCloseTo(100.5, 5);
    expect(impact.radius).toBe(6);
    expect(impact.speed).toBeGreaterThan(100);
    expect(impact.scale).toBeGreaterThan(6);
    expect(impact.scale).toBeLessThanOrEqual(12);
    // Rests flush: bottom of the disc sits just above the surface cell centers.
    expect(impact.centerY + 6).toBeLessThan(100.5);
    expect(impact.centerY + 6).toBeGreaterThan(100.5 - 0.1);
    expect(boulder.y).toBe(impact.centerY);
  });

  it("hits terrain under its edge rather than only under its center", () => {
    const world = new ParticleWorld(60, 80, 7);
    // A narrow pillar offset from the boulder's center but within its radius.
    for (let y = 60; y < 80; y += 1) world.set(34, y, MaterialId.Stone);
    const boulder = new Boulder({ x: 30, y: 5, radius: 6 });
    const impact = dropUntilImpact(boulder, world);

    expect(impact?.cellX).toBe(34);
    expect(impact?.cellY).toBe(60);
  });

  it("does not retrigger the strike on further steps at rest", () => {
    const world = floorWorld(40, 60, 50);
    const boulder = new Boulder({ x: 20, y: 5, radius: 4 });
    const impact = dropUntilImpact(boulder, world);
    expect(impact).not.toBeNull();
    const restY = boulder.y;

    for (let i = 0; i < 120; i += 1) {
      expect(boulder.step(world, DT)).toBeNull();
    }
    expect(boulder.impact).toBe(impact);
    expect(boulder.y).toBe(restY);
    expect(boulder.previousY).toBe(restY);
  });

  it("registers a thin surface crossed in a single fast step", () => {
    const world = new ParticleWorld(40, 200, 7);
    for (let x = 0; x < 40; x += 1) world.set(x, 60, MaterialId.Clay);
    const boulder = new Boulder({ x: 20, y: 40, radius: 2, vy: 1200 }, { maxSpeed: 1200 });

    // A single step travels ~20 cells, from well above to well below the one-cell layer.
    const impact = boulder.step(world, DT);
    expect(impact).not.toBeNull();
    expect(impact?.cellY).toBe(60);
    // Stopped against the layer rather than past it (the disc's lowest sampled cell
    // centers sit half a cell off-axis here, so its exact bottom may dip slightly).
    expect(boulder.y + boulder.radius).toBeLessThan(61);
    expect(boulder.y).toBeGreaterThan(55);
  });

  it("caps per-step travel at terminal speed", () => {
    const world = new ParticleWorld(40, 4000, 7);
    const boulder = new Boulder({ x: 20, y: 5, radius: 3 }, { gravity: 220, maxSpeed: 300 });
    for (let i = 0; i < 300; i += 1) boulder.step(world, DT);
    expect(boulder.vy).toBe(300);
    const before = boulder.y;
    boulder.step(world, DT);
    expect(boulder.y - before).toBeCloseTo(300 * DT, 9);
  });

  it("leaves an empty world without a spurious boundary impact", () => {
    const world = new ParticleWorld(30, 40, 7);
    const boulder = new Boulder({ x: 2, y: 5, radius: 4, vx: -20 });
    expect(dropUntilImpact(boulder, world)).toBeNull();
    expect(boulder.state).toBe("exited");
    expect(boulder.impact).toBeNull();

    const exitedY = boulder.y;
    expect(boulder.step(world, DT)).toBeNull();
    expect(boulder.y).toBe(exitedY);
  });

  it("falls out through the bottom of a cleared world", () => {
    const world = floorWorld(30, 40, 30);
    world.clear();
    const boulder = new Boulder({ x: 15, y: -10, radius: 3 });
    expect(dropUntilImpact(boulder, world)).toBeNull();
    expect(boulder.state).toBe("exited");
    expect(boulder.y - boulder.radius).toBeGreaterThanOrEqual(world.height);
  });

  it("restores initial motion without stale contact state on reset", () => {
    const world = floorWorld(40, 60, 50);
    const spawn = { x: 20, y: 5, radius: 4 };
    const boulder = new Boulder(spawn);
    const firstTrace: number[] = [];
    for (let i = 0; i < 5; i += 1) {
      boulder.step(world, DT);
      firstTrace.push(boulder.y);
    }
    const first = dropUntilImpact(boulder, world);
    expect(first).not.toBeNull();

    boulder.reset();
    expect(boulder.state).toBe("falling");
    expect(boulder.impact).toBeNull();
    expect(boulder.x).toBe(20);
    expect(boulder.y).toBe(5);
    expect(boulder.vy).toBe(0);
    const secondTrace: number[] = [];
    for (let i = 0; i < 5; i += 1) {
      boulder.step(world, DT);
      secondTrace.push(boulder.y);
    }
    expect(secondTrace).toEqual(firstTrace);
    expect(dropUntilImpact(boulder, world)).toEqual(first);

    boulder.reset({ x: 10, y: 2, radius: 2 });
    expect(boulder.radius).toBe(2);
    expect(dropUntilImpact(boulder, world)?.cellY).toBe(50);
  });

  it("strikes immediately when spawned overlapping terrain", () => {
    const world = floorWorld(20, 20, 10);
    const boulder = new Boulder({ x: 10, y: 10, radius: 3 });
    const impact = boulder.step(world, DT);
    expect(impact?.step).toBe(1);
    expect(impact?.speed).toBe(0);
    expect(boulder.step(world, DT)).toBeNull();
  });

  it("produces identical results for identical initial conditions", () => {
    const run = () => {
      const world = new ParticleWorld(120, 90, 99);
      world.seedDemoScene();
      const boulder = new Boulder({ x: 61.3, y: 4, radius: 5, vx: 7 });
      const trace: number[] = [];
      let impact: BoulderImpact | null = null;
      for (let i = 0; i < 200 && !impact; i += 1) {
        impact = boulder.step(world, DT);
        trace.push(boulder.x, boulder.y);
      }
      return { trace, impact };
    };

    const a = run();
    expect(a.impact).not.toBeNull();
    expect(run()).toEqual(a);
  });

  it("rejects invalid configuration", () => {
    expect(() => new Boulder({ x: 0, y: 0, radius: 0 })).toThrow(RangeError);
    expect(() => new Boulder({ x: Number.NaN, y: 0, radius: 2 })).toThrow(RangeError);
    expect(() => new Boulder({ x: 0, y: 0, radius: 2 }, { maxSpeed: 0 })).toThrow(RangeError);
  });

  it("penetrates yieldable terrain and stops when blocked by bedrock", () => {
    const world = floorWorld(60, 80, 40);
    for (let y = 55; y < 80; y += 1) {
      for (let x = 0; x < 60; x += 1) {
        world.set(x, y, MaterialId.Stone);
      }
    }
    const boulder = new Boulder({ x: 30, y: 10, radius: 5 }, { gravity: 140, maxSpeed: 180 });
    const penetrate = (bx: number, by: number, r: number): number => {
      let hardness = 0;
      for (let y = Math.max(0, Math.floor(by - r)); y <= Math.min(79, Math.floor(by + r)); y += 1) {
        for (
          let x = Math.max(0, Math.floor(bx - r));
          x <= Math.min(59, Math.floor(bx + r));
          x += 1
        ) {
          const ox = x + 0.5 - bx;
          const oy = y + 0.5 - by;
          if (ox * ox + oy * oy > r * r) continue;
          const mat = world.get(x, y);
          if (mat === MaterialId.Stone) return -1;
          if (mat !== MaterialId.Empty) {
            world.set(x, y, MaterialId.Empty);
            hardness += 0.2;
          }
        }
      }
      return hardness;
    };

    let impact: BoulderImpact | null = null;
    for (let i = 0; i < 120; i += 1) {
      const hit = boulder.step(world, DT, penetrate);
      if (hit) impact = hit;
    }

    expect(impact?.cellY).toBe(40);
    expect(boulder.state).toBe("landed");
    expect(boulder.y).toBeGreaterThan(impact?.centerY ?? 0);
    expect(boulder.y + boulder.radius).toBeLessThan(56);
    expect(world.get(30, 55)).toBe(MaterialId.Stone);
  });
});
