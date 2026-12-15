import { describe, expect, it, vi } from "vitest";
import { MaterialId } from "./materials.ts";
import { ParticleWorld } from "./world.ts";

function createDemo(): ParticleWorld {
  const world = new ParticleWorld(240, 150);
  world.seedDemoScene();
  return world;
}

function advance(world: ParticleWorld, ticks: number): void {
  for (let i = 0; i < ticks; i += 1) world.step(1 / 60);
}

describe("Boulder demo", () => {
  it("strikes the grass once, displaces it locally and rests on the crater floor", () => {
    const world = createDemo();
    const rock = world.boulder;
    if (!rock) throw new Error("Missing boulder");
    const applyImpact = vi.spyOn(world, "applyImpact");
    const initialY = rock.y;
    const initial = world.cells.slice();
    expect(initialY - rock.radius).toBeGreaterThan(0);

    advance(world, 30);
    expect(rock.y).toBeGreaterThan(initialY);
    expect(rock.y + rock.radius).toBeLessThan(60);
    expect(world.cells).toEqual(initial);
    while (!rock.impact && world.tick < 120) world.step();
    const impact = rock.impact;
    if (!impact) throw new Error("Missed the target");
    expect(impact.step).toBe(world.tick);
    expect(impact.cellY).toBe(60);
    expect(rock.y + rock.radius).toBeCloseTo(60.5, 1);
    expect(applyImpact).toHaveBeenCalledWith(impact);
    expect(world.get(impact.cellX, impact.cellY)).toBe(MaterialId.Empty);
    expect(world.get(75, 60)).toBe(MaterialId.Grass);
    expect(world.isSettling).toBe(true);
    const air = world.cells.subarray(0, 60 * world.width);
    expect(air).toContain(MaterialId.Grass);
    const spray = air.slice();
    advance(world, 5);
    expect(air).not.toEqual(spray);

    advance(world, 100);
    expect(world.isSettling).toBe(false);
    expect(rock.state).toBe("landed");
    expect(rock.y).toBeGreaterThan(impact.centerY);
    const floor = Math.round(rock.y + rock.radius);
    expect(world.get(impact.cellX, floor - 1)).toBe(MaterialId.Empty);
    expect(world.get(impact.cellX, floor)).toBe(MaterialId.Grass);
    const settled = world.cells.slice();
    const restY = rock.y;
    advance(world, 120);
    expect(rock.y).toBe(restY);
    expect(world.cells).toEqual(settled);
    expect(applyImpact).toHaveBeenCalledTimes(1);
  });

  it("replays the same seeded scene from mid-drop, mid-impact and after settling", () => {
    const world = createDemo();
    const start = world.shades.slice();
    const spawn = world.boulder?.y;
    advance(world, 120);
    const result = world.cells.slice();
    const shades = world.shades.slice();
    const hit = world.boulder?.impact;
    if (!hit) throw new Error("Missed the target");

    for (const ticks of [20, hit.step, 120]) {
      world.seedDemoScene();
      advance(world, ticks);
      world.seedDemoScene();
      expect(world.tick).toBe(0);
      expect(world.isSettling).toBe(false);
      expect(world.boulder?.y).toBe(spawn);
      expect(world.boulder?.impact).toBeNull();
      expect(world.shades).toEqual(start);
      advance(world, 120);
      expect(world.boulder?.impact).toEqual(hit);
      expect(world.cells).toEqual(result);
      expect(world.shades).toEqual(shades);
    }
  });

  it("cancels the drop and any moving debris on Clear, even with new terrain", () => {
    const world = createDemo();
    for (const ticks of [20, 65]) {
      world.seedDemoScene();
      advance(world, ticks);
      world.clear();
      expect(world.boulder).toBeNull();
      expect(world.activeParticles).toBe(0);
      expect(world.isSettling).toBe(false);
      world.paintDisc(120, 60, 5, MaterialId.Stone);
      const painted = world.cells.slice();
      advance(world, 120);
      expect(world.cells).toEqual(painted);
    }
  });
});
