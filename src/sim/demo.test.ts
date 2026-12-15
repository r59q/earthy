import { describe, expect, it } from "vitest";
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
  it("plows through grass and earth into clay, sprays layered ejecta, and settles cleanly", () => {
    const world = createDemo();
    const rock = world.boulder;
    if (!rock) throw new Error("Missing boulder");
    const initialY = rock.y;
    const initial = world.cells.slice();
    expect(initialY - rock.radius).toBeGreaterThan(0);

    // Freefall through clear air before contact.
    advance(world, 25);
    expect(rock.y).toBeGreaterThan(initialY);
    expect(rock.y + rock.radius).toBeLessThan(60);
    expect(world.cells).toEqual(initial);

    // Advance until first contact with Grass at y = 60.
    while (!rock.impact && world.tick < 120) world.step();
    const impact = rock.impact;
    if (!impact) throw new Error("Missed the target");
    expect(impact.step).toBe(world.tick);
    expect(impact.cellY).toBe(60);
    expect(rock.state).toBe("crashing");
    expect(world.isSettling).toBe(true);
    expect(world.ejectaCount).toBeGreaterThan(0);
    expect(world.get(75, 60)).toBe(MaterialId.Grass);

    // Track all materials launched as airborne ejecta during the crash.
    const seenEjecta = new Set<MaterialId>();
    for (let t = 0; t < 60; t += 1) {
      for (let i = 0; i < world.ejectaCount; i += 1) {
        seenEjecta.add((world.ejectaMaterial[i] ?? MaterialId.Empty) as MaterialId);
      }
      world.step();
    }
    expect(seenEjecta.has(MaterialId.Grass)).toBe(true);
    expect(seenEjecta.has(MaterialId.Earth)).toBe(true);
    expect(seenEjecta.has(MaterialId.Clay)).toBe(true);
    expect(seenEjecta.has(MaterialId.Stone)).toBe(false);

    // Wait for full settling.
    advance(world, 220);
    expect(world.isSettling).toBe(false);
    expect(world.ejectaCount).toBe(0);
    expect(rock.state).toBe("landed");

    // Boulder should have punched through Grass (60..71) and Earth (72..95) into Clay (96..122).
    const floor = Math.round(rock.y + rock.radius);
    expect(floor).toBeGreaterThanOrEqual(96);
    expect(floor).toBeLessThan(123);
    expect(world.get(impact.cellX, floor)).toBe(MaterialId.Clay);
    // Stone bedrock at the base remains completely intact.
    expect(world.get(impact.cellX, 123)).toBe(MaterialId.Stone);
    expect(world.get(impact.cellX, 149)).toBe(MaterialId.Stone);
    // Crater above the boulder stays visibly open.
    expect(world.get(impact.cellX, 60)).toBe(MaterialId.Empty);
    expect(world.get(impact.cellX, 75)).toBe(MaterialId.Empty);

    // Settled state stays completely calm with zero drift or floating debris.
    const settled = world.cells.slice();
    const restY = rock.y;
    advance(world, 120);
    expect(rock.y).toBe(restY);
    expect(world.cells).toEqual(settled);
    expect(world.activeParticles).toBe(world.gridParticles);
  });

  it("stops the boulder cleanly against an unyielding Stone barrier", () => {
    const world = createDemo();
    // Paint a Stone cap across the top of the terrain square.
    for (let x = 90; x <= 150; x += 1) {
      for (let y = 55; y <= 59; y += 1) {
        world.set(x, y, MaterialId.Stone);
      }
    }
    advance(world, 120);
    const rock = world.boulder;
    expect(rock?.state).toBe("landed");
    expect((rock?.y ?? 0) + (rock?.radius ?? 0)).toBeLessThanOrEqual(56);
    expect(world.get(120, 55)).toBe(MaterialId.Stone);
  });

  it("replays the same seeded scene from mid-drop, mid-crash and after settling", () => {
    const world = createDemo();
    const start = world.shades.slice();
    const spawn = world.boulder?.y;
    advance(world, 220);
    const result = world.cells.slice();
    const shades = world.shades.slice();
    const hit = world.boulder?.impact;
    if (!hit) throw new Error("Missed the target");

    for (const ticks of [20, hit.step, hit.step + 15, 220]) {
      world.seedDemoScene();
      advance(world, ticks);
      world.seedDemoScene();
      expect(world.tick).toBe(0);
      expect(world.isSettling).toBe(false);
      expect(world.ejectaCount).toBe(0);
      expect(world.boulder?.y).toBe(spawn);
      expect(world.boulder?.impact).toBeNull();
      expect(world.shades).toEqual(start);
      advance(world, 220);
      expect(world.boulder?.impact).toEqual(hit);
      expect(world.cells).toEqual(result);
      expect(world.shades).toEqual(shades);
    }
  });

  it("cancels the drop and any airborne ejecta on Clear, even with new terrain", () => {
    const world = createDemo();
    for (const ticks of [20, 55]) {
      world.seedDemoScene();
      advance(world, ticks);
      world.clear();
      expect(world.boulder).toBeNull();
      expect(world.activeParticles).toBe(0);
      expect(world.ejectaCount).toBe(0);
      expect(world.isSettling).toBe(false);
      world.paintDisc(120, 60, 5, MaterialId.Stone);
      const painted = world.cells.slice();
      advance(world, 120);
      expect(world.cells).toEqual(painted);
    }
  });
});
