import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import { demoLayerMaterial, ParticleWorld } from "./world.ts";

describe("ParticleWorld", () => {
  it.each([
    [240, 150],
    [40, 30],
    [3, 2],
  ])("seeds a bounded layered square in a %i by %i world", (width, height) => {
    const world = new ParticleWorld(width, height, 42);
    world.seedDemoScene();
    const side = Math.max(1, Math.min(width, Math.floor(height * 0.6)));
    const left = Math.floor((width - side) / 2);
    const top = height - side;

    expect(world.activeParticles).toBe(side * side);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const inside = x >= left && x < left + side && y >= top;
        const expected = inside ? demoLayerMaterial(y - top, side) : MaterialId.Empty;
        expect(world.get(x, y)).toBe(expected);
      }
    }
    if (side >= 4) {
      expect(new Set(world.cells).size).toBe(5);
      // Verify contiguous bottom-to-top ordering: Stone -> Clay -> Earth -> Grass.
      const seenOrder: MaterialId[] = [];
      for (let y = height - 1; y >= top; y -= 1) {
        const mat = world.get(left, y);
        if (seenOrder[seenOrder.length - 1] !== mat) {
          seenOrder.push(mat);
        }
      }
      expect(seenOrder).toEqual([
        MaterialId.Stone,
        MaterialId.Clay,
        MaterialId.Earth,
        MaterialId.Grass,
      ]);
    }
  });

  it("keeps the terrain stable and restores it after edits", () => {
    const world = new ParticleWorld(240, 150, 42);
    world.seedDemoScene();
    const original = world.cells.slice();
    const count = world.activeParticles;
    for (let i = 0; i < 30; i += 1) world.step();
    expect(world.cells).toEqual(original);
    expect(world.activeParticles).toBe(count);

    world.paintDisc(120, 10, 4, MaterialId.Water);
    world.paintDisc(120, 100, 4, MaterialId.Empty);
    world.step();
    world.seedDemoScene();
    expect(world.cells).toEqual(original);
    expect(world.activeParticles).toBe(count);
    expect(world.tick).toBe(0);
  });

  it("tracks active particles accurately across set, paint, and clear", () => {
    const world = new ParticleWorld(16, 16, 42);
    expect(world.activeParticles).toBe(0);

    world.set(4, 4, MaterialId.Sand);
    world.set(4, 4, MaterialId.Sand);
    expect(world.activeParticles).toBe(1);

    world.set(4, 4, MaterialId.Stone);
    expect(world.activeParticles).toBe(1);

    world.set(4, 4, MaterialId.Empty);
    expect(world.activeParticles).toBe(0);

    world.paintDisc(8, 8, 2, MaterialId.Water);
    expect(world.activeParticles).toBeGreaterThan(5);

    world.clear();
    expect(world.activeParticles).toBe(0);
    expect(world.tick).toBe(0);
  });

  it("drops sand downward under gravity and rests on a stone floor", () => {
    const world = new ParticleWorld(9, 8, 7);
    for (let x = 3; x <= 5; x += 1) {
      world.set(x, 6, MaterialId.Stone);
    }
    world.set(4, 1, MaterialId.Sand);

    for (let i = 0; i < 8; i += 1) {
      world.step();
    }

    expect(world.get(4, 6)).toBe(MaterialId.Stone);
    expect(world.get(4, 5)).toBe(MaterialId.Sand);
    expect(world.get(4, 1)).toBe(MaterialId.Empty);
  });

  it("slides sand diagonally off an unsupported ledge", () => {
    const world = new ParticleWorld(5, 5, 7);
    world.set(2, 3, MaterialId.Stone);
    world.set(2, 2, MaterialId.Sand);

    world.step();

    const slidLeft = world.get(1, 3) === MaterialId.Sand;
    const slidRight = world.get(3, 3) === MaterialId.Sand;
    expect(slidLeft || slidRight).toBe(true);
    expect(world.get(2, 2)).toBe(MaterialId.Empty);
  });

  it("sinks dense sand through water via density displacement", () => {
    const world = new ParticleWorld(5, 6, 123);
    for (let x = 1; x <= 3; x += 1) {
      world.set(x, 5, MaterialId.Stone);
    }
    world.set(1, 4, MaterialId.Stone);
    world.set(3, 4, MaterialId.Stone);
    world.set(1, 3, MaterialId.Stone);
    world.set(3, 3, MaterialId.Stone);

    world.set(2, 4, MaterialId.Water);
    world.set(2, 3, MaterialId.Sand);

    world.step();

    expect(world.get(2, 4)).toBe(MaterialId.Sand);
    expect(world.get(2, 3)).toBe(MaterialId.Water);
  });

  it("spreads water laterally along a flat surface", () => {
    const world = new ParticleWorld(11, 5, 99);
    for (let x = 0; x < world.width; x += 1) {
      world.set(x, 4, MaterialId.Stone);
    }
    world.set(5, 2, MaterialId.Water);
    world.set(5, 3, MaterialId.Water);

    for (let i = 0; i < 6; i += 1) {
      world.step();
    }

    // Both water particles should now lie on row 3, spread apart rather than stacked.
    let waterOnFloor = 0;
    for (let x = 0; x < world.width; x += 1) {
      if (world.get(x, 3) === MaterialId.Water) {
        waterOnFloor += 1;
      }
    }
    expect(waterOnFloor).toBe(2);
    expect(world.get(5, 2)).toBe(MaterialId.Empty);
  });

  it("produces deterministic results for identical seeds", () => {
    const run = () => {
      const world = new ParticleWorld(40, 30, 1337);
      world.seedDemoScene();
      for (let i = 0; i < 20; i += 1) {
        world.step();
      }
      return { cells: Array.from(world.cells), shades: Array.from(world.shades) };
    };

    expect(run()).toEqual(run());
  });
});
