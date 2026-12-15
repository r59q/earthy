import { describe, expect, it } from "vitest";
import { MATERIALS, MaterialId } from "./materials.ts";
import { ParticleWorld } from "./world.ts";

const contact = { cellX: 24, cellY: 16, scale: 8 };

function layeredPatch(seed = 42): ParticleWorld {
  const world = new ParticleWorld(64, 32, seed);
  const layers = [MaterialId.Grass, MaterialId.Earth, MaterialId.Earth, MaterialId.Clay];
  for (let y = contact.cellY; y < world.height; y += 1) {
    for (let x = 0; x < world.width; x += 1) {
      world.set(x, y, layers[y - contact.cellY] ?? MaterialId.Stone);
    }
  }
  return world;
}

/** Count every occupied material/shade pair across the grid and airborne ejecta. */
function inventory(world: ParticleWorld): Map<number, number> {
  const counts = new Map<number, number>();
  let occupied = 0;
  for (let y = 0; y < world.height; y += 1) {
    for (let x = 0; x < world.width; x += 1) {
      const material = world.get(x, y);
      const shade = world.getShade(x, y);
      if (shade >= MATERIALS[material].palette.length) {
        throw new Error(`Invalid shade ${shade} at (${x}, ${y})`);
      }
      if (material !== MaterialId.Empty) {
        occupied += 1;
        const key = material * 256 + shade;
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
  }
  for (let i = 0; i < world.ejectaCount; i += 1) {
    const material = (world.ejectaMaterial[i] ?? MaterialId.Empty) as MaterialId;
    const shade = world.ejectaShade[i] ?? 0;
    if (shade >= MATERIALS[material].palette.length) {
      throw new Error(`Invalid ejecta shade ${shade} at index ${i}`);
    }
    const key = material * 256 + shade;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  expect(world.gridParticles).toBe(occupied);
  expect(world.activeParticles).toBe(occupied + world.ejectaCount);
  return counts;
}

function settle(world: ParticleWorld): void {
  for (let i = 0; i < 240 && world.isSettling; i += 1) world.step();
  expect(world.isSettling).toBe(false);
}

describe("ParticleWorld terrain impact", () => {
  it("throws the struck layers over the rim, then settles into a persistent dent", () => {
    const world = layeredPatch();
    const before = inventory(world);
    const { cellX, cellY, scale } = contact;
    world.applyImpact(contact);
    expect(world.get(cellX, cellY)).toBe(MaterialId.Empty);
    expect(world.get(cellX, cellY + 2)).toBe(MaterialId.Empty);
    expect(world.get(cellX, cellY + 4)).toBe(MaterialId.Stone);
    expect(inventory(world)).toEqual(before);

    // Airborne ejecta contain the struck layers and move across multiple fixed steps.
    const launched = world.ejectaMaterial.subarray(0, world.ejectaCount);
    expect(launched).toContain(MaterialId.Grass);
    expect(launched).toContain(MaterialId.Clay);
    for (let i = 0; i < 4; i += 1) {
      const prevY = world.ejectaY.slice(0, world.ejectaCount);
      world.step();
      expect(world.ejectaY.slice(0, world.ejectaCount)).not.toEqual(prevY);
      expect(inventory(world)).toEqual(before);
    }

    settle(world);
    expect(world.ejectaCount).toBe(0);
    expect(world.activeParticles).toBeLessThanOrEqual(
      Array.from(before.values()).reduce((sum, n) => sum + n, 0),
    );
    expect(world.get(cellX, cellY)).toBe(MaterialId.Empty);
    const rim = world.indexOf(cellX, cellY - 1);
    expect(world.cells.slice(rim - 2 * scale, rim).some(Boolean)).toBe(true);
    expect(world.cells.slice(rim + 1, rim + 2 * scale + 1).some(Boolean)).toBe(true);
    const air = world.cells.subarray(0, cellY * world.width);
    for (let i = 0; i < air.length; i += 1) {
      if (air[i] !== MaterialId.Empty) {
        expect(world.cells[i + world.width]).not.toBe(MaterialId.Empty);
      }
    }

    const cells = world.cells.slice();
    const shades = world.shades.slice();
    for (let i = 0; i < 120; i += 1) world.step();
    expect(world.cells).toEqual(cells);
    expect(world.shades).toEqual(shades);
  });

  it("uses the supplied radius and location, including on an uneven surface", () => {
    const world = layeredPatch();
    const hit = { cellX: 45, cellY: 14, scale: 3.5 };
    world.set(45, 14, MaterialId.Stone);
    world.set(45, 15, MaterialId.Clay);
    const before = inventory(world);
    world.applyImpact(hit);
    settle(world);
    expect(world.get(45, 14)).toBe(MaterialId.Empty);
    expect(world.get(45, 15)).toBe(MaterialId.Empty);
    expect(world.get(45, 16)).toBe(MaterialId.Grass);
    expect(world.get(contact.cellX, contact.cellY)).toBe(MaterialId.Grass);
    expect(inventory(world)).toEqual(before);
  });

  it.each([0, 24, 63])("leaves a one-cell dent for a small hit at x = %i", (cellX) => {
    const world = layeredPatch();
    const before = inventory(world);
    world.applyImpact({ ...contact, cellX, scale: 1 });
    expect(world.isSettling).toBe(true);
    settle(world);
    expect(world.get(cellX, contact.cellY)).toBe(MaterialId.Empty);
    expect(world.get(cellX, contact.cellY + 1)).toBe(MaterialId.Earth);
    expect(inventory(world)).toEqual(before);
  });

  it.each([0, 63])("clips an edge strike at x = %i without disturbing distant cells", (cellX) => {
    const world = layeredPatch();
    const cells = world.cells.slice();
    const shades = world.shades.slice();
    world.applyImpact({ ...contact, cellX });
    expect(world.isSettling).toBe(true);
    expect(world.get(cellX, contact.cellY)).toBe(MaterialId.Empty);
    inventory(world);
    settle(world);
    inventory(world);
    for (let i = 0; i < cells.length; i += 1) {
      if (Math.abs((i % world.width) - cellX) > 2 * contact.scale) {
        expect(world.cells[i]).toBe(cells[i]);
        expect(world.shades[i]).toBe(shades[i]);
      }
    }
  });

  it("ignores empty and out-of-bounds contacts even when the radius overlaps solids", () => {
    const world = layeredPatch();
    const cells = world.cells.slice();
    const shades = world.shades.slice();
    world.applyImpact({ ...contact, cellY: contact.cellY - 1 });
    world.applyImpact({ ...contact, cellX: -1 });
    world.applyImpact({ ...contact, cellX: world.width });
    world.applyImpact({ ...contact, scale: 0 });
    expect(world.isSettling).toBe(false);
    world.step();
    expect(world.cells).toEqual(cells);
    expect(world.shades).toEqual(shades);
    inventory(world);
  });

  it("bounds very large hits and lets debris drop out of a thin ledge", () => {
    const world = new ParticleWorld(150, 100, 8);
    for (let x = 50; x <= 100; x += 1) world.set(x, 40, MaterialId.Clay);
    world.applyImpact({ cellX: 75, cellY: 40, scale: Number.MAX_VALUE });
    expect(world.isSettling).toBe(true);
    expect(world.get(50, 40)).toBe(MaterialId.Clay);
    expect(world.get(100, 40)).toBe(MaterialId.Clay);
    settle(world);
    expect(world.tick).toBeLessThan(240);
    expect(world.cells.subarray(41 * world.width).some(Boolean)).toBe(false);
    inventory(world);
  });

  it("cancels pending movement on reset and clear", () => {
    const world = layeredPatch();
    world.applyImpact(contact);
    world.step();
    expect(world.isSettling).toBe(true);
    const cells = world.cells.slice();
    const shades = world.shades.slice();
    world.resetImpact();
    expect(world.isSettling).toBe(false);
    for (let i = 0; i < 40; i += 1) world.step();
    expect(world.cells).toEqual(cells);
    expect(world.shades).toEqual(shades);

    world.applyImpact({ ...contact, cellX: 50 });
    expect(world.isSettling).toBe(true);
    world.clear();
    expect(world.isSettling).toBe(false);
    world.step();
    expect(world.activeParticles).toBe(0);
    expect(world.cells.some(Boolean)).toBe(false);
  });

  it("replays identical cell and shade motion for equal seeds", () => {
    const a = layeredPatch(101);
    const b = layeredPatch(101);
    a.applyImpact(contact);
    b.applyImpact(contact);
    for (let i = 0; i < 240; i += 1) {
      expect(b.cells).toEqual(a.cells);
      expect(b.shades).toEqual(a.shades);
      expect(b.ejectaCount).toBe(a.ejectaCount);
      expect(b.isSettling).toBe(a.isSettling);
      if (!a.isSettling) break;
      a.step();
      b.step();
    }
    expect(a.isSettling).toBe(false);
  });
});
