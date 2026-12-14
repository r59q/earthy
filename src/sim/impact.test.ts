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

/** Count every material/shade pair, including empty cells. */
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
      if (material !== MaterialId.Empty) occupied += 1;
      const key = material * 256 + shade;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  expect(world.activeParticles).toBe(occupied);
  return counts;
}

function settle(world: ParticleWorld): void {
  for (let i = 0; i < 100 && world.isSettling; i += 1) world.step();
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

    // Airborne material changes position across multiple fixed steps.
    const air = world.cells.subarray(0, cellY * world.width);
    expect(air).toContain(MaterialId.Grass);
    expect(air).toContain(MaterialId.Clay);
    for (let i = 0; i < 4; i += 1) {
      const previous = air.slice();
      world.step();
      expect(air).not.toEqual(previous);
      expect(inventory(world)).toEqual(before);
    }

    settle(world);
    expect(inventory(world)).toEqual(before);
    expect(world.get(cellX, cellY)).toBe(MaterialId.Empty);
    const rim = world.indexOf(cellX, cellY - 1);
    expect(world.cells.slice(rim - 2 * scale, rim).some(Boolean)).toBe(true);
    expect(world.cells.slice(rim + 1, rim + 2 * scale + 1).some(Boolean)).toBe(true);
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
});
