import { describe, expect, it } from "vitest";
import {
  BRUSH_MATERIALS,
  getCompactedMaterial,
  isCompactableMaterial,
  isLoosePowder,
  isMobileMaterial,
  MATERIALS,
  MaterialId,
  type MaterialSpec,
  UNYIELDING_HARDNESS,
} from "./materials.ts";

describe("materials", () => {
  it("defines complete, bounded physical properties for every MaterialId", () => {
    for (const id of Object.values(MaterialId)) {
      const spec = MATERIALS[id];
      expect(spec).toBeDefined();
      expect(spec.id).toBe(id);
      expect(spec.density).toBeGreaterThanOrEqual(0);
      expect(spec.hardness).toBeGreaterThanOrEqual(0);
      expect(spec.hardness).toBeLessThanOrEqual(1);
      expect(spec.clodCohesion).toBeGreaterThanOrEqual(0);
      expect(spec.clodCohesion).toBeLessThanOrEqual(1);
      expect(spec.slumpChance).toBeGreaterThanOrEqual(0);
      expect(spec.slumpChance).toBeLessThanOrEqual(1);
      expect(spec.tireGrip).toBeGreaterThanOrEqual(0);
      expect(spec.tireGrip).toBeLessThanOrEqual(1);
      expect(spec.palette.length).toBeGreaterThan(0);
    }

    expect(MATERIALS[MaterialId.Stone].hardness).toBeGreaterThanOrEqual(UNYIELDING_HARDNESS);
    expect(MATERIALS[MaterialId.Clay].hardness).toBeLessThan(UNYIELDING_HARDNESS);
  });

  it("defines a three-stage snow compaction progression from loose powder to dirt-like dense snow to low-grip ice", () => {
    const snow = MATERIALS[MaterialId.Snow];
    const packed = MATERIALS[MaterialId.PackedSnow];
    const ice = MATERIALS[MaterialId.Ice];

    expect(snow.phase).toBe("powder");
    expect(packed.phase).toBe("solid");
    expect(ice.phase).toBe("solid");

    expect(isCompactableMaterial(MaterialId.Snow)).toBe(true);
    expect(isCompactableMaterial(MaterialId.PackedSnow)).toBe(true);
    expect(isCompactableMaterial(MaterialId.Ice)).toBe(false);
    expect(isCompactableMaterial(MaterialId.Sand)).toBe(false);

    expect(getCompactedMaterial(MaterialId.Snow)).toBe(MaterialId.PackedSnow);
    expect(getCompactedMaterial(MaterialId.PackedSnow)).toBe(MaterialId.Ice);
    expect(getCompactedMaterial(MaterialId.Ice)).toBeNull();

    // Density and hardness increase across stages while Ice remains below unyielding bedrock.
    expect(snow.density).toBeLessThan(MATERIALS[MaterialId.Water].density);
    expect(packed.density).toBeGreaterThan(snow.density);
    expect(ice.density).toBeGreaterThan(packed.density);

    expect(snow.hardness).toBeLessThan(packed.hardness);
    expect(packed.hardness).toBeLessThan(ice.hardness);
    expect(ice.hardness).toBeLessThan(UNYIELDING_HARDNESS);

    // Dense snow acts dirt-like (firm grip & cohesion), while Ice is hard and slippery.
    expect(packed.tireGrip).toBeGreaterThan(snow.tireGrip);
    expect(ice.tireGrip).toBeLessThan(snow.tireGrip);
    expect(packed.clodCohesion).toBeGreaterThan(0.6);

    // Snow is available in the Sandbox brush palette with a unique shortcut.
    expect(BRUSH_MATERIALS.some((spec) => spec.id === MaterialId.Snow)).toBe(true);
    const shortcuts = BRUSH_MATERIALS.map((spec) => spec.shortcut);
    expect(new Set(shortcuts).size).toBe(shortcuts.length);
  });

  it("classifies powder and liquid phases as mobile materials, including custom specs", () => {
    expect(isMobileMaterial(MaterialId.Empty)).toBe(false);
    expect(isMobileMaterial(MaterialId.Sand)).toBe(true);
    expect(isMobileMaterial(MaterialId.Water)).toBe(true);
    expect(isMobileMaterial(MaterialId.Stone)).toBe(false);
    expect(isMobileMaterial(MaterialId.Clay)).toBe(false);
    expect(isMobileMaterial(MaterialId.Earth)).toBe(false);
    expect(isMobileMaterial(MaterialId.Grass)).toBe(false);
    expect(isMobileMaterial(MaterialId.Snow)).toBe(true);
    expect(isMobileMaterial(MaterialId.PackedSnow)).toBe(false);
    expect(isMobileMaterial(MaterialId.Ice)).toBe(false);

    const customPowder = 12 as MaterialId;
    const customLiquid = 13 as MaterialId;
    const customSolid = 14 as MaterialId;
    const registry = MATERIALS as Record<number, MaterialSpec>;
    registry[customPowder] = { ...MATERIALS[MaterialId.Sand], id: customPowder, key: "ash" };
    registry[customLiquid] = { ...MATERIALS[MaterialId.Water], id: customLiquid, key: "oil" };
    registry[customSolid] = { ...MATERIALS[MaterialId.Earth], id: customSolid, key: "peat" };
    try {
      expect(isMobileMaterial(customPowder)).toBe(true);
      expect(isMobileMaterial(customLiquid)).toBe(true);
      expect(isMobileMaterial(customSolid)).toBe(false);
      expect(isLoosePowder(MaterialId.Sand)).toBe(true);
      expect(isLoosePowder(MaterialId.Snow)).toBe(false);
      expect(isLoosePowder(MaterialId.Earth)).toBe(false);
      expect(isLoosePowder(MaterialId.Grass)).toBe(false);
      expect(isLoosePowder(MaterialId.Water)).toBe(false);
      expect(isLoosePowder(customPowder)).toBe(true);
      expect(MATERIALS[MaterialId.Sand].hardness).toBeLessThan(
        MATERIALS[MaterialId.Grass].hardness,
      );
      expect(MATERIALS[MaterialId.Sand].clodCohesion).toBeLessThan(
        MATERIALS[MaterialId.Earth].clodCohesion,
      );
    } finally {
      delete registry[customPowder];
      delete registry[customLiquid];
      delete registry[customSolid];
    }
  });
});
