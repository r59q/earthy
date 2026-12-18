import { describe, expect, it } from "vitest";
import {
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

  it("classifies powder and liquid phases as mobile materials, including custom specs", () => {
    expect(isMobileMaterial(MaterialId.Empty)).toBe(false);
    expect(isMobileMaterial(MaterialId.Sand)).toBe(true);
    expect(isMobileMaterial(MaterialId.Water)).toBe(true);
    expect(isMobileMaterial(MaterialId.Stone)).toBe(false);
    expect(isMobileMaterial(MaterialId.Clay)).toBe(false);
    expect(isMobileMaterial(MaterialId.Earth)).toBe(false);
    expect(isMobileMaterial(MaterialId.Grass)).toBe(false);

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
    } finally {
      delete registry[customPowder];
      delete registry[customLiquid];
      delete registry[customSolid];
    }
  });
});
