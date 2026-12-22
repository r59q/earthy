import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import {
  computeStrataFrequency,
  computeStratifiedLayers,
  DEFAULT_TERRAIN_LAYER_CONFIG,
  fillStratifiedColumn,
  type StratifiedLayerConfig,
} from "./voxelTerrain.ts";
import { VoxelWorld } from "./voxelWorld.ts";

function digestWorld(world: VoxelWorld): string {
  let cellHash = 0x811c9dc5;
  let shadeHash = 0x811c9dc5;
  for (let y = 0; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        cellHash = Math.imul(cellHash ^ world.getCell(x, y, z), 0x01000193);
        shadeHash = Math.imul(shadeHash ^ world.getShade(x, y, z), 0x01000193);
      }
    }
  }
  const cHex = (cellHash >>> 0).toString(16).padStart(8, "0");
  const sHex = (shadeHash >>> 0).toString(16).padStart(8, "0");
  return `${cHex}:${sHex}:${world.activeParticles}`;
}

describe("voxelTerrain shared stratified column helpers", () => {
  it("computes strata frequency from the smaller horizontal span with a minimum wavelength of 5", () => {
    expect(computeStrataFrequency(80, 80)).toBeCloseTo(1 / (80 * 0.28), 10);
    expect(computeStrataFrequency(480, 192)).toBeCloseTo(1 / (192 * 0.28), 10);
    expect(computeStrataFrequency(10, 40)).toBeCloseTo(1 / 5, 10);
    expect(computeStrataFrequency(1, 1)).toBeCloseTo(1 / 5, 10);
  });

  it("computes valid monotonic Stone -> Clay -> Earth -> Surface bounds for noise-modulated and fixed surfaces", () => {
    const strataFreq = computeStrataFrequency(80, 80);
    const seed = 0x517cc1b7;

    // Default noise-modulated surface leaves at least 1 voxel per layer across all heights >= 4.
    for (const surfaceHeight of [4, 8, 14, 32]) {
      for (let z = 0; z < 8; z += 1) {
        for (let x = 0; x < 8; x += 1) {
          const profile = computeStratifiedLayers(
            x,
            z,
            surfaceHeight,
            strataFreq,
            seed,
            DEFAULT_TERRAIN_LAYER_CONFIG,
          );
          expect(profile.surfaceHeight).toBe(surfaceHeight);
          expect(profile.stoneTop).toBeGreaterThanOrEqual(1);
          expect(profile.clayTop).toBeGreaterThan(profile.stoneTop);
          expect(profile.earthTop).toBeGreaterThan(profile.clayTop);
          expect(profile.surfaceHeight).toBeGreaterThan(profile.earthTop);
        }
      }
    }

    // Hard cap on noise-modulated surface thickness is respected.
    const cappedConfig: StratifiedLayerConfig = {
      surface: { ratio: 0.4, noiseRatio: 0.1, minNoiseAmplitude: 1, maxThickness: 2 },
      earth: { ratio: 0.26, noiseRatio: 0.07, minNoiseAmplitude: 1 },
      clay: { ratio: 0.28, noiseRatio: 0.07, minNoiseAmplitude: 1 },
    };
    for (let x = 0; x < 16; x += 1) {
      const profile = computeStratifiedLayers(x, 3, 24, strataFreq, seed, cappedConfig);
      expect(profile.surfaceHeight - profile.earthTop).toBeLessThanOrEqual(2);
      expect(profile.surfaceHeight - profile.earthTop).toBeGreaterThanOrEqual(1);
    }

    // Fixed surface thickness is applied exactly when room allows and clamped to surfaceHeight - 3 otherwise.
    const fixedConfig: StratifiedLayerConfig = {
      surface: { fixedThickness: 4 },
      earth: { ratio: 0.22, noiseRatio: 0.06, minNoiseAmplitude: 1 },
      clay: { ratio: 0.26, noiseRatio: 0.06, minNoiseAmplitude: 1 },
    };
    const deepProfile = computeStratifiedLayers(5, 7, 14, strataFreq, seed, fixedConfig);
    expect(deepProfile.surfaceHeight - deepProfile.earthTop).toBe(4);
    expect(deepProfile.stoneTop).toBeGreaterThanOrEqual(1);

    const tightProfile = computeStratifiedLayers(5, 7, 5, strataFreq, seed, fixedConfig);
    expect(tightProfile.surfaceHeight - tightProfile.earthTop).toBe(2);
    expect(tightProfile.stoneTop).toBe(1);
    expect(tightProfile.clayTop).toBe(2);
    expect(tightProfile.earthTop).toBe(3);
  });

  it("handles short columns (< 4 voxels) with Stone bedrock and a 1-voxel surface cap", () => {
    const freq = computeStrataFrequency(12, 12);

    expect(computeStratifiedLayers(0, 0, 0, freq, 1)).toEqual({
      surfaceHeight: 0,
      stoneTop: 0,
      clayTop: 0,
      earthTop: 0,
    });
    expect(computeStratifiedLayers(0, 0, 1, freq, 1)).toEqual({
      surfaceHeight: 1,
      stoneTop: 0,
      clayTop: 0,
      earthTop: 0,
    });
    expect(computeStratifiedLayers(0, 0, 2, freq, 1)).toEqual({
      surfaceHeight: 2,
      stoneTop: 1,
      clayTop: 1,
      earthTop: 1,
    });
    expect(computeStratifiedLayers(0, 0, 3, freq, 1)).toEqual({
      surfaceHeight: 3,
      stoneTop: 2,
      clayTop: 2,
      earthTop: 2,
    });
  });

  it("fills vertical columns bottom-to-top with Stone, Clay, Earth, and the chosen surface material", () => {
    const writes: Array<{ x: number; y: number; z: number; material: MaterialId }> = [];
    const target = {
      set(x: number, y: number, z: number, material: MaterialId) {
        writes.push({ x, y, z, material });
      },
    };

    fillStratifiedColumn(
      target,
      3,
      4,
      { surfaceHeight: 6, stoneTop: 2, clayTop: 3, earthTop: 4 },
      MaterialId.Sand,
    );

    expect(writes).toEqual([
      { x: 3, y: 0, z: 4, material: MaterialId.Stone },
      { x: 3, y: 1, z: 4, material: MaterialId.Stone },
      { x: 3, y: 2, z: 4, material: MaterialId.Clay },
      { x: 3, y: 3, z: 4, material: MaterialId.Earth },
      { x: 3, y: 4, z: 4, material: MaterialId.Sand },
      { x: 3, y: 5, z: 4, material: MaterialId.Sand },
    ]);
  });

  it("preserves exact deterministic snapshots for both stratified terrain and driving course seeders", () => {
    const terrainMargin = new VoxelWorld(32, 28, 32, 1337);
    terrainMargin.seedTerrain({ margin: 3, baseHeightRatio: 0.6, reliefAmplitude: 4 });
    expect(digestWorld(terrainMargin)).toBe("0b1d45fb:8b9d6ce6:11566");

    const terrainShort = new VoxelWorld(12, 3, 12, 42);
    terrainShort.seedTerrain();
    expect(digestWorld(terrainShort)).toBe("0cb42ed5:12cf82ef:288");

    const courseDefault = new VoxelWorld(36, 24, 30, 0x1337c0de);
    courseDefault.seedDrivingCourse();
    expect(digestWorld(courseDefault)).toBe("0fcbd246:4ec8025b:12479");

    const courseCustom = new VoxelWorld(36, 24, 30, 0x1337c0de);
    courseCustom.seedDrivingCourse({
      sectionOrder: [MaterialId.Sand, MaterialId.Grass, MaterialId.Stone],
      sandDepth: 6,
      corridorWidth: 16,
    });
    expect(digestWorld(courseCustom)).toBe("d629f19f:4ec8025b:12479");

    const courseShort = new VoxelWorld(12, 3, 8, 99);
    courseShort.seedDrivingCourse();
    expect(digestWorld(courseShort)).toBe("ce1ad715:91285d37:96");
  });
});
