import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { MATERIALS, MaterialId, type MaterialSpec } from "../sim/materials.ts";
import { type DisplacedSoilVoxel, launchTireDirt } from "../sim/tireDirt.ts";
import {
  CLOD_MAX_VOXELS,
  MAX_VOXEL_CLODS,
  MAX_VOXEL_DUST,
  MAX_VOXEL_EJECTA,
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
} from "../sim/voxelDebris.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  MAX_CLOD_VOXEL_INSTANCES,
  packClodInstances,
  packDustInstances,
  packEjectaInstances,
  VoxelDebrisOverlay,
} from "./debrisInstancer.ts";
import { DEFAULT_MATERIAL_PALETTE, MaterialRenderPalette } from "./materialPalette.ts";
import type { VoxelSceneContext } from "./voxelRenderer.ts";

function createMockClodView(count: number, maxVoxelsPerClod = 8): ReadonlyVoxelClodView {
  const cap = Math.max(count, 4);
  return {
    count,
    capacity: cap,
    maxVoxelsPerClod,
    totalVoxels: 0,
    x: new Float32Array(cap),
    y: new Float32Array(cap),
    z: new Float32Array(cap),
    previousX: new Float32Array(cap),
    previousY: new Float32Array(cap),
    previousZ: new Float32Array(cap),
    vx: new Float32Array(cap),
    vy: new Float32Array(cap),
    vz: new Float32Array(cap),
    qx: new Float32Array(cap),
    qy: new Float32Array(cap),
    qz: new Float32Array(cap),
    qw: new Float32Array(cap).fill(1),
    previousQx: new Float32Array(cap),
    previousQy: new Float32Array(cap),
    previousQz: new Float32Array(cap),
    previousQw: new Float32Array(cap).fill(1),
    radius: new Float32Array(cap).fill(1),
    voxelCount: new Uint8Array(cap),
    voxelOffsetX: new Float32Array(cap * maxVoxelsPerClod),
    voxelOffsetY: new Float32Array(cap * maxVoxelsPerClod),
    voxelOffsetZ: new Float32Array(cap * maxVoxelsPerClod),
    voxelMaterial: new Uint8Array(cap * maxVoxelsPerClod),
    voxelShade: new Uint8Array(cap * maxVoxelsPerClod),
  };
}

function createMockEjectaView(count: number): ReadonlyVoxelEjectaView {
  const cap = Math.max(count, 8);
  return {
    count,
    capacity: cap,
    x: new Float32Array(cap),
    y: new Float32Array(cap),
    z: new Float32Array(cap),
    previousX: new Float32Array(cap),
    previousY: new Float32Array(cap),
    previousZ: new Float32Array(cap),
    vx: new Float32Array(cap),
    vy: new Float32Array(cap),
    vz: new Float32Array(cap),
    material: new Uint8Array(cap),
    shade: new Uint8Array(cap),
  };
}

function createMockDustView(count: number): ReadonlyVoxelDustView {
  const cap = Math.max(count, 8);
  return {
    count,
    capacity: cap,
    x: new Float32Array(cap),
    y: new Float32Array(cap),
    z: new Float32Array(cap),
    previousX: new Float32Array(cap),
    previousY: new Float32Array(cap),
    previousZ: new Float32Array(cap),
    size: new Float32Array(cap),
    age: new Uint16Array(cap),
    maxAge: new Uint16Array(cap).fill(20),
    material: new Uint8Array(cap),
    shade: new Uint8Array(cap),
  };
}

function expectLinearColorMatch(
  colors: Float32Array,
  instanceIndex: number,
  material: MaterialId,
  shade: number,
): void {
  const lutOff = DEFAULT_MATERIAL_PALETTE.colorOffset(material, shade);
  const lut = DEFAULT_MATERIAL_PALETTE.linearRgbLut;
  const base = instanceIndex * 3;
  expect(colors[base]).toBeCloseTo(lut[lutOff] ?? 0, 6);
  expect(colors[base + 1]).toBeCloseTo(lut[lutOff + 1] ?? 0, 6);
  expect(colors[base + 2]).toBeCloseTo(lut[lutOff + 2] ?? 0, 6);
}

describe("debrisInstancer — clod, ejecta, and dust packing & GPU lifecycle", () => {
  it("packs tumbling multi-voxel clods with alpha interpolation, rigid rotation, and palette shades", () => {
    const clods = createMockClodView(2, 8);
    // Clod 0: 2 sub-voxels (Grass shade 1 at +0.5 X, Earth shade 2 at -0.5 X), rotating 90° around Y.
    (clods.previousX as Float32Array)[0] = 10;
    (clods.previousY as Float32Array)[0] = 20;
    (clods.previousZ as Float32Array)[0] = 30;
    (clods.x as Float32Array)[0] = 14;
    (clods.y as Float32Array)[0] = 24;
    (clods.z as Float32Array)[0] = 34;
    (clods.previousQw as Float32Array)[0] = 1;
    (clods.qy as Float32Array)[0] = Math.SQRT1_2;
    (clods.qw as Float32Array)[0] = Math.SQRT1_2;
    (clods.voxelCount as Uint8Array)[0] = 2;
    (clods.voxelOffsetX as Float32Array)[0] = 0.5;
    (clods.voxelMaterial as Uint8Array)[0] = MaterialId.Grass;
    (clods.voxelShade as Uint8Array)[0] = 1;
    (clods.voxelOffsetX as Float32Array)[1] = -0.5;
    (clods.voxelMaterial as Uint8Array)[1] = MaterialId.Earth;
    (clods.voxelShade as Uint8Array)[1] = 2;

    // Clod 1: 1 sub-voxel (Clay shade 3 at origin), testing negated quaternion shortest arc.
    (clods.previousX as Float32Array)[1] = 5;
    (clods.x as Float32Array)[1] = 5;
    (clods.previousQw as Float32Array)[1] = 1;
    (clods.qw as Float32Array)[1] = -1;
    (clods.voxelCount as Uint8Array)[1] = 1;
    (clods.voxelMaterial as Uint8Array)[8] = MaterialId.Clay;
    (clods.voxelShade as Uint8Array)[8] = 3;

    const matrices = new Float32Array(16 * 8);
    const colors = new Float32Array(3 * 8);

    // At alpha = 0 -> identity rotation around (10, 20, 30), offset along +X.
    const count0 = packClodInstances(clods, 0, DEFAULT_MATERIAL_PALETTE, matrices, colors, 8);
    expect(count0).toBe(3);
    expect(matrices[12]).toBeCloseTo(10 + 0.5 * 1.02, 5);
    expect(matrices[13]).toBeCloseTo(20, 5);
    expect(matrices[14]).toBeCloseTo(30, 5);
    expect(matrices[16 + 12]).toBeCloseTo(10 - 0.5 * 1.02, 5);
    expectLinearColorMatch(colors, 0, MaterialId.Grass, 1);
    expectLinearColorMatch(colors, 1, MaterialId.Earth, 2);
    expectLinearColorMatch(colors, 2, MaterialId.Clay, 3);

    // At alpha = 1 -> 90° Y rotation moves local +X offset to world -Z around (14, 24, 34).
    const count1 = packClodInstances(clods, 1, DEFAULT_MATERIAL_PALETTE, matrices, colors, 8);
    expect(count1).toBe(3);
    expect(matrices[12]).toBeCloseTo(14, 5);
    expect(matrices[13]).toBeCloseTo(24, 5);
    expect(matrices[14]).toBeCloseTo(34 - 0.5 * 1.02, 5);
    expect(matrices[16 + 14]).toBeCloseTo(34 + 0.5 * 1.02, 5);

    // Clod 1 with negated quaternion (-1) stays identity orientation (dot < 0 handled).
    expect(matrices[32 + 0]).toBeCloseTo(1.05, 5);
    expect(matrices[32 + 5]).toBeCloseTo(1.05, 5);
    expect(matrices[32 + 10]).toBeCloseTo(1.05, 5);

    // At alpha = 0.5 -> centroid midpoint (12, 22, 32) and 45° rotated offset.
    packClodInstances(clods, 0.5, DEFAULT_MATERIAL_PALETTE, matrices, colors, 8);
    const diag = 0.5 * 1.02 * Math.SQRT1_2;
    expect(matrices[12]).toBeCloseTo(12 + diag, 5);
    expect(matrices[13]).toBeCloseTo(22, 5);
    expect(matrices[14]).toBeCloseTo(32 - diag, 5);

    // Respects maxInstances cap cleanly.
    expect(packClodInstances(clods, 1, DEFAULT_MATERIAL_PALETTE, matrices, colors, 2)).toBe(2);

    // Zero clods returns 0 immediately without modifying buffers.
    const empty = createMockClodView(0);
    matrices.fill(-99);
    expect(packClodInstances(empty, 0.5, DEFAULT_MATERIAL_PALETTE, matrices, colors, 8)).toBe(0);
    expect(matrices[0]).toBe(-99);
  });

  it("packs single-voxel ejecta across all strata palettes with swap-remove invariance", () => {
    const strata: readonly MaterialId[] = [
      MaterialId.Grass,
      MaterialId.Earth,
      MaterialId.Clay,
      MaterialId.Stone,
      MaterialId.Sand,
      MaterialId.Water,
    ];
    const ejecta = createMockEjectaView(strata.length);

    for (let i = 0; i < strata.length; i += 1) {
      (ejecta.previousX as Float32Array)[i] = i * 2;
      (ejecta.previousY as Float32Array)[i] = 10;
      (ejecta.previousZ as Float32Array)[i] = 5;
      (ejecta.x as Float32Array)[i] = i * 2 + 4;
      (ejecta.y as Float32Array)[i] = 14;
      (ejecta.z as Float32Array)[i] = 9;
      (ejecta.material as Uint8Array)[i] = strata[i] ?? MaterialId.Earth;
      (ejecta.shade as Uint8Array)[i] = i & 3;
    }

    const matrices = new Float32Array(16 * strata.length);
    const colors = new Float32Array(3 * strata.length);

    const written = packEjectaInstances(ejecta, 0.5, DEFAULT_MATERIAL_PALETTE, matrices, colors);
    expect(written).toBe(strata.length);

    const mat4 = new THREE.Matrix4();
    for (let i = 0; i < strata.length; i += 1) {
      const mOff = i * 16;
      expect(matrices[mOff + 12]).toBeCloseTo(i * 2 + 2, 5);
      expect(matrices[mOff + 13]).toBeCloseTo(12, 5);
      expect(matrices[mOff + 14]).toBeCloseTo(7, 5);
      expect(matrices[mOff + 15]).toBe(1);

      mat4.fromArray(matrices, mOff);
      expect(mat4.determinant()).toBeGreaterThan(0.15);
      expectLinearColorMatch(colors, i, strata[i] ?? MaterialId.Earth, i & 3);
    }

    // Swap-remove invariance: copying particle 3 into slot 0 produces the exact same matrix & color.
    const expectedSlot3Matrix = Array.from(matrices.subarray(3 * 16, 4 * 16));
    const expectedSlot3Color = Array.from(colors.subarray(3 * 3, 4 * 3));

    const swapped = createMockEjectaView(1);
    (swapped.previousX as Float32Array)[0] = ejecta.previousX[3] ?? 0;
    (swapped.previousY as Float32Array)[0] = ejecta.previousY[3] ?? 0;
    (swapped.previousZ as Float32Array)[0] = ejecta.previousZ[3] ?? 0;
    (swapped.x as Float32Array)[0] = ejecta.x[3] ?? 0;
    (swapped.y as Float32Array)[0] = ejecta.y[3] ?? 0;
    (swapped.z as Float32Array)[0] = ejecta.z[3] ?? 0;
    (swapped.material as Uint8Array)[0] = ejecta.material[3] ?? 0;
    (swapped.shade as Uint8Array)[0] = ejecta.shade[3] ?? 0;

    const swapMat = new Float32Array(16);
    const swapCol = new Float32Array(3);
    packEjectaInstances(swapped, 0.5, DEFAULT_MATERIAL_PALETTE, swapMat, swapCol);
    expect(Array.from(swapMat)).toEqual(expectedSlot3Matrix);
    expect(Array.from(swapCol)).toEqual(expectedSlot3Color);

    // Zero ejecta fast path returns 0.
    expect(
      packEjectaInstances(createMockEjectaView(0), 1, DEFAULT_MATERIAL_PALETTE, swapMat, swapCol),
    ).toBe(0);
  });

  it("derives ejecta instance scale from MaterialSpec.phase for any newly defined material", () => {
    const customLiquid = 11 as MaterialId;
    const customPowder = 12 as MaterialId;
    const customSolid = 13 as MaterialId;

    const customMaterials: Record<number, MaterialSpec> = {
      ...MATERIALS,
      [customLiquid]: { ...MATERIALS[MaterialId.Water], id: customLiquid, key: "oil" },
      [customPowder]: { ...MATERIALS[MaterialId.Sand], id: customPowder, key: "ash" },
      [customSolid]: { ...MATERIALS[MaterialId.Earth], id: customSolid, key: "loam" },
    };
    const palette = new MaterialRenderPalette(customMaterials);

    expect(palette.isLiquid(customLiquid)).toBe(true);
    expect(palette.isOpaque(customLiquid)).toBe(false);
    expect(palette.isOpaque(customPowder)).toBe(true);
    expect(palette.isOpaque(customSolid)).toBe(true);

    expect(palette.ejectaScale(customLiquid, 2)).toBeCloseTo(
      palette.ejectaScale(MaterialId.Water, 2),
      6,
    );
    expect(palette.ejectaScale(customPowder, 2)).toBeCloseTo(
      palette.ejectaScale(MaterialId.Sand, 2),
      6,
    );
    expect(palette.ejectaScale(customSolid, 2)).toBeCloseTo(
      palette.ejectaScale(MaterialId.Earth, 2),
      6,
    );

    const ejecta = createMockEjectaView(3);
    (ejecta.material as Uint8Array)[0] = customLiquid;
    (ejecta.material as Uint8Array)[1] = customPowder;
    (ejecta.material as Uint8Array)[2] = customSolid;
    (ejecta.shade as Uint8Array)[0] = 1;
    (ejecta.shade as Uint8Array)[1] = 1;
    (ejecta.shade as Uint8Array)[2] = 1;

    const matrices = new Float32Array(16 * 3);
    const colors = new Float32Array(3 * 3);
    expect(packEjectaInstances(ejecta, 1, palette, matrices, colors)).toBe(3);

    const scaleOf = (i: number) => {
      const o = i * 16;
      return Math.hypot(matrices[o] ?? 0, matrices[o + 1] ?? 0, matrices[o + 2] ?? 0);
    };
    expect(scaleOf(0)).toBeCloseTo(0.58 + 1 * 0.03, 5);
    expect(scaleOf(1)).toBeCloseTo(0.64 + 1 * 0.03, 5);
    expect(scaleOf(2)).toBeCloseTo(0.72 + 1 * 0.045, 5);
  });

  it("packs dust/splash bursts with lifecycle fade-out and skips expired puffs", () => {
    const dust = createMockDustView(3);
    // Particle 0: fresh puff (age 2 / 20)
    (dust.previousX as Float32Array)[0] = 4;
    (dust.x as Float32Array)[0] = 6;
    (dust.y as Float32Array)[0] = 12;
    (dust.previousY as Float32Array)[0] = 10;
    (dust.size as Float32Array)[0] = 0.6;
    (dust.age as Uint16Array)[0] = 2;
    (dust.maxAge as Uint16Array)[0] = 20;
    (dust.material as Uint8Array)[0] = MaterialId.Earth;
    (dust.shade as Uint8Array)[0] = 1;

    // Particle 1: expired puff (age == maxAge) -> skipped
    (dust.size as Float32Array)[1] = 0.6;
    (dust.age as Uint16Array)[1] = 20;
    (dust.maxAge as Uint16Array)[1] = 20;

    // Particle 2: late puff (age 16 / 20) -> smaller than fresh puff
    (dust.x as Float32Array)[2] = 9;
    (dust.previousX as Float32Array)[2] = 9;
    (dust.size as Float32Array)[2] = 0.6;
    (dust.age as Uint16Array)[2] = 16;
    (dust.maxAge as Uint16Array)[2] = 20;
    (dust.material as Uint8Array)[2] = MaterialId.Water;
    (dust.shade as Uint8Array)[2] = 2;

    const matrices = new Float32Array(16 * 4);
    const colors = new Float32Array(3 * 4);
    const written = packDustInstances(dust, 0.5, DEFAULT_MATERIAL_PALETTE, matrices, colors);

    expect(written).toBe(2);
    expect(matrices[12]).toBeCloseTo(5, 5);
    expect(matrices[13]).toBeCloseTo(11, 5);
    expectLinearColorMatch(colors, 0, MaterialId.Earth, 1);
    expectLinearColorMatch(colors, 1, MaterialId.Water, 2);

    const scaleFresh = Math.hypot(matrices[0] ?? 0, matrices[1] ?? 0, matrices[2] ?? 0);
    const scaleLate = Math.hypot(matrices[16] ?? 0, matrices[17] ?? 0, matrices[18] ?? 0);
    expect(scaleFresh).toBeGreaterThan(scaleLate);
    expect(scaleLate).toBeGreaterThan(0);

    expect(
      packDustInstances(createMockDustView(0), 1, DEFAULT_MATERIAL_PALETTE, matrices, colors),
    ).toBe(0);
  });

  it("pre-allocates GPU instanced meshes, skips uploads when idle, updates on 3D impact, and disposes cleanly", () => {
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    scene.add(overlayRoot);
    const camera = new THREE.PerspectiveCamera();
    const context: VoxelSceneContext = { scene, overlayRoot, camera };

    const overlay = new VoxelDebrisOverlay(DEFAULT_MATERIAL_PALETTE);
    expect(overlay.clodMesh.instanceMatrix.count).toBe(MAX_CLOD_VOXEL_INSTANCES);
    expect(overlay.clodMesh.instanceMatrix.count).toBe(MAX_VOXEL_CLODS * CLOD_MAX_VOXELS);
    expect(overlay.ejectaMesh.instanceMatrix.count).toBe(MAX_VOXEL_EJECTA);
    expect(overlay.dustMesh.instanceMatrix.count).toBe(MAX_VOXEL_DUST);

    expect(overlay.clodMesh.instanceMatrix.usage).toBe(THREE.DynamicDrawUsage);
    expect(overlay.clodMesh.instanceColor?.usage).toBe(THREE.DynamicDrawUsage);
    expect(overlay.ejectaMesh.instanceMatrix.usage).toBe(THREE.DynamicDrawUsage);
    expect(overlay.ejectaMesh.instanceColor?.usage).toBe(THREE.DynamicDrawUsage);
    expect(overlay.dustMesh.instanceMatrix.usage).toBe(THREE.DynamicDrawUsage);
    expect(overlay.dustMesh.instanceColor?.usage).toBe(THREE.DynamicDrawUsage);

    expect(overlay.clodMesh.castShadow).toBe(true);
    expect(overlay.clodMesh.receiveShadow).toBe(true);
    expect(overlay.ejectaMesh.castShadow).toBe(false);
    expect(overlay.ejectaMesh.receiveShadow).toBe(true);
    expect(overlay.dustMesh.castShadow).toBe(false);
    expect(overlay.dustMesh.receiveShadow).toBe(false);
    expect(overlay.clodMesh.frustumCulled).toBe(false);
    expect(overlay.ejectaMesh.frustumCulled).toBe(false);
    expect(overlay.dustMesh.frustumCulled).toBe(false);

    overlay.attach(context);
    expect(overlayRoot.children).toHaveLength(3);

    // Resting world: zero draw & zero GPU buffer uploads.
    const world = new VoxelWorld(36, 36, 36, 101, 8);
    world.seedDemoScene();

    const clodMatVersion0 = overlay.clodMesh.instanceMatrix.version;
    const ejectaMatVersion0 = overlay.ejectaMesh.instanceMatrix.version;
    const dustMatVersion0 = overlay.dustMesh.instanceMatrix.version;

    overlay.update(world, 0.5);
    expect(overlay.clodMesh.visible).toBe(false);
    expect(overlay.ejectaMesh.visible).toBe(false);
    expect(overlay.dustMesh.visible).toBe(false);
    expect(overlay.clodMesh.count).toBe(0);
    expect(overlay.ejectaMesh.count).toBe(0);
    expect(overlay.dustMesh.count).toBe(0);
    expect(overlay.clodMesh.instanceMatrix.version).toBe(clodMatVersion0);
    expect(overlay.ejectaMesh.instanceMatrix.version).toBe(ejectaMatVersion0);
    expect(overlay.dustMesh.instanceMatrix.version).toBe(dustMatVersion0);

    // Step until the boulder impacts and throws airborne clods, ejecta, and dust.
    let sawAllThree = false;
    for (let step = 0; step < 120; step += 1) {
      world.step(1 / 60);
      if (world.clodCount > 0 && world.ejectaCount > 0 && world.dustCount > 0) {
        overlay.update(world, 0.5);
        expect(overlay.activeClodInstances).toBe(world.clods.totalVoxels);
        expect(overlay.activeEjectaInstances).toBe(world.ejectaCount);
        expect(overlay.activeDustInstances).toBeGreaterThan(0);
        expect(overlay.clodMesh.visible).toBe(true);
        expect(overlay.ejectaMesh.visible).toBe(true);
        expect(overlay.dustMesh.visible).toBe(true);
        expect(overlay.clodMesh.instanceMatrix.version).toBeGreaterThan(clodMatVersion0);
        expect(overlay.ejectaMesh.instanceMatrix.version).toBeGreaterThan(ejectaMatVersion0);
        expect(overlay.dustMesh.instanceMatrix.version).toBeGreaterThan(dustMatVersion0);
        expect(overlay.clodMesh.instanceMatrix.updateRanges).toEqual([
          { start: 0, count: overlay.activeClodInstances * 16 },
        ]);
        expect(overlay.clodMesh.instanceColor?.updateRanges).toEqual([
          { start: 0, count: overlay.activeClodInstances * 3 },
        ]);
        expect(overlay.ejectaMesh.instanceMatrix.updateRanges).toEqual([
          { start: 0, count: overlay.activeEjectaInstances * 16 },
        ]);
        expect(overlay.ejectaMesh.instanceColor?.updateRanges).toEqual([
          { start: 0, count: overlay.activeEjectaInstances * 3 },
        ]);
        expect(overlay.dustMesh.instanceMatrix.updateRanges).toEqual([
          { start: 0, count: overlay.activeDustInstances * 16 },
        ]);
        expect(overlay.dustMesh.instanceColor?.updateRanges).toEqual([
          { start: 0, count: overlay.activeDustInstances * 3 },
        ]);
        sawAllThree = true;
        break;
      }
    }
    expect(sawAllThree).toBe(true);

    // Clearing active impact returns to zero draw & zero further buffer uploads.
    world.resetImpact();
    const clodVerAfterImpact = overlay.clodMesh.instanceMatrix.version;
    const ejectaVerAfterImpact = overlay.ejectaMesh.instanceMatrix.version;
    const dustVerAfterImpact = overlay.dustMesh.instanceMatrix.version;

    overlay.update(world, 1);
    expect(overlay.clodMesh.visible).toBe(false);
    expect(overlay.ejectaMesh.visible).toBe(false);
    expect(overlay.dustMesh.visible).toBe(false);
    expect(overlay.clodMesh.instanceMatrix.version).toBe(clodVerAfterImpact);
    expect(overlay.ejectaMesh.instanceMatrix.version).toBe(ejectaVerAfterImpact);
    expect(overlay.dustMesh.instanceMatrix.version).toBe(dustVerAfterImpact);

    // Dispose cleans up every mesh, geometry, and material idempotently.
    const clodMeshDispose = vi.spyOn(overlay.clodMesh, "dispose");
    const clodGeoDispose = vi.spyOn(overlay.clodMesh.geometry, "dispose");
    const clodMatDispose = vi.spyOn(overlay.clodMesh.material as THREE.Material, "dispose");
    const ejectaMeshDispose = vi.spyOn(overlay.ejectaMesh, "dispose");
    const ejectaGeoDispose = vi.spyOn(overlay.ejectaMesh.geometry, "dispose");
    const ejectaMatDispose = vi.spyOn(overlay.ejectaMesh.material as THREE.Material, "dispose");
    const dustMeshDispose = vi.spyOn(overlay.dustMesh, "dispose");
    const dustGeoDispose = vi.spyOn(overlay.dustMesh.geometry, "dispose");
    const dustMatDispose = vi.spyOn(overlay.dustMesh.material as THREE.Material, "dispose");

    overlay.dispose();
    overlay.dispose();

    expect(overlayRoot.children).toHaveLength(0);
    expect(clodMeshDispose).toHaveBeenCalledTimes(1);
    expect(clodGeoDispose).toHaveBeenCalledTimes(1);
    expect(clodMatDispose).toHaveBeenCalledTimes(1);
    expect(ejectaMeshDispose).toHaveBeenCalledTimes(1);
    expect(ejectaGeoDispose).toHaveBeenCalledTimes(1);
    expect(ejectaMatDispose).toHaveBeenCalledTimes(1);
    expect(dustMeshDispose).toHaveBeenCalledTimes(1);
    expect(dustGeoDispose).toHaveBeenCalledTimes(1);
    expect(dustMatDispose).toHaveBeenCalledTimes(1);
  });

  it("renders airborne clods, ejecta, and dust launched from a 20-voxel-scale accelerating tire and hides them after settling", () => {
    const world = new VoxelWorld(96, 32, 64, 2026);
    const layout = world.seedDrivingCourse();
    const sx = Math.floor(layout.start.x);
    const sy = layout.corridor.surfaceY;
    const sz = Math.floor(layout.start.z);

    const displaced: DisplacedSoilVoxel[] = [];
    for (let y = sy; y >= sy - 1; y -= 1) {
      for (let z = sz - 2; z <= sz + 1; z += 1) {
        for (let x = sx - 2; x <= sx + 1; x += 1) {
          const mat = world.get(x, y, z);
          const shade = world.getShade(x, y, z);
          world.set(x, y, z, MaterialId.Empty);
          displaced.push({ x, y, z, material: mat, shade });
        }
      }
    }

    const res = launchTireDirt(world, {
      wheel: {
        contactX: layout.start.x,
        contactY: layout.start.y,
        contactZ: layout.start.z,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10,
        wheelHeading: layout.start.heading,
        speed: 14,
      },
      throttle: 1,
      displaced,
    });
    expect(res.launchedCount).toBeGreaterThan(10);

    const overlay = new VoxelDebrisOverlay(DEFAULT_MATERIAL_PALETTE);
    world.step(1 / 60);
    overlay.update(world, 0.5);

    expect(overlay.activeClodInstances + overlay.activeEjectaInstances).toBe(
      world.airborneVoxelCount,
    );
    expect(overlay.activeClodInstances).toBeGreaterThan(0);
    expect(overlay.activeDustInstances).toBeGreaterThan(0);
    expect(overlay.clodMesh.visible).toBe(true);
    expect(overlay.dustMesh.visible).toBe(true);

    for (let tick = 0; tick < 300 && world.isSettling; tick += 1) {
      world.step(1 / 60);
    }
    overlay.update(world, 1);
    expect(overlay.activeClodInstances).toBe(0);
    expect(overlay.activeEjectaInstances).toBe(0);
    expect(overlay.activeDustInstances).toBe(0);

    // Smooth mode uses sculpted organic clod geometry and lightweight rounded ejecta geometry;
    // blocky mode restores unit BoxGeometry for both layers.
    const smoothGeom = overlay.clodMesh.geometry;
    const smoothEjectaGeom = overlay.ejectaMesh.geometry;
    expect(smoothEjectaGeom).not.toBe(smoothGeom);
    overlay.setTerrainStyle("blocky");
    const blockyGeom = overlay.clodMesh.geometry;
    expect(blockyGeom).not.toBe(smoothGeom);
    expect(overlay.ejectaMesh.geometry).toBe(blockyGeom);
    overlay.setTerrainStyle("smooth");
    expect(overlay.clodMesh.geometry).toBe(smoothGeom);
    expect(overlay.ejectaMesh.geometry).toBe(smoothEjectaGeom);
    expect(overlay.clodMesh.visible).toBe(false);
    expect(overlay.ejectaMesh.visible).toBe(false);
    expect(overlay.dustMesh.visible).toBe(false);

    overlay.dispose();
  });
});
