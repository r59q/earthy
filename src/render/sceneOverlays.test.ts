import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import { BrushPreviewOverlay, BuildPlateOverlay } from "./sceneOverlays.ts";
import { StudioEnvironment } from "./studioEnvironment.ts";
import { createWaterNormalTexture, VoxelChunkGpuStore } from "./voxelChunkGpuStore.ts";
import type { VoxelSceneContext } from "./voxelRenderer.ts";

function createTestSceneContext(): VoxelSceneContext {
  const scene = new THREE.Scene();
  const overlayRoot = new THREE.Group();
  scene.add(overlayRoot);
  const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.5, 500);
  return { scene, overlayRoot, camera };
}

describe("BuildPlateOverlay", () => {
  it("mounts border and interior grid lines, updates when world dimensions change, and disposes cleanly", () => {
    const context = createTestSceneContext();
    const overlay = new BuildPlateOverlay(16, 16);
    overlay.attach(context);

    const plateGroup = context.scene.getObjectByName("build-plate");
    expect(plateGroup).toBeDefined();
    expect(plateGroup?.getObjectByName("build-plate-border")).toBeDefined();
    expect(plateGroup?.getObjectByName("build-plate-grid")).toBeDefined();

    // Updating with the same dimensions keeps the existing border object intact (no redundant rebuild).
    const smallWorld = new VoxelWorld(16, 16, 16, 1, 8);
    const originalBorder = plateGroup?.getObjectByName("build-plate-border");
    overlay.update(smallWorld, 1, 0);
    expect(plateGroup?.getObjectByName("build-plate-border")).toBe(originalBorder);

    // Updating with a larger world rebuilds the plate geometry to match the new footprint.
    const largerWorld = new VoxelWorld(32, 16, 24, 1, 8);
    overlay.update(largerWorld, 1, 0);
    const rebuiltBorder = plateGroup?.getObjectByName("build-plate-border");
    expect(rebuiltBorder).toBeDefined();
    expect(rebuiltBorder).not.toBe(originalBorder);

    overlay.dispose();
    overlay.dispose();
    expect(context.scene.getObjectByName("build-plate")).toBeUndefined();
  });
});

describe("BrushPreviewOverlay", () => {
  it("starts hidden, updates transform and material color on preview, hides on null, and disposes cleanly", () => {
    const context = createTestSceneContext();
    const overlay = new BrushPreviewOverlay();
    overlay.attach(context);

    expect(context.scene.getObjectByName("brush-preview")).toBe(overlay.group);
    expect(overlay.group.visible).toBe(false);

    overlay.setPreview({ x: 4, y: 8, z: 12, radius: 3, material: MaterialId.Sand });
    expect(overlay.group.visible).toBe(true);
    expect(overlay.group.position.x).toBeCloseTo(4.5, 5);
    expect(overlay.group.position.y).toBeCloseTo(8.5, 5);
    expect(overlay.group.position.z).toBeCloseTo(12.5, 5);
    expect(overlay.group.scale.x).toBeCloseTo(3.45, 5);

    overlay.setPreview({ x: 2, y: 3, z: 4, radius: 0, material: MaterialId.Empty });
    expect(overlay.group.visible).toBe(true);
    expect(overlay.group.scale.x).toBeCloseTo(0.65, 5);

    overlay.setPreview(null);
    expect(overlay.group.visible).toBe(false);

    overlay.dispose();
    overlay.dispose();
    expect(context.scene.getObjectByName("brush-preview")).toBeUndefined();
  });
});

describe("StudioEnvironment", () => {
  it("creates studio ground, fog, and lights, fits them to world dimensions, and disposes cleanly", () => {
    const scene = new THREE.Scene();
    const env = new StudioEnvironment(scene, 1024);

    expect(scene.fog).toBeInstanceOf(THREE.Fog);
    const ground = scene.getObjectByName("studio-ground");
    expect(ground).toBeDefined();

    env.fitToWorld({ width: 80, height: 64, depth: 80 });
    expect(ground?.position.x).toBeCloseTo(40, 5);
    expect(ground?.position.z).toBeCloseTo(40, 5);
    expect((scene.fog as THREE.Fog).near).toBeGreaterThan(0);
    expect((scene.fog as THREE.Fog).far).toBeGreaterThan((scene.fog as THREE.Fog).near);

    env.dispose();
    env.dispose();
    expect(scene.fog).toBeNull();
    expect(scene.getObjectByName("studio-ground")).toBeUndefined();
  });
});

describe("VoxelChunkGpuStore and water normal texture", () => {
  it("generates a deterministic periodic tangent-space water normal texture", () => {
    const texA = createWaterNormalTexture(16);
    const texB = createWaterNormalTexture(16);
    expect(texA.wrapS).toBe(THREE.RepeatWrapping);
    expect(texA.wrapT).toBe(THREE.RepeatWrapping);
    expect(texA.image.data).toEqual(texB.image.data);
    texA.dispose();
    texB.dispose();
  });

  it("uploads opaque and water chunks into GPU slots, hides cleared chunks, and disposes cleanly", () => {
    const scene = new THREE.Scene();
    const store = new VoxelChunkGpuStore(scene, DEFAULT_MATERIAL_PALETTE);
    const world = new VoxelWorld(16, 16, 16, 7, 8);

    world.set(2, 2, 2, MaterialId.Stone);
    world.set(10, 2, 2, MaterialId.Water);

    store.sync(world, 1.5);
    expect(store.totalChunks).toBe(world.chunkCount);
    expect(store.activeOpaqueChunks).toBe(1);
    expect(store.activeWaterChunks).toBe(1);
    expect(store.lastRebuiltChunks).toBeGreaterThan(0);

    // Clearing the world empties both layers and hides their GPU slots.
    world.clear();
    store.sync(world, 2.0);
    expect(store.activeOpaqueChunks).toBe(0);
    expect(store.activeWaterChunks).toBe(0);

    store.dispose();
    store.dispose();
    expect(scene.getObjectByName("voxel-terrain")).toBeUndefined();
    expect(scene.getObjectByName("voxel-water")).toBeUndefined();
  });

  it("sets DynamicDrawUsage, tracks partial upload ranges, and grows chunk buffers dynamically", () => {
    const scene = new THREE.Scene();
    const store = new VoxelChunkGpuStore(scene, DEFAULT_MATERIAL_PALETTE);
    const world = new VoxelWorld(8, 8, 8, 19, 8);

    // Start with a single opaque voxel and a single water voxel inside chunk (0, 0, 0).
    world.set(1, 1, 1, MaterialId.Stone);
    world.set(6, 1, 1, MaterialId.Water);
    store.sync(world, 0.5);

    const terrainGroup = scene.getObjectByName("voxel-terrain");
    const waterGroup = scene.getObjectByName("voxel-water");
    const opaqueMesh = terrainGroup?.children[0] as THREE.Mesh;
    const waterMesh = waterGroup?.children[0] as THREE.Mesh;

    const opaquePos = opaqueMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const opaqueRough = opaqueMesh.geometry.getAttribute("aRoughness") as THREE.BufferAttribute;
    const opaqueIdx = opaqueMesh.geometry.getIndex() as THREE.BufferAttribute;
    const waterUv = waterMesh.geometry.getAttribute("uv") as THREE.BufferAttribute;

    expect(store.getTerrainStyle()).toBe("smooth");
    expect(opaquePos.usage).toBe(THREE.DynamicDrawUsage);
    expect(opaqueRough.usage).toBe(THREE.DynamicDrawUsage);
    expect(opaqueIdx.usage).toBe(THREE.DynamicDrawUsage);
    expect(waterUv.usage).toBe(THREE.DynamicDrawUsage);
    // Smooth Surface Nets shares the 8 corner dual vertices per isolated voxel (3x fewer vertices).
    expect(opaquePos.updateRanges).toEqual([{ start: 0, count: 8 * 3 }]);
    expect(opaqueRough.updateRanges).toEqual([{ start: 0, count: 8 }]);
    expect(opaqueIdx.updateRanges).toEqual([{ start: 0, count: 36 }]);
    expect(waterUv.updateRanges).toEqual([{ start: 0, count: 8 * 2 }]);

    // Switching to blocky style rebuilds the chunk cleanly with 24 unshared cube-face vertices.
    store.setTerrainStyle("blocky");
    store.sync(world, 0.75);
    expect(opaquePos.updateRanges).toEqual([{ start: 0, count: 24 * 3 }]);
    expect(opaqueIdx.updateRanges).toEqual([{ start: 0, count: 36 }]);
    expect(waterUv.updateRanges).toEqual([{ start: 0, count: 24 * 2 }]);
    store.setTerrainStyle("smooth");
    store.sync(world, 0.85);

    const initialVertCap = opaquePos.count;
    const initialIdxCap = opaqueIdx.count;

    // Fill a 3D checkerboard inside the same chunk so geometry exceeds initial slot capacities.
    for (let y = 0; y < 8; y += 1) {
      for (let z = 0; z < 8; z += 1) {
        for (let x = 0; x < 8; x += 1) {
          if ((x + y + z) % 2 === 0) {
            world.set(x, y, z, x < 4 ? MaterialId.Stone : MaterialId.Water);
          }
        }
      }
    }
    store.sync(world, 1.0);

    const grownPos = opaqueMesh.geometry.getAttribute("position") as THREE.BufferAttribute;
    const grownNorm = opaqueMesh.geometry.getAttribute("normal") as THREE.BufferAttribute;
    const grownCol = opaqueMesh.geometry.getAttribute("color") as THREE.BufferAttribute;
    const grownIdx = opaqueMesh.geometry.getIndex() as THREE.BufferAttribute;
    const grownWaterUv = waterMesh.geometry.getAttribute("uv") as THREE.BufferAttribute;

    expect(grownPos).not.toBe(opaquePos);
    expect(grownPos.count).toBeGreaterThan(initialVertCap);
    expect(grownIdx.count).toBeGreaterThan(initialIdxCap);
    expect(grownPos.usage).toBe(THREE.DynamicDrawUsage);
    expect(grownNorm.usage).toBe(THREE.DynamicDrawUsage);
    expect(grownCol.usage).toBe(THREE.DynamicDrawUsage);
    expect(grownIdx.usage).toBe(THREE.DynamicDrawUsage);
    expect(grownWaterUv.usage).toBe(THREE.DynamicDrawUsage);
    expect(grownIdx.updateRanges).toEqual([
      { start: 0, count: opaqueMesh.geometry.drawRange.count },
    ]);

    store.dispose();
  });
});
