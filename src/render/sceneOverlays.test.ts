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
});
