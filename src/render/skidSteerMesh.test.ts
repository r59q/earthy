import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { SkidSteer } from "../sim/skidSteer.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { SkidSteerMeshOverlay } from "./skidSteerMesh.ts";

describe("SkidSteerMeshOverlay", () => {
  it("articulates boom, bucket, hydraulic cylinders, scrolling tracks, and dynamic cargo mound, and disposes cleanly", () => {
    const world = new VoxelWorld(120, 48, 120, 0x123456, 16);
    for (let x = 0; x < 120; x += 1) {
      for (let z = 0; z < 120; z += 1) {
        world.set(x, 0, z, MaterialId.Stone);
        world.set(x, 1, z, MaterialId.Grass);
      }
    }

    const loader = new SkidSteer(world, { x: 60.5, y: 2, z: 60.5, heading: 0 });
    const overlay = new SkidSteerMeshOverlay(loader);
    const overlayRoot = new THREE.Group();
    overlay.attach({
      overlayRoot,
      scene: new THREE.Scene(),
      camera: new THREE.PerspectiveCamera(),
    });
    expect(overlayRoot.children).toHaveLength(1);
    expect(overlay.cargoVoxels.visible).toBe(false);
    expect(overlay.cargoVoxels.count).toBe(0);

    const restBoomRot = overlay.boom.rotation.z;
    const restRodScale = overlay.liftRods[0].scale.z;
    const beforeMat = new THREE.Matrix4();
    overlay.trackCleats.getMatrixAt(0, beforeMat);

    // Raise boom, curl bucket, spin tracks, and push mixed Sand & Grass voxels on opposite sides.
    for (let i = 0; i < 35; i += 1) {
      loader.step({ throttle: 0.5, steer: 1, boom: 1, bucketTilt: 1 });
    }
    for (let i = 0; i < 60; i += 1) {
      loader.pushCargo(MaterialId.Sand, i % 4, -10);
    }
    for (let i = 0; i < 60; i += 1) {
      loader.pushCargo(MaterialId.Grass, i % 4, 10);
    }
    overlay.update();

    expect(overlay.boom.rotation.z).toBeGreaterThan(restBoomRot);
    expect(overlay.liftRods[0].scale.z).not.toBeCloseTo(restRodScale, 2);
    // Smooth mode (default) renders scooped cargo as a continuous Surface Nets mound inside the bucket.
    expect(overlay.smoothCargoMesh.visible).toBe(true);
    expect(overlay.smoothCargoMesh.geometry.drawRange.count).toBeGreaterThan(0);
    expect(overlay.cargoVoxels.visible).toBe(false);
    expect(overlay.cargoVoxels.count).toBe(120);

    // Toggling to blocky mode reveals discrete instanced cubes and hides the smooth mound.
    overlay.setTerrainStyle("blocky");
    expect(overlay.cargoVoxels.visible).toBe(true);
    expect(overlay.smoothCargoMesh.visible).toBe(false);
    overlay.setTerrainStyle("smooth");
    expect(overlay.smoothCargoMesh.visible).toBe(true);
    expect(overlay.cargoVoxels.visible).toBe(false);

    // Verify discrete per-voxel placement (left Sand vs right Grass) and distinct per-instance colors.
    const leftMat = new THREE.Matrix4();
    const rightMat = new THREE.Matrix4();
    overlay.cargoVoxels.getMatrixAt(0, leftMat);
    overlay.cargoVoxels.getMatrixAt(60, rightMat);
    expect(leftMat.elements[14]).toBeLessThan(-4);
    expect(rightMat.elements[14]).toBeGreaterThan(4);

    const leftColor = new THREE.Color();
    const rightColor = new THREE.Color();
    overlay.cargoVoxels.getColorAt(0, leftColor);
    overlay.cargoVoxels.getColorAt(60, rightColor);
    expect(leftColor.r).toBeGreaterThan(rightColor.r);
    expect(rightColor.g).toBeGreaterThan(rightColor.r);

    const afterMat = new THREE.Matrix4();
    overlay.trackCleats.getMatrixAt(0, afterMat);
    expect(afterMat.elements).not.toEqual(beforeMat.elements);

    const disposeChassis = vi.spyOn(overlay.chassis.geometry, "dispose");
    const disposeBucket = vi.spyOn(overlay.bucket.geometry, "dispose");
    overlay.dispose();
    overlay.dispose();
    expect(overlayRoot.children).toHaveLength(0);
    expect(overlay.chassis.children).toHaveLength(0);
    expect(disposeChassis).toHaveBeenCalledTimes(1);
    expect(disposeBucket).toHaveBeenCalledTimes(1);
  });
});
