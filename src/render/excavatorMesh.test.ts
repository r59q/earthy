import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { Excavator } from "../sim/excavator.ts";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { ExcavatorMeshOverlay } from "./excavatorMesh.ts";

describe("ExcavatorMeshOverlay", () => {
  it("articulates turret slew, boom, stick, bucket, hydraulic cylinders, crawler tracks, cargo meshes, and disposes cleanly", () => {
    const world = new VoxelWorld(160, 56, 160, 0xabcdef, 16);
    for (let x = 0; x < 160; x += 1) {
      for (let z = 0; z < 160; z += 1) {
        world.set(x, 0, z, MaterialId.Stone);
        world.set(x, 1, z, MaterialId.Grass);
      }
    }

    const ex = new Excavator(world, { x: 80.5, y: 2, z: 80.5, heading: 0 });
    const overlay = new ExcavatorMeshOverlay(ex);
    const overlayRoot = new THREE.Group();
    overlay.attach({
      overlayRoot,
      scene: new THREE.Scene(),
      camera: new THREE.PerspectiveCamera(),
    });
    expect(overlayRoot.children).toHaveLength(1);
    expect(overlay.cargoVoxels.visible).toBe(false);
    expect(overlay.cargoVoxels.count).toBe(0);

    const restHouseRotY = overlay.house.rotation.y;
    const restBoomRotZ = overlay.boom.rotation.z;
    const restStickRotZ = overlay.stick.rotation.z;
    const restBucketRotZ = overlay.bucket.rotation.z;
    const restBoomRodScale = overlay.boomRods[0].scale.z;
    const beforeCleat = new THREE.Matrix4();
    overlay.trackCleats.getMatrixAt(0, beforeCleat);

    for (let i = 0; i < 35; i += 1) {
      ex.step({
        throttle: 0.4,
        steer: 1,
        slew: 1,
        excavatorBoom: 1,
        stick: 1,
        bucketTilt: 1,
      });
    }
    for (let i = 0; i < 50; i += 1) {
      ex.pushCargo(MaterialId.Sand, i % 4, -5);
    }
    for (let i = 0; i < 50; i += 1) {
      ex.pushCargo(MaterialId.Grass, i % 4, 5);
    }
    overlay.update();

    expect(overlay.house.rotation.y).toBeLessThan(restHouseRotY);
    expect(overlay.boom.rotation.z).toBeGreaterThan(restBoomRotZ);
    expect(overlay.stick.rotation.z).not.toBeCloseTo(restStickRotZ, 2);
    expect(overlay.bucket.rotation.z).not.toBeCloseTo(restBucketRotZ, 2);
    expect(overlay.boomRods[0].scale.z).not.toBeCloseTo(restBoomRodScale, 2);

    // Smooth mode renders Surface Nets mound; blocky mode renders instanced voxels.
    expect(overlay.smoothCargoMesh.visible).toBe(true);
    expect(overlay.smoothCargoMesh.geometry.drawRange.count).toBeGreaterThan(0);
    expect(overlay.cargoVoxels.visible).toBe(false);
    expect(overlay.cargoVoxels.count).toBe(100);

    overlay.setTerrainStyle("blocky");
    expect(overlay.cargoVoxels.visible).toBe(true);
    expect(overlay.smoothCargoMesh.visible).toBe(false);
    overlay.setTerrainStyle("smooth");
    expect(overlay.smoothCargoMesh.visible).toBe(true);
    expect(overlay.cargoVoxels.visible).toBe(false);

    const afterCleat = new THREE.Matrix4();
    overlay.trackCleats.getMatrixAt(0, afterCleat);
    expect(afterCleat.elements).not.toEqual(beforeCleat.elements);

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
