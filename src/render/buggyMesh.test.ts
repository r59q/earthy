import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { Buggy } from "../sim/buggy.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { BuggyMeshOverlay } from "./buggyMesh.ts";

describe("BuggyMeshOverlay", () => {
  it("applies chassis angles in local order and poses upright wheels at their live hubs", () => {
    const world = new VoxelWorld(48, 16, 24);
    const buggy = new Buggy(world, world.seedDrivingCourse().start);
    const overlay = new BuggyMeshOverlay(buggy);
    for (let i = 0; i < 30; i++) {
      buggy.step({ throttle: 1, steer: 0.6, brake: 0 });
    }
    const body = buggy.chassis;
    body.pitch = 0.2;
    body.bank = -0.3;
    overlay.update();
    expect(overlay.chassis.position.toArray()).toEqual([body.x, body.y, body.z]);
    const reference = new THREE.Object3D();
    reference.rotateY(-body.heading).rotateZ(body.pitch).rotateX(-body.bank);
    expect(overlay.chassis.quaternion.angleTo(reference.quaternion)).toBeCloseTo(0);

    for (const [i, wheel] of buggy.wheels.entries()) {
      const mesh = overlay.wheels[i];
      expect(mesh?.position.toArray()).toEqual([wheel.x, wheel.y, wheel.z]);
      expect(mesh?.scale.x).toBe(wheel.radius);
      reference.rotation.set(0, 0, 0);
      reference.rotateY(-(body.heading + wheel.steering)).rotateZ(-wheel.roll);
      expect(mesh?.quaternion.angleTo(reference.quaternion)).toBeCloseTo(0);
    }
    overlay.dispose();
  });

  it("unmounts all parts and frees the shared wheel geometry and material once", () => {
    const world = new VoxelWorld(48, 16, 24);
    const overlay = new BuggyMeshOverlay(new Buggy(world, world.seedDrivingCourse().start));
    const overlayRoot = new THREE.Group();
    overlay.attach({
      overlayRoot,
      scene: new THREE.Scene(),
      camera: new THREE.PerspectiveCamera(),
    });
    expect(overlayRoot.children).toHaveLength(5);
    const tire = overlay.wheels[0]?.geometry;
    if (!tire) throw new Error("Missing wheel geometry");
    const disposeTire = vi.spyOn(tire, "dispose");
    const disposeBody = vi.spyOn(overlay.chassis.geometry, "dispose");
    const disposeMaterial = vi.spyOn(overlay.chassis.material, "dispose");
    overlay.dispose();
    overlay.dispose();
    expect(overlayRoot.children).toHaveLength(0);
    expect(disposeTire).toHaveBeenCalledTimes(1);
    expect(disposeBody).toHaveBeenCalledTimes(1);
    expect(disposeMaterial).toHaveBeenCalledTimes(1);
  });
});
