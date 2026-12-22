import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { CourseBallSystem } from "../sim/courseBalls.ts";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { CourseBallsOverlay, createCourseBallGeometry } from "./courseBallsMesh.ts";

describe("CourseBallsOverlay", () => {
  it("builds vertex-colored paneled ball geometry and syncs interpolated transforms cleanly", () => {
    const geo = createCourseBallGeometry("coral");
    expect(geo.getAttribute("position").count).toBeGreaterThan(100);
    expect(geo.getAttribute("color").count).toBe(geo.getAttribute("position").count);
    geo.dispose();

    const world = new VoxelWorld(64, 32, 64, 1, 16);
    for (let z = 0; z < 64; z += 1) {
      for (let x = 0; x < 64; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
      }
    }

    const system = new CourseBallSystem(world, [
      { x: 20, z: 32, radius: 6, color: "amber", vx: 30 },
      { x: 45, z: 32, radius: 10, color: "sky" },
    ]);
    const overlay = new CourseBallsOverlay(system);
    const root = new THREE.Group();
    overlay.attach({
      scene: new THREE.Scene(),
      overlayRoot: root,
      camera: new THREE.PerspectiveCamera(),
    });

    expect(overlay.meshes).toHaveLength(2);
    expect(overlay.group.parent).toBe(root);
    expect(overlay.meshes[0]?.position.x).toBeCloseTo(20, 5);
    expect(overlay.meshes[1]?.scale.x).toBeCloseTo(10, 5);

    system.step(null, 1 / 60);
    const ball0 = system.balls[0];
    if (!ball0) throw new Error("Expected ball 0");

    overlay.update(world, 0.5);
    expect(overlay.meshes[0]?.position.x).toBeCloseTo((ball0.previousX + ball0.x) * 0.5, 4);

    // Deactivating a ball hides its mesh cleanly.
    ball0.active = false;
    overlay.update(world, 1);
    expect(overlay.meshes[0]?.visible).toBe(false);
    expect(overlay.meshes[1]?.visible).toBe(true);

    overlay.dispose();
    expect(overlay.group.parent).toBeNull();
  });
});
