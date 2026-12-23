import * as THREE from "three";
import { describe, expect, it } from "vitest";
import type { Buggy } from "../sim/buggy.ts";
import { computeCraterMapLayout } from "../sim/craterMap.ts";
import { CraterObjectiveTracker } from "../sim/craterObjective.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { CraterZoneOverlay } from "./craterZoneMesh.ts";

describe("CraterZoneOverlay", () => {
  it("attaches, animates across partial and completed states, and disposes cleanly", () => {
    const layout = computeCraterMapLayout(512, 160, 512, 99);
    const tracker = new CraterObjectiveTracker(layout.collectionZone);
    const overlay = new CraterZoneOverlay(layout, tracker);
    const world = new VoxelWorld(32, 32, 32);

    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    const camera = new THREE.PerspectiveCamera();
    scene.add(overlayRoot);

    overlay.attach({ scene, overlayRoot, camera });
    expect(overlay.group.parent).toBe(overlayRoot);

    overlay.update(world, 1, 0.5);

    // Complete all three machines and verify update transitions without throwing.
    const z = layout.collectionZone;
    const parked = {
      chassis: { x: z.centerX, y: z.groundY + 14, z: z.centerZ },
    } as unknown as Buggy;
    tracker.step({ buggy: parked, skidsteer: parked, excavator: parked }, parked.chassis, 1);
    expect(tracker.completed).toBe(true);

    overlay.update(world, 1, 1.5);

    overlay.dispose();
    expect(overlay.group.parent).toBeNull();
    expect(overlay.group.children.length).toBe(0);
  });
});
