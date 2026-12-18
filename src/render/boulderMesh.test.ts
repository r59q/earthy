import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { Boulder3D } from "../sim/boulder3d.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  BoulderMeshOverlay,
  type BoulderPoseSource,
  clampRenderAlpha,
  createBoulderRenderPose,
  createSculptedBoulderGeometry,
  interpolateQuaternion,
  sampleBoulderRenderPose,
} from "./boulderMesh.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import type { VoxelSceneContext } from "./voxelRenderer.ts";

function makePoseSource(overrides: Partial<BoulderPoseSource> = {}): BoulderPoseSource {
  return {
    previousX: 10,
    previousY: 40,
    previousZ: 20,
    x: 14,
    y: 30,
    z: 28,
    previousQx: 0,
    previousQy: 0,
    previousQz: 0,
    previousQw: 1,
    qx: 0,
    qy: Math.SQRT1_2,
    qz: 0,
    qw: Math.SQRT1_2,
    radius: 4.5,
    state: "falling",
    ...overrides,
  };
}

describe("boulderMesh — alpha interpolation, visibility gating, sculpted geometry, and overlay", () => {
  it("clamps render alpha to [0, 1] and defaults undefined or NaN to 1", () => {
    expect(clampRenderAlpha(undefined)).toBe(1);
    expect(clampRenderAlpha(Number.NaN)).toBe(1);
    expect(clampRenderAlpha(-0.5)).toBe(0);
    expect(clampRenderAlpha(Number.NEGATIVE_INFINITY)).toBe(0);
    expect(clampRenderAlpha(0)).toBe(0);
    expect(clampRenderAlpha(0.37)).toBeCloseTo(0.37, 8);
    expect(clampRenderAlpha(1)).toBe(1);
    expect(clampRenderAlpha(2.4)).toBe(1);
    expect(clampRenderAlpha(Number.POSITIVE_INFINITY)).toBe(1);
  });

  it("performs shortest-arc spherical quaternion interpolation across alpha edge cases", () => {
    const out = { qx: 0, qy: 0, qz: 0, qw: 1 };

    // 90° rotation around Y: (0, sin(pi/4), 0, cos(pi/4))
    const half90 = Math.SQRT1_2;
    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 0, out);
    expect(out.qx).toBeCloseTo(0, 6);
    expect(out.qy).toBeCloseTo(0, 6);
    expect(out.qz).toBeCloseTo(0, 6);
    expect(out.qw).toBeCloseTo(1, 6);

    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 1, out);
    expect(out.qy).toBeCloseTo(half90, 6);
    expect(out.qw).toBeCloseTo(half90, 6);

    // Midpoint of 90° around Y must be exact 45° around Y: (0, sin(pi/8), 0, cos(pi/8)).
    interpolateQuaternion(0, 0, 0, 1, 0, half90, 0, half90, 0.5, out);
    expect(out.qx).toBeCloseTo(0, 6);
    expect(out.qy).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(out.qz).toBeCloseTo(0, 6);
    expect(out.qw).toBeCloseTo(Math.cos(Math.PI / 8), 6);
    expect(Math.hypot(out.qx, out.qy, out.qz, out.qw)).toBeCloseTo(1, 6);

    // Opposite-sign equivalent quaternion (-q represents same orientation): must take shortest arc.
    interpolateQuaternion(0, 0, 0, 1, 0, -half90, 0, -half90, 0.5, out);
    expect(Math.abs(out.qy)).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(Math.abs(out.qw)).toBeCloseTo(Math.cos(Math.PI / 8), 6);
    expect(out.qy * out.qw).toBeGreaterThan(0);

    // Nearly identical quaternions take linear fast-path and stay normalized.
    interpolateQuaternion(0, 0, 0, 1, 0.001, 0, 0, 0.9999995, 0.5, out);
    expect(out.qx).toBeCloseTo(0.0005, 5);
    expect(Math.hypot(out.qx, out.qy, out.qz, out.qw)).toBeCloseTo(1, 6);

    // Degenerate zero-length inputs safely fall back to identity.
    interpolateQuaternion(0, 0, 0, 0, 0, 0, 0, 0, 0.5, out);
    expect(out).toEqual({ qx: 0, qy: 0, qz: 0, qw: 1 });
  });

  it("interpolates boulder position/orientation, clamps alpha, and gates visibility", () => {
    const pose = createBoulderRenderPose();
    const src = makePoseSource();

    // alpha = 0 -> previous step
    const atZero = sampleBoulderRenderPose(src, 0, pose);
    expect(atZero).toBe(pose);
    expect(pose.visible).toBe(true);
    expect(pose.x).toBeCloseTo(10, 6);
    expect(pose.y).toBeCloseTo(40, 6);
    expect(pose.z).toBeCloseTo(20, 6);
    expect(pose.qw).toBeCloseTo(1, 6);
    expect(pose.radius).toBe(4.5);

    // alpha = 0.5 -> midpoint
    sampleBoulderRenderPose(src, 0.5, pose);
    expect(pose.visible).toBe(true);
    expect(pose.x).toBeCloseTo(12, 6);
    expect(pose.y).toBeCloseTo(35, 6);
    expect(pose.z).toBeCloseTo(24, 6);
    expect(pose.qy).toBeCloseTo(Math.sin(Math.PI / 8), 6);
    expect(pose.qw).toBeCloseTo(Math.cos(Math.PI / 8), 6);

    // alpha = 1 and omitted -> current step
    sampleBoulderRenderPose(src, 1, pose);
    expect(pose.x).toBeCloseTo(14, 6);
    expect(pose.y).toBeCloseTo(30, 6);
    expect(pose.z).toBeCloseTo(28, 6);
    expect(pose.qy).toBeCloseTo(Math.SQRT1_2, 6);

    sampleBoulderRenderPose(src, undefined, pose);
    expect(pose.x).toBeCloseTo(14, 6);

    // Out-of-range alpha clamps cleanly.
    sampleBoulderRenderPose(src, -5, pose);
    expect(pose.x).toBeCloseTo(10, 6);
    expect(pose.y).toBeCloseTo(40, 6);

    sampleBoulderRenderPose(src, 9, pose);
    expect(pose.x).toBeCloseTo(14, 6);
    expect(pose.y).toBeCloseTo(30, 6);

    // Visibility gating for null, exited, and invalid radius.
    sampleBoulderRenderPose(null, 0.5, pose);
    expect(pose.visible).toBe(false);

    sampleBoulderRenderPose(makePoseSource({ state: "exited" }), 0.5, pose);
    expect(pose.visible).toBe(false);

    sampleBoulderRenderPose(makePoseSource({ radius: 0 }), 0.5, pose);
    expect(pose.visible).toBe(false);

    sampleBoulderRenderPose(makePoseSource({ state: "crashing" }), 0.5, pose);
    expect(pose.visible).toBe(true);

    sampleBoulderRenderPose(makePoseSource({ state: "landed" }), 0.5, pose);
    expect(pose.visible).toBe(true);
  });

  it("interpolates cleanly against a live stepping Boulder3D rigid body", () => {
    const world = new VoxelWorld(32, 32, 32, 7, 8);
    const boulder = new Boulder3D({
      x: 16,
      y: 26,
      z: 16,
      radius: 3,
      vx: 6,
      vy: 0,
      vz: -3,
      wx: 2,
      wy: 1.5,
      wz: -1,
    });

    boulder.step(world, 1 / 60);

    const interpolateSpy = vi.spyOn(boulder, "interpolate");
    const p0 = sampleBoulderRenderPose(boulder, 0, createBoulderRenderPose());
    const pHalf = sampleBoulderRenderPose(boulder, 0.5, createBoulderRenderPose());
    const p1 = sampleBoulderRenderPose(boulder, 1, createBoulderRenderPose());

    expect(interpolateSpy).toHaveBeenCalledTimes(3);
    expect(p0.visible).toBe(true);
    expect(p0.x).toBeCloseTo(16, 5);
    expect(p1.x).toBeCloseTo(boulder.x, 5);
    expect(p1.y).toBeLessThan(p0.y);
    expect(pHalf.x).toBeCloseTo((p0.x + p1.x) * 0.5, 5);
    expect(pHalf.y).toBeCloseTo((p0.y + p1.y) * 0.5, 5);
    expect(pHalf.z).toBeCloseTo((p0.z + p1.z) * 0.5, 5);
    expect(Math.hypot(pHalf.qx, pHalf.qy, pHalf.qz, pHalf.qw)).toBeCloseTo(1, 5);

    const direct = boulder.interpolate(0.5, createBoulderRenderPose());
    expect(pHalf.qx).toBeCloseTo(direct.qx, 8);
    expect(pHalf.qy).toBeCloseTo(direct.qy, 8);
    expect(pHalf.qz).toBeCloseTo(direct.qz, 8);
    expect(pHalf.qw).toBeCloseTo(direct.qw, 8);
  });

  it("builds a deterministic, watertight, faceted rocky boulder geometry with unit nominal radius", () => {
    const geoA = createSculptedBoulderGeometry(DEFAULT_MATERIAL_PALETTE, { detail: 2, seed: 3 });
    const geoB = createSculptedBoulderGeometry(DEFAULT_MATERIAL_PALETTE, { detail: 2, seed: 3 });

    const posA = geoA.getAttribute("position") as THREE.BufferAttribute;
    const normA = geoA.getAttribute("normal") as THREE.BufferAttribute;
    const colA = geoA.getAttribute("color") as THREE.BufferAttribute;
    const posB = geoB.getAttribute("position") as THREE.BufferAttribute;

    expect(geoA.index).toBeNull();
    expect(posA.count).toBeGreaterThan(100);
    expect(posA.count % 3).toBe(0);
    expect(normA.count).toBe(posA.count);
    expect(colA.count).toBe(posA.count);
    expect(Array.from(posA.array)).toEqual(Array.from(posB.array));

    let minR = Number.POSITIVE_INFINITY;
    let maxR = 0;
    let sumR = 0;
    const dirMap = new Map<string, number>();

    for (let i = 0; i < posA.count; i += 1) {
      const x = posA.getX(i);
      const y = posA.getY(i);
      const z = posA.getZ(i);
      const r = Math.hypot(x, y, z);
      minR = Math.min(minR, r);
      maxR = Math.max(maxR, r);
      sumR += r;

      // Watertight check: vertices along the same unit direction must share identical radius.
      const key = `${Math.round((x / r) * 1e4)},${Math.round((y / r) * 1e4)},${Math.round((z / r) * 1e4)}`;
      const existing = dirMap.get(key);
      if (existing !== undefined) {
        expect(r).toBeCloseTo(existing, 5);
      } else {
        dirMap.set(key, r);
      }

      // Normals must be unit-length and colors must be finite linear RGB in [0, 1].
      const nLen = Math.hypot(normA.getX(i), normA.getY(i), normA.getZ(i));
      expect(nLen).toBeCloseTo(1, 4);
      expect(colA.getX(i)).toBeGreaterThan(0);
      expect(colA.getX(i)).toBeLessThanOrEqual(1);
      expect(colA.getY(i)).toBeGreaterThan(0);
      expect(colA.getZ(i)).toBeGreaterThan(0);
    }

    const meanR = sumR / posA.count;
    expect(meanR).toBeCloseTo(1, 3);
    expect(minR).toBeGreaterThan(0.75);
    expect(maxR).toBeLessThan(1.2);
    // Must be sculpted/craggy rather than a smooth constant-radius sphere.
    expect(maxR - minR).toBeGreaterThan(0.08);

    geoA.dispose();
    geoB.dispose();
  });

  it("manages BoulderMeshOverlay scene mounting, updates, shadow flags, and disposal cleanly", () => {
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    scene.add(overlayRoot);
    const camera = new THREE.PerspectiveCamera();
    const context: VoxelSceneContext = { scene, overlayRoot, camera };

    const overlay = new BoulderMeshOverlay(DEFAULT_MATERIAL_PALETTE);
    expect(overlay.mesh.castShadow).toBe(true);
    expect(overlay.mesh.receiveShadow).toBe(true);
    expect(overlay.isVisible).toBe(false);

    overlay.attach(context);
    expect(overlayRoot.children).toContain(overlay.mesh);

    const world = new VoxelWorld(32, 32, 32, 42, 8);
    // No boulder yet -> hidden.
    overlay.update(world, 0.5);
    expect(overlay.isVisible).toBe(false);

    // Spawn boulder and step once -> visible and interpolated.
    world.spawnBoulder({ x: 16, y: 24, z: 16, radius: 3.5, vx: 4, wz: 2 });
    world.step(1 / 60);
    const rock = world.boulder;
    expect(rock).not.toBeNull();

    overlay.update(world, 0.5);
    expect(overlay.isVisible).toBe(true);
    expect(overlay.mesh.position.x).toBeCloseTo(((rock?.previousX ?? 0) + (rock?.x ?? 0)) * 0.5, 5);
    expect(overlay.mesh.position.y).toBeCloseTo(((rock?.previousY ?? 0) + (rock?.y ?? 0)) * 0.5, 5);
    expect(overlay.mesh.scale.x).toBeCloseTo(3.5, 5);

    // Empty world: let boulder fall out of bounds until "exited" -> hidden cleanly.
    for (let i = 0; i < 180 && rock?.state !== "exited"; i += 1) {
      world.step(1 / 60);
    }
    expect(rock?.state).toBe("exited");
    overlay.update(world, 1);
    expect(overlay.isVisible).toBe(false);

    const geoDispose = vi.spyOn(overlay.mesh.geometry, "dispose");
    const matDispose = vi.spyOn(overlay.mesh.material as THREE.Material, "dispose");
    overlay.dispose();
    overlay.dispose(); // idempotent

    expect(overlayRoot.children).not.toContain(overlay.mesh);
    expect(geoDispose).toHaveBeenCalledTimes(1);
    expect(matDispose).toHaveBeenCalledTimes(1);
  });
});
