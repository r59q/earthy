import { describe, expect, it, vi } from "vitest";
import { HERO_CAMERA_FRAMING } from "../render/voxelRenderer.ts";
import {
  createWorldCameraPreset,
  OrbitCameraController,
  type OrbitCameraPreset,
} from "./cameraController.ts";

describe("OrbitCameraController", () => {
  it("initializes to hero diorama framing and smoothly damps orbit/zoom inputs", () => {
    const controller = new OrbitCameraController({ width: 80, height: 64, depth: 80 });
    const setCameraOrbit = vi.fn();

    const home = controller.current;
    expect(home.target).toEqual({
      x: 40,
      y: 64 * HERO_CAMERA_FRAMING.targetYRatio,
      z: 40,
    });
    expect(home.distance).toBeCloseTo(80 * HERO_CAMERA_FRAMING.distanceSpanRatio, 5);

    controller.orbitByPixels(100, 40);
    expect(controller.desired.azimuth).toBeLessThan(home.azimuth);
    expect(controller.desired.elevation).toBeGreaterThan(home.elevation);

    // One frame moves partway toward desired state (smooth damping, not instant snap).
    const moved = controller.update(1 / 60, { setCameraOrbit });
    expect(moved).toBe(true);
    expect(setCameraOrbit).toHaveBeenCalledTimes(1);
    expect(controller.current.azimuth).toBeLessThan(home.azimuth);
    expect(controller.current.azimuth).toBeGreaterThan(controller.desired.azimuth);

    // After enough frames, current settles cleanly onto desired and stops emitting updates.
    for (let i = 0; i < 120; i += 1) {
      controller.update(1 / 60, { setCameraOrbit });
    }
    expect(controller.isAnimating).toBe(false);
    expect(controller.current.azimuth).toBeCloseTo(controller.desired.azimuth, 4);
    expect(controller.current.elevation).toBeCloseTo(controller.desired.elevation, 4);
    expect(controller.update(1 / 60, { setCameraOrbit })).toBe(false);
  });

  it("clamps elevation and zoom distance within safe bounds", () => {
    const controller = new OrbitCameraController({ width: 80, height: 64, depth: 80 });
    const { minElevation, maxElevation, minDistance, maxDistance } = controller.bounds;

    // Extreme downward/upward drag stays within [minElevation, maxElevation].
    controller.orbitByPixels(0, 10_000);
    expect(controller.desired.elevation).toBe(maxElevation);
    controller.orbitByPixels(0, -10_000);
    expect(controller.desired.elevation).toBe(minElevation);

    // Repeated wheel zoom in / out stays within [minDistance, maxDistance].
    for (let i = 0; i < 40; i += 1) {
      controller.zoomByDelta(-200, 0);
    }
    expect(controller.desired.distance).toBe(minDistance);

    for (let i = 0; i < 60; i += 1) {
      controller.zoomByDelta(200, 0);
    }
    expect(controller.desired.distance).toBe(maxDistance);
  });

  it("resets view via shortest angular arc or immediately when requested", () => {
    const controller = new OrbitCameraController({ width: 80, height: 64, depth: 80 });
    const homeAzimuth = controller.current.azimuth;
    const setCameraOrbit = vi.fn();

    // Orbit more than a full turn (+3 full rotations + 0.2 rad).
    controller.orbitByPixels(-(Math.PI * 6 + 0.2) / 0.0065, 50);
    controller.zoomByDelta(-120, 0);
    for (let i = 0; i < 120; i += 1) {
      controller.update(1 / 60, { setCameraOrbit });
    }

    const beforeResetAzimuth = controller.current.azimuth;
    controller.resetView(false);
    // Shortest arc means desired azimuth is within PI of current azimuth (no multi-turn unwind).
    expect(Math.abs(controller.desired.azimuth - beforeResetAzimuth)).toBeLessThanOrEqual(
      Math.PI + 1e-6,
    );

    for (let i = 0; i < 120; i += 1) {
      controller.update(1 / 60, { setCameraOrbit });
    }
    const diffMod = Math.atan2(
      Math.sin(controller.current.azimuth - homeAzimuth),
      Math.cos(controller.current.azimuth - homeAzimuth),
    );
    expect(Math.abs(diffMod)).toBeLessThan(1e-3);
    expect(controller.current.distance).toBeCloseTo(80 * HERO_CAMERA_FRAMING.distanceSpanRatio, 3);

    // Immediate reset snaps in a single call.
    controller.orbitByPixels(150, -30);
    controller.resetView(true);
    expect(controller.current.azimuth).toBeCloseTo(homeAzimuth, 5);
  });

  it("applies mode camera presets and follows a moving target while preserving user orbit and zoom", () => {
    const world = { width: 80, height: 64, depth: 80 };
    const controller = new OrbitCameraController(world);
    const sandboxPreset = createWorldCameraPreset(world);
    const sandboxBounds = controller.bounds;

    const customPreset: OrbitCameraPreset = {
      homeAzimuth: -0.8,
      homeElevation: 0.28,
      homeDistance: 9,
      homeTarget: { x: 12, y: 4, z: 20 },
      minDistance: 5,
      maxDistance: 32,
    };

    controller.applyPreset(customPreset, true);
    expect(controller.current).toEqual({
      azimuth: -0.8,
      elevation: 0.28,
      distance: 9,
      target: { x: 12, y: 4, z: 20 },
    });
    expect(controller.bounds).toMatchObject({ minDistance: 5, maxDistance: 32 });

    // User orbits and zooms relative to the followed target.
    controller.orbitByPixels(40, -10);
    controller.zoomByDelta(-120, 0);
    const desiredOffset = controller.desired.azimuth - customPreset.homeAzimuth;
    const desiredDistance = controller.desired.distance;

    // Target translates and rotates; camera carries the user's orbit and zoom offset along.
    controller.followTarget({ x: 18, y: 4.5, z: 22 }, -1.1);
    expect(controller.current.target).toEqual({ x: 18, y: 4.5, z: 22 });
    expect(controller.desired.target).toEqual({ x: 18, y: 4.5, z: 22 });
    expect(controller.desired.azimuth).toBeCloseTo(-1.1 + desiredOffset, 6);
    expect(controller.desired.distance).toBeCloseTo(desiredDistance, 6);

    // Reset view snaps to the updated followed home pose.
    controller.resetView(true);
    expect(controller.current).toEqual({
      azimuth: -1.1,
      elevation: 0.28,
      distance: 9,
      target: { x: 18, y: 4.5, z: 22 },
    });

    // Switching back to the world preset restores sandbox framing and bounds.
    controller.applyPreset(sandboxPreset, true);
    expect(controller.bounds).toEqual(sandboxBounds);
    expect(controller.current.distance).toBeCloseTo(sandboxPreset.homeDistance, 5);
  });
});
