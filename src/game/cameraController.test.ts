import { describe, expect, it, vi } from "vitest";
import { HERO_CAMERA_FRAMING } from "../render/voxelRenderer.ts";
import { OrbitCameraController } from "./cameraController.ts";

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
});
