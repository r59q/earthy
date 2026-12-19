import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { HERO_CAMERA_FRAMING } from "../render/voxelRenderer.ts";
import { BUGGY_PLANNING_ENVELOPE, computeDrivingCourseLayout } from "../sim/voxelCourse.ts";
import {
  computeVehicleCameraScale,
  createVehicleCameraPreset,
  createWorldCameraPreset,
  DRIVE_CAMERA_FRAMING,
  OrbitCameraController,
  type OrbitCameraPreset,
  type VehicleCameraSubject,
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

  it("scales driving camera presets proportionally for baseline, target 20-voxel, and non-uniform vehicles", () => {
    const targetScale = BUGGY_PLANNING_ENVELOPE.tireDiameter / 1.2;
    const baselineVehicle: VehicleCameraSubject = {
      chassis: { x: 20, y: 15.1, z: 12, heading: 0.25 },
      wheels: [
        { radius: 0.6, forward: 1.5, right: -1, y: 14.6 },
        { radius: 0.6, forward: 1.5, right: 1, y: 14.6 },
        { radius: 0.6, forward: -1.5, right: -1, y: 14.6 },
        { radius: 0.6, forward: -1.5, right: 1, y: 14.6 },
      ],
    };
    const basePreset = createVehicleCameraPreset(baselineVehicle);
    expect(computeVehicleCameraScale(baselineVehicle)).toBeCloseTo(1, 5);
    expect(basePreset.homeDistance).toBeCloseTo(DRIVE_CAMERA_FRAMING.homeDistance, 5);
    expect(basePreset.minDistance).toBeCloseTo(DRIVE_CAMERA_FRAMING.minDistance, 5);
    expect(basePreset.maxDistance).toBeCloseTo(DRIVE_CAMERA_FRAMING.maxDistance, 5);
    expect(basePreset.homeAzimuth).toBeCloseTo(DRIVE_CAMERA_FRAMING.azimuthOffset - 0.25, 6);

    const targetRideHeight = 1.1 * targetScale;
    const targetRadius = BUGGY_PLANNING_ENVELOPE.tireDiameter * 0.5;
    const halfWb = BUGGY_PLANNING_ENVELOPE.wheelbase * 0.5;
    const halfTrack = BUGGY_PLANNING_ENVELOPE.track * 0.5;
    const targetLevel: VehicleCameraSubject = {
      chassis: { x: 56.5, y: 14 + targetRideHeight, z: 96, heading: 0 },
      wheels: [
        { radius: targetRadius, forward: halfWb, right: -halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: halfWb, right: halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: -halfWb, right: -halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: -halfWb, right: halfTrack, y: 14 + targetRadius },
      ],
    };
    const targetPreset = createVehicleCameraPreset(targetLevel);
    expect(computeVehicleCameraScale(targetLevel)).toBeCloseTo(targetScale, 5);
    expect(targetPreset.homeDistance).toBeCloseTo(
      DRIVE_CAMERA_FRAMING.homeDistance * targetScale,
      4,
    );
    expect(targetPreset.minDistance).toBeCloseTo(DRIVE_CAMERA_FRAMING.minDistance * targetScale, 4);
    expect(targetPreset.maxDistance).toBeCloseTo(DRIVE_CAMERA_FRAMING.maxDistance * targetScale, 4);

    // Spawning on a pitched/banked slope preserves the same vehicle framing scale.
    const targetSloped: VehicleCameraSubject = {
      chassis: { x: 56.5, y: 19 + targetRideHeight, z: 96, heading: 0 },
      wheels: [
        { radius: targetRadius, forward: halfWb, right: -halfTrack, y: 22 + targetRadius },
        { radius: targetRadius, forward: halfWb, right: halfTrack, y: 26 + targetRadius },
        { radius: targetRadius, forward: -halfWb, right: -halfTrack, y: 12 + targetRadius },
        { radius: targetRadius, forward: -halfWb, right: halfTrack, y: 16 + targetRadius },
      ],
    };
    expect(computeVehicleCameraScale(targetSloped)).toBeCloseTo(targetScale, 5);

    // An elongated wheelbase widens camera distance to fit the dominant dimension.
    const elongated: VehicleCameraSubject = {
      chassis: targetLevel.chassis,
      wheels: [
        { radius: targetRadius, forward: 30, right: -halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: 30, right: halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: -30, right: -halfTrack, y: 14 + targetRadius },
        { radius: targetRadius, forward: -30, right: halfTrack, y: 14 + targetRadius },
      ],
    };
    expect(computeVehicleCameraScale(elongated)).toBeCloseTo(20, 5);
    expect(createVehicleCameraPreset(elongated).homeDistance).toBeCloseTo(180, 4);
  });

  it("frames the entire target-scale vehicle and usable road ahead without clipping at the home view", () => {
    const layout = computeDrivingCourseLayout(480, 32, 192, 0x517cc1b7);
    const scale = BUGGY_PLANNING_ENVELOPE.tireDiameter / 1.2;
    const radius = BUGGY_PLANNING_ENVELOPE.tireDiameter * 0.5;
    const rideHeight = 1.1 * scale;
    const halfWb = BUGGY_PLANNING_ENVELOPE.wheelbase * 0.5;
    const halfTrack = BUGGY_PLANNING_ENVELOPE.track * 0.5;
    const groundY = layout.start.y;

    const vehicle: VehicleCameraSubject = {
      chassis: {
        x: layout.start.x,
        y: groundY + rideHeight,
        z: layout.start.z,
        heading: layout.start.heading,
      },
      wheels: [
        { radius, forward: halfWb, right: -halfTrack, y: groundY + radius },
        { radius, forward: halfWb, right: halfTrack, y: groundY + radius },
        { radius, forward: -halfWb, right: -halfTrack, y: groundY + radius },
        { radius, forward: -halfWb, right: halfTrack, y: groundY + radius },
      ],
    };

    const preset = createVehicleCameraPreset(vehicle);
    const controller = new OrbitCameraController({ width: 480, height: 32, depth: 192 });
    controller.applyPreset(preset, true);
    for (const aspect of [9 / 16, 4 / 3, 16 / 10, 16 / 9]) {
      const camera = new THREE.PerspectiveCamera(38, aspect, 1, 480 * 14);
      controller.setViewportAspect(aspect);
      controller.applyTo({
        setCameraOrbit(azimuth, elevation, distance, target) {
          if (!target) throw new Error("Missing vehicle target");
          const cosE = Math.cos(elevation);
          camera.position.set(
            target.x + Math.sin(azimuth) * cosE * distance,
            target.y + Math.sin(elevation) * distance,
            target.z + Math.cos(azimuth) * cosE * distance,
          );
          camera.lookAt(target.x, target.y, target.z);
        },
      });
      camera.updateMatrixWorld();
      camera.updateProjectionMatrix();

      // Every corner of the full vehicle envelope (tires to roof) fits inside the viewport with margin.
      const halfLength = BUGGY_PLANNING_ENVELOPE.length * 0.5;
      const halfWidth = BUGGY_PLANNING_ENVELOPE.width * 0.5;
      const topY = groundY + 2.37 * scale;
      for (const x of [layout.start.x - halfLength, layout.start.x + halfLength]) {
        for (const y of [groundY, topY]) {
          for (const z of [layout.start.z - halfWidth, layout.start.z + halfWidth]) {
            const ndc = new THREE.Vector3(x, y, z).project(camera);
            expect(ndc.x).toBeGreaterThan(-0.9);
            expect(ndc.x).toBeLessThan(0.9);
            expect(ndc.y).toBeGreaterThan(-0.9);
            expect(ndc.y).toBeLessThan(0.9);
            expect(ndc.z).toBeGreaterThan(-1);
            expect(ndc.z).toBeLessThan(1);
          }
        }
      }

      // Usable road ahead (one vehicle length ahead and the Grass -> Sand boundary) is visible in frame.
      for (const roadX of [
        layout.start.x + BUGGY_PLANNING_ENVELOPE.length,
        layout.boundaries[0].x,
      ]) {
        const ndc = new THREE.Vector3(roadX, groundY, layout.start.z).project(camera);
        expect(ndc.x).toBeGreaterThan(-0.95);
        expect(ndc.x).toBeLessThan(0.95);
        expect(ndc.y).toBeGreaterThan(-0.95);
        expect(ndc.y).toBeLessThan(0.95);
        expect(ndc.z).toBeGreaterThan(-1);
        expect(ndc.z).toBeLessThan(1);
      }
    }
  });
});
