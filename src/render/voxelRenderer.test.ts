import { describe, expect, it, vi } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  getDevicePixelRatio,
  type MutableRay3D,
  ThreeVoxelWorldRenderer,
  type VoxelSceneOverlay,
} from "./voxelRenderer.ts";

function createMockFallbackCanvas(width = 800, height = 500) {
  const fillText = vi.fn();
  const fillRect = vi.fn();
  const ctx2d = {
    fillStyle: "",
    textAlign: "",
    textBaseline: "",
    font: "",
    fillRect,
    fillText,
  };

  const attributes = new Map<string, string>();
  const dataset: Record<string, string> = {};

  const canvas = {
    width,
    height,
    clientWidth: width,
    clientHeight: height,
    dataset,
    setAttribute(name: string, value: string) {
      attributes.set(name, value);
    },
    getAttribute(name: string) {
      return attributes.get(name) ?? null;
    },
    getBoundingClientRect() {
      return {
        left: 100,
        top: 50,
        width,
        height,
        right: 100 + width,
        bottom: 50 + height,
        x: 100,
        y: 50,
        toJSON() {
          return this;
        },
      };
    },
    getContext(kind: string) {
      if (kind === "2d") {
        return ctx2d;
      }
      return null;
    },
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  } as unknown as HTMLCanvasElement;

  return { canvas, ctx2d, fillRect, fillText, dataset, attributes };
}

describe("ThreeVoxelWorldRenderer — fallback, camera hooks, ray unprojection, and disposal", () => {
  it("enters a clean fallback state without throwing when WebGL2 context creation fails", () => {
    const { canvas, fillRect, fillText, dataset, attributes } = createMockFallbackCanvas(640, 400);
    const onFallback = vi.fn();

    const renderer = new ThreeVoxelWorldRenderer(canvas, {
      width: 640,
      height: 400,
      dpr: 2,
      onFallback,
    });

    expect(renderer.isFallback).toBe(true);
    expect(renderer.getTerrainStyle()).toBe("smooth");
    renderer.setTerrainStyle("blocky");
    expect(renderer.getTerrainStyle()).toBe("blocky");
    renderer.setTerrainStyle("smooth");
    expect(renderer.getTerrainStyle()).toBe("smooth");
    expect(renderer.fallbackReason).toMatch(/WebGL2/i);
    expect(renderer.getSceneContext()).toBeNull();
    expect(renderer.stats.boulderVisible).toBe(false);
    expect(renderer.stats.activeClodInstances).toBe(0);
    expect(renderer.stats.activeEjectaInstances).toBe(0);
    expect(renderer.stats.activeDustInstances).toBe(0);
    expect(onFallback).toHaveBeenCalledTimes(1);
    expect(dataset.renderFallback).toBe("true");
    expect(attributes.get("aria-label")).toMatch(/WebGL2/i);
    expect(fillRect).toHaveBeenCalled();
    expect(fillText).toHaveBeenCalled();

    // Rendering, resizing, and brush preview updates in fallback mode remain safe no-ops.
    const world = new VoxelWorld(16, 16, 16, 123, 8);
    world.seedTerrain();
    expect(() => renderer.render(world)).not.toThrow();
    expect(() =>
      renderer.setBrushPreview({ x: 8, y: 4, z: 8, radius: 3, material: MaterialId.Sand }),
    ).not.toThrow();
    expect(() => renderer.setBrushPreview(null)).not.toThrow();
    expect(() => renderer.resize(900, 500, 1.5)).not.toThrow();
    expect(canvas.width).toBe(1350);
    expect(canvas.height).toBe(750);

    // Dispose is safe and idempotent.
    expect(() => renderer.dispose()).not.toThrow();
    expect(() => renderer.dispose()).not.toThrow();
  });

  it("supports camera pose/orbit controls and accurate voxel-space screen-to-ray unprojection", () => {
    const { canvas } = createMockFallbackCanvas(800, 400);
    const renderer = new ThreeVoxelWorldRenderer(canvas, {
      width: 800,
      height: 400,
      dpr: 1,
      fov: 45,
    });

    renderer.setCameraPose({
      position: { x: 40, y: 30, z: 100 },
      target: { x: 40, y: 30, z: 0 },
      fov: 50,
    });
    const pose = renderer.getCameraPose();
    expect(pose.position).toEqual({ x: 40, y: 30, z: 100 });
    expect(pose.target).toEqual({ x: 40, y: 30, z: 0 });
    expect(pose.fov).toBe(50);

    // Center NDC (0, 0) must emit a ray directly along -Z from camera position.
    const centerRay = renderer.screenToRay(0, 0);
    expect(centerRay.origin.x).toBeCloseTo(40, 5);
    expect(centerRay.origin.y).toBeCloseTo(30, 5);
    expect(centerRay.origin.z).toBeCloseTo(100, 5);
    expect(centerRay.direction.x).toBeCloseTo(0, 5);
    expect(centerRay.direction.y).toBeCloseTo(0, 5);
    expect(centerRay.direction.z).toBeCloseTo(-1, 5);

    // Top-right NDC (+1, +1) must aim toward (+X, +Y, -Z) with unit length.
    const scratchRay: MutableRay3D = {
      origin: { x: 0, y: 0, z: 0 },
      direction: { x: 0, y: 0, z: 0 },
    };
    const topRight = renderer.screenToRay(1, 1, scratchRay);
    expect(topRight).toBe(scratchRay);
    expect(topRight.direction.x).toBeGreaterThan(0.2);
    expect(topRight.direction.y).toBeGreaterThan(0.2);
    expect(topRight.direction.z).toBeLessThan(0);
    const length = Math.hypot(topRight.direction.x, topRight.direction.y, topRight.direction.z);
    expect(length).toBeCloseTo(1, 5);

    // clientToRay at canvas center (left=100, top=50, width=800, height=400 -> center at 500, 250).
    const clientCenter = renderer.clientToRay(500, 250);
    expect(clientCenter).not.toBeNull();
    expect(clientCenter?.direction.x).toBeCloseTo(0, 5);
    expect(clientCenter?.direction.y).toBeCloseTo(0, 5);
    expect(clientCenter?.direction.z).toBeCloseTo(-1, 5);

    // Orbit positioning places camera at requested spherical offset around target.
    renderer.setCameraOrbit(Math.PI * 0.5, 0, 50, { x: 10, y: 20, z: 30 });
    const orbitPose = renderer.getCameraPose();
    expect(orbitPose.position.x).toBeCloseTo(60, 4);
    expect(orbitPose.position.y).toBeCloseTo(20, 4);
    expect(orbitPose.position.z).toBeCloseTo(30, 4);

    // Framing a world positions the camera in an elevated 3/4 viewpoint above the diorama center.
    renderer.frameWorld({ width: 80, height: 64, depth: 80 });
    const framed = renderer.getCameraPose();
    expect(framed.target.x).toBeCloseTo(40, 4);
    expect(framed.target.z).toBeCloseTo(40, 4);
    expect(framed.position.y).toBeGreaterThan(framed.target.y);
    expect(framed.position.x).toBeGreaterThan(framed.target.x);
    expect(framed.position.z).toBeGreaterThan(framed.target.z);

    // Framing an expanded 480x32x192 course updates framing cleanly and keeps ray unprojection accurate
    // even at close chase-camera distance (near plane stays clamped <= 1.0).
    renderer.frameWorld({ width: 480, height: 32, depth: 192 });
    const expanded = renderer.getCameraPose();
    expect(expanded.target.x).toBeCloseTo(240, 4);
    expect(expanded.target.z).toBeCloseTo(96, 4);
    renderer.setCameraOrbit(-0.8, 0.28, 9, { x: 56.5, y: 15.1, z: 96 });
    const chaseRay = renderer.screenToRay(0, 0);
    expect(
      Math.hypot(chaseRay.direction.x, chaseRay.direction.y, chaseRay.direction.z),
    ).toBeCloseTo(1, 5);

    // Switching back to 80x64x80 restores sandbox framing cleanly.
    renderer.frameWorld({ width: 80, height: 64, depth: 80 });
    const restored = renderer.getCameraPose();
    expect(restored.target).toEqual(framed.target);
    expect(restored.position.x).toBeCloseTo(framed.position.x, 4);
    expect(restored.position.y).toBeCloseTo(framed.position.y, 4);
    expect(restored.position.z).toBeCloseTo(framed.position.z, 4);

    renderer.dispose();
  });

  it("manages dynamic overlay lifecycle and disposes overlays cleanly", () => {
    const { canvas } = createMockFallbackCanvas(640, 400);
    const renderer = new ThreeVoxelWorldRenderer(canvas);

    const overlayA: VoxelSceneOverlay = {
      attach: vi.fn(),
      update: vi.fn(),
      collectStats(stats) {
        stats.boulderVisible = true;
        stats.activeClodInstances = 5;
      },
      dispose: vi.fn(),
    };
    const overlayB: VoxelSceneOverlay = {
      update: vi.fn(),
      collectStats(stats) {
        stats.activeDustInstances = 3;
      },
      dispose: vi.fn(),
    };

    renderer.addOverlay(overlayA);
    renderer.addOverlay(overlayB);
    expect(renderer.stats.boulderVisible).toBe(true);
    expect(renderer.stats.activeClodInstances).toBe(5);
    expect(renderer.stats.activeDustInstances).toBe(3);

    renderer.removeOverlay(overlayA);
    expect(overlayA.dispose).toHaveBeenCalledTimes(1);
    expect(renderer.stats.boulderVisible).toBe(false);
    expect(renderer.stats.activeClodInstances).toBe(0);
    expect(renderer.stats.activeDustInstances).toBe(3);

    renderer.dispose();
    expect(overlayB.dispose).toHaveBeenCalledTimes(1);
    expect(overlayA.dispose).toHaveBeenCalledTimes(1);
  });

  it("reads positive finite window.devicePixelRatio and safely falls back to 1 otherwise", () => {
    expect(getDevicePixelRatio()).toBe(1);

    const descriptor = Object.getOwnPropertyDescriptor(globalThis, "window");
    const setMockWindow = (devicePixelRatio: unknown) => {
      Object.defineProperty(globalThis, "window", {
        value: { devicePixelRatio },
        configurable: true,
        writable: true,
      });
    };

    try {
      setMockWindow(2.5);
      expect(getDevicePixelRatio()).toBe(2.5);

      setMockWindow(0);
      expect(getDevicePixelRatio()).toBe(1);

      setMockWindow(-1);
      expect(getDevicePixelRatio()).toBe(1);

      setMockWindow(Number.NaN);
      expect(getDevicePixelRatio()).toBe(1);

      setMockWindow(Number.POSITIVE_INFINITY);
      expect(getDevicePixelRatio()).toBe(1);
    } finally {
      if (descriptor) {
        Object.defineProperty(globalThis, "window", descriptor);
      } else {
        delete (globalThis as { window?: unknown }).window;
      }
    }
  });
});
