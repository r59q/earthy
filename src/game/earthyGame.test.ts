import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  BrushPreviewState,
  CameraPose,
  MutableRay3D,
  Ray3D,
  Vec3Like,
  VoxelRendererStats,
  VoxelSceneContext,
  VoxelSceneOverlay,
  VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";
import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { EarthyGame, type GameHudSnapshot } from "./earthyGame.ts";

type EventListenerMap = Map<string, Set<EventListener>>;

interface MockCanvasHarness {
  canvas: HTMLCanvasElement;
  listeners: EventListenerMap;
  setPointerCapture: ReturnType<typeof vi.fn>;
  releasePointerCapture: ReturnType<typeof vi.fn>;
  dispatch: (type: string, event: Record<string, unknown>) => void;
  setSize: (width: number, height: number) => void;
}

function createMockCanvas(width = 960, height = 600): MockCanvasHarness {
  let cssWidth = width;
  let cssHeight = height;
  const listeners: EventListenerMap = new Map();
  const capturedPointers = new Set<number>();
  const dataset: Record<string, string> = {};

  const setPointerCapture = vi.fn((pointerId: number) => {
    capturedPointers.add(pointerId);
  });
  const releasePointerCapture = vi.fn((pointerId: number) => {
    capturedPointers.delete(pointerId);
  });
  const hasPointerCapture = vi.fn((pointerId: number) => capturedPointers.has(pointerId));

  const canvas = {
    get clientWidth() {
      return cssWidth;
    },
    get clientHeight() {
      return cssHeight;
    },
    dataset,
    getBoundingClientRect() {
      return {
        left: 0,
        top: 0,
        width: cssWidth,
        height: cssHeight,
        right: cssWidth,
        bottom: cssHeight,
        x: 0,
        y: 0,
        toJSON() {
          return this;
        },
      };
    },
    addEventListener(type: string, listener: EventListener) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListener) {
      listeners.get(type)?.delete(listener);
    },
    setPointerCapture,
    releasePointerCapture,
    hasPointerCapture,
  } as unknown as HTMLCanvasElement;

  return {
    canvas,
    listeners,
    setPointerCapture,
    releasePointerCapture,
    dispatch(type, event) {
      const eventObj = {
        preventDefault: vi.fn(),
        ...event,
      } as unknown as Event;
      for (const listener of listeners.get(type) ?? []) {
        listener(eventObj);
      }
    },
    setSize(nextWidth, nextHeight) {
      cssWidth = nextWidth;
      cssHeight = nextHeight;
    },
  };
}

interface MockRendererHarness {
  renderer: VoxelWorldRenderer;
  renderCalls: Array<{ tick: number; alpha: number; particles: number }>;
  orbitCalls: Array<{
    azimuth: number;
    elevation: number;
    distance: number;
    target: Vec3Like | undefined;
  }>;
  resizeCalls: Array<{ width: number; height: number; dpr: number | undefined }>;
  brushPreviews: Array<BrushPreviewState | null>;
  disposeSpy: ReturnType<typeof vi.fn>;
  frameWorldSpy: ReturnType<typeof vi.fn>;
  setClientRayResolver: (resolver: (clientX: number, clientY: number) => Ray3D | null) => void;
}

function createMockRenderer(
  options: { isFallback?: boolean; fallbackReason?: string | null } = {},
): MockRendererHarness {
  const renderCalls: Array<{ tick: number; alpha: number; particles: number }> = [];
  const orbitCalls: Array<{
    azimuth: number;
    elevation: number;
    distance: number;
    target: Vec3Like | undefined;
  }> = [];
  const resizeCalls: Array<{ width: number; height: number; dpr: number | undefined }> = [];
  const brushPreviews: Array<BrushPreviewState | null> = [];

  let cameraPose: { position: Vec3Like; target: Vec3Like; fov: number } = {
    position: { x: 100, y: 80, z: 100 },
    target: { x: 20, y: 5, z: 20 },
    fov: 38,
  };

  let clientRayResolver: (clientX: number, clientY: number) => Ray3D | null = () => null;

  const stats: VoxelRendererStats = {
    totalChunks: 0,
    activeOpaqueChunks: 0,
    activeWaterChunks: 0,
    lastRebuiltChunks: 0,
    totalRebuiltChunks: 0,
    boulderVisible: false,
    activeClodInstances: 0,
    activeEjectaInstances: 0,
    activeDustInstances: 0,
  };

  const disposeSpy = vi.fn();
  const frameWorldSpy = vi.fn();

  const renderer: VoxelWorldRenderer = {
    isFallback: options.isFallback ?? false,
    fallbackReason: options.fallbackReason ?? null,
    stats,
    render(world: VoxelWorld, alpha = 1) {
      renderCalls.push({ tick: world.tick, alpha, particles: world.activeParticles });
    },
    resize(width: number, height: number, dpr?: number) {
      resizeCalls.push({ width, height, dpr });
    },
    dispose: disposeSpy,
    frameWorld: frameWorldSpy,
    setCameraPose(pose: CameraPose) {
      cameraPose = {
        position: { ...pose.position },
        target: { ...pose.target },
        fov: pose.fov ?? cameraPose.fov,
      };
    },
    setCameraOrbit(azimuth: number, elevation: number, distance: number, target?: Vec3Like) {
      orbitCalls.push({ azimuth, elevation, distance, target });
      const t = target ?? cameraPose.target;
      const cosE = Math.cos(elevation);
      cameraPose = {
        position: {
          x: t.x + Math.sin(azimuth) * cosE * distance,
          y: t.y + Math.sin(elevation) * distance,
          z: t.z + Math.cos(azimuth) * cosE * distance,
        },
        target: { ...t },
        fov: cameraPose.fov,
      };
    },
    getCameraPose() {
      return cameraPose;
    },
    screenToRay(_ndcX: number, _ndcY: number, out?: MutableRay3D): Ray3D {
      const ray: Ray3D = {
        origin: { x: 0, y: 20, z: 0 },
        direction: { x: 0, y: -1, z: 0 },
      };
      if (out) {
        out.origin.x = ray.origin.x;
        out.origin.y = ray.origin.y;
        out.origin.z = ray.origin.z;
        out.direction.x = ray.direction.x;
        out.direction.y = ray.direction.y;
        out.direction.z = ray.direction.z;
        return out;
      }
      return ray;
    },
    clientToRay(clientX: number, clientY: number, out?: MutableRay3D): Ray3D | null {
      const ray = clientRayResolver(clientX, clientY);
      if (!ray) {
        return null;
      }
      if (out) {
        out.origin.x = ray.origin.x;
        out.origin.y = ray.origin.y;
        out.origin.z = ray.origin.z;
        out.direction.x = ray.direction.x;
        out.direction.y = ray.direction.y;
        out.direction.z = ray.direction.z;
        return out;
      }
      return ray;
    },
    addOverlay(_overlay: VoxelSceneOverlay) {},
    removeOverlay(_overlay: VoxelSceneOverlay) {},
    getSceneContext(): VoxelSceneContext | null {
      return null;
    },
    setBrushPreview(preview: BrushPreviewState | null) {
      brushPreviews.push(preview ? { ...preview } : null);
    },
  };

  return {
    renderer,
    renderCalls,
    orbitCalls,
    resizeCalls,
    brushPreviews,
    disposeSpy,
    frameWorldSpy,
    setClientRayResolver(resolver) {
      clientRayResolver = resolver;
    },
  };
}

function stubAnimationFrames() {
  let frameCallback: FrameRequestCallback = vi.fn();
  const cancelFrame = vi.fn();
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    frameCallback = callback;
    return 42;
  });
  vi.stubGlobal("cancelAnimationFrame", cancelFrame);
  return {
    runFrame(timestampMs: number) {
      frameCallback(timestampMs);
    },
    cancelFrame,
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("EarthyGame — 3D session controller", () => {
  it("steps the 3D voxel world on scheduled frames, forwards interpolation alpha, and supports Step/Reset/Clear", () => {
    const { runFrame } = stubAnimationFrames();
    const { canvas } = createMockCanvas(960, 600);
    const mock = createMockRenderer();
    const snapshots: GameHudSnapshot[] = [];

    // Use a compact 3D world and non-default 50Hz step rate for fast deterministic testing.
    const game = new EarthyGame({
      canvas,
      width: 32,
      height: 32,
      depth: 32,
      seed: 1234,
      stepHz: 50,
      renderer: mock.renderer,
      onHudUpdate: (snapshot) => snapshots.push(snapshot),
    });

    const { world } = game;
    game.start();
    try {
      const initialCells = world.cells.slice();
      const initialBoulderY = world.boulder?.y;
      expect(initialBoulderY).toBeDefined();
      expect(mock.frameWorldSpy).toHaveBeenCalledWith(world);
      expect(snapshots.at(-1)).toMatchObject({
        width: 32,
        height: 32,
        depth: 32,
        paused: false,
        material: MaterialId.Sand,
        rendererFallback: null,
      });

      // First frame initializes timestamp; 10ms elapsed at 50Hz (20ms/step) yields alpha = 0.5.
      runFrame(0);
      runFrame(10);
      expect(world.tick).toBe(0);
      expect(mock.renderCalls.at(-1)?.alpha).toBeCloseTo(0.5, 5);

      // Advance fixed 20ms steps until the 3D boulder drops and impacts the stratified terrain.
      let t = 30;
      while (!world.boulder?.impact && t < 1600) {
        runFrame(t);
        t += 20;
      }
      expect(world.boulder?.impact).not.toBeNull();
      expect(world.isSettling).toBe(true);
      expect(world.boulder?.y ?? 0).toBeLessThan(initialBoulderY ?? 0);

      // Pause + single-step advances by exactly 1 tick and renders authoritative state (alpha = 1).
      const tickAtImpact = world.tick;
      game.stepOnce();
      expect(world.tick).toBe(tickAtImpact + 1);
      expect(mock.renderCalls.at(-1)?.alpha).toBe(1);
      expect(snapshots.at(-1)?.paused).toBe(true);

      // Subsequent rAF while paused does not advance simulation tick.
      runFrame(t + 200);
      expect(world.tick).toBe(tickAtImpact + 1);

      // Reset restores the exact initial 3D terrain & boulder while preserving paused state.
      game.resetDemo();
      expect(world.tick).toBe(0);
      expect(world.boulder?.y).toBe(initialBoulderY);
      expect(world.cells).toEqual(initialCells);
      runFrame(t + 400);
      expect(world.tick).toBe(0);

      // Clear empties the entire 3D world and removes the boulder cleanly.
      game.clearWorld();
      expect(world.activeParticles).toBe(0);
      expect(world.boulder).toBeNull();
      game.stepOnce();
      expect(world.activeParticles).toBe(0);
    } finally {
      game.dispose();
    }
  });

  it("applies 3D raycast painting onto voxel surfaces, erasing directly, and painting onto the floor plane when cleared", () => {
    stubAnimationFrames();
    const { canvas, dispatch } = createMockCanvas(800, 500);
    const mock = createMockRenderer();

    const game = new EarthyGame({
      canvas,
      width: 24,
      height: 24,
      depth: 24,
      seed: 7,
      renderer: mock.renderer,
    });
    const { world } = game;
    game.start();
    game.togglePaused();
    game.setBrushRadius(1);

    try {
      const surfaceY12 = world.getSurfaceY(12, 12);
      const surfaceY14 = world.getSurfaceY(14, 12);
      const surfaceY16 = world.getSurfaceY(16, 12);
      expect(surfaceY12).toBeGreaterThan(2);
      expect(world.get(12, surfaceY12 + 1, 12)).toBe(MaterialId.Empty);

      // Map clientX into world X (12..16) aiming straight down at the terrain surface.
      mock.setClientRayResolver((clientX) => ({
        origin: { x: 12.5 + clientX * 0.1, y: 30, z: 12.5 },
        direction: { x: 0, y: -1, z: 0 },
      }));

      // Left-drag paints Sand onto the adjacent empty voxel above the struck terrain face,
      // interpolating continuously across the 3D stroke and re-rendering immediately while paused.
      const rendersBeforePaint = mock.renderCalls.length;
      game.setMaterial(MaterialId.Sand);
      dispatch("pointerdown", { button: 0, pointerId: 1, clientX: 0, clientY: 0, altKey: false });
      dispatch("pointermove", { button: 0, pointerId: 1, clientX: 40, clientY: 0, altKey: false });
      dispatch("pointerup", { button: 0, pointerId: 1, clientX: 40, clientY: 0, altKey: false });

      expect(world.get(12, surfaceY12 + 1, 12)).toBe(MaterialId.Sand);
      expect(world.get(14, world.getSurfaceY(14, 12), 12)).toBe(MaterialId.Sand);
      expect(world.getSurfaceY(14, 12)).toBeGreaterThan(surfaceY14);
      expect(world.get(16, surfaceY16 + 1, 12)).toBe(MaterialId.Sand);
      expect(mock.renderCalls.length).toBeGreaterThan(rendersBeforePaint);

      // Erase tool (key 4 -> MaterialId.Empty) carves directly at the hit occupied voxel.
      game.setMaterial(MaterialId.Empty);
      dispatch("pointerdown", { button: 0, pointerId: 2, clientX: 0, clientY: 0, altKey: false });
      dispatch("pointerup", { button: 0, pointerId: 2, clientX: 0, clientY: 0, altKey: false });
      expect(world.get(12, surfaceY12 + 1, 12)).toBe(MaterialId.Empty);

      // After Clear, ray misses voxels and falls back to the interactive horizontal target plane.
      game.clearWorld();
      expect(world.activeParticles).toBe(0);
      game.setMaterial(MaterialId.Stone);
      dispatch("pointerdown", { button: 0, pointerId: 3, clientX: 0, clientY: 0, altKey: false });
      dispatch("pointerup", { button: 0, pointerId: 3, clientX: 0, clientY: 0, altKey: false });
      expect(world.get(12, 0, 12)).toBe(MaterialId.Stone);
      expect(world.activeParticles).toBeGreaterThan(0);
    } finally {
      game.dispose();
    }
  });

  it("supports right-drag, middle-drag, and Alt+left-drag orbit, wheel zoom, and smooth/immediate view reset", () => {
    const { runFrame } = stubAnimationFrames();
    const { canvas, dispatch } = createMockCanvas(900, 600);
    const mock = createMockRenderer();

    const game = new EarthyGame({
      canvas,
      width: 40,
      height: 32,
      depth: 40,
      renderer: mock.renderer,
    });
    game.start();

    try {
      const homeAzimuth = game.camera.current.azimuth;
      const homeElevation = game.camera.current.elevation;
      const homeDistance = game.camera.current.distance;

      // Right-drag orbits camera smoothly.
      dispatch("pointerdown", {
        button: 2,
        pointerId: 10,
        clientX: 200,
        clientY: 200,
        altKey: false,
      });
      expect(canvas.dataset.interaction).toBe("orbit");
      dispatch("pointermove", {
        button: 2,
        pointerId: 10,
        clientX: 300,
        clientY: 240,
        altKey: false,
      });
      dispatch("pointerup", {
        button: 2,
        pointerId: 10,
        clientX: 300,
        clientY: 240,
        altKey: false,
      });
      expect(canvas.dataset.interaction).toBeUndefined();

      // Middle-drag also orbits.
      const afterRightAzimuth = game.camera.desired.azimuth;
      dispatch("pointerdown", {
        button: 1,
        pointerId: 11,
        clientX: 300,
        clientY: 240,
        altKey: false,
      });
      dispatch("pointermove", {
        button: 1,
        pointerId: 11,
        clientX: 340,
        clientY: 240,
        altKey: false,
      });
      dispatch("pointerup", {
        button: 1,
        pointerId: 11,
        clientX: 340,
        clientY: 240,
        altKey: false,
      });
      expect(game.camera.desired.azimuth).toBeLessThan(afterRightAzimuth);

      // Alt + left-drag orbits instead of painting.
      const beforeAltParticles = game.world.activeParticles;
      const beforeAltAzimuth = game.camera.desired.azimuth;
      dispatch("pointerdown", {
        button: 0,
        pointerId: 12,
        clientX: 340,
        clientY: 240,
        altKey: true,
      });
      dispatch("pointermove", {
        button: 0,
        pointerId: 12,
        clientX: 380,
        clientY: 260,
        altKey: true,
      });
      dispatch("pointerup", { button: 0, pointerId: 12, clientX: 380, clientY: 260, altKey: true });
      expect(game.camera.desired.azimuth).toBeLessThan(beforeAltAzimuth);
      expect(game.world.activeParticles).toBe(beforeAltParticles);

      // Mouse wheel zooms in and out.
      dispatch("wheel", { deltaY: -120, deltaMode: 0 });
      expect(game.camera.desired.distance).toBeLessThan(homeDistance);

      // Advance frames so damping updates the renderer camera orbit.
      for (let i = 0; i < 60; i += 1) {
        runFrame(i * 16);
      }
      expect(game.camera.current.azimuth).not.toBeCloseTo(homeAzimuth, 2);
      expect(game.camera.current.elevation).not.toBeCloseTo(homeElevation, 2);
      expect(mock.orbitCalls.length).toBeGreaterThan(2);

      // Smooth view reset eases back to default hero angle.
      game.resetView();
      for (let i = 60; i < 180; i += 1) {
        runFrame(i * 16);
      }
      expect(game.camera.current.azimuth).toBeCloseTo(homeAzimuth, 3);
      expect(game.camera.current.elevation).toBeCloseTo(homeElevation, 3);
      expect(game.camera.current.distance).toBeCloseTo(homeDistance, 2);
    } finally {
      game.dispose();
    }
  });

  it("propagates WebGL fallback state, syncs DPI viewport resizes, and cleans up all resources on dispose()", () => {
    const { cancelFrame } = stubAnimationFrames();
    const { canvas, listeners, setSize } = createMockCanvas(640, 400);
    const mock = createMockRenderer({
      isFallback: true,
      fallbackReason: "WebGL2 unavailable in test harness",
    });

    const onFallback = vi.fn();
    const snapshots: GameHudSnapshot[] = [];

    const game = new EarthyGame({
      canvas,
      width: 20,
      height: 20,
      depth: 20,
      renderer: mock.renderer,
      onRendererFallback: onFallback,
      onHudUpdate: (s) => snapshots.push(s),
    });

    expect(game.isFallback).toBe(true);
    expect(game.fallbackReason).toBe("WebGL2 unavailable in test harness");
    expect(onFallback).toHaveBeenCalledTimes(1);
    expect(onFallback).toHaveBeenCalledWith("WebGL2 unavailable in test harness");

    game.start();
    expect(snapshots.at(-1)?.rendererFallback).toBe("WebGL2 unavailable in test harness");
    expect(mock.resizeCalls.at(-1)).toEqual({ width: 640, height: 400, dpr: 1 });

    setSize(1280, 720);
    game.syncViewportSize();
    expect(mock.resizeCalls.at(-1)).toEqual({ width: 1280, height: 720, dpr: 1 });

    // All canvas input listeners are registered before dispose and fully removed after dispose.
    expect(listeners.get("pointerdown")?.size).toBe(1);
    expect(listeners.get("pointerleave")?.size).toBe(1);
    expect(listeners.get("wheel")?.size).toBe(1);
    expect(listeners.get("contextmenu")?.size).toBe(1);

    game.dispose();
    game.dispose(); // idempotent

    expect(cancelFrame).toHaveBeenCalledWith(42);
    expect(mock.disposeSpy).toHaveBeenCalledTimes(1);
    expect(listeners.get("pointerdown")?.size).toBe(0);
    expect(listeners.get("pointermove")?.size).toBe(0);
    expect(listeners.get("pointerup")?.size).toBe(0);
    expect(listeners.get("pointercancel")?.size).toBe(0);
    expect(listeners.get("pointerleave")?.size).toBe(0);
    expect(listeners.get("wheel")?.size).toBe(0);
    expect(listeners.get("contextmenu")?.size).toBe(0);
  });

  it("updates 3D brush preview on hover and tool changes, and hides it during orbit or leave", () => {
    stubAnimationFrames();
    const { canvas, dispatch } = createMockCanvas();
    const mock = createMockRenderer();

    const game = new EarthyGame({
      canvas,
      width: 24,
      height: 24,
      depth: 24,
      seed: 99,
      renderer: mock.renderer,
    });
    game.clearWorld();
    game.world.set(10, 5, 10, MaterialId.Stone);

    mock.setClientRayResolver(() => ({
      origin: { x: 10.5, y: 20, z: 10.5 },
      direction: { x: 0, y: -1, z: 0 },
    }));

    // Hovering over the stone column places the additive brush preview on the top adjacent voxel.
    dispatch("pointermove", { pointerId: 1, clientX: 200, clientY: 150 });
    expect(mock.brushPreviews.at(-1)).toEqual({
      x: 10,
      y: 6,
      z: 10,
      radius: 3,
      material: MaterialId.Sand,
    });

    // Changing brush radius or material refreshes the preview in place.
    game.setBrushRadius(5);
    expect(mock.brushPreviews.at(-1)).toEqual({
      x: 10,
      y: 6,
      z: 10,
      radius: 5,
      material: MaterialId.Sand,
    });

    game.setMaterial(MaterialId.Empty);
    expect(mock.brushPreviews.at(-1)).toEqual({
      x: 10,
      y: 5,
      z: 10,
      radius: 5,
      material: MaterialId.Empty,
    });

    // Starting an orbit drag hides the brush preview; pointerleave also hides it.
    dispatch("pointerdown", { pointerId: 2, button: 2, clientX: 200, clientY: 150 });
    expect(mock.brushPreviews.at(-1)).toBeNull();
    dispatch("pointerup", { pointerId: 2, button: 2, clientX: 200, clientY: 150 });
    expect(mock.brushPreviews.at(-1)?.material).toBe(MaterialId.Empty);

    dispatch("pointerleave", {});
    expect(mock.brushPreviews.at(-1)).toBeNull();

    game.dispose();
  });
});
