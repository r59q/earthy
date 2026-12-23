import { afterEach, describe, expect, it, vi } from "vitest";
import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import { CourseBallsOverlay } from "../render/courseBallsMesh.ts";
import { ExcavatorMeshOverlay } from "../render/excavatorMesh.ts";
import { PlayerMeshOverlay } from "../render/playerMesh.ts";
import { SkidSteerMeshOverlay } from "../render/skidSteerMesh.ts";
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
import { BUGGY_WHEEL_RADIUS, Buggy, emitBuggyTireSpray } from "../sim/buggy.ts";
import { MaterialId } from "../sim/materials.ts";
import {
  BUGGY_PLANNING_ENVELOPE,
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
  sampleDrivingCourseSurfaceY,
} from "../sim/voxelCourse.ts";
import {
  DEFAULT_CHUNK_SIZE,
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "../sim/voxelWorld.ts";
import { WheelTracks } from "../sim/wheelTracks.ts";
import { DRIVE_CAMERA_FRAMING } from "./cameraController.ts";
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
  overlays: Set<VoxelSceneOverlay>;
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
  const overlays = new Set<VoxelSceneOverlay>();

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
      for (const overlay of overlays) overlay.update(world, alpha, 0);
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
      orbitCalls.push({
        azimuth,
        elevation,
        distance,
        target: target ? { ...target } : undefined,
      });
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
    addOverlay(overlay: VoxelSceneOverlay) {
      overlays.add(overlay);
    },
    removeOverlay(overlay: VoxelSceneOverlay) {
      if (overlays.delete(overlay)) overlay.dispose();
    },
    getSceneContext(): VoxelSceneContext | null {
      return null;
    },
    setBrushPreview(preview: BrushPreviewState | null) {
      brushPreviews.push(preview ? { ...preview } : null);
    },
  };

  return {
    renderer,
    overlays,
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
      const initialSnapshot = world.snapshot();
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
      expect(world.matchesSnapshot(initialSnapshot, false)).toBe(true);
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

    // Missing all voxels while erasing clears the preview during both hover and paint strokes.
    mock.setClientRayResolver(() => ({
      origin: { x: 1.5, y: 20, z: 1.5 },
      direction: { x: 0, y: -1, z: 0 },
    }));
    dispatch("pointermove", { pointerId: 1, clientX: 40, clientY: 40 });
    expect(mock.brushPreviews.at(-1)).toBeNull();
    dispatch("pointerdown", { pointerId: 3, button: 0, clientX: 40, clientY: 40, altKey: false });
    expect(mock.brushPreviews.at(-1)).toBeNull();
    dispatch("pointerup", { pointerId: 3, button: 0, clientX: 40, clientY: 40, altKey: false });

    // Null ray from renderer also clears an active brush preview.
    game.setMaterial(MaterialId.Sand);
    mock.setClientRayResolver(() => ({
      origin: { x: 10.5, y: 20, z: 10.5 },
      direction: { x: 0, y: -1, z: 0 },
    }));
    dispatch("pointermove", { pointerId: 1, clientX: 200, clientY: 150 });
    expect(mock.brushPreviews.at(-1)?.material).toBe(MaterialId.Sand);

    mock.setClientRayResolver(() => null);
    dispatch("pointermove", { pointerId: 1, clientX: 200, clientY: 150 });
    expect(mock.brushPreviews.at(-1)).toBeNull();

    game.dispose();
  });
});

function createDrivingSession(
  driveWorld = { width: 300, height: 24, depth: 120, chunkSize: 16 },
  seed = 777,
  stepHz = 50,
) {
  const { runFrame } = stubAnimationFrames();
  const browser = Object.assign(new EventTarget(), { document: new EventTarget() });
  vi.stubGlobal("window", browser);
  const surface = createMockCanvas();
  const mock = createMockRenderer();
  const snapshots: GameHudSnapshot[] = [];
  const game = new EarthyGame({
    canvas: surface.canvas,
    width: 32,
    height: 24,
    depth: 32,
    driveWorld,
    stepHz,
    seed,
    renderer: mock.renderer,
    onHudUpdate: (snapshot) => snapshots.push(snapshot),
  });
  game.start();
  const layout = computeDrivingCourseLayout(
    driveWorld.width,
    driveWorld.height,
    driveWorld.depth,
    seed,
  );

  function key(key: string, type = "keydown", repeat = false): boolean {
    const event = Object.assign(new Event(type, { cancelable: true }), { key, repeat });
    browser.dispatchEvent(event);
    return event.defaultPrevented;
  }

  return { game, mock, snapshots, layout, surface, browser, runFrame, key };
}

describe("EarthyGame driving course", () => {
  it("deepens the same tracks through the default course strata across respawns until reset", () => {
    const { game, layout, key } = createDrivingSession(
      {
        width: DEFAULT_DRIVING_COURSE_WIDTH,
        height: DEFAULT_DRIVING_COURSE_HEIGHT,
        depth: DEFAULT_DRIVING_COURSE_DEPTH,
        chunkSize: DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
      },
      0x517cc1b7,
      60,
    );
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      game.buggyTuning.set("horsepower", 240);
      game.buggyTuning.set("friction", 0.4);
      const { world } = game;
      const total = world.gridParticles;
      const { surfaceY } = layout.corridor;
      const rear = game.buggy?.wheels[2];
      if (!rear) throw new Error("Missing rear wheel");
      const tread = [];
      for (let x = Math.floor(rear.x) - 20; x <= Math.floor(rear.x) - 16; x++) {
        for (let z = Math.floor(rear.z) - 4; z < Math.floor(rear.z) + 4; z++) {
          let rock = surfaceY;
          while (rock >= 0 && world.get(x, rock, z) !== MaterialId.Stone) rock--;
          expect(rock).toBeGreaterThanOrEqual(0);
          tread.push({ x, z, rock });
        }
      }

      for (let pass = 1; pass <= 8; pass++) {
        const buggy: Buggy | null = game.buggy;
        key("s");
        for (let i = 0; i < 600 && game.buggy === buggy; i++) game.stepOnce();
        key("s", "keyup");
        expect(game.buggy !== buggy).toBe(true);
        for (let i = 0; i < 120; i++) game.stepOnce();
        expect(game.buggy?.chassis.x).toBe(layout.start.x);
        expect(world.isSettling).toBe(false);
        expect(world.gridParticles + world.exitedDebrisVoxelCount).toBe(total);

        let depth = 0;
        const exposed = new Set<MaterialId>();
        for (const { x, z, rock } of tread) {
          const top = world.getSurfaceY(x, z);
          depth += surfaceY - top;
          exposed.add(world.get(x, top, z));
          expect(world.get(x, rock, z)).toBe(MaterialId.Stone);
        }
        const mean = depth / tread.length;
        if (pass === 1) {
          expect(mean).toBeGreaterThan(1);
          expect(mean).toBeLessThan(4);
          expect(exposed.has(MaterialId.Earth)).toBe(true);
        } else if (pass === 3) {
          expect(mean).toBeGreaterThan(4);
          expect(exposed.has(MaterialId.Clay)).toBe(true);
        } else if (pass === 8) {
          expect(mean).toBeGreaterThan(7);
          expect(exposed.has(MaterialId.Stone)).toBe(true);
        }
      }
      game.resetDemo();
      expect(world.gridParticles).toBe(total);
      expect(world.exitedDebrisVoxelCount).toBe(0);
      for (const { x, z } of tread) {
        expect(world.getSurfaceY(x, z)).toBe(surfaceY);
        expect(world.get(x, surfaceY, z)).toBe(MaterialId.Grass);
      }
    } finally {
      game.dispose();
    }
  });

  it("bogs the buggy in bounds through self-dug Drive ruts without respawning and recovers cleanly on Drive reset with retained tuning", () => {
    const { game, layout, key } = createDrivingSession(
      {
        width: DEFAULT_DRIVING_COURSE_WIDTH,
        height: DEFAULT_DRIVING_COURSE_HEIGHT,
        depth: DEFAULT_DRIVING_COURSE_DEPTH,
        chunkSize: DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
      },
      0x517cc1b7,
      60,
    );
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      game.buggyTuning.set("horsepower", 240);
      game.buggyTuning.set("friction", 0.4);
      const { world } = game;
      const initialParticles = world.gridParticles;
      const { surfaceY } = layout.corridor;

      // Fresh-ground control: 3 seconds (180 ticks at 60 Hz) of W from spawn.
      const controlBuggy = game.buggy;
      if (!controlBuggy) throw new Error("Missing drive buggy");
      key("w");
      for (let i = 0; i < 180; i++) game.stepOnce();
      key("w", "keyup");
      const freshTravel = controlBuggy.chassis.x - layout.start.x;
      expect(freshTravel).toBeGreaterThan(80);
      expect(game.buggy).toBe(controlBuggy);

      // Reset to fresh terrain with retained tuning before running the excavation sequence.
      game.resetDemo();
      game.enterVehicle("buggy", true);
      const diggingBuggy = game.buggy;
      if (!diggingBuggy) throw new Error("Missing reset buggy");
      expect(diggingBuggy).not.toBe(controlBuggy);
      expect(diggingBuggy.tuning.horsepower).toBe(240);
      expect(diggingBuggy.tuning.friction).toBe(0.4);
      expect(world.gridParticles).toBe(initialParticles);

      // Repeated in-bounds W/S rocking (20 cycles × 15 ticks each) digs deep self-dug ruts.
      for (let cycle = 0; cycle < 20; cycle++) {
        key("w");
        for (let i = 0; i < 15; i++) game.stepOnce();
        key("w", "keyup");
        key("s");
        for (let i = 0; i < 15; i++) game.stepOnce();
        key("s", "keyup");
        expect(game.buggy).toBe(diggingBuggy);
      }
      key("b");
      for (let i = 0; i < 30; i++) game.stepOnce();
      key("b", "keyup");

      const meanRutDepth =
        diggingBuggy.wheels.reduce((sum, w) => sum + (surfaceY + 1 - w.contact.contactY), 0) / 4;
      expect(meanRutDepth).toBeGreaterThan(5.5);

      // Sustained W demand (180 ticks = 3 s) stays trapped in bounds with active wheelspin and no respawn.
      const stuckStartX = diggingBuggy.chassis.x;
      const startRolls = diggingBuggy.wheels.map((w) => w.roll);
      let peakRpm = 0;
      let peakPower = 0;
      let peakSlip = 0;

      key("w");
      for (let i = 0; i < 180; i++) {
        game.stepOnce();
        expect(game.buggy).toBe(diggingBuggy);
        expect(diggingBuggy.chassis.y).toBeGreaterThan(20);
        expect(Object.values(diggingBuggy.chassis).every(Number.isFinite)).toBe(true);
        expect(Number.isFinite(diggingBuggy.speed)).toBe(true);
        peakRpm = Math.max(peakRpm, diggingBuggy.drivetrain.rpm);
        peakPower = Math.max(peakPower, diggingBuggy.drivetrain.power);
        for (const wheel of diggingBuggy.wheels) {
          peakSlip = Math.max(peakSlip, wheel.slip);
        }
      }
      key("w", "keyup");

      const stuckTravel = diggingBuggy.chassis.x - stuckStartX;
      const minRollDelta = Math.min(
        ...diggingBuggy.wheels.map((w, i) => w.roll - (startRolls[i] ?? 0)),
      );
      expect(Math.abs(stuckTravel)).toBeLessThan(1);
      expect(minRollDelta).toBeGreaterThan(8);
      expect(peakRpm).toBeGreaterThan(5000);
      expect(peakPower).toBeGreaterThan(0);
      expect(peakSlip).toBeGreaterThan(1);

      // Drive reset restores fresh terrain and mobility while retaining the active tuning.
      expect(game.handleShortcut("r")).toBe(true);
      game.enterVehicle("buggy", true);
      const recoveredBuggy = game.buggy;
      if (!recoveredBuggy) throw new Error("Missing recovered buggy");
      expect(recoveredBuggy).not.toBe(diggingBuggy);
      expect(recoveredBuggy.tuning).toBe(game.buggyTuning);
      expect(recoveredBuggy.tuning.horsepower).toBe(240);
      expect(recoveredBuggy.tuning.friction).toBe(0.4);
      expect(world.gridParticles).toBe(initialParticles);
      expect(world.exitedDebrisVoxelCount).toBe(0);
      expect(
        recoveredBuggy.wheels.every(
          (w) =>
            w.grounded && w.material === MaterialId.Grass && w.contact.contactY === surfaceY + 1,
        ),
      ).toBe(true);

      key("w");
      for (let i = 0; i < 180; i++) game.stepOnce();
      key("w", "keyup");
      expect(recoveredBuggy.chassis.x - layout.start.x).toBeCloseTo(freshTravel, 4);
    } finally {
      game.dispose();
    }
  }, 30_000);

  it("reports live engine output and preserves the setup across fresh drives", () => {
    const { game, snapshots, key } = createDrivingSession();
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      game.buggyTuning.set("horsepower", 175);
      game.buggyTuning.set("stiffness", 0.6);
      game.buggyTuning.set("steeringSpeed", 360);
      key("s");
      game.stepOnce();
      const { drivetrain } = game.buggy ?? {};
      expect(snapshots.at(-1)?.drive).toMatchObject({
        gear: -1,
        rpm: drivetrain?.rpm,
        torque: drivetrain?.torque,
        power: drivetrain?.power,
      });
      expect(drivetrain?.power).toBeGreaterThan(0);
      game.resetDemo();
      game.enterVehicle("buggy", true);
      expect(game.buggy?.tuning.horsepower).toBe(175);
      expect(game.buggy?.tuning.steeringSpeed).toBe(360);
      expect(snapshots.at(-1)?.drive).toMatchObject({ gear: 1, power: 0 });
      game.toggleDrive();
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      expect(game.buggy?.tuning.stiffness).toBe(0.6);
      expect(game.buggy?.tuning.steeringSpeed).toBe(360);
      expect(game.buggy?.tuning).toBe(game.buggyTuning);
    } finally {
      game.dispose();
    }
  });

  it("recovers at rest after driving off the edge without rewinding the world", () => {
    const { game, mock, snapshots, layout, runFrame, key } = createDrivingSession();
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const original = game.buggy;
      if (!original) throw new Error("Missing drive");
      const rear = original.wheels[2];
      const x = Math.floor(rear.x);
      const z = Math.floor(rear.z);
      const height = game.world.getSurfaceY(x, z);
      key("s");
      for (let time = 0; time <= 6000 && game.buggy === original; time += 20) {
        runFrame(time);
      }
      expect(game.buggy).not.toBe(original);
      expect(game.buggy?.tuning).toBe(original.tuning);
      expect(game.world.tick).toBeGreaterThan(50);
      expect(mock.overlays.size).toBe(5);
      expect(snapshots.at(-1)?.drive?.speed).toBe(0);
      const live = new Buggy(game.world, layout.start, original.tuning);
      expect(snapshots.at(-1)?.drive?.contacts).toEqual(live.wheels.map((wheel) => wheel.material));
      expect(game.buggy?.wheels).toEqual(live.wheels);
      expect(game.world.getSurfaceY(x, z)).toBeLessThan(height);
      expect(live.wheels.some((wheel) => wheel.contact.contactY < layout.start.y)).toBe(true);
      game.stepOnce();
      expect(game.buggy?.chassis.x).toBe(layout.start.x);
      expect(game.buggy?.speed).toBe(0);
    } finally {
      game.dispose();
    }
  });

  it("renders all parked vehicles and the player and removes their overlays on every scene transition", () => {
    const { game, mock, key } = createDrivingSession();
    game.toggleDrive();
    expect(mock.overlays.size).toBe(5);
    const overlay = Array.from(mock.overlays).find((o) => o instanceof BuggyMeshOverlay);
    if (!overlay) throw new Error("Missing buggy overlay");
    const dispose = vi.spyOn(overlay, "dispose");
    game.enterVehicle("buggy", true);
    key("w");
    key("a");
    game.stepOnce();
    expect(overlay.chassis.position.x).toBe(game.buggy?.chassis.x);
    expect(overlay.wheels[0]?.rotation.z).toBeLessThan(0);
    expect(overlay.wheels[0]?.rotation.y).toBeGreaterThan(0);
    game.resetDemo();
    expect(dispose).toHaveBeenCalledTimes(1);
    expect(mock.overlays.has(overlay)).toBe(false);
    expect(mock.overlays.size).toBe(5);
    game.toggleDrive();
    expect(mock.overlays.size).toBe(0);
    game.toggleDrive();
    // Clear is gated out in drive mode, so the live overlays stay mounted.
    game.clearWorld();
    expect(game.mode).toBe("drive");
    expect(mock.overlays.size).toBe(5);
    game.dispose();
    expect(mock.overlays.size).toBe(0);
  });

  it("uses the course start and advances the buggy only on fixed ticks, including paused Step", () => {
    const { game, mock, snapshots, layout, runFrame, key } = createDrivingSession();
    try {
      expect(key("ArrowUp")).toBe(false);
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const buggy = game.buggy;
      expect(buggy).toBeInstanceOf(Buggy);
      const { width, height, depth, initialSeed, chunkSize } = game.world;
      const terrain = new VoxelWorld(width, height, depth, initialSeed, chunkSize);
      terrain.seedDrivingCourse();
      const reference = new Buggy(terrain, layout.start);
      const tracks = new WheelTracks(terrain);
      function advance(steer: number) {
        const command = { throttle: 1, steer, brake: 0 };
        terrain.step(1 / 50);
        reference.step(command, 1 / 50, tracks.onRoll);
        emitBuggyTireSpray(terrain, reference, command, 1 / 50);
      }
      expect(buggy?.chassis).toEqual(reference.chassis);
      expect(buggy?.wheels).toEqual(reference.wheels);
      expect(game.world.boulder).toBeNull();
      expect(key("ArrowUp")).toBe(true);
      key("d");
      runFrame(0);
      runFrame(19);
      expect(buggy?.speed).toBe(0);
      expect(game.world.airborneVoxelCount).toBe(0);
      runFrame(60);
      for (let i = 0; i < 3; i++) {
        advance(1);
      }
      expect(game.world.tick).toBe(3);
      expect(game.world.airborneVoxelCount).toBeGreaterThan(0);
      expect(buggy?.chassis).toEqual(reference.chassis);
      expect(buggy?.wheels).toEqual(reference.wheels);
      game.togglePaused();
      runFrame(160);
      expect(game.world.tick).toBe(3);
      expect(game.world.airborneVoxelCount).toBe(terrain.airborneVoxelCount);
      expect(game.world.matchesWorld(terrain, false)).toBe(true);
      expect(buggy?.speed).toBe(reference.speed);
      expect(buggy?.wheels).toEqual(reference.wheels);
      key("d", "keyup");
      key("ArrowLeft");
      game.stepOnce();
      advance(-1);
      expect(game.world.tick).toBe(4);
      expect(game.world.matchesWorld(terrain, false)).toBe(true);
      expect(game.world.airborneVoxelCount).toBe(terrain.airborneVoxelCount);
      expect(buggy?.wheels).toEqual(reference.wheels);
      expect(mock.renderCalls.at(-1)?.alpha).toBe(1);
      expect(snapshots.at(-1)?.drive?.speed).toBe(reference.speed);
      expect(snapshots.at(-1)?.drive?.contacts).toEqual(reference.wheels.map((w) => w.material));
      key("ArrowUp", "keyup");
      key("ArrowLeft", "keyup");
      key("b");
      const steeringBeforeRelease = buggy?.wheels[0].steering ?? 0;
      expect(steeringBeforeRelease).toBeGreaterThan(0);
      game.stepOnce();
      expect(buggy?.speed).toBeLessThan(reference.speed);
      // Releasing steering unwinds the steering column smoothly toward center rather than snapping to 0.
      expect(buggy?.wheels[0].steering).toBeGreaterThan(0);
      expect(buggy?.wheels[0].steering).toBeLessThan(steeringBeforeRelease);
      game.stepOnce();
      expect(buggy?.speed).toBe(0);
      for (let i = 0; i < 15; i += 1) {
        game.stepOnce();
      }
      expect(buggy?.wheels[0].steering).toBe(0);
      expect(buggy?.steering.columnAngle).toBe(0);
      key("b", "keyup");
      key("s");
      game.stepOnce();
      expect(buggy?.speed).toBeLessThan(0);
    } finally {
      game.dispose();
    }
  });

  it("follows both live axle transitions with orbit, zoom and view reset available", () => {
    const { game, mock, snapshots, layout, surface, runFrame, key } = createDrivingSession();
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const buggy = game.buggy;
      if (!buggy) throw new Error("Missing drive");
      const home = game.camera.current;
      surface.dispatch("pointerdown", { button: 0, pointerId: 5, clientX: 200, clientY: 200 });
      surface.dispatch("pointermove", { pointerId: 5, clientX: 260, clientY: 180 });
      surface.dispatch("pointerup", { pointerId: 5 });
      surface.dispatch("wheel", { deltaY: -120, deltaMode: 0 });
      expect(game.camera.desired.distance).toBeLessThan(home.distance);
      expect(game.camera.desired.azimuth).toBeLessThan(home.azimuth);
      expect(mock.brushPreviews.at(-1)).toBeNull();

      key("w");
      let time = 0;
      runFrame(time);
      for (const boundary of layout.boundaries) {
        // Sample once the full front contact patch has crossed the seam.
        while (buggy.wheels[0].contact.minX < boundary.x && time < 8000) {
          time += 20;
          runFrame(time);
        }
        for (const wheel of buggy.wheels.slice(0, 2)) {
          const expectedFront: MaterialId[] = [boundary.toMaterial];
          if (boundary.toMaterial === MaterialId.Snow) {
            expectedFront.push(MaterialId.PackedSnow);
          }
          expect(expectedFront).toContain(wheel.material);
        }
        // The front tires may have exposed subsoil or compacted snow in the rear axle's path.
        for (const wheel of buggy.wheels.slice(2)) {
          expect(wheel.contact.maxX).toBeLessThan(boundary.x);
          const surfaces: MaterialId[] = [boundary.fromMaterial];
          if (boundary.fromMaterial === MaterialId.Grass) surfaces.push(MaterialId.Earth);
          if (boundary.fromMaterial === MaterialId.Snow) {
            surfaces.push(MaterialId.PackedSnow, MaterialId.Ice, MaterialId.Earth);
          }
          expect(surfaces).toContain(wheel.material);
          expect(wheel.contact.cellMaterial.subarray(0, wheel.contact.count)).toContain(
            wheel.material,
          );
        }
        const { x, y, z } = buggy.chassis;
        expect(mock.orbitCalls.at(-1)?.target).toEqual({ x, y, z });
      }
      game.resetView(true);
      expect(Math.abs(buggy.chassis.heading)).toBeLessThan(0.01);
      expect(game.camera.current).toEqual({
        ...home,
        azimuth: home.azimuth - buggy.chassis.heading,
        target: { x: buggy.chassis.x, y: buggy.chassis.y, z: buggy.chassis.z },
      });
      key("a");
      game.stepOnce();
      expect(game.camera.current.azimuth).toBeCloseTo(home.azimuth - buggy.chassis.heading);
      expect(snapshots.at(-1)?.drive?.contacts).toEqual(buggy.wheels.map((w) => w.material));
    } finally {
      game.dispose();
    }
  });

  it("drops held commands on lost focus, reset, mode exit, and disposal", () => {
    const { game, snapshots, surface, browser, key } = createDrivingSession();
    const sandboxView = game.camera.current;
    surface.dispatch("pointerdown", { button: 0, pointerId: 2, clientX: 3, clientY: 5 });
    game.toggleDrive();
    expect(surface.releasePointerCapture).toHaveBeenCalledWith(2);
    game.enterVehicle("buggy", true);
    const start = { ...game.buggy?.chassis };
    const startSnapshot = game.world.snapshot();
    key("w");
    key("a");
    browser.dispatchEvent(new Event("blur"));
    key("w", "keydown", true);
    game.stepOnce();
    expect(game.buggy?.chassis).toEqual(start);
    expect(game.buggy?.wheels[0].steering).toBe(0);
    key("s");
    browser.document.dispatchEvent(new Event("visibilitychange"));
    game.stepOnce();
    expect(game.buggy?.speed).toBe(0);
    key("w");
    game.stepOnce();
    expect(game.buggy?.speed).toBeGreaterThan(0);
    game.resetDemo();
    expect(snapshots.at(-1)?.paused).toBe(true);
    expect(game.world.tick).toBe(0);
    expect(game.world.matchesSnapshot(startSnapshot, false)).toBe(true);
    game.enterVehicle("buggy", true);
    game.stepOnce();
    expect(game.buggy?.chassis).toEqual(start);
    key("w");
    game.toggleDrive();
    expect(game.buggy).toBeNull();
    expect(game.world.boulder).not.toBeNull();
    expect(game.camera.current).toEqual(sandboxView);
    expect(key("ArrowUp")).toBe(false);
    game.toggleDrive();
    game.stepOnce();
    expect(game.buggy?.speed).toBe(0);
    key("a");
    // Clear is disallowed in drive mode and leaves the driving session intact.
    game.clearWorld();
    expect(game.mode).toBe("drive");
    expect(game.buggy).not.toBeNull();
    // Exiting back to sandbox drops driving input and enables Clear and painting again.
    game.setMode("sandbox");
    expect(game.mode).toBe("sandbox");
    expect(game.buggy).toBeNull();
    expect(key("a")).toBe(false);
    game.clearWorld();
    expect(game.world.activeParticles).toBe(0);
    expect(snapshots.at(-1)?.drive).toBeNull();
    surface.dispatch("pointerdown", { button: 0, pointerId: 3 });
    expect(surface.canvas.dataset.interaction).toBe("paint");
    game.toggleDrive();
    game.dispose();
    expect(game.buggy).toBeNull();
    expect(key("ArrowRight")).toBe(false);
  });

  it("cuts and sprays dirt, restores fresh turf on restart and drops live debris on exit", () => {
    const { game, runFrame, key } = createDrivingSession();
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const drive = game.world;
      const wheel = game.buggy?.wheels[2];
      if (!wheel) throw new Error("Missing rear wheel");
      const x = Math.floor(wheel.x) + 10;
      const tread = Array.from({ length: 8 }, (_, i) => Math.floor(wheel.z) - 4 + i);
      const surface = drive.getSurfaceY(x, Math.floor(wheel.z));
      const shades = tread.map((z) => drive.getShade(x, surface, z));
      const hasRut = () => tread.some((z) => drive.getSurfaceY(x, z) < surface);
      const total = drive.gridParticles;
      expect(drive.dustCount).toBe(0);
      key("w");
      for (let time = 0; time <= 1600; time += 20) {
        runFrame(time);
      }
      expect(game.world.dustCount).toBeGreaterThan(0);
      expect(hasRut()).toBe(true);
      expect(drive.airborneVoxelCount).toBeGreaterThan(0);
      expect(drive.activeParticles + drive.exitedDebrisVoxelCount).toBe(total);

      game.resetDemo();
      game.enterVehicle("buggy", true);
      for (const z of tread) {
        expect(drive.getSurfaceY(x, z)).toBe(surface);
        expect(drive.get(x, surface, z)).toBe(MaterialId.Grass);
      }
      expect(tread.map((z) => drive.getShade(x, surface, z))).toEqual(shades);
      expect(drive.gridParticles).toBe(total);
      expect(drive.airborneVoxelCount).toBe(0);
      expect(game.world.dustCount).toBe(0);

      key("w");
      for (let time = 1620; time <= 2600; time += 20) {
        runFrame(time);
      }
      expect(game.world.dustCount).toBeGreaterThan(0);
      expect(hasRut()).toBe(true);
      expect(drive.airborneVoxelCount).toBeGreaterThan(0);

      game.toggleDrive();
      expect(drive.isSettling).toBe(false);
      expect(drive.airborneVoxelCount).toBe(0);
      expect(game.world.dustCount).toBe(0);
    } finally {
      game.dispose();
    }
  });

  it("switches between the 80x64x80 sandbox and expanded default driving course cleanly across repeated enter, restart, leave, and clear cycles", () => {
    stubAnimationFrames();
    const browser = Object.assign(new EventTarget(), { document: new EventTarget() });
    vi.stubGlobal("window", browser);
    const surface = createMockCanvas();
    const mock = createMockRenderer();
    const snapshots: GameHudSnapshot[] = [];

    // Default options (no custom width/height/depth) exercise the real production scene dimensions.
    const game = new EarthyGame({
      canvas: surface.canvas,
      seed: 0x517cc1b7,
      stepHz: 50,
      renderer: mock.renderer,
      onHudUpdate: (snapshot) => snapshots.push(snapshot),
    });

    function key(keyName: string, type = "keydown"): boolean {
      const event = Object.assign(new Event(type, { cancelable: true }), {
        key: keyName,
        repeat: false,
      });
      browser.dispatchEvent(event);
      return event.defaultPrevented;
    }

    game.start();
    try {
      const sandboxWorld = game.world;
      const sandboxView = game.camera.current;
      const sandboxBounds = game.camera.bounds;

      // Initial sandbox stays at the existing 80x64x80 scale.
      expect(sandboxWorld.width).toBe(DEFAULT_VOXEL_WORLD_WIDTH);
      expect(sandboxWorld.height).toBe(DEFAULT_VOXEL_WORLD_HEIGHT);
      expect(sandboxWorld.depth).toBe(DEFAULT_VOXEL_WORLD_DEPTH);
      expect(sandboxWorld.chunkSize).toBe(DEFAULT_CHUNK_SIZE);
      expect(sandboxWorld.boulder).not.toBeNull();
      expect(snapshots.at(-1)).toMatchObject({
        width: DEFAULT_VOXEL_WORLD_WIDTH,
        height: DEFAULT_VOXEL_WORLD_HEIGHT,
        depth: DEFAULT_VOXEL_WORLD_DEPTH,
        drive: null,
      });

      const expectedDriveLayout = computeDrivingCourseLayout(
        DEFAULT_DRIVING_COURSE_WIDTH,
        DEFAULT_DRIVING_COURSE_HEIGHT,
        DEFAULT_DRIVING_COURSE_DEPTH,
        sandboxWorld.initialSeed,
      );

      // Enter Drive: allocates expanded course world, frames it, spawns all vehicles & player on foot.
      game.toggleDrive();
      const firstDriveWorld = game.world;
      expect(firstDriveWorld).not.toBe(sandboxWorld);
      expect(firstDriveWorld.width).toBe(DEFAULT_DRIVING_COURSE_WIDTH);
      expect(firstDriveWorld.height).toBe(DEFAULT_DRIVING_COURSE_HEIGHT);
      expect(firstDriveWorld.depth).toBe(DEFAULT_DRIVING_COURSE_DEPTH);
      expect(firstDriveWorld.chunkSize).toBe(DEFAULT_DRIVING_COURSE_CHUNK_SIZE);
      expect(firstDriveWorld.boulder).toBeNull();
      expect(mock.frameWorldSpy).toHaveBeenLastCalledWith(firstDriveWorld);
      const buggyOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof BuggyMeshOverlay);
      const skidOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof SkidSteerMeshOverlay);
      const excavatorOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof ExcavatorMeshOverlay);
      const playerOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof PlayerMeshOverlay);
      const ballsOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof CourseBallsOverlay);
      expect(buggyOverlays()).toHaveLength(1);
      expect(skidOverlays()).toHaveLength(1);
      expect(excavatorOverlays()).toHaveLength(1);
      expect(playerOverlays()).toHaveLength(1);
      expect(ballsOverlays()).toHaveLength(1);
      expect(game.player).not.toBeNull();
      expect(game.mountedVehicle).toBeNull();
      expect(game.courseBalls?.balls.length ?? 0).toBeGreaterThan(0);
      expect(game.buggy?.chassis.x).toBe(expectedDriveLayout.start.x);
      expect(game.buggy?.chassis.z).toBe(expectedDriveLayout.start.z);
      expect(game.buggy?.wheels.every((wheel) => wheel.radius === BUGGY_WHEEL_RADIUS)).toBe(true);
      expect(game.buggy?.wheels.every((wheel) => wheel.grounded)).toBe(true);
      expect(snapshots.at(-1)).toMatchObject({
        width: DEFAULT_DRIVING_COURSE_WIDTH,
        height: DEFAULT_DRIVING_COURSE_HEIGHT,
        depth: DEFAULT_DRIVING_COURSE_DEPTH,
        drive: {
          vehicle: null,
          speed: 0,
          contacts: [MaterialId.Grass],
        },
      });

      // Verify Grass, Sand, Stone sections and obstacle surface heights exist on the expanded world.
      expect(expectedDriveLayout.jump).not.toBeNull();
      expect(expectedDriveLayout.rough).not.toBeNull();
      for (const section of expectedDriveLayout.sections) {
        const sampleX = Math.floor((section.minX + section.maxX) * 0.5);
        const sampleZ = Math.floor(expectedDriveLayout.corridor.centerZ);
        const expectedSurfaceY = sampleDrivingCourseSurfaceY(
          sampleX,
          sampleZ,
          expectedDriveLayout,
          firstDriveWorld.height,
        );
        expect(firstDriveWorld.getSurfaceY(sampleX, sampleZ)).toBe(expectedSurfaceY);
        expect(firstDriveWorld.get(sampleX, expectedSurfaceY, sampleZ)).toBe(section.material);
      }

      const initialDriveParticles = firstDriveWorld.activeParticles;
      const sampleX = Math.floor(expectedDriveLayout.start.x);
      const sampleY = expectedDriveLayout.corridor.surfaceY;
      const sampleZ = Math.floor(expectedDriveLayout.start.z);
      const initialStartMaterial = firstDriveWorld.getCell(sampleX, sampleY, sampleZ);
      const initialStartShade = firstDriveWorld.getShade(sampleX, sampleY, sampleZ);

      // Enter buggy, drive forward briefly, then restart Drive: identical seeded terrain/layout and fresh overlays.
      game.enterVehicle("buggy", true);
      expect(key("w")).toBe(true);
      game.stepOnce();
      expect(game.buggy?.speed).toBeGreaterThan(0);
      const firstOverlay = buggyOverlays()[0];
      game.resetDemo();
      expect(game.world).toBe(firstDriveWorld);
      expect(game.world.tick).toBe(0);
      expect(game.world.activeParticles).toBe(initialDriveParticles);
      expect(game.world.getCell(sampleX, sampleY, sampleZ)).toBe(initialStartMaterial);
      expect(game.world.getShade(sampleX, sampleY, sampleZ)).toBe(initialStartShade);
      expect(buggyOverlays()).toHaveLength(1);
      expect(ballsOverlays()).toHaveLength(1);
      expect(buggyOverlays()[0]).not.toBe(firstOverlay);
      expect(game.buggy?.chassis.x).toBe(expectedDriveLayout.start.x);
      expect(game.buggy?.speed).toBe(0);
      // Old held key was dropped on restart.
      game.stepOnce();
      expect(game.buggy?.speed).toBe(0);

      // Leave Drive to Boulder demo: restores 80x64x80 sandbox, framing, boulder, zero overlays, no drive key capture.
      game.toggleDrive();
      expect(game.world).toBe(sandboxWorld);
      expect(game.world.width).toBe(DEFAULT_VOXEL_WORLD_WIDTH);
      expect(game.world.height).toBe(DEFAULT_VOXEL_WORLD_HEIGHT);
      expect(game.world.depth).toBe(DEFAULT_VOXEL_WORLD_DEPTH);
      expect(game.world.chunkSize).toBe(DEFAULT_CHUNK_SIZE);
      expect(game.world.boulder).not.toBeNull();
      expect(game.buggy).toBeNull();
      expect(mock.overlays.size).toBe(0);
      expect(mock.frameWorldSpy).toHaveBeenLastCalledWith(sandboxWorld);
      expect(game.camera.current).toEqual(sandboxView);
      expect(game.camera.bounds).toEqual(sandboxBounds);
      expect(key("w")).toBe(false);
      expect(snapshots.at(-1)).toMatchObject({
        width: DEFAULT_VOXEL_WORLD_WIDTH,
        height: DEFAULT_VOXEL_WORLD_HEIGHT,
        depth: DEFAULT_VOXEL_WORLD_DEPTH,
        drive: null,
      });

      // Re-enter Drive: Clear is ignored in drive mode; leaving Drive then Clear returns to an empty 80x64x80 sandbox ready for painting.
      game.toggleDrive();
      expect(game.mode).toBe("drive");
      expect(game.world.width).toBe(DEFAULT_DRIVING_COURSE_WIDTH);
      expect(buggyOverlays()).toHaveLength(1);
      expect(ballsOverlays()).toHaveLength(1);
      expect(key("ArrowUp")).toBe(true);

      game.clearWorld();
      expect(game.mode).toBe("drive");
      expect(game.world.width).toBe(DEFAULT_DRIVING_COURSE_WIDTH);
      expect(game.buggy).not.toBeNull();
      expect(buggyOverlays()).toHaveLength(1);
      expect(ballsOverlays()).toHaveLength(1);

      game.setMode("sandbox");
      game.clearWorld();
      expect(game.mode).toBe("sandbox");
      expect(game.world).toBe(sandboxWorld);
      expect(game.world.width).toBe(DEFAULT_VOXEL_WORLD_WIDTH);
      expect(game.world.height).toBe(DEFAULT_VOXEL_WORLD_HEIGHT);
      expect(game.world.depth).toBe(DEFAULT_VOXEL_WORLD_DEPTH);
      expect(game.world.activeParticles).toBe(0);
      expect(game.world.boulder).toBeNull();
      expect(game.buggy).toBeNull();
      expect(mock.overlays.size).toBe(0);
      expect(mock.frameWorldSpy).toHaveBeenLastCalledWith(sandboxWorld);
      expect(game.camera.current).toEqual(sandboxView);
      expect(key("ArrowUp")).toBe(false);
      expect(snapshots.at(-1)).toMatchObject({
        mode: "sandbox",
        width: DEFAULT_VOXEL_WORLD_WIDTH,
        height: DEFAULT_VOXEL_WORLD_HEIGHT,
        depth: DEFAULT_VOXEL_WORLD_DEPTH,
        activeParticles: 0,
        drive: null,
      });

      // Painting onto the cleared sandbox floor works immediately after leaving Drive.
      mock.setClientRayResolver(() => ({
        origin: { x: 40.5, y: 30, z: 40.5 },
        direction: { x: 0, y: -1, z: 0 },
      }));
      game.setBrushRadius(1);
      game.setMaterial(MaterialId.Stone);
      surface.dispatch("pointerdown", {
        button: 0,
        pointerId: 1,
        clientX: 480,
        clientY: 300,
        altKey: false,
      });
      surface.dispatch("pointerup", {
        button: 0,
        pointerId: 1,
        clientX: 480,
        clientY: 300,
        altKey: false,
      });
      expect(game.world.get(40, 0, 40)).toBe(MaterialId.Stone);
      expect(game.world.activeParticles).toBeGreaterThan(0);

      // One more enter -> leave cycle to verify repeated transitions remain rock-solid.
      game.toggleDrive();
      expect(game.world.width).toBe(DEFAULT_DRIVING_COURSE_WIDTH);
      expect(buggyOverlays()).toHaveLength(1);
      expect(ballsOverlays()).toHaveLength(1);
      game.toggleDrive();
      expect(game.world).toBe(sandboxWorld);
      expect(game.world.boulder).not.toBeNull();
      expect(mock.overlays.size).toBe(0);
    } finally {
      game.dispose();
    }
  }, 30_000);

  it("gates keyboard shortcuts and capabilities cleanly by the active game mode", () => {
    const { game, mock, snapshots } = createDrivingSession();
    try {
      // Initial sandbox mode exposes brush and clear capabilities.
      expect(game.mode).toBe("sandbox");
      expect(game.modeCapabilities).toEqual({
        brush: true,
        clear: true,
        primaryDragOrbits: false,
      });
      expect(snapshots.at(-1)).toMatchObject({
        mode: "sandbox",
        capabilities: { brush: true, clear: true, primaryDragOrbits: false },
      });

      // Sandbox shortcuts select materials (1 Sand, 2 Water, 3 Stone, 4 Snow, 5 Erase), adjust brush radius, etc.
      expect(game.handleShortcut("4")).toBe(true);
      expect(game.material).toBe(MaterialId.Snow);
      expect(game.handleShortcut("5")).toBe(true);
      expect(game.material).toBe(MaterialId.Empty);
      expect(game.handleShortcut("2")).toBe(true);
      expect(game.material).toBe(MaterialId.Water);
      expect(game.handleShortcut("]")).toBe(true);
      expect(game.radius).toBe(4);
      expect(game.handleShortcut("[")).toBe(true);
      expect(game.radius).toBe(3);

      expect(game.handleShortcut("c")).toBe(true);
      expect(game.world.activeParticles).toBe(0);
      expect(game.handleShortcut("r")).toBe(true);
      expect(game.world.activeParticles).toBeGreaterThan(0);

      // Space pauses on initial press and ignores key repeats while remaining handled.
      expect(game.handleShortcut(" ", false)).toBe(true);
      expect(snapshots.at(-1)?.paused).toBe(true);
      expect(game.handleShortcut(" ", true)).toBe(true);
      expect(snapshots.at(-1)?.paused).toBe(true);
      expect(game.handleShortcut(" ", false)).toBe(true);
      expect(snapshots.at(-1)?.paused).toBe(false);

      // Enter drive mode: sandbox-only shortcuts (material, brush size, clear) are rejected.
      game.setMode("drive");
      expect(game.mode).toBe("drive");
      expect(game.modeCapabilities).toEqual({
        brush: false,
        clear: false,
        primaryDragOrbits: true,
      });
      expect(snapshots.at(-1)).toMatchObject({
        mode: "drive",
        capabilities: { brush: false, clear: false, primaryDragOrbits: true },
      });

      const particlesBeforeBlockedShortcuts = game.world.activeParticles;
      const buggyBeforeBlockedShortcuts = game.buggy;

      expect(game.handleShortcut("1")).toBe(false);
      expect(game.handleShortcut("3")).toBe(false);
      expect(game.handleShortcut("4")).toBe(false);
      expect(game.handleShortcut("5")).toBe(false);
      expect(game.handleShortcut("[")).toBe(false);
      expect(game.handleShortcut("]")).toBe(false);
      expect(game.handleShortcut("c")).toBe(false);
      expect(game.handleShortcut("C")).toBe(false);

      expect(game.mode).toBe("drive");
      expect(game.material).toBe(MaterialId.Water);
      expect(game.radius).toBe(3);
      expect(game.world.activeParticles).toBe(particlesBeforeBlockedShortcuts);
      expect(game.buggy).toBe(buggyBeforeBlockedShortcuts);
      expect(mock.overlays.size).toBe(5);

      // Shared playback, reset, and camera shortcuts continue to work in drive mode.
      expect(game.handleShortcut(".")).toBe(true);
      expect(snapshots.at(-1)?.paused).toBe(true);
      expect(game.world.tick).toBe(1);

      expect(game.handleShortcut("r")).toBe(true);
      expect(game.mode).toBe("drive");
      expect(game.world.tick).toBe(0);
      expect(game.buggy).not.toBe(buggyBeforeBlockedShortcuts);

      game.camera.orbitByPixels(80, 20);
      const orbitedAzimuth = game.camera.desired.azimuth;
      expect(game.handleShortcut("v")).toBe(true);
      expect(game.camera.desired.azimuth).not.toBe(orbitedAzimuth);

      expect(game.handleShortcut("0")).toBe(true);
      // In Drive mode, Spacebar is reserved for the handbrake while P toggles pause.
      expect(game.handleShortcut(" ", false)).toBe(false);
      expect(snapshots.at(-1)?.paused).toBe(true);
      expect(game.handleShortcut("p", false)).toBe(true);
      expect(snapshots.at(-1)?.paused).toBe(false);

      // Unrecognized keys return false.
      expect(game.handleShortcut("x")).toBe(false);
    } finally {
      game.dispose();
    }
  });

  it("scales drive camera and mesh for the 20-voxel-tire buggy, supports moving/paused/post-respawn orbit and zoom, and restores sandbox framing", () => {
    const scale = BUGGY_PLANNING_ENVELOPE.tireDiameter / 1.2;

    const { runFrame } = stubAnimationFrames();
    const browser = Object.assign(new EventTarget(), { document: new EventTarget() });
    vi.stubGlobal("window", browser);
    const surface = createMockCanvas(960, 600);
    const mock = createMockRenderer();

    const game = new EarthyGame({
      canvas: surface.canvas,
      seed: 0x517cc1b7,
      stepHz: 50,
      renderer: mock.renderer,
    });

    function key(keyName: string, type = "keydown"): void {
      const event = Object.assign(new Event(type, { cancelable: true }), {
        key: keyName,
        repeat: false,
      });
      browser.dispatchEvent(event);
    }

    game.start();
    try {
      const sandboxView = game.camera.current;
      const sandboxBounds = game.camera.bounds;

      // Entering Drive spawns all parked vehicles & player; boarding the buggy frames it at target scale.
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const firstBuggy = game.buggy;
      if (!firstBuggy) throw new Error("Missing scaled buggy");
      const getBuggyOverlays = () =>
        Array.from(mock.overlays).filter((overlay) => overlay instanceof BuggyMeshOverlay);
      expect(getBuggyOverlays()).toHaveLength(1);
      const firstOverlay = getBuggyOverlays()[0];
      if (!firstOverlay) throw new Error("Missing buggy overlay");
      const disposeFirst = vi.spyOn(firstOverlay, "dispose");

      expect(firstOverlay.dimensions.scaleX).toBeCloseTo(scale, 4);
      expect(firstOverlay.dimensions.scaleY).toBeCloseTo(scale, 4);

      const expectedHomeDistance = DRIVE_CAMERA_FRAMING.homeDistance * scale;
      const expectedMinDistance = DRIVE_CAMERA_FRAMING.minDistance * scale;
      const expectedMaxDistance = DRIVE_CAMERA_FRAMING.maxDistance * scale;
      expect(game.camera.current.distance).toBeCloseTo(expectedHomeDistance, 4);
      expect(game.camera.bounds.minDistance).toBeCloseTo(expectedMinDistance, 4);
      expect(game.camera.bounds.maxDistance).toBeCloseTo(expectedMaxDistance, 4);

      // Orbit and zoom while moving.
      key("w");
      key("d");
      runFrame(0);
      runFrame(40);
      surface.dispatch("pointerdown", { button: 0, pointerId: 1, clientX: 300, clientY: 200 });
      surface.dispatch("pointermove", { pointerId: 1, clientX: 380, clientY: 170 });
      surface.dispatch("pointerup", { pointerId: 1 });
      surface.dispatch("wheel", { deltaY: 120, deltaMode: 0 });
      const movingDesiredDistance = game.camera.desired.distance;
      expect(movingDesiredDistance).toBeGreaterThan(expectedHomeDistance);
      expect(movingDesiredDistance).toBeLessThanOrEqual(expectedMaxDistance);
      runFrame(60);
      expect(game.camera.current.target).toEqual({
        x: firstBuggy.chassis.x,
        y: firstBuggy.chassis.y,
        z: firstBuggy.chassis.z,
      });

      // Reset view while moving returns to scaled home distance at the live chassis position.
      game.resetView(true);
      expect(game.camera.current.distance).toBeCloseTo(expectedHomeDistance, 4);
      expect(game.camera.current.azimuth).toBeCloseTo(
        DRIVE_CAMERA_FRAMING.azimuthOffset - firstBuggy.chassis.heading,
        5,
      );

      // Orbit, zoom, and smooth view reset remain usable while paused without advancing ticks.
      game.togglePaused();
      const pausedTick = game.world.tick;
      const pausedAzimuth = game.camera.current.azimuth;
      surface.dispatch("pointerdown", { button: 0, pointerId: 2, clientX: 400, clientY: 250 });
      surface.dispatch("pointermove", { pointerId: 2, clientX: 490, clientY: 290 });
      surface.dispatch("pointerup", { pointerId: 2 });
      surface.dispatch("wheel", { deltaY: -120, deltaMode: 0 });
      for (let t = 80; t <= 480; t += 20) {
        runFrame(t);
      }
      expect(game.world.tick).toBe(pausedTick);
      expect(game.camera.current.azimuth).not.toBeCloseTo(pausedAzimuth, 2);
      expect(game.camera.current.distance).toBeLessThan(expectedHomeDistance);

      game.resetView(false);
      for (let t = 500; t <= 1500; t += 20) {
        runFrame(t);
      }
      expect(game.world.tick).toBe(pausedTick);
      expect(game.camera.current.distance).toBeCloseTo(expectedHomeDistance, 2);

      // Simulate driving off the edge -> respawn disposes old overlay and restores scaled framing.
      game.togglePaused();
      key("w", "keyup");
      key("d", "keyup");
      firstBuggy.chassis.x = -100;
      firstBuggy.chassis.y = -5;
      runFrame(1520);
      expect(game.buggy).not.toBe(firstBuggy);
      expect(disposeFirst).toHaveBeenCalledTimes(1);
      expect(getBuggyOverlays()).toHaveLength(1);
      expect(game.camera.current.distance).toBeCloseTo(expectedHomeDistance, 4);
      expect(game.camera.bounds.minDistance).toBeCloseTo(expectedMinDistance, 4);
      expect(game.camera.bounds.maxDistance).toBeCloseTo(expectedMaxDistance, 4);

      // Orbit and zoom remain usable after respawn.
      const postRespawnAzimuth = game.camera.current.azimuth;
      surface.dispatch("pointerdown", { button: 0, pointerId: 3, clientX: 200, clientY: 200 });
      surface.dispatch("pointermove", { pointerId: 3, clientX: 260, clientY: 220 });
      surface.dispatch("pointerup", { pointerId: 3 });
      surface.dispatch("wheel", { deltaY: -120, deltaMode: 0 });
      runFrame(1540);
      expect(game.camera.desired.azimuth).toBeLessThan(postRespawnAzimuth);
      expect(game.camera.desired.distance).toBeLessThan(expectedHomeDistance);
      expect(game.camera.desired.distance).toBeGreaterThanOrEqual(expectedMinDistance);

      // Restart Drive disposes the post-respawn overlay and mounts fresh overlays; re-boarding buggy restores scaled framing.
      const secondOverlay = getBuggyOverlays()[0];
      if (!secondOverlay) throw new Error("Missing second overlay");
      const disposeSecond = vi.spyOn(secondOverlay, "dispose");
      game.resetDemo();
      expect(disposeSecond).toHaveBeenCalledTimes(1);
      expect(getBuggyOverlays()).toHaveLength(1);
      game.enterVehicle("buggy", true);
      expect(game.camera.current.distance).toBeCloseTo(expectedHomeDistance, 4);

      // Switching back to sandbox disposes the active overlay and restores sandbox framing & bounds.
      const thirdOverlay = getBuggyOverlays()[0];
      if (!thirdOverlay) throw new Error("Missing third overlay");
      const disposeThird = vi.spyOn(thirdOverlay, "dispose");
      game.setMode("sandbox");
      expect(disposeThird).toHaveBeenCalledTimes(1);
      expect(mock.overlays.size).toBe(0);
      expect(game.camera.current).toEqual(sandboxView);
      expect(game.camera.bounds).toEqual(sandboxBounds);
    } finally {
      game.dispose();
    }
  });

  it("traverses the default Drive jump and rough terrain from spawn with normal controls without respawn, follows with camera, and resets deterministically", () => {
    const { runFrame } = stubAnimationFrames();
    const browser = Object.assign(new EventTarget(), { document: new EventTarget() });
    vi.stubGlobal("window", browser);
    const surface = createMockCanvas(960, 600);
    const mock = createMockRenderer();

    const game = new EarthyGame({
      canvas: surface.canvas,
      seed: 0x517cc1b7,
      stepHz: 60,
      renderer: mock.renderer,
    });

    function key(keyName: string, type = "keydown"): void {
      const event = Object.assign(new Event(type, { cancelable: true }), {
        key: keyName,
        repeat: false,
      });
      browser.dispatchEvent(event);
    }

    game.start();
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const spawnedBuggy = game.buggy;
      if (!spawnedBuggy) throw new Error("Missing drive buggy");

      const layout = computeDrivingCourseLayout(
        game.world.width,
        game.world.height,
        game.world.depth,
        game.world.initialSeed,
      );
      expect(layout.jump).not.toBeNull();
      expect(layout.rough).not.toBeNull();
      if (!layout.jump || !layout.rough) throw new Error("Expected default course obstacles");

      const initialParticles = game.world.activeParticles;
      const crestX = layout.jump.rampEndX - 1;
      const midZ = Math.floor(layout.corridor.centerZ);
      const initialCrestY = game.world.getSurfaceY(crestX, midZ);
      expect(initialCrestY).toBe(layout.jump.crestSurfaceY);

      key("w");
      let timeMs = 0;
      runFrame(timeMs);

      let allAirborneSteps = 0;
      let landedAndContinued = false;
      let maxRoughBank = 0;
      let maxRoughCompSpan = 0;
      let roughMinComp = Number.POSITIVE_INFINITY;
      let roughMaxComp = Number.NEGATIVE_INFINITY;
      const seenMaterials = new Set<MaterialId>();

      // Advance at 60Hz (~16.67ms/frame) across the jump, rough Sand section, and into Stone.
      for (let step = 1; step <= 2400; step += 1) {
        timeMs = (step * 1000) / 60;
        runFrame(timeMs);
        expect(game.buggy).toBe(spawnedBuggy);

        for (const wheel of spawnedBuggy.wheels) {
          if (wheel.grounded) seenMaterials.add(wheel.material);
        }

        const cx = spawnedBuggy.chassis.x;
        if (cx >= layout.jump.rampStartX && cx <= layout.jump.landingEndX + 40) {
          if (spawnedBuggy.wheels.every((w) => !w.grounded)) {
            allAirborneSteps += 1;
          }
        }
        if (
          allAirborneSteps >= 5 &&
          cx > layout.jump.landingEndX + 20 &&
          spawnedBuggy.wheels.every((w) => w.grounded)
        ) {
          landedAndContinued = true;
        }
        if (cx >= layout.rough.minX + 10 && cx <= layout.rough.maxX - 10) {
          maxRoughBank = Math.max(maxRoughBank, Math.abs(spawnedBuggy.chassis.bank));
          for (const wheel of spawnedBuggy.wheels) {
            roughMinComp = Math.min(roughMinComp, wheel.compression);
            roughMaxComp = Math.max(roughMaxComp, wheel.compression);
          }
          maxRoughCompSpan = roughMaxComp - roughMinComp;
        }
        const stoneSection = layout.sections.find((s) => s.material === MaterialId.Stone);
        if (
          stoneSection &&
          spawnedBuggy.wheels[2].grounded &&
          spawnedBuggy.wheels[2].material === MaterialId.Stone &&
          cx > stoneSection.minX + 60
        ) {
          break;
        }
      }

      expect(allAirborneSteps).toBeGreaterThanOrEqual(10);
      expect(landedAndContinued).toBe(true);
      expect(maxRoughBank).toBeGreaterThan(0.045);
      expect(maxRoughCompSpan).toBeGreaterThan(4);
      expect(seenMaterials.has(MaterialId.Grass)).toBe(true);
      expect(seenMaterials.has(MaterialId.Sand)).toBe(true);
      expect(seenMaterials.has(MaterialId.Snow) || seenMaterials.has(MaterialId.PackedSnow)).toBe(
        true,
      );
      expect(seenMaterials.has(MaterialId.Stone)).toBe(true);
      expect(mock.orbitCalls.at(-1)?.target).toEqual({
        x: spawnedBuggy.chassis.x,
        y: spawnedBuggy.chassis.y,
        z: spawnedBuggy.chassis.z,
      });

      // Reset deterministically restores the obstacle course, particles, and spawn pose.
      game.resetDemo();
      expect(game.world.tick).toBe(0);
      expect(game.world.activeParticles).toBe(initialParticles);
      expect(game.world.getSurfaceY(crestX, midZ)).toBe(initialCrestY);
      expect(game.buggy).not.toBe(spawnedBuggy);
      expect(game.buggy?.chassis.x).toBe(layout.start.x);
      expect(game.buggy?.chassis.z).toBe(layout.start.z);
      expect(game.buggy?.speed).toBe(0);
      expect(game.buggy?.wheels.every((w) => w.grounded && w.material === MaterialId.Grass)).toBe(
        true,
      );
    } finally {
      game.dispose();
    }
  }, 30_000);

  it("shatters breakable walls when rammed at speed in Drive mode and restores the intact world on reset", () => {
    const { game, layout, key } = createDrivingSession(
      { width: 320, height: 32, depth: 160, chunkSize: 16 },
      0x517cc1b7,
      60,
    );
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const buggy = game.buggy;
      if (!buggy) throw new Error("Missing drive buggy");

      const wallMinX = Math.floor(layout.start.x) + 120;
      const wallMaxX = wallMinX + 5;
      const wallMinZ = Math.floor(layout.start.z) - 32;
      const wallMaxZ = Math.floor(layout.start.z) + 32;
      const baseY = layout.corridor.surfaceY + 1;
      const topY = baseY + 14;
      for (let y = baseY; y < topY; y += 1) {
        for (let z = wallMinZ; z < wallMaxZ; z += 1) {
          for (let x = wallMinX; x < wallMaxX; x += 1) {
            game.world.set(
              x,
              y,
              z,
              x === wallMinX || x === wallMaxX - 1 ? MaterialId.Clay : MaterialId.Earth,
            );
          }
        }
      }

      const countWall = () => {
        let count = 0;
        for (let y = baseY; y < topY; y += 1) {
          for (let z = wallMinZ; z < wallMaxZ; z += 1) {
            for (let x = wallMinX; x < wallMaxX; x += 1) {
              if (game.world.get(x, y, z) !== MaterialId.Empty) count += 1;
            }
          }
        }
        return count;
      };

      const wallBefore = countWall();
      let maxAirborne = 0;
      key("w");
      for (let i = 0; i < 200; i += 1) {
        game.stepOnce();
        maxAirborne = Math.max(maxAirborne, game.world.airborneVoxelCount);
        if (buggy.wheels[2].x > wallMaxX + 5) {
          break;
        }
      }
      key("w", "keyup");

      expect(buggy.wheels[2].x).toBeGreaterThan(wallMaxX);
      expect(countWall()).toBeLessThan(wallBefore - 1500);
      expect(maxAirborne).toBeGreaterThan(200);

      // Reset clears the custom breached wall and restores the clean seeded course.
      game.resetDemo();
      expect(game.world.tick).toBe(0);
      expect(game.world.airborneVoxelCount).toBe(0);
    } finally {
      game.dispose();
    }
  });

  it("engages the handbrake on Spacebar in Drive mode, locking the rear wheels and carving skid tracks without pausing", () => {
    const { game, snapshots, layout, key } = createDrivingSession(
      { width: 320, height: 32, depth: 160, chunkSize: 16 },
      0x517cc1b7,
      60,
    );
    try {
      game.toggleDrive();
      game.enterVehicle("buggy", true);
      const buggy = game.buggy;
      if (!buggy) throw new Error("Missing drive buggy");

      // Accelerate to high speed on Grass.
      key("w");
      for (let i = 0; i < 65; i += 1) {
        game.stepOnce();
      }
      key("w", "keyup");
      const speedBeforeHandbrake = buggy.speed;
      expect(speedBeforeHandbrake).toBeGreaterThan(60);

      // Press Spacebar: must NOT pause in Drive mode, must lock rear wheels, decelerate, and carve tracks.
      expect(game.handleShortcut(" ", false)).toBe(false);
      expect(key(" ")).toBe(true);
      const rearLeftRollBefore = buggy.wheels[2].roll;
      const rearRightRollBefore = buggy.wheels[3].roll;
      const frontRollBefore = buggy.wheels[0].roll;
      const skidStartX = Math.floor(buggy.wheels[2].x);
      for (let i = 0; i < 35; i += 1) {
        game.stepOnce();
      }
      key(" ", "keyup");

      expect(buggy.wheels[2].roll).toBe(rearLeftRollBefore);
      expect(buggy.wheels[3].roll).toBe(rearRightRollBefore);
      expect(buggy.wheels[0].roll).toBeGreaterThan(frontRollBefore + 1);
      expect(buggy.speed).toBeLessThan(speedBeforeHandbrake - 20);

      let carvedCells = 0;
      const rearZ = Math.floor(buggy.wheels[2].z);
      const skidEndX = Math.floor(buggy.wheels[2].x);
      for (let x = skidStartX; x <= skidEndX; x += 1) {
        for (let z = rearZ - 4; z <= rearZ + 4; z += 1) {
          if (game.world.getSurfaceY(x, z) < layout.corridor.surfaceY) {
            carvedCells += 1;
          }
        }
      }
      expect(carvedCells).toBeGreaterThan(20);
      expect(snapshots.at(-1)?.mode).toBe("drive");
    } finally {
      game.dispose();
    }
  });

  it("boots directly into Drive mode when initialMode is 'drive' and switches cleanly to Sandbox", () => {
    stubAnimationFrames();
    const surface = createMockCanvas();
    const mock = createMockRenderer();
    const snapshots: GameHudSnapshot[] = [];
    const game = new EarthyGame({
      canvas: surface.canvas,
      initialMode: "drive",
      driveWorld: { width: 120, height: 24, depth: 80, chunkSize: 16 },
      seed: 123,
      renderer: mock.renderer,
      onHudUpdate: (s) => snapshots.push(s),
    });

    try {
      expect(game.mode).toBe("drive");
      expect(game.buggy).not.toBeNull();
      expect(game.world.width).toBe(120);
      expect(game.world.height).toBe(24);
      expect(game.world.depth).toBe(80);
      expect(mock.frameWorldSpy).toHaveBeenCalledTimes(1);

      game.start();
      expect(snapshots.at(-1)?.mode).toBe("drive");
      expect(snapshots.at(-1)?.drive).not.toBeNull();

      // Switching to sandbox mounts the boulder diorama cleanly.
      game.toggleDrive();
      expect(game.mode).toBe("sandbox");
      expect(game.buggy).toBeNull();
      expect(game.world.boulder).not.toBeNull();
      expect(snapshots.at(-1)?.mode).toBe("sandbox");
      expect(snapshots.at(-1)?.drive).toBeNull();
    } finally {
      game.dispose();
    }
  });

  it("starts on foot with all vehicles parked, disables Tab swapping, and supports walking between vehicles to enter and exit via Enter", () => {
    const { game, mock, snapshots, key } = createDrivingSession(
      { width: 420, height: 32, depth: 260, chunkSize: 16 },
      0x517cc1b7,
      60,
    );
    try {
      game.toggleDrive();
      // Starts on foot with all three vehicles parked live in the world.
      expect(game.player).not.toBeNull();
      expect(game.mountedVehicle).toBeNull();
      expect(game.buggy).not.toBeNull();
      expect(game.skidSteer).not.toBeNull();
      expect(game.excavator).not.toBeNull();
      expect(mock.overlays.size).toBe(5);
      expect(snapshots.at(-1)?.drive?.vehicle).toBeNull();

      // Tab no longer swaps vehicles.
      expect(game.handleShortcut("Tab")).toBe(false);
      expect(game.mountedVehicle).toBeNull();

      const initialTotal = game.world.gridParticles;
      const buggy = game.buggy;
      const skidSteer = game.skidSteer;
      const excavator = game.excavator;
      const player = game.player;
      if (!buggy || !skidSteer || !excavator || !player) {
        throw new Error("Missing vehicles or player");
      }

      // Walk on foot briefly and verify the player moves smoothly.
      const startPlayerX = player.x;
      const startPlayerZ = player.z;
      key("w");
      for (let i = 0; i < 20; i += 1) game.stepOnce();
      key("w", "keyup");
      expect(Math.hypot(player.x - startPlayerX, player.z - startPlayerZ)).toBeGreaterThan(5);

      // Stand beside the Buggy, press Enter to board it, drive it forward, and press Enter to exit.
      player.setPose({
        x: buggy.chassis.x,
        y: player.y,
        z: buggy.chassis.z - 28,
        heading: 0,
      });
      game.stepOnce();
      expect(game.nearbyVehicle).toBe("buggy");
      expect(snapshots.at(-1)?.drive?.nearbyVehicle).toBe("buggy");

      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBe("buggy");
      expect(snapshots.at(-1)?.drive?.vehicle).toBe("buggy");

      const buggyStartX = buggy.chassis.x;
      key("w");
      for (let i = 0; i < 45; i += 1) game.stepOnce();
      key("w", "keyup");
      expect(buggy.chassis.x).toBeGreaterThan(buggyStartX + 18);

      // Exit the Buggy via Enter: Buggy brakes smoothly to rest where left, player steps out beside it.
      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBeNull();
      expect(snapshots.at(-1)?.drive?.vehicle).toBeNull();
      for (let i = 0; i < 30; i += 1) game.stepOnce();
      const parkedBuggyX = buggy.chassis.x;
      expect(Math.abs(buggy.speed)).toBeLessThan(0.5);
      expect(Math.hypot(player.x - parkedBuggyX, player.z - buggy.chassis.z)).toBeGreaterThan(18);
      expect(Math.hypot(player.x - parkedBuggyX, player.z - buggy.chassis.z)).toBeLessThan(65);

      // Walk over to the parked Skid-steer, board via Enter, operate scoop & drive, then exit.
      player.setPose({
        x: skidSteer.chassis.x,
        y: player.y,
        z: skidSteer.chassis.z - 26,
        heading: 0,
      });
      game.stepOnce();
      expect(game.nearbyVehicle).toBe("skidsteer");
      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBe("skidsteer");
      expect(snapshots.at(-1)?.drive?.vehicle).toBe("skidsteer");

      const skidStartX = skidSteer.chassis.x;
      key("q");
      key("w");
      for (let i = 0; i < 60; i += 1) game.stepOnce();
      key("q", "keyup");
      key("w", "keyup");
      expect(skidSteer.chassis.x).toBeGreaterThan(skidStartX + 10);
      // Buggy remains parked where we left it!
      expect(buggy.chassis.x).toBeCloseTo(parkedBuggyX, 0);

      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBeNull();

      // Walk over to the parked Excavator, board via Enter, slew the turret & dig, then exit.
      player.setPose({
        x: excavator.chassis.x,
        y: player.y,
        z: excavator.chassis.z - 32,
        heading: 0,
      });
      game.stepOnce();
      expect(game.nearbyVehicle).toBe("excavator");
      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBe("excavator");
      expect(snapshots.at(-1)?.drive?.vehicle).toBe("excavator");

      key("e");
      key("k");
      key("u");
      key("f");
      for (let i = 0; i < 40; i += 1) game.stepOnce();
      key("e", "keyup");
      key("k", "keyup");
      key("u", "keyup");
      key("f", "keyup");
      expect(excavator.arm.slewAngle).toBeGreaterThan(0.3);

      expect(game.handleShortcut("Enter")).toBe(true);
      expect(game.mountedVehicle).toBeNull();

      // Exact voxel conservation across driving & operating all vehicles.
      expect(
        game.world.gridParticles +
          game.world.airborneVoxelCount +
          game.world.exitedDebrisVoxelCount +
          skidSteer.bucket.cargoCount +
          excavator.arm.cargoCount,
      ).toBe(initialTotal);
    } finally {
      game.dispose();
    }
  });

  it("toggles smooth and blocky terrain styles via method and M shortcut without altering simulation state", () => {
    const harness = createMockCanvas();
    const snapshots: GameHudSnapshot[] = [];
    const setTerrainStyle = vi.fn();
    let style: "smooth" | "blocky" = "smooth";
    const mock = createMockRenderer();
    mock.renderer.getTerrainStyle = () => style;
    mock.renderer.setTerrainStyle = (next) => {
      style = next;
      setTerrainStyle(next);
    };

    const game = new EarthyGame({
      canvas: harness.canvas,
      width: 24,
      height: 24,
      depth: 24,
      renderer: mock.renderer,
      onHudUpdate: (snap) => snapshots.push(snap),
    });

    try {
      expect(game.terrainStyle).toBe("smooth");
      const beforeParticles = game.world.activeParticles;

      expect(game.handleShortcut("m")).toBe(true);
      expect(game.terrainStyle).toBe("blocky");
      expect(setTerrainStyle).toHaveBeenLastCalledWith("blocky");
      expect(snapshots.at(-1)?.terrainStyle).toBe("blocky");

      // Repeated keydown events should not flicker the style.
      expect(game.handleShortcut("m", true)).toBe(true);
      expect(game.terrainStyle).toBe("blocky");

      expect(game.toggleTerrainStyle()).toBe("smooth");
      expect(game.terrainStyle).toBe("smooth");
      expect(setTerrainStyle).toHaveBeenLastCalledWith("smooth");
      expect(snapshots.at(-1)?.terrainStyle).toBe("smooth");
      expect(game.world.activeParticles).toBe(beforeParticles);
    } finally {
      game.dispose();
    }
  });
});
