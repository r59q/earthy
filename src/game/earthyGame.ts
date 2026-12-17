import { FixedTimestepLoop, type LoopStats } from "../engine/loop.ts";
import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import {
  type MutableRay3D,
  ThreeVoxelWorldRenderer,
  type VoxelRendererOptions,
  type VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";
import { Buggy, type BuggyStart, emitBuggyTireSpray } from "../sim/buggy.ts";
import { MATERIALS, MaterialId } from "../sim/materials.ts";
import {
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "../sim/voxelCourse.ts";
import {
  DEFAULT_CHUNK_SIZE,
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "../sim/voxelWorld.ts";
import { OrbitCameraController } from "./cameraController.ts";
import { DrivingInput } from "./drivingInput.ts";
import {
  raycastVoxelWorld,
  resolveBrushTarget,
  type VoxelCoord,
  type VoxelRaycastHit,
} from "./voxelRaycast.ts";

export interface GameHudSnapshot {
  fps: number;
  activeParticles: number;
  width: number;
  height: number;
  depth: number;
  paused: boolean;
  material: MaterialId;
  brushRadius: number;
  drive: { speed: number; contacts: MaterialId[] } | null;
  rendererFallback: string | null;
}

export type VoxelWorldRendererFactory = (
  canvas: HTMLCanvasElement,
  options: VoxelRendererOptions,
) => VoxelWorldRenderer;

export interface WorldSizeConfig {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly chunkSize?: number;
}

export interface EarthyGameOptions {
  canvas: HTMLCanvasElement;
  width?: number;
  height?: number;
  depth?: number;
  /** Optional dimensions for the Drive buggy scene (defaults to the expanded course unless sandbox dimensions are customized). */
  driveWorld?: WorldSizeConfig;
  seed?: number;
  stepHz?: number;
  /** Optional injected 3D renderer (decouples headless tests from WebGL). */
  renderer?: VoxelWorldRenderer;
  /** Optional custom renderer factory used when `renderer` is omitted. */
  createRenderer?: VoxelWorldRendererFactory;
  onHudUpdate?: (snapshot: GameHudSnapshot) => void;
  /** Called if the 3D WebGL renderer enters fallback mode. */
  onRendererFallback?: (reason: string) => void;
}

type InteractionMode = "none" | "paint" | "orbit";

const DEFAULT_BRUSH_RADIUS = 3;
const MIN_BRUSH_RADIUS = 1;
const MAX_BRUSH_RADIUS = 8;
const HUD_UPDATE_INTERVAL_MS = 120;

function isMobileBrushMaterial(material: MaterialId): boolean {
  const phase = MATERIALS[material].phase;
  return phase === "powder" || phase === "liquid";
}

function currentDevicePixelRatio(): number {
  if (typeof window !== "undefined" && typeof window.devicePixelRatio === "number") {
    return window.devicePixelRatio || 1;
  }
  return 1;
}

/**
 * Coordinates the boulder sandbox and driving course, fixed-timestep simulation loop,
 * decoupled 3D renderer, smooth spherical orbit camera, and 3D raycast brush input.
 */
export class EarthyGame {
  readonly camera: OrbitCameraController;

  private readonly sandboxWorld: VoxelWorld;
  private readonly driveWorldConfig: {
    readonly width: number;
    readonly height: number;
    readonly depth: number;
    readonly chunkSize: number;
  };
  private activeWorld: VoxelWorld;

  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: VoxelWorldRenderer;
  private readonly loop: FixedTimestepLoop;
  private readonly stepHz: number;
  private readonly onHudUpdate?: (snapshot: GameHudSnapshot) => void;
  private readonly onRendererFallback?: (reason: string) => void;
  private drive: {
    start: BuggyStart;
    buggy: Buggy;
    input: DrivingInput;
    overlay: BuggyMeshOverlay;
  } | null = null;

  private readonly rayScratch: MutableRay3D = {
    origin: { x: 0, y: 0, z: 0 },
    direction: { x: 0, y: 0, z: 0 },
  };
  private readonly brushPreviewScratch = {
    x: 0,
    y: 0,
    z: 0,
    radius: DEFAULT_BRUSH_RADIUS,
    material: MaterialId.Sand as MaterialId,
  };

  private selectedMaterial: MaterialId = MaterialId.Sand;
  private brushRadius = DEFAULT_BRUSH_RADIUS;
  private interactionMode: InteractionMode = "none";
  private activePointerId: number | null = null;
  private pointerHovering = false;
  private hoverClientX = 0;
  private hoverClientY = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private lastStrokeTarget: VoxelCoord | null = null;
  private lastStrokeKind: VoxelRaycastHit["kind"] | null = null;
  private lastHudPushMs = 0;
  private fallbackNotified = false;
  private resizeObserver: ResizeObserver | null = null;
  private disposed = false;

  constructor(options: EarthyGameOptions) {
    const hasCustomSandboxSize =
      options.width !== undefined || options.height !== undefined || options.depth !== undefined;
    const width = options.width ?? DEFAULT_VOXEL_WORLD_WIDTH;
    const height = options.height ?? DEFAULT_VOXEL_WORLD_HEIGHT;
    const depth = options.depth ?? DEFAULT_VOXEL_WORLD_DEPTH;
    this.stepHz = options.stepHz ?? 60;

    this.canvas = options.canvas;
    this.sandboxWorld =
      options.seed !== undefined
        ? new VoxelWorld(width, height, depth, options.seed)
        : new VoxelWorld(width, height, depth);
    this.activeWorld = this.sandboxWorld;

    this.driveWorldConfig = options.driveWorld
      ? {
          width: options.driveWorld.width,
          height: options.driveWorld.height,
          depth: options.driveWorld.depth,
          chunkSize: options.driveWorld.chunkSize ?? DEFAULT_CHUNK_SIZE,
        }
      : hasCustomSandboxSize
        ? {
            width,
            height,
            depth,
            chunkSize: this.sandboxWorld.chunkSize,
          }
        : {
            width: DEFAULT_DRIVING_COURSE_WIDTH,
            height: DEFAULT_DRIVING_COURSE_HEIGHT,
            depth: DEFAULT_DRIVING_COURSE_DEPTH,
            chunkSize: DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
          };

    if (options.onHudUpdate) {
      this.onHudUpdate = options.onHudUpdate;
    }
    if (options.onRendererFallback) {
      this.onRendererFallback = options.onRendererFallback;
    }

    const rendererOptions: VoxelRendererOptions = {
      dpr: currentDevicePixelRatio(),
      onFallback: (reason) => this.notifyRendererFallback(reason),
    };
    const initialSize = this.measureCanvasCssSize();
    if (initialSize) {
      rendererOptions.width = initialSize.width;
      rendererOptions.height = initialSize.height;
    }

    if (options.renderer) {
      this.renderer = options.renderer;
    } else if (options.createRenderer) {
      this.renderer = options.createRenderer(this.canvas, rendererOptions);
    } else {
      this.renderer = new ThreeVoxelWorldRenderer(this.canvas, rendererOptions);
    }

    if (this.renderer.isFallback) {
      this.notifyRendererFallback(
        this.renderer.fallbackReason ?? "WebGL2 context could not be initialized.",
      );
    }

    this.world.seedDemoScene();
    this.renderer.frameWorld(this.world);
    this.camera = new OrbitCameraController(this.world);
    this.camera.applyTo(this.renderer);

    this.loop = new FixedTimestepLoop(
      {
        update: (dtSeconds) => this.onUpdate(dtSeconds),
        render: (alpha, stats) => this.onRender(alpha, stats),
      },
      { stepHz: this.stepHz },
    );

    this.bindInputEvents();
    this.bindResizeObserver();
  }

  get world(): VoxelWorld {
    return this.activeWorld;
  }

  start(): void {
    if (this.disposed) {
      return;
    }
    this.syncViewportSize();
    this.camera.applyTo(this.renderer);
    this.renderer.render(this.world, 1);
    this.emitHudSnapshot(0, true);
    this.loop.start();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    this.loop.stop();
    this.unbindInputEvents();
    this.unbindResizeObserver();
    this.endSession();
    this.activeWorld = this.sandboxWorld;
    this.renderer.dispose();
  }

  get isFallback(): boolean {
    return this.renderer.isFallback;
  }

  get fallbackReason(): string | null {
    return this.renderer.fallbackReason;
  }

  get material(): MaterialId {
    return this.selectedMaterial;
  }

  setMaterial(material: MaterialId): void {
    this.selectedMaterial = material;
    this.refreshHoverBrushPreview();
    this.emitHudSnapshot(0, true);
  }

  get radius(): number {
    return this.brushRadius;
  }

  setBrushRadius(radius: number): void {
    this.brushRadius = Math.max(MIN_BRUSH_RADIUS, Math.min(MAX_BRUSH_RADIUS, Math.round(radius)));
    this.refreshHoverBrushPreview();
    this.emitHudSnapshot(0, true);
  }

  togglePaused(): boolean {
    const paused = this.loop.togglePaused();
    this.emitHudSnapshot(0, true);
    return paused;
  }

  stepOnce(): void {
    if (!this.loop.isPaused) {
      this.loop.setPaused(true);
    }
    this.loop.stepOnce();
    this.emitHudSnapshot(0, true);
  }

  get buggy(): Buggy | null {
    return this.drive?.buggy ?? null;
  }

  toggleDrive(): void {
    this.loop.setPaused(false);
    this.loadScene(this.drive ? "demo" : "drive");
  }

  resetDemo(): void {
    this.loadScene(this.drive ? "drive" : "demo");
  }

  clearWorld(): void {
    this.loadScene("empty");
  }

  private endSession(): void {
    this.clearInteractionState();
    this.pointerHovering = false;
    this.renderer.setBrushPreview?.(null);
    if (this.drive) {
      this.drive.input.dispose();
      this.renderer.removeOverlay(this.drive.overlay);
      this.drive = null;
    }
  }

  private spawnBuggy(start: BuggyStart): void {
    this.endSession();
    const buggy = new Buggy(this.world, start);
    const overlay = new BuggyMeshOverlay(buggy);
    this.drive = { start, buggy, input: new DrivingInput(), overlay };
    this.renderer.addOverlay(overlay);
    this.camera.followVehicle(buggy.chassis, true);
  }

  private ensureSceneWorld(scene: "drive" | "demo" | "empty"): boolean {
    if (scene === "drive") {
      const cfg = this.driveWorldConfig;
      if (
        this.activeWorld.width === cfg.width &&
        this.activeWorld.height === cfg.height &&
        this.activeWorld.depth === cfg.depth &&
        this.activeWorld.chunkSize === cfg.chunkSize
      ) {
        return false;
      }
      this.activeWorld = new VoxelWorld(
        cfg.width,
        cfg.height,
        cfg.depth,
        this.sandboxWorld.initialSeed,
        cfg.chunkSize,
      );
      return true;
    }

    if (this.activeWorld === this.sandboxWorld) {
      return false;
    }
    this.activeWorld = this.sandboxWorld;
    return true;
  }

  private loadScene(scene: "drive" | "demo" | "empty"): void {
    if (this.disposed) {
      return;
    }
    if (scene === "drive") {
      this.endSession();
      const switchedWorld = this.ensureSceneWorld("drive");
      const layout = this.activeWorld.seedDrivingCourse();
      if (switchedWorld) {
        this.renderer.frameWorld(this.activeWorld);
      }
      this.spawnBuggy(layout.start);
    } else {
      const wasDriving = this.drive !== null;
      if (wasDriving) {
        this.endSession();
      }
      const switchedWorld = this.ensureSceneWorld(scene);
      if (scene === "demo") {
        this.activeWorld.seedDemoScene();
      } else {
        this.activeWorld.clear();
      }
      if (switchedWorld) {
        this.renderer.frameWorld(this.activeWorld);
      }
      if (wasDriving || switchedWorld) {
        this.camera.configureForWorld(this.activeWorld, true);
      }
      this.refreshHoverBrushPreview(false);
    }
    this.camera.applyTo(this.renderer);
    this.renderer.render(this.activeWorld, 1);
    this.emitHudSnapshot(0, true);
  }

  /** Smoothly ease (or immediately snap) the camera back to the scene's home view. */
  resetView(immediate = false): void {
    this.camera.resetView(immediate);
    if (immediate) {
      this.camera.applyTo(this.renderer);
      this.renderer.render(this.world, 1);
    }
  }

  /** Manually sync the renderer viewport to the canvas's current CSS box and DPR. */
  syncViewportSize(): void {
    if (this.disposed) {
      return;
    }
    const size = this.measureCanvasCssSize();
    if (!size) {
      return;
    }
    this.renderer.resize(size.width, size.height, currentDevicePixelRatio());
  }

  private onUpdate(dtSeconds: number): void {
    if (
      this.interactionMode === "paint" &&
      this.activePointerId !== null &&
      isMobileBrushMaterial(this.selectedMaterial)
    ) {
      this.applyBrushAtClient(this.lastPointerX, this.lastPointerY, false);
    }
    this.world.step(dtSeconds);
    if (this.drive) {
      const { buggy, input } = this.drive;
      buggy.step(input, dtSeconds);
      if (buggy.chassis.y < 0) {
        // Off the finite course. Recover the vehicle without rewinding the world.
        this.spawnBuggy(this.drive.start);
        this.emitHudSnapshot(0, true);
      } else {
        emitBuggyTireSpray(this.world, buggy, input, dtSeconds);
        this.camera.followVehicle(buggy.chassis);
      }
    }
  }

  private onRender(alpha: number, stats: LoopStats): void {
    const frameDt = stats.frameDeltaSeconds > 0 ? stats.frameDeltaSeconds : 1 / this.stepHz;
    this.camera.update(frameDt, this.renderer);
    this.renderer.render(this.world, alpha);

    const now = performance.now();
    if (now - this.lastHudPushMs >= HUD_UPDATE_INTERVAL_MS) {
      this.lastHudPushMs = now;
      this.emitHudSnapshot(stats.fps, false);
    }
  }

  private emitHudSnapshot(fps: number, force: boolean): void {
    if (!this.onHudUpdate) {
      return;
    }
    if (force) {
      this.lastHudPushMs = performance.now();
    }
    this.onHudUpdate({
      fps,
      activeParticles: this.world.activeParticles,
      width: this.world.width,
      height: this.world.height,
      depth: this.world.depth,
      paused: this.loop.isPaused,
      material: this.selectedMaterial,
      brushRadius: this.brushRadius,
      drive: this.drive
        ? {
            speed: this.drive.buggy.speed,
            contacts: this.drive.buggy.wheels.map((wheel) => wheel.material),
          }
        : null,
      rendererFallback: this.renderer.isFallback
        ? (this.renderer.fallbackReason ?? "WebGL2 context could not be initialized.")
        : null,
    });
  }

  private notifyRendererFallback(reason: string): void {
    if (this.fallbackNotified) {
      return;
    }
    this.fallbackNotified = true;
    this.onRendererFallback?.(reason);
  }

  private measureCanvasCssSize(): { width: number; height: number } | null {
    const cw = this.canvas.clientWidth;
    const ch = this.canvas.clientHeight;
    if (typeof cw === "number" && typeof ch === "number" && cw > 0 && ch > 0) {
      return { width: cw, height: ch };
    }
    if (typeof this.canvas.getBoundingClientRect === "function") {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        return { width: rect.width, height: rect.height };
      }
    }
    return null;
  }

  private bindResizeObserver(): void {
    if (
      typeof ResizeObserver !== "undefined" &&
      typeof Element !== "undefined" &&
      this.canvas instanceof Element
    ) {
      this.resizeObserver = new ResizeObserver((entries) => {
        const entry = entries[0];
        if (!entry) {
          this.syncViewportSize();
          return;
        }
        const { width, height } = entry.contentRect;
        if (width > 0 && height > 0) {
          this.renderer.resize(width, height, currentDevicePixelRatio());
          if (this.loop.isPaused) {
            this.renderer.render(this.world, 1);
          }
        }
      });
      this.resizeObserver.observe(this.canvas);
    }

    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", this.onWindowResize);
    }
  }

  private unbindResizeObserver(): void {
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    if (typeof window !== "undefined" && typeof window.removeEventListener === "function") {
      window.removeEventListener("resize", this.onWindowResize);
    }
  }

  private readonly onWindowResize = (): void => {
    this.syncViewportSize();
    if (this.loop.isPaused) {
      this.renderer.render(this.world, 1);
    }
  };

  private bindInputEvents(): void {
    this.canvas.addEventListener("pointerdown", this.onPointerDown);
    this.canvas.addEventListener("pointermove", this.onPointerMove);
    this.canvas.addEventListener("pointerup", this.onPointerUp);
    this.canvas.addEventListener("pointercancel", this.onPointerUp);
    this.canvas.addEventListener("pointerleave", this.onPointerLeave);
    this.canvas.addEventListener("wheel", this.onWheel, { passive: false });
    this.canvas.addEventListener("contextmenu", this.onContextMenu);
  }

  private unbindInputEvents(): void {
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerUp);
    this.canvas.removeEventListener("pointerleave", this.onPointerLeave);
    this.canvas.removeEventListener("wheel", this.onWheel);
    this.canvas.removeEventListener("contextmenu", this.onContextMenu);
  }

  private readonly onContextMenu = (event: MouseEvent): void => {
    event.preventDefault();
  };

  private readonly onWheel = (event: WheelEvent): void => {
    event.preventDefault();
    this.camera.zoomByDelta(event.deltaY, event.deltaMode);
  };

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (this.activePointerId !== null) {
      return;
    }

    const isOrbitTrigger =
      event.button === 2 ||
      event.button === 1 ||
      (event.button === 0 && (event.altKey || this.drive !== null));
    const isPaintTrigger = event.button === 0 && !event.altKey;

    if (!isOrbitTrigger && !isPaintTrigger) {
      return;
    }

    event.preventDefault();
    if (typeof this.canvas.setPointerCapture === "function") {
      this.canvas.setPointerCapture(event.pointerId);
    }

    this.activePointerId = event.pointerId;
    this.pointerHovering = true;
    this.hoverClientX = event.clientX;
    this.hoverClientY = event.clientY;
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;
    this.lastStrokeTarget = null;
    this.lastStrokeKind = null;

    if (isOrbitTrigger) {
      this.interactionMode = "orbit";
      this.setCanvasInteractionState("orbit");
      this.renderer.setBrushPreview?.(null);
      return;
    }

    this.interactionMode = "paint";
    this.setCanvasInteractionState("paint");
    const edited = this.applyBrushAtClient(event.clientX, event.clientY, false);
    if (edited && this.loop.isPaused) {
      this.renderer.render(this.world, 1);
      this.emitHudSnapshot(0, true);
    }
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    this.pointerHovering = true;
    this.hoverClientX = event.clientX;
    this.hoverClientY = event.clientY;

    if (this.activePointerId !== event.pointerId) {
      if (this.interactionMode === "none") {
        this.updateBrushPreviewAtClient(event.clientX, event.clientY);
      }
      return;
    }

    const dx = event.clientX - this.lastPointerX;
    const dy = event.clientY - this.lastPointerY;
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;

    if (this.interactionMode === "orbit") {
      this.camera.orbitByPixels(dx, dy);
      return;
    }

    if (this.interactionMode === "paint") {
      const edited = this.applyBrushAtClient(event.clientX, event.clientY, true);
      if (edited && this.loop.isPaused) {
        this.renderer.render(this.world, 1);
        this.emitHudSnapshot(0, true);
      }
    }
  };

  private readonly onPointerUp = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }
    this.clearInteractionState();
    if (this.pointerHovering) {
      this.updateBrushPreviewAtClient(event.clientX, event.clientY);
    }
  };

  private readonly onPointerLeave = (): void => {
    this.pointerHovering = false;
    if (this.interactionMode === "none") {
      this.renderer.setBrushPreview?.(null);
    }
  };

  private clearInteractionState(): void {
    if (this.activePointerId !== null && this.canvas.hasPointerCapture?.(this.activePointerId)) {
      this.canvas.releasePointerCapture(this.activePointerId);
    }
    this.activePointerId = null;
    this.interactionMode = "none";
    this.lastStrokeTarget = null;
    this.lastStrokeKind = null;
    this.setCanvasInteractionState(null);
  }

  private setCanvasInteractionState(state: "orbit" | "paint" | null): void {
    if (!this.canvas.dataset) {
      return;
    }
    if (state === null) {
      delete this.canvas.dataset.interaction;
    } else {
      this.canvas.dataset.interaction = state;
    }
  }

  private applyBrushAtClient(
    clientX: number,
    clientY: number,
    interpolateStroke: boolean,
  ): boolean {
    const ray = this.renderer.clientToRay(clientX, clientY, this.rayScratch);
    if (!ray) {
      return false;
    }

    const material = this.selectedMaterial;
    const isErase = material === MaterialId.Empty;
    const hit = raycastVoxelWorld(this.world, ray, {
      allowPlaneFallback: !isErase,
      fallbackPlaneY: 0,
    });

    if (!hit) {
      this.lastStrokeTarget = null;
      this.lastStrokeKind = null;
      this.renderer.setBrushPreview?.(null);
      return false;
    }

    const target = resolveBrushTarget(hit, material);
    this.pushBrushPreview(target);
    const maxStrokeJump = Math.max(24, this.brushRadius * 6);

    if (
      interpolateStroke &&
      this.lastStrokeTarget !== null &&
      this.lastStrokeKind === hit.kind &&
      Math.hypot(
        target.x - this.lastStrokeTarget.x,
        target.y - this.lastStrokeTarget.y,
        target.z - this.lastStrokeTarget.z,
      ) <= maxStrokeJump
    ) {
      this.world.paintStroke(
        this.lastStrokeTarget.x,
        this.lastStrokeTarget.y,
        this.lastStrokeTarget.z,
        target.x,
        target.y,
        target.z,
        this.brushRadius,
        material,
      );
    } else {
      this.world.paintSphere(target.x, target.y, target.z, this.brushRadius, material);
    }

    this.lastStrokeTarget = target;
    this.lastStrokeKind = hit.kind;
    return true;
  }

  private pushBrushPreview(target: VoxelCoord): void {
    const setPreview = this.renderer.setBrushPreview;
    if (!setPreview) {
      return;
    }
    this.brushPreviewScratch.x = target.x;
    this.brushPreviewScratch.y = target.y;
    this.brushPreviewScratch.z = target.z;
    this.brushPreviewScratch.radius = this.brushRadius;
    this.brushPreviewScratch.material = this.selectedMaterial;
    setPreview.call(this.renderer, this.brushPreviewScratch);
  }

  private updateBrushPreviewAtClient(clientX: number, clientY: number): void {
    const setPreview = this.renderer.setBrushPreview;
    if (!setPreview || this.drive) {
      return;
    }
    const ray = this.renderer.clientToRay(clientX, clientY, this.rayScratch);
    if (!ray) {
      setPreview.call(this.renderer, null);
      return;
    }
    const material = this.selectedMaterial;
    const hit = raycastVoxelWorld(this.world, ray, {
      allowPlaneFallback: material !== MaterialId.Empty,
      fallbackPlaneY: 0,
    });
    if (!hit) {
      setPreview.call(this.renderer, null);
      return;
    }
    this.pushBrushPreview(resolveBrushTarget(hit, material));
  }

  private refreshHoverBrushPreview(renderIfPaused = true): void {
    if (!this.pointerHovering || this.interactionMode === "orbit") {
      return;
    }
    this.updateBrushPreviewAtClient(this.hoverClientX, this.hoverClientY);
    if (renderIfPaused && this.loop.isPaused) {
      this.renderer.render(this.world, 1);
    }
  }
}
