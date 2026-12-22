import { FixedTimestepLoop, type LoopStats } from "../engine/loop.ts";
import {
  getDevicePixelRatio,
  type MutableRay3D,
  type TerrainStyle,
  ThreeVoxelWorldRenderer,
  type VoxelRendererOptions,
  type VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";
import type { Buggy } from "../sim/buggy.ts";
import type { CourseBallSystem } from "../sim/courseBalls.ts";
import type { CoursePropSystem } from "../sim/courseProps.ts";
import { BRUSH_MATERIALS, isMobileMaterial, MaterialId } from "../sim/materials.ts";
import { clamp } from "../sim/math.ts";
import type { SkidSteer } from "../sim/skidSteer.ts";
import {
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "../sim/voxelCourse.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";
import {
  DEFAULT_CHUNK_SIZE,
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  VoxelWorld,
} from "../sim/voxelWorld.ts";
import { OrbitCameraController } from "./cameraController.ts";
import { EngineSound } from "./engineSound.ts";
import {
  type BuggyFactory,
  DriveGameMode,
  type DriveTelemetry,
  type DriveVehicleId,
  type GameMode,
  type GameModeCapabilities,
  type GameModeContext,
  type GameModeId,
  type ResolvedWorldSizeConfig,
  SandboxGameMode,
} from "./gameMode.ts";
import {
  raycastVoxelWorld,
  resolveBrushTarget,
  type VoxelCoord,
  type VoxelRaycastHit,
} from "./voxelRaycast.ts";

export type {
  BuggyFactory,
  DriveTelemetry,
  DriveVehicleId,
  GameModeCapabilities,
  GameModeId,
  TerrainStyle,
};

export interface GameHudSnapshot {
  mode: GameModeId;
  capabilities: GameModeCapabilities;
  fps: number;
  activeParticles: number;
  width: number;
  height: number;
  depth: number;
  paused: boolean;
  material: MaterialId;
  brushRadius: number;
  terrainStyle: TerrainStyle;
  drive: DriveTelemetry | null;
  rendererFallback: string | null;
}

export type VoxelWorldRendererFactory = (
  canvas: HTMLCanvasElement,
  options: VoxelRendererOptions,
) => VoxelWorldRenderer;

export interface WorldSizeConfig extends WorldDimensions {
  readonly chunkSize?: number;
}

export interface EarthyGameOptions {
  canvas: HTMLCanvasElement;
  width?: number;
  height?: number;
  depth?: number;
  /** Optional initial game mode on startup (defaults to `"sandbox"`). */
  initialMode?: GameModeId;
  /** Optional dimensions for the Drive buggy scene (defaults to the expanded course unless sandbox dimensions are customized). */
  driveWorld?: WorldSizeConfig;
  seed?: number;
  stepHz?: number;
  /** Optional injected 3D renderer (decouples headless tests from WebGL). */
  renderer?: VoxelWorldRenderer;
  /** Optional custom renderer factory used when `renderer` is omitted. */
  createRenderer?: VoxelWorldRendererFactory;
  /** Optional custom buggy factory for Drive mode. */
  createBuggy?: BuggyFactory;
  onHudUpdate?: (snapshot: GameHudSnapshot) => void;
  /** Called if the 3D WebGL renderer enters fallback mode. */
  onRendererFallback?: (reason: string) => void;
}

type InteractionMode = "none" | "paint" | "orbit";

const DEFAULT_BRUSH_RADIUS = 3;
const MIN_BRUSH_RADIUS = 1;
const MAX_BRUSH_RADIUS = 8;
const HUD_UPDATE_INTERVAL_MS = 120;
const DEFAULT_FALLBACK_REASON = "WebGL2 context could not be initialized.";
const SHORTCUT_TO_MATERIAL = new Map<string, MaterialId>(
  BRUSH_MATERIALS.map((spec) => [spec.shortcut, spec.id]),
);

/**
 * Coordinates the boulder sandbox and driving course, fixed-timestep simulation loop,
 * decoupled 3D renderer, smooth spherical orbit camera, and 3D raycast brush input.
 */
export class EarthyGame {
  readonly camera: OrbitCameraController;

  private readonly sandboxWorld: VoxelWorld;
  private readonly modes: { sandbox: SandboxGameMode; drive: DriveGameMode };
  private readonly modeContext: GameModeContext;
  private activeMode: GameMode;
  private activeWorld: VoxelWorld;

  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: VoxelWorldRenderer;
  private readonly loop: FixedTimestepLoop;
  private readonly stepHz: number;
  private readonly onHudUpdate?: (snapshot: GameHudSnapshot) => void;
  private readonly onRendererFallback?: (reason: string) => void;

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
  private activeTerrainStyle: TerrainStyle = "smooth";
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
  private engineSound: EngineSound | null = null;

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

    const driveWorldConfig: ResolvedWorldSizeConfig = options.driveWorld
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
      dpr: getDevicePixelRatio(),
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
      this.notifyRendererFallback(this.renderer.fallbackReason ?? DEFAULT_FALLBACK_REASON);
    }
    this.activeTerrainStyle = this.renderer.getTerrainStyle?.() ?? "smooth";

    this.camera = new OrbitCameraController(this.sandboxWorld);
    this.modes = {
      sandbox: new SandboxGameMode(this.sandboxWorld),
      drive: new DriveGameMode(this.sandboxWorld, driveWorldConfig, options.createBuggy),
    };
    this.modeContext = {
      renderer: this.renderer,
      camera: this.camera,
      setWorld: (world) => {
        if (this.activeWorld === world) {
          return false;
        }
        this.activeWorld = world;
        return true;
      },
      clearInteraction: () => {
        this.clearInteractionState();
        this.pointerHovering = false;
        this.renderer.setBrushPreview?.(null);
      },
      notifyHud: () => {
        this.emitHudSnapshot(0, true);
      },
    };
    const initialMode = options.initialMode ?? "sandbox";
    this.activeMode = this.modes[initialMode];
    const worldBeforeEnter = this.activeWorld;
    this.activeMode.enter(this.modeContext);
    if (this.activeWorld === worldBeforeEnter) {
      this.renderer.frameWorld(this.activeWorld);
    }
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
    this.stopEngineSound();
    this.unbindInputEvents();
    this.unbindResizeObserver();
    this.modeContext.clearInteraction();
    this.activeMode.exit(this.modeContext);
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
    if (this.disposed) {
      return;
    }
    this.selectedMaterial = material;
    this.refreshHoverBrushPreview();
    this.emitHudSnapshot(0, true);
  }

  get radius(): number {
    return this.brushRadius;
  }

  setBrushRadius(radius: number): void {
    if (this.disposed) {
      return;
    }
    this.brushRadius = clamp(Math.round(radius), MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS);
    this.refreshHoverBrushPreview();
    this.emitHudSnapshot(0, true);
  }

  get terrainStyle(): TerrainStyle {
    return this.activeTerrainStyle;
  }

  setTerrainStyle(style: TerrainStyle): void {
    if (this.disposed || this.activeTerrainStyle === style) {
      return;
    }
    this.activeTerrainStyle = style;
    this.renderer.setTerrainStyle?.(style);
    if (this.loop.isPaused) {
      this.renderer.render(this.world, 1);
    }
    this.emitHudSnapshot(0, true);
  }

  toggleTerrainStyle(): TerrainStyle {
    const next: TerrainStyle = this.activeTerrainStyle === "smooth" ? "blocky" : "smooth";
    this.setTerrainStyle(next);
    return this.activeTerrainStyle;
  }

  togglePaused(): boolean {
    if (this.disposed) {
      return this.loop.isPaused;
    }
    const paused = this.loop.togglePaused();
    this.emitHudSnapshot(0, true);
    return paused;
  }

  stepOnce(): void {
    if (this.disposed) {
      return;
    }
    if (!this.loop.isPaused) {
      this.loop.setPaused(true);
    }
    this.loop.stepOnce();
    this.emitHudSnapshot(0, true);
  }

  get mode(): GameModeId {
    return this.activeMode.id;
  }

  get modeCapabilities(): GameModeCapabilities {
    return this.activeMode.capabilities;
  }

  get buggy(): Buggy | null {
    return this.activeMode.buggy;
  }

  get skidSteer(): SkidSteer | null {
    return this.activeMode.id === "drive" ? this.modes.drive.skidSteer : null;
  }

  get vehicle(): DriveVehicleId {
    return this.modes.drive.vehicle;
  }

  setVehicle(vehicleId: DriveVehicleId): void {
    if (this.disposed) {
      return;
    }
    this.modes.drive.setVehicle(this.modeContext, vehicleId);
    if (this.activeMode.id === "drive") {
      this.refreshSceneAfterWorldChange(false);
    }
  }

  toggleVehicle(): void {
    if (this.disposed) {
      return;
    }
    this.modes.drive.toggleVehicle(this.modeContext);
    if (this.activeMode.id === "drive") {
      this.refreshSceneAfterWorldChange(false);
    }
  }

  get courseBalls(): CourseBallSystem | null {
    return this.activeMode.id === "drive" ? this.modes.drive.balls : null;
  }

  get courseProps(): CoursePropSystem | null {
    return this.activeMode.id === "drive" ? this.modes.drive.props : null;
  }

  get buggyTuning() {
    return this.modes.drive.tuning;
  }

  get engineSoundEnabled(): boolean {
    return this.engineSound !== null;
  }

  async toggleEngineSound(): Promise<void> {
    if (this.engineSound) {
      this.stopEngineSound();
    } else if ((this.buggy || this.skidSteer) && !this.disposed) {
      const sound = new EngineSound();
      this.engineSound = sound;
      try {
        await sound.start();
      } catch (error) {
        if (this.engineSound !== sound) return;
        this.stopEngineSound();
        throw error;
      }
    }
  }

  private stopEngineSound(): void {
    this.engineSound?.dispose();
    this.engineSound = null;
  }

  setMode(modeId: GameModeId): void {
    if (this.disposed || this.activeMode.id === modeId) {
      return;
    }
    this.loop.setPaused(false);
    this.stopEngineSound();
    this.modeContext.clearInteraction();
    this.activeMode.exit(this.modeContext);
    this.activeMode = this.modes[modeId];
    this.activeMode.enter(this.modeContext);
    this.refreshSceneAfterWorldChange(false);
  }

  toggleDrive(): void {
    this.setMode(this.activeMode.id === "drive" ? "sandbox" : "drive");
  }

  resetDemo(): void {
    if (this.disposed) {
      return;
    }
    this.clearInteractionState();
    this.activeMode.reset(this.modeContext);
    this.refreshSceneAfterWorldChange(true);
  }

  clearWorld(): void {
    if (this.disposed || !this.activeMode.capabilities.clear || !this.activeMode.clear) {
      return;
    }
    this.clearInteractionState();
    this.activeMode.clear(this.modeContext);
    this.refreshSceneAfterWorldChange(true);
  }

  private refreshSceneAfterWorldChange(refreshHover: boolean): void {
    if (refreshHover) {
      this.refreshHoverBrushPreview(false);
    }
    this.camera.applyTo(this.renderer);
    this.renderer.render(this.activeWorld, 1);
    this.emitHudSnapshot(0, true);
  }

  /**
   * Dispatch a keyboard shortcut gated by the active game mode's capabilities.
   * Returns `true` if the active mode handled the key.
   */
  handleShortcut(key: string, repeat = false): boolean {
    if (this.disposed) {
      return false;
    }

    const { capabilities } = this.activeMode;
    if (capabilities.brush) {
      const mappedMaterial = SHORTCUT_TO_MATERIAL.get(key);
      if (mappedMaterial !== undefined) {
        this.setMaterial(mappedMaterial);
        return true;
      }
      if (key === "[" || key === "]") {
        this.setBrushRadius(this.brushRadius + (key === "[" ? -1 : 1));
        return true;
      }
    }

    switch (key.toLowerCase()) {
      case " ":
        // In Drive mode, Spacebar is reserved for the handbrake (handled by DrivingInput).
        if (this.activeMode.id === "drive") {
          return false;
        }
        if (!repeat) {
          this.togglePaused();
        }
        return true;
      case "p":
        if (!repeat) {
          this.togglePaused();
        }
        return true;
      case ".":
        this.stepOnce();
        return true;
      case "r":
        this.resetDemo();
        return true;
      case "c":
        if (!capabilities.clear) {
          return false;
        }
        this.clearWorld();
        return true;
      case "tab":
        if (this.activeMode.id !== "drive") {
          return false;
        }
        if (!repeat) {
          this.toggleVehicle();
        }
        return true;
      case "v":
      case "0":
        this.resetView();
        return true;
      case "m":
        if (!repeat) {
          this.toggleTerrainStyle();
        }
        return true;
      default:
        return false;
    }
  }

  /** Smoothly ease (or immediately snap) the camera back to the scene's home view. */
  resetView(immediate = false): void {
    if (this.disposed) {
      return;
    }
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
    this.resizeViewport(size.width, size.height);
  }

  private resizeViewport(width: number, height: number): void {
    this.renderer.resize(width, height, getDevicePixelRatio());
    this.camera.setViewportAspect(width / height);
    this.camera.applyTo(this.renderer);
  }

  private onUpdate(dtSeconds: number): void {
    if (
      this.activeMode.capabilities.brush &&
      this.interactionMode === "paint" &&
      this.activePointerId !== null &&
      isMobileMaterial(this.selectedMaterial)
    ) {
      this.applyBrushAtClient(this.lastPointerX, this.lastPointerY, false);
    }
    this.world.step(dtSeconds);
    this.activeMode.step(this.modeContext, dtSeconds);
  }

  private onRender(alpha: number, stats: LoopStats): void {
    if (this.engineSound) {
      if (this.buggy) {
        const { rpm, torque } = this.buggy.drivetrain;
        this.engineSound.update(rpm, torque, stats.paused);
      } else if (this.skidSteer) {
        this.engineSound.update(this.skidSteer.rpm, this.skidSteer.torque, stats.paused);
      }
    }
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
      mode: this.activeMode.id,
      capabilities: this.activeMode.capabilities,
      fps,
      activeParticles: this.world.activeParticles,
      width: this.world.width,
      height: this.world.height,
      depth: this.world.depth,
      paused: this.loop.isPaused,
      material: this.selectedMaterial,
      brushRadius: this.brushRadius,
      terrainStyle: this.activeTerrainStyle,
      drive: this.activeMode.getDriveTelemetry(),
      rendererFallback: this.renderer.isFallback
        ? (this.renderer.fallbackReason ?? DEFAULT_FALLBACK_REASON)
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
          this.resizeViewport(width, height);
          if (this.loop.isPaused) {
            this.renderer.render(this.world, 1);
          }
        }
      });
      this.resizeObserver.observe(this.canvas);
    } else if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", this.onWindowResize);
    }
  }

  private unbindResizeObserver(): void {
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    } else if (typeof window !== "undefined" && typeof window.removeEventListener === "function") {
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
    this.canvas.addEventListener("pointercancel", this.onPointerCancel);
    this.canvas.addEventListener("pointerleave", this.onPointerLeave);
    this.canvas.addEventListener("wheel", this.onWheel, { passive: false });
    this.canvas.addEventListener("contextmenu", this.onContextMenu);
  }

  private unbindInputEvents(): void {
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerCancel);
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

    const { capabilities } = this.activeMode;
    const isOrbitTrigger =
      event.button === 2 ||
      event.button === 1 ||
      (event.button === 0 && (event.altKey || capabilities.primaryDragOrbits));
    const isPaintTrigger = !isOrbitTrigger && event.button === 0 && capabilities.brush;

    if (!isOrbitTrigger && !isPaintTrigger) {
      return;
    }

    event.preventDefault();
    this.canvas.focus?.({ preventScroll: true });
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

  private readonly onPointerCancel = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }
    this.clearInteractionState();
    this.pointerHovering = false;
    this.renderer.setBrushPreview?.(null);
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

  private raycastBrushAtClient(
    clientX: number,
    clientY: number,
  ): { target: VoxelCoord; kind: VoxelRaycastHit["kind"] } | null {
    const ray = this.renderer.clientToRay(clientX, clientY, this.rayScratch);
    if (!ray) {
      this.renderer.setBrushPreview?.(null);
      return null;
    }

    const material = this.selectedMaterial;
    const hit = raycastVoxelWorld(this.world, ray, {
      allowPlaneFallback: material !== MaterialId.Empty,
      fallbackPlaneY: 0,
    });
    if (!hit) {
      this.renderer.setBrushPreview?.(null);
      return null;
    }

    const target = resolveBrushTarget(hit, material);
    this.pushBrushPreview(target);
    return { target, kind: hit.kind };
  }

  private applyBrushAtClient(
    clientX: number,
    clientY: number,
    interpolateStroke: boolean,
  ): boolean {
    const brushHit = this.raycastBrushAtClient(clientX, clientY);
    if (!brushHit) {
      this.lastStrokeTarget = null;
      this.lastStrokeKind = null;
      return false;
    }

    const { target, kind } = brushHit;
    const material = this.selectedMaterial;
    const maxStrokeJump = Math.max(24, this.brushRadius * 6);

    if (
      interpolateStroke &&
      this.lastStrokeTarget !== null &&
      this.lastStrokeKind === kind &&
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
    this.lastStrokeKind = kind;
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
    if (!this.renderer.setBrushPreview || !this.activeMode.capabilities.brush) {
      return;
    }
    this.raycastBrushAtClient(clientX, clientY);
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
