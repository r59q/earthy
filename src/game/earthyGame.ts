import { FixedTimestepLoop, type LoopStats } from "../engine/loop.ts";
import {
  LIGHTING_PRESET_LABELS,
  LIGHTING_PRESET_ORDER,
  type LightingPresetId,
} from "../render/studioEnvironment.ts";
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
import {
  type CraterMapLayout,
  DEFAULT_CRATER_MAP_CHUNK_SIZE,
  DEFAULT_CRATER_MAP_DEPTH,
  DEFAULT_CRATER_MAP_HEIGHT,
  DEFAULT_CRATER_MAP_WIDTH,
} from "../sim/craterMap.ts";
import type { CraterObjectiveState, CraterObjectiveTracker } from "../sim/craterObjective.ts";
import type { Excavator } from "../sim/excavator.ts";
import { BRUSH_MATERIALS, isMobileMaterial, MaterialId } from "../sim/materials.ts";
import { clamp } from "../sim/math.ts";
import type { PlayerCharacter } from "../sim/player.ts";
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
  type DriveMapId,
  type DriveTelemetry,
  type DriveVehicleId,
  type GameMode,
  type GameModeCapabilities,
  type GameModeContext,
  type GameModeId,
  type ResolvedWorldSizeConfig,
  SandboxGameMode,
  VEHICLE_LABELS,
} from "./gameMode.ts";
import {
  type MutableVoxelRaycastHit,
  raycastVoxelWorld,
  resolveBrushTarget,
  type VoxelCoord,
  type VoxelRaycastHit,
} from "./voxelRaycast.ts";

export type {
  BuggyFactory,
  CraterMapLayout,
  CraterObjectiveState,
  DriveMapId,
  DriveTelemetry,
  DriveVehicleId,
  GameModeCapabilities,
  GameModeId,
  LightingPresetId,
  TerrainStyle,
};
export { LIGHTING_PRESET_LABELS, VEHICLE_LABELS };

export interface GameHudSnapshot {
  mode: GameModeId;
  driveMap: DriveMapId;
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
  lightingPreset: LightingPresetId;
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
  /** Optional initial Drive map on startup (defaults to `"proving-ground"`). */
  initialDriveMap?: DriveMapId;
  /** Optional initial terrain meshing/shading style (`"smooth"` or `"blocky"`). */
  terrainStyle?: TerrainStyle;
  /** Optional dimensions for the Drive buggy scene (defaults to the expanded course unless sandbox dimensions are customized). */
  driveWorld?: WorldSizeConfig;
  /** Optional dimensions for the Crater Escape map (defaults to the large 1536×224×1536 crater world). */
  craterWorld?: WorldSizeConfig;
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
  private readonly raycastHitScratch: MutableVoxelRaycastHit = {
    voxel: { x: 0, y: 0, z: 0 },
    normal: { x: 0, y: 0, z: 0 },
    adjacent: { x: 0, y: 0, z: 0 },
    distance: 0,
    kind: "voxel",
  };
  private readonly lastStrokeCoordScratch = { x: 0, y: 0, z: 0 };
  private hasLastStrokeTarget = false;
  private hoverPreviewDirty = false;
  private pausedPaintHudDirty = false;

  private selectedMaterial: MaterialId = MaterialId.Sand;
  private brushRadius = DEFAULT_BRUSH_RADIUS;
  private activeTerrainStyle: TerrainStyle = "smooth";
  private activeLightingPreset: LightingPresetId = "daylight";
  private prevSandboxClods = 0;
  private interactionMode: InteractionMode = "none";
  private activePointerId: number | null = null;
  private pointerHovering = false;
  private hoverClientX = 0;
  private hoverClientY = 0;
  private lastPointerX = 0;
  private lastPointerY = 0;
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

    const craterWorldConfig: ResolvedWorldSizeConfig = options.craterWorld
      ? {
          width: options.craterWorld.width,
          height: options.craterWorld.height,
          depth: options.craterWorld.depth,
          chunkSize: options.craterWorld.chunkSize ?? DEFAULT_CRATER_MAP_CHUNK_SIZE,
        }
      : {
          width: DEFAULT_CRATER_MAP_WIDTH,
          height: DEFAULT_CRATER_MAP_HEIGHT,
          depth: DEFAULT_CRATER_MAP_DEPTH,
          chunkSize: DEFAULT_CRATER_MAP_CHUNK_SIZE,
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
    if (options.terrainStyle !== undefined) {
      rendererOptions.terrainStyle = options.terrainStyle;
    }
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
    this.activeLightingPreset = this.renderer.getLightingPreset?.() ?? "daylight";

    this.camera = new OrbitCameraController(this.sandboxWorld);
    this.modes = {
      sandbox: new SandboxGameMode(this.sandboxWorld),
      drive: new DriveGameMode(
        this.sandboxWorld,
        driveWorldConfig,
        options.createBuggy,
        undefined,
        craterWorldConfig,
        options.initialDriveMap ?? "proving-ground",
      ),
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
    this.renderer.setBuildPlateVisible?.(this.activeMode.capabilities.brush);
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

  get lightingPreset(): LightingPresetId {
    return this.activeLightingPreset;
  }

  setLightingPreset(preset: LightingPresetId): void {
    if (this.disposed || this.activeLightingPreset === preset) {
      return;
    }
    this.activeLightingPreset = preset;
    this.renderer.setLightingPreset?.(preset);
    if (this.loop.isPaused) {
      this.renderer.render(this.world, 1);
    }
    this.emitHudSnapshot(0, true);
  }

  cycleLightingPreset(): LightingPresetId {
    const idx = LIGHTING_PRESET_ORDER.indexOf(this.activeLightingPreset);
    const next = LIGHTING_PRESET_ORDER[(idx + 1) % LIGHTING_PRESET_ORDER.length] ?? "daylight";
    this.setLightingPreset(next);
    return this.activeLightingPreset;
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

  get driveMap(): DriveMapId {
    return this.modes.drive.mapId;
  }

  get craterLayout(): CraterMapLayout | null {
    return this.activeMode.id === "drive" ? this.modes.drive.craterLayout : null;
  }

  get craterObjective(): CraterObjectiveTracker | null {
    return this.activeMode.id === "drive" ? this.modes.drive.craterObjective : null;
  }

  get modeCapabilities(): GameModeCapabilities {
    return this.activeMode.capabilities;
  }

  get player(): PlayerCharacter | null {
    return this.activeMode.id === "drive" ? this.modes.drive.player : null;
  }

  get buggy(): Buggy | null {
    return this.activeMode.buggy;
  }

  get skidSteer(): SkidSteer | null {
    return this.activeMode.id === "drive" ? this.modes.drive.skidSteer : null;
  }

  get excavator(): Excavator | null {
    return this.activeMode.id === "drive" ? this.modes.drive.excavator : null;
  }

  get mountedVehicle(): DriveVehicleId | null {
    return this.activeMode.id === "drive" ? this.modes.drive.mountedVehicle : null;
  }

  get nearbyVehicle(): DriveVehicleId | null {
    return this.activeMode.id === "drive" ? this.modes.drive.nearbyVehicle : null;
  }

  enterVehicle(vehicleId?: DriveVehicleId, immediateCamera = false): boolean {
    if (this.disposed || this.activeMode.id !== "drive") {
      return false;
    }
    const entered = this.modes.drive.enterVehicle(this.modeContext, vehicleId, immediateCamera);
    if (entered) {
      this.refreshSceneAfterWorldChange(false);
    }
    return entered;
  }

  exitVehicle(immediateCamera = false): boolean {
    if (this.disposed || this.activeMode.id !== "drive") {
      return false;
    }
    const exited = this.modes.drive.exitVehicle(this.modeContext, immediateCamera);
    if (exited) {
      this.refreshSceneAfterWorldChange(false);
    }
    return exited;
  }

  toggleVehicleMount(immediateCamera = false): boolean {
    if (this.disposed || this.activeMode.id !== "drive") {
      return false;
    }
    const changed = this.modes.drive.toggleVehicleMount(this.modeContext, immediateCamera);
    if (changed) {
      this.refreshSceneAfterWorldChange(false);
    }
    return changed;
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
    } else if ((this.buggy || this.skidSteer || this.excavator) && !this.disposed) {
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
    this.renderer.setBuildPlateVisible?.(this.activeMode.capabilities.brush);
    this.refreshSceneAfterWorldChange(false);
  }

  toggleDrive(): void {
    this.setMode(this.activeMode.id === "drive" ? "sandbox" : "drive");
  }

  /** Switch to a Drive map (`"crater"` or `"proving-ground"`), entering Drive mode if needed. */
  setDriveMap(mapId: DriveMapId): void {
    if (this.disposed) {
      return;
    }
    if (this.activeMode.id !== "drive") {
      this.modes.drive.setMap(this.modeContext, mapId);
      this.setMode("drive");
      return;
    }
    this.loop.setPaused(false);
    this.stopEngineSound();
    this.modeContext.clearInteraction();
    if (this.modes.drive.setMap(this.modeContext, mapId)) {
      this.refreshSceneAfterWorldChange(false);
    }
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
      case "enter":
        if (this.activeMode.id !== "drive") {
          return false;
        }
        if (!repeat) {
          return this.toggleVehicleMount();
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
      case "l":
        if (!repeat) {
          this.cycleLightingPreset();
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
    if (this.activeMode.id === "sandbox") {
      const clods = this.world.clodCount;
      if (clods > this.prevSandboxClods + 8) {
        this.camera.addImpulse(Math.min(1.6, (clods - this.prevSandboxClods) * 0.06));
      }
      this.prevSandboxClods = clods;
    } else {
      this.prevSandboxClods = 0;
    }
    this.activeMode.step(this.modeContext, dtSeconds);
  }

  private onRender(alpha: number, stats: LoopStats): void {
    if (this.hoverPreviewDirty) {
      this.hoverPreviewDirty = false;
      if (this.pointerHovering && this.interactionMode === "none") {
        this.updateBrushPreviewAtClient(this.hoverClientX, this.hoverClientY);
      }
    }
    if (this.engineSound) {
      const mounted = this.mountedVehicle;
      if (mounted === "buggy" && this.buggy) {
        const { rpm, torque } = this.buggy.drivetrain;
        this.engineSound.update(rpm, torque, stats.paused);
      } else if (mounted === "skidsteer" && this.skidSteer) {
        this.engineSound.update(this.skidSteer.rpm, this.skidSteer.torque, stats.paused);
      } else if (mounted === "excavator" && this.excavator) {
        this.engineSound.update(this.excavator.rpm, this.excavator.torque, stats.paused);
      } else {
        this.engineSound.update(0, 0, true);
      }
    }
    const frameDt = stats.frameDeltaSeconds > 0 ? stats.frameDeltaSeconds : 1 / this.stepHz;
    this.camera.update(frameDt, this.renderer);
    this.renderer.render(this.world, alpha);

    if (this.pausedPaintHudDirty) {
      this.pausedPaintHudDirty = false;
      this.emitHudSnapshot(stats.fps, true);
      return;
    }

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
      driveMap: this.modes.drive.mapId,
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
      lightingPreset: this.activeLightingPreset,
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
    this.hoverPreviewDirty = false;
    this.hoverClientX = event.clientX;
    this.hoverClientY = event.clientY;
    this.lastPointerX = event.clientX;
    this.lastPointerY = event.clientY;
    this.hasLastStrokeTarget = false;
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
      if (this.interactionMode === "none" && this.activeMode.capabilities.brush) {
        if (this.loop.isRunning) {
          this.hoverPreviewDirty = true;
        } else {
          this.updateBrushPreviewAtClient(event.clientX, event.clientY);
        }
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
        if (this.loop.isRunning) {
          this.pausedPaintHudDirty = true;
        } else {
          this.renderer.render(this.world, 1);
          this.emitHudSnapshot(0, true);
        }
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
    this.hoverPreviewDirty = false;
    this.renderer.setBrushPreview?.(null);
  };

  private readonly onPointerLeave = (): void => {
    this.pointerHovering = false;
    this.hoverPreviewDirty = false;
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
    this.hasLastStrokeTarget = false;
    this.lastStrokeKind = null;
    this.hoverPreviewDirty = false;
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

  private raycastBrushAtClient(clientX: number, clientY: number): VoxelRaycastHit | null {
    const ray = this.renderer.clientToRay(clientX, clientY, this.rayScratch);
    if (!ray) {
      this.renderer.setBrushPreview?.(null);
      return null;
    }

    const material = this.selectedMaterial;
    const hit = raycastVoxelWorld(
      this.world,
      ray,
      {
        allowPlaneFallback: material !== MaterialId.Empty,
        fallbackPlaneY: 0,
      },
      this.raycastHitScratch,
    );
    if (!hit) {
      this.renderer.setBrushPreview?.(null);
      return null;
    }

    const target = resolveBrushTarget(hit, material);
    this.pushBrushPreview(target);
    return hit;
  }

  private applyBrushAtClient(
    clientX: number,
    clientY: number,
    interpolateStroke: boolean,
  ): boolean {
    const hit = this.raycastBrushAtClient(clientX, clientY);
    if (!hit) {
      this.hasLastStrokeTarget = false;
      this.lastStrokeKind = null;
      return false;
    }

    const material = this.selectedMaterial;
    const target = resolveBrushTarget(hit, material);
    const kind = hit.kind;
    const maxStrokeJump = Math.max(24, this.brushRadius * 6);

    if (
      interpolateStroke &&
      this.hasLastStrokeTarget &&
      this.lastStrokeKind === kind &&
      Math.hypot(
        target.x - this.lastStrokeCoordScratch.x,
        target.y - this.lastStrokeCoordScratch.y,
        target.z - this.lastStrokeCoordScratch.z,
      ) <= maxStrokeJump
    ) {
      this.world.paintStroke(
        this.lastStrokeCoordScratch.x,
        this.lastStrokeCoordScratch.y,
        this.lastStrokeCoordScratch.z,
        target.x,
        target.y,
        target.z,
        this.brushRadius,
        material,
      );
    } else {
      this.world.paintSphere(target.x, target.y, target.z, this.brushRadius, material);
    }

    this.lastStrokeCoordScratch.x = target.x;
    this.lastStrokeCoordScratch.y = target.y;
    this.lastStrokeCoordScratch.z = target.z;
    this.hasLastStrokeTarget = true;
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
