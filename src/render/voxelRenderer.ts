import * as THREE from "three";
import type { MaterialId } from "../sim/materials.ts";
import { clamp } from "../sim/math.ts";
import { clampAlpha } from "../sim/quat.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";
import {
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  type VoxelWorld,
} from "../sim/voxelWorld.ts";
import { AmbientParticlesOverlay } from "./ambientParticlesOverlay.ts";
import { BoulderMeshOverlay } from "./boulderMesh.ts";
import { VoxelDebrisOverlay } from "./debrisInstancer.ts";
import { GroundCoverOverlay } from "./groundCoverOverlay.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import { PostProcessingPipeline } from "./postProcessing.ts";
import { BrushPreviewOverlay, BuildPlateOverlay } from "./sceneOverlays.ts";
import { type LightingPresetId, StudioEnvironment } from "./studioEnvironment.ts";
import { type TerrainStyle, VoxelChunkGpuStore } from "./voxelChunkGpuStore.ts";
import { renderWebGLFallbackNotice, tryAcquireWebGLContext } from "./webglFallback.ts";

export type { LightingPresetId, TerrainStyle };

export interface Vec3Like {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface Ray3D {
  readonly origin: Vec3Like;
  readonly direction: Vec3Like;
}

export interface MutableRay3D {
  origin: { x: number; y: number; z: number };
  direction: { x: number; y: number; z: number };
}

export interface CameraPose {
  readonly position: Vec3Like;
  readonly target: Vec3Like;
  readonly fov?: number;
}

export interface BrushPreviewState {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly material: MaterialId;
}

export interface MutableVoxelRendererStats {
  totalChunks: number;
  activeOpaqueChunks: number;
  activeWaterChunks: number;
  lastRebuiltChunks: number;
  totalRebuiltChunks: number;
  boulderVisible: boolean;
  activeClodInstances: number;
  activeEjectaInstances: number;
  activeDustInstances: number;
}

export type VoxelRendererStats = Readonly<MutableVoxelRendererStats>;

/**
 * Shared Three.js scene hooks exposed to dynamic 3D overlays (such as the 3D boulder,
 * tumbling clods, ejecta sprays, dust clouds, build plate, and brush preview) so they
 * mount into the same lit and shadow-mapped voxel coordinate space (`[0..width, 0..height, 0..depth]`).
 */
export interface VoxelSceneContext {
  readonly scene: THREE.Scene;
  readonly overlayRoot: THREE.Group;
  readonly camera: THREE.PerspectiveCamera;
}

export interface VoxelSceneOverlay {
  attach?(context: VoxelSceneContext): void;
  update(world: VoxelWorld, alpha: number, elapsedSeconds: number): void;
  setTerrainStyle?(style: TerrainStyle): void;
  setLightingPreset?(preset: LightingPresetId, sunDir: Vec3Like): void;
  collectStats?(stats: MutableVoxelRendererStats): void;
  dispose(): void;
}

export interface VoxelRendererOptions {
  /** Initial viewport CSS width in pixels (defaults to canvas clientWidth or 960). */
  width?: number;
  /** Initial viewport CSS height in pixels (defaults to canvas clientHeight or 600). */
  height?: number;
  /** Initial device pixel ratio (defaults to clamped window.devicePixelRatio or 1). */
  dpr?: number;
  /** Perspective camera vertical field of view in degrees (default 38). */
  fov?: number;
  /** Shadow map resolution in texels (default 2048). */
  shadowMapSize?: number;
  /** Maximum DPR clamp to protect GPU fill-rate on high-DPI displays (default 2). */
  maxDpr?: number;
  /** Optional custom material palette LUT. */
  palette?: MaterialRenderPalette;
  /** Initial terrain meshing/shading style (`"smooth"` Surface Nets + organic shader, or `"blocky"`). */
  terrainStyle?: TerrainStyle;
  /** Initial atmosphere & lighting preset (`"daylight"`, `"golden"`, or `"alpine"`). */
  lightingPreset?: LightingPresetId;
  /** Called if WebGL context creation fails and fallback mode is activated. */
  onFallback?: (reason: string) => void;
}

/**
 * Decoupled 3D voxel terrain renderer contract.
 * Downstream game controllers and camera/brush modules program against this interface
 * without coupling directly to WebGL or Three.js internals.
 */
export interface VoxelWorldRenderer {
  readonly isFallback: boolean;
  readonly fallbackReason: string | null;
  readonly stats: VoxelRendererStats;

  render(world: VoxelWorld, alpha?: number): void;
  resize(width: number, height: number, dpr?: number): void;
  dispose(): void;

  /** Position the camera in the default 3/4 hero diorama viewpoint framing `world`. */
  frameWorld(world: WorldDimensions): void;
  setCameraPose(pose: CameraPose): void;
  setCameraOrbit(
    azimuth: number,
    elevation: number,
    distance: number,
    target?: Vec3Like,
    fov?: number,
  ): void;
  getCameraPose(): Readonly<{ position: Vec3Like; target: Vec3Like; fov: number }>;

  /** Unproject Normalized Device Coordinates (`ndcX`, `ndcY` in `[-1, 1]`) to a voxel-space ray. */
  screenToRay(ndcX: number, ndcY: number, out?: MutableRay3D): Ray3D;
  /** Unproject browser client coordinates relative to the canvas into a voxel-space ray. */
  clientToRay(clientX: number, clientY: number, out?: MutableRay3D): Ray3D | null;

  /** Attach or detach dynamic 3D overlays (e.g. boulder and ejecta meshes). */
  addOverlay(overlay: VoxelSceneOverlay): void;
  removeOverlay(overlay: VoxelSceneOverlay): void;
  /** Return Three.js scene hooks for overlays, or `null` when running in WebGL fallback mode. */
  getSceneContext(): VoxelSceneContext | null;
  /** Position and style the 3D brush preview gizmo, or pass `null` to hide it. */
  setBrushPreview?(preview: BrushPreviewState | null): void;
  /** Show or hide the sandbox build-plate wireframe border/grid overlay. */
  setBuildPlateVisible?(visible: boolean): void;
  /** Switch terrain presentation between smooth Surface Nets and classic blocky voxels. */
  setTerrainStyle?(style: TerrainStyle): void;
  /** Query the active terrain presentation style. */
  getTerrainStyle?(): TerrainStyle;
  /** Switch atmosphere, sky dome, and directional lighting preset. */
  setLightingPreset?(preset: LightingPresetId): void;
  /** Query the active atmosphere & lighting preset. */
  getLightingPreset?(): LightingPresetId;
}

const DEFAULT_FOV = 38;
const DEFAULT_SHADOW_MAP_SIZE = 2048;
const DEFAULT_MAX_DPR = 2;

/** Shared default 3/4 hero diorama framing constants (frames full block + falling boulder cleanly). */
export const HERO_CAMERA_FRAMING = {
  azimuth: 0.68,
  elevation: 0.54,
  targetYRatio: 0.22,
  distanceSpanRatio: 2.24,
} as const;

/** Return the current browser `window.devicePixelRatio`, or `1` when unavailable or non-positive. */
export function getDevicePixelRatio(): number {
  if (typeof window !== "undefined" && typeof window.devicePixelRatio === "number") {
    const dpr = window.devicePixelRatio;
    if (Number.isFinite(dpr) && dpr > 0) {
      return dpr;
    }
  }
  return 1;
}

/**
 * Real-time Three.js 3D voxel terrain renderer coordinating WebGL lifecycle, camera/ray
 * unprojection, chunk GPU storage, studio lighting, and dynamic scene overlays.
 */
export class ThreeVoxelWorldRenderer implements VoxelWorldRenderer {
  private readonly canvas: HTMLCanvasElement;
  private readonly palette: MaterialRenderPalette;
  private readonly maxDpr: number;
  private readonly onFallback?: (reason: string) => void;

  private readonly camera: THREE.PerspectiveCamera;
  private readonly cameraTarget = new THREE.Vector3();
  private readonly rayOriginScratch = new THREE.Vector3();
  private readonly rayTargetScratch = new THREE.Vector3();

  private webglRenderer: THREE.WebGLRenderer | null = null;
  private postProcessing: PostProcessingPipeline | null = null;
  private scene: THREE.Scene | null = null;
  private sceneContext: VoxelSceneContext | null = null;
  private environment: StudioEnvironment | null = null;
  private chunkStore: VoxelChunkGpuStore | null = null;
  private terrainStyle: TerrainStyle;
  private lightingPreset: LightingPresetId;
  private readonly sunDirScratch = new THREE.Vector3(-0.68, 0.56, 0.46).normalize();

  private readonly overlays = new Set<VoxelSceneOverlay>();
  private brushPreview: BrushPreviewOverlay | null = null;
  private buildPlate: BuildPlateOverlay | null = null;
  private buildPlateVisible = true;

  private cachedCanvasRect: { left: number; top: number; width: number; height: number } | null =
    null;
  private rectObserver: ResizeObserver | null = null;
  private rectWindowBound = false;

  private shadowDirty = true;
  private lastShadowWorld: VoxelWorld | null = null;
  private lastShadowTick = -1;
  private lastShadowTerrainRev = -1;
  private lastShadowFocusX = Number.NaN;
  private lastShadowFocusY = Number.NaN;
  private lastShadowFocusZ = Number.NaN;
  private lastShadowCamDist = Number.NaN;

  private viewportWidth: number;
  private viewportHeight: number;
  private viewportDpr: number;
  private framedWidth = 0;
  private framedHeight = 0;
  private framedDepth = 0;
  private elapsedSeconds = 0;
  private lastRenderMs = 0;
  private readonly rebuildSyncScratch = {
    maxRebuilds: 48,
    maxTimeMs: 12,
    focusX: 0,
    focusY: 0,
    focusZ: 0,
    focusSyncRadius: 0,
  };

  private fallbackActive = false;
  private fallbackMessage: string | null = null;
  private contextLost = false;
  private disposed = false;

  private readonly onContextLost = (event: Event): void => {
    event.preventDefault();
    this.contextLost = true;
  };

  private readonly onContextRestored = (): void => {
    this.contextLost = false;
    this.shadowDirty = true;
    this.chunkStore?.resetQueue();
  };

  private readonly invalidateCanvasRect = (): void => {
    this.cachedCanvasRect = null;
  };

  constructor(canvas: HTMLCanvasElement, options: VoxelRendererOptions = {}) {
    this.canvas = canvas;
    this.palette = options.palette ?? DEFAULT_MATERIAL_PALETTE;
    this.terrainStyle = options.terrainStyle ?? "smooth";
    this.lightingPreset = options.lightingPreset ?? "daylight";
    this.maxDpr = Math.max(1, options.maxDpr ?? DEFAULT_MAX_DPR);
    if (options.onFallback) {
      this.onFallback = options.onFallback;
    }

    this.viewportWidth = Math.max(1, Math.round(options.width ?? (canvas.clientWidth || 960)));
    this.viewportHeight = Math.max(1, Math.round(options.height ?? (canvas.clientHeight || 600)));
    this.viewportDpr = clamp(options.dpr ?? getDevicePixelRatio(), 1, this.maxDpr);

    const fov = options.fov ?? DEFAULT_FOV;
    this.camera = new THREE.PerspectiveCamera(
      fov,
      this.viewportWidth / this.viewportHeight,
      0.5,
      1200,
    );

    this.initWebGL(options.shadowMapSize ?? DEFAULT_SHADOW_MAP_SIZE);
    this.bindCanvasRectObservers();
    this.frameWorld({
      width: DEFAULT_VOXEL_WORLD_WIDTH,
      height: DEFAULT_VOXEL_WORLD_HEIGHT,
      depth: DEFAULT_VOXEL_WORLD_DEPTH,
    });
    // Clear framed dimensions so the first real world passed to `render()` fits its exact size.
    this.framedWidth = 0;
    this.framedHeight = 0;
    this.framedDepth = 0;
  }

  get isFallback(): boolean {
    return this.fallbackActive;
  }

  get fallbackReason(): string | null {
    return this.fallbackMessage;
  }

  get stats(): VoxelRendererStats {
    const stats: MutableVoxelRendererStats = {
      totalChunks: this.chunkStore?.totalChunks ?? 0,
      activeOpaqueChunks: this.chunkStore?.activeOpaqueChunks ?? 0,
      activeWaterChunks: this.chunkStore?.activeWaterChunks ?? 0,
      lastRebuiltChunks: this.chunkStore?.lastRebuiltChunks ?? 0,
      totalRebuiltChunks: this.chunkStore?.totalRebuiltChunks ?? 0,
      boulderVisible: false,
      activeClodInstances: 0,
      activeEjectaInstances: 0,
      activeDustInstances: 0,
    };
    for (const overlay of this.overlays) {
      overlay.collectStats?.(stats);
    }
    return stats;
  }

  frameWorld(world: WorldDimensions): void {
    const cx = world.width * 0.5;
    const cy = world.height * HERO_CAMERA_FRAMING.targetYRatio;
    const cz = world.depth * 0.5;
    const span = Math.max(world.width, world.depth, world.height);

    const distance = span * HERO_CAMERA_FRAMING.distanceSpanRatio;
    this.setCameraOrbit(HERO_CAMERA_FRAMING.azimuth, HERO_CAMERA_FRAMING.elevation, distance, {
      x: cx,
      y: cy,
      z: cz,
    });
    this.fitSceneToWorld(world);
    this.framedWidth = world.width;
    this.framedHeight = world.height;
    this.framedDepth = world.depth;
  }

  setCameraPose(pose: CameraPose): void {
    this.camera.position.set(pose.position.x, pose.position.y, pose.position.z);
    this.cameraTarget.set(pose.target.x, pose.target.y, pose.target.z);
    if (pose.fov !== undefined && pose.fov > 1 && pose.fov < 175) {
      this.camera.fov = pose.fov;
      this.camera.updateProjectionMatrix();
    }
    this.camera.lookAt(this.cameraTarget);
    this.camera.updateMatrixWorld();
  }

  setCameraOrbit(
    azimuth: number,
    elevation: number,
    distance: number,
    target?: Vec3Like,
    fov?: number,
  ): void {
    if (target) {
      this.cameraTarget.set(target.x, target.y, target.z);
    }
    if (fov !== undefined && fov > 1 && fov < 175 && Math.abs(this.camera.fov - fov) > 1e-4) {
      this.camera.fov = fov;
      this.camera.updateProjectionMatrix();
    }
    const clampedElevation = clamp(elevation, -Math.PI * 0.48, Math.PI * 0.48);
    const clampedDistance = Math.max(2, distance);
    const cosElev = Math.cos(clampedElevation);

    const x = this.cameraTarget.x + Math.sin(azimuth) * cosElev * clampedDistance;
    const y = this.cameraTarget.y + Math.sin(clampedElevation) * clampedDistance;
    const z = this.cameraTarget.z + Math.cos(azimuth) * cosElev * clampedDistance;

    this.camera.position.set(x, y, z);
    this.camera.lookAt(this.cameraTarget);
    this.camera.updateMatrixWorld();
  }

  getCameraPose(): Readonly<{ position: Vec3Like; target: Vec3Like; fov: number }> {
    return {
      position: {
        x: this.camera.position.x,
        y: this.camera.position.y,
        z: this.camera.position.z,
      },
      target: {
        x: this.cameraTarget.x,
        y: this.cameraTarget.y,
        z: this.cameraTarget.z,
      },
      fov: this.camera.fov,
    };
  }

  screenToRay(ndcX: number, ndcY: number, out?: MutableRay3D): Ray3D {
    this.camera.updateMatrixWorld();
    const origin = this.rayOriginScratch.copy(this.camera.position);
    const target = this.rayTargetScratch.set(ndcX, ndcY, 0.5).unproject(this.camera);
    target.sub(origin).normalize();

    if (out) {
      out.origin.x = origin.x;
      out.origin.y = origin.y;
      out.origin.z = origin.z;
      out.direction.x = target.x;
      out.direction.y = target.y;
      out.direction.z = target.z;
      return out;
    }

    return {
      origin: { x: origin.x, y: origin.y, z: origin.z },
      direction: { x: target.x, y: target.y, z: target.z },
    };
  }

  clientToRay(clientX: number, clientY: number, out?: MutableRay3D): Ray3D | null {
    let rect = this.cachedCanvasRect;
    if (!rect) {
      if (typeof this.canvas.getBoundingClientRect !== "function") {
        return null;
      }
      const measured = this.canvas.getBoundingClientRect();
      if (measured.width <= 0 || measured.height <= 0) {
        return null;
      }
      rect = {
        left: measured.left,
        top: measured.top,
        width: measured.width,
        height: measured.height,
      };
      if (this.rectObserver !== null || this.rectWindowBound) {
        this.cachedCanvasRect = rect;
      }
    }
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -(((clientY - rect.top) / rect.height) * 2 - 1);
    return this.screenToRay(ndcX, ndcY, out);
  }

  addOverlay(overlay: VoxelSceneOverlay): void {
    if (this.disposed || this.overlays.has(overlay)) {
      return;
    }
    this.overlays.add(overlay);
    this.shadowDirty = true;
    if (this.sceneContext && overlay.attach) {
      overlay.attach(this.sceneContext);
    }
    overlay.setTerrainStyle?.(this.terrainStyle);
    const sun = this.environment?.getSunDirection(this.sunDirScratch) ?? this.sunDirScratch;
    overlay.setLightingPreset?.(this.lightingPreset, sun);
  }

  removeOverlay(overlay: VoxelSceneOverlay): void {
    if (!this.overlays.delete(overlay)) {
      return;
    }
    this.shadowDirty = true;
    if (overlay === this.brushPreview) {
      this.brushPreview = null;
    }
    if (overlay === this.buildPlate) {
      this.buildPlate = null;
    }
    overlay.dispose();
  }

  getSceneContext(): VoxelSceneContext | null {
    return this.sceneContext;
  }

  setBrushPreview(preview: BrushPreviewState | null): void {
    if (this.disposed) {
      return;
    }
    this.brushPreview?.setPreview(preview);
  }

  setBuildPlateVisible(visible: boolean): void {
    if (this.disposed) {
      return;
    }
    this.buildPlateVisible = visible;
    this.buildPlate?.setVisible(visible);
  }

  getTerrainStyle(): TerrainStyle {
    return this.terrainStyle;
  }

  setTerrainStyle(style: TerrainStyle): void {
    if (this.disposed || this.terrainStyle === style) {
      return;
    }
    this.terrainStyle = style;
    this.shadowDirty = true;
    this.chunkStore?.setTerrainStyle(style);
    for (const overlay of this.overlays) {
      overlay.setTerrainStyle?.(style);
    }
  }

  getLightingPreset(): LightingPresetId {
    return this.lightingPreset;
  }

  setLightingPreset(preset: LightingPresetId): void {
    if (this.disposed || this.lightingPreset === preset) {
      return;
    }
    this.lightingPreset = preset;
    this.shadowDirty = true;
    this.environment?.setLightingPreset(preset);
    this.postProcessing?.setLightingPreset(preset);
    const sun = this.environment?.getSunDirection(this.sunDirScratch) ?? this.sunDirScratch;
    const cfg = this.environment?.getPresetConfig();
    if (cfg) {
      this.chunkStore?.setEnvironmentAtmosphere(sun, cfg.mistRgb, cfg.mistStrength);
    }
    for (const overlay of this.overlays) {
      overlay.setLightingPreset?.(preset, sun);
    }
  }

  resize(width: number, height: number, dpr?: number): void {
    if (this.disposed) {
      return;
    }
    this.cachedCanvasRect = null;
    const safeWidth = Math.max(1, Math.round(width));
    const safeHeight = Math.max(1, Math.round(height));
    const safeDpr = clamp(dpr ?? this.viewportDpr, 1, this.maxDpr);
    if (
      safeWidth === this.viewportWidth &&
      safeHeight === this.viewportHeight &&
      safeDpr === this.viewportDpr
    ) {
      return;
    }

    this.viewportWidth = safeWidth;
    this.viewportHeight = safeHeight;
    this.viewportDpr = safeDpr;

    this.camera.aspect = safeWidth / safeHeight;
    this.camera.updateProjectionMatrix();

    if (this.webglRenderer) {
      this.webglRenderer.setPixelRatio(safeDpr);
      this.webglRenderer.setSize(safeWidth, safeHeight, false);
      this.postProcessing?.resize(safeWidth, safeHeight, safeDpr);
    } else if (this.fallbackActive) {
      this.renderFallbackNotice();
    }
  }

  render(world: VoxelWorld, alpha = 1): void {
    if (this.disposed) {
      return;
    }

    const nowMs = typeof performance !== "undefined" ? performance.now() : 0;
    if (this.lastRenderMs > 0 && nowMs >= this.lastRenderMs) {
      const dtSec = Math.min(0.1, (nowMs - this.lastRenderMs) * 0.001);
      this.elapsedSeconds += dtSec;
    }
    this.lastRenderMs = nowMs;

    if (this.framedWidth === 0) {
      this.frameWorld(world);
    } else if (
      this.framedWidth !== world.width ||
      this.framedHeight !== world.height ||
      this.framedDepth !== world.depth
    ) {
      this.fitSceneToWorld(world);
      this.framedWidth = world.width;
      this.framedHeight = world.height;
      this.framedDepth = world.depth;
    }

    if (this.fallbackActive || this.contextLost || !this.webglRenderer || !this.scene) {
      return;
    }

    const camDist = this.camera.position.distanceTo(this.cameraTarget);
    this.environment?.updateFrame(this.elapsedSeconds, this.camera.position);
    this.environment?.updateShadowFocus(
      this.cameraTarget.x,
      this.cameraTarget.y,
      this.cameraTarget.z,
      camDist,
    );
    const syncOpts = this.rebuildSyncScratch;
    syncOpts.maxRebuilds = world.chunkSize >= 32 ? 48 : 96;
    syncOpts.maxTimeMs = world.chunkSize >= 32 ? 4 : 12;
    syncOpts.focusX = this.cameraTarget.x;
    syncOpts.focusY = this.cameraTarget.y;
    syncOpts.focusZ = this.cameraTarget.z;
    // A vehicle's entire trail used to bypass the rebuild budget on large maps.
    syncOpts.focusSyncRadius =
      world.chunkSize >= 32 ? 0 : Math.max(world.chunkSize * 6, camDist * 1.6);
    this.chunkStore?.sync(world, this.elapsedSeconds, syncOpts);

    const clampedAlpha = clampAlpha(alpha);
    for (const overlay of this.overlays) {
      overlay.update(world, clampedAlpha, this.elapsedSeconds);
    }

    const terrainRev = (world as { terrainRevision?: number }).terrainRevision;
    const revValue = typeof terrainRev === "number" ? terrainRev : -1;
    const focusMoved =
      !Number.isFinite(this.lastShadowFocusX) ||
      Math.abs(this.cameraTarget.x - this.lastShadowFocusX) >= 1 ||
      Math.abs(this.cameraTarget.y - this.lastShadowFocusY) >= 1 ||
      Math.abs(this.cameraTarget.z - this.lastShadowFocusZ) >= 1 ||
      Math.abs(camDist - this.lastShadowCamDist) >= 4;
    if (
      this.shadowDirty ||
      world !== this.lastShadowWorld ||
      world.tick !== this.lastShadowTick ||
      (this.chunkStore?.lastRebuiltChunks ?? 0) > 0 ||
      (revValue >= 0 && revValue !== this.lastShadowTerrainRev) ||
      focusMoved
    ) {
      this.webglRenderer.shadowMap.needsUpdate = true;
      this.shadowDirty = false;
      this.lastShadowWorld = world;
      this.lastShadowTick = world.tick;
      this.lastShadowTerrainRev = revValue;
      this.lastShadowFocusX = this.cameraTarget.x;
      this.lastShadowFocusY = this.cameraTarget.y;
      this.lastShadowFocusZ = this.cameraTarget.z;
      this.lastShadowCamDist = camDist;
    }

    if (this.postProcessing) {
      this.postProcessing.render(this.elapsedSeconds);
    } else {
      this.webglRenderer.render(this.scene, this.camera);
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.unbindCanvasRectObservers();

    for (const overlay of this.overlays) {
      overlay.dispose();
    }
    this.overlays.clear();
    this.brushPreview = null;
    this.buildPlate = null;
    this.lastShadowWorld = null;

    this.chunkStore?.dispose();
    this.chunkStore = null;

    this.postProcessing?.dispose();
    this.postProcessing = null;

    this.environment?.dispose();
    this.environment = null;

    if (typeof this.canvas.removeEventListener === "function") {
      this.canvas.removeEventListener("webglcontextlost", this.onContextLost);
      this.canvas.removeEventListener("webglcontextrestored", this.onContextRestored);
    }

    if (this.webglRenderer) {
      this.webglRenderer.dispose();
      this.webglRenderer = null;
    }

    this.scene?.clear();
    this.scene = null;
    this.sceneContext = null;
  }

  private initWebGL(shadowMapSize: number): void {
    const context = tryAcquireWebGLContext(this.canvas);
    if (!context) {
      this.activateFallback(
        "WebGL2 is unavailable in this browser or environment. Hardware-accelerated WebGL2 is required for 3D terrain rendering.",
      );
      return;
    }

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        context,
        antialias: false,
        alpha: false,
        powerPreference: "high-performance",
      });
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      this.activateFallback(`Failed to initialize 3D WebGL renderer: ${detail}`);
      return;
    }

    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.shadowMap.autoUpdate = false;
    renderer.shadowMap.needsUpdate = true;
    renderer.setPixelRatio(this.viewportDpr);
    renderer.setSize(this.viewportWidth, this.viewportHeight, false);
    this.webglRenderer = renderer;

    if (typeof this.canvas.addEventListener === "function") {
      this.canvas.addEventListener("webglcontextlost", this.onContextLost);
      this.canvas.addEventListener("webglcontextrestored", this.onContextRestored);
    }

    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    overlayRoot.name = "voxel-overlays";
    scene.add(overlayRoot);
    this.scene = scene;
    this.sceneContext = { scene, overlayRoot, camera: this.camera };

    this.environment = new StudioEnvironment(scene, shadowMapSize, renderer, this.lightingPreset);
    this.chunkStore = new VoxelChunkGpuStore(scene, this.palette, this.terrainStyle);
    const sun = this.environment.getSunDirection(this.sunDirScratch);
    const presetCfg = this.environment.getPresetConfig();
    this.chunkStore.setEnvironmentAtmosphere(sun, presetCfg.mistRgb, presetCfg.mistStrength);

    try {
      this.postProcessing = new PostProcessingPipeline(
        renderer,
        scene,
        this.camera,
        this.viewportWidth,
        this.viewportHeight,
        this.viewportDpr,
        this.lightingPreset,
      );
    } catch {
      this.postProcessing = null;
    }

    // Mount all built-in scene overlays through the uniform VoxelSceneOverlay lifecycle.
    const buildPlate = new BuildPlateOverlay(DEFAULT_VOXEL_WORLD_WIDTH, DEFAULT_VOXEL_WORLD_DEPTH);
    buildPlate.setVisible(this.buildPlateVisible);
    this.buildPlate = buildPlate;
    this.addOverlay(buildPlate);
    this.addOverlay(new GroundCoverOverlay());
    this.addOverlay(new AmbientParticlesOverlay());
    this.addOverlay(new BoulderMeshOverlay(this.palette));
    this.addOverlay(new VoxelDebrisOverlay(this.palette));
    const brushPreview = new BrushPreviewOverlay();
    this.brushPreview = brushPreview;
    this.addOverlay(brushPreview);
  }

  private bindCanvasRectObservers(): void {
    if (
      typeof ResizeObserver !== "undefined" &&
      typeof Element !== "undefined" &&
      this.canvas instanceof Element
    ) {
      this.rectObserver = new ResizeObserver(this.invalidateCanvasRect);
      this.rectObserver.observe(this.canvas);
    }
    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
      window.addEventListener("resize", this.invalidateCanvasRect, { passive: true });
      window.addEventListener("scroll", this.invalidateCanvasRect, {
        passive: true,
        capture: true,
      });
      this.rectWindowBound = true;
    }
  }

  private unbindCanvasRectObservers(): void {
    this.cachedCanvasRect = null;
    if (this.rectObserver) {
      this.rectObserver.disconnect();
      this.rectObserver = null;
    }
    if (
      this.rectWindowBound &&
      typeof window !== "undefined" &&
      typeof window.removeEventListener === "function"
    ) {
      window.removeEventListener("resize", this.invalidateCanvasRect);
      window.removeEventListener("scroll", this.invalidateCanvasRect, true);
      this.rectWindowBound = false;
    }
  }

  private fitSceneToWorld(world: WorldDimensions): void {
    const span = Math.max(world.width, world.depth, world.height);
    this.camera.near = clamp(span * 0.01, 0.25, 1.0);
    this.camera.far = Math.max(300, span * 14);
    this.camera.updateProjectionMatrix();

    this.environment?.fitToWorld(world);
    this.shadowDirty = true;
  }

  private activateFallback(reason: string): void {
    this.fallbackActive = true;
    this.fallbackMessage = reason;

    if (this.canvas.dataset) {
      this.canvas.dataset.renderFallback = "true";
    }
    if (typeof this.canvas.setAttribute === "function") {
      this.canvas.setAttribute("aria-label", reason);
    }

    this.renderFallbackNotice();
    this.onFallback?.(reason);
  }

  private renderFallbackNotice(): void {
    renderWebGLFallbackNotice(
      this.canvas,
      this.viewportWidth,
      this.viewportHeight,
      this.viewportDpr,
      this.fallbackMessage ?? "WebGL2 context could not be initialized.",
    );
  }
}
