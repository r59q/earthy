import * as THREE from "three";
import { MATERIALS, MaterialId } from "../sim/materials.ts";
import {
  DEFAULT_VOXEL_WORLD_DEPTH,
  DEFAULT_VOXEL_WORLD_HEIGHT,
  DEFAULT_VOXEL_WORLD_WIDTH,
  type VoxelWorld,
} from "../sim/voxelWorld.ts";
import { BoulderMeshOverlay, clampRenderAlpha } from "./boulderMesh.ts";
import { VoxelDebrisOverlay } from "./debrisInstancer.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import {
  ChunkMeshScratch,
  ChunkRebuildQueue,
  type LayerMeshBuffer,
  meshVoxelChunk,
} from "./voxelMesher.ts";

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

export interface VoxelRendererStats {
  readonly totalChunks: number;
  readonly activeOpaqueChunks: number;
  readonly activeWaterChunks: number;
  readonly lastRebuiltChunks: number;
  readonly totalRebuiltChunks: number;
  readonly boulderVisible: boolean;
  readonly activeClodInstances: number;
  readonly activeEjectaInstances: number;
  readonly activeDustInstances: number;
}

/**
 * Shared Three.js scene hooks exposed to dynamic 3D overlays (such as the 3D boulder,
 * tumbling clods, ejecta sprays, and dust clouds) so they mount into the same lit and
 * shadow-mapped voxel coordinate space (`[0..width, 0..height, 0..depth]`).
 */
export interface VoxelSceneContext {
  readonly scene: THREE.Scene;
  readonly overlayRoot: THREE.Group;
  readonly camera: THREE.PerspectiveCamera;
}

export interface VoxelSceneOverlay {
  attach?(context: VoxelSceneContext): void;
  update(world: VoxelWorld, alpha: number, elapsedSeconds: number): void;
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
  frameWorld(world: Pick<VoxelWorld, "width" | "height" | "depth">): void;
  setCameraPose(pose: CameraPose): void;
  setCameraOrbit(azimuth: number, elevation: number, distance: number, target?: Vec3Like): void;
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
}

interface ChunkGpuSlot {
  readonly mesh: THREE.Mesh;
  readonly geometry: THREE.BufferGeometry;
  positionAttr: THREE.BufferAttribute;
  normalAttr: THREE.BufferAttribute;
  colorAttr: THREE.BufferAttribute;
  uvAttr: THREE.BufferAttribute | null;
  indexAttr: THREE.BufferAttribute;
  vertexCapacity: number;
  indexCapacity: number;
}

const BACKDROP_HEX = 0x1a2230;
const GROUND_HEX = 0x242e3e;
const BUILD_PLATE_BORDER_HEX = 0x6f84a0;
const BUILD_PLATE_GRID_HEX = 0x4d5e75;
const ERASE_PREVIEW_HEX = 0xe86a58;
const KEY_SUN_HEX = 0xfff3de;
const SKY_FILL_HEX = 0xc4ddf8;
const GROUND_BOUNCE_HEX = 0x66503e;
const RIM_LIGHT_HEX = 0x94bce8;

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

const SQRT3_HALF = Math.sqrt(3) * 0.5;
const INITIAL_SLOT_VERTICES = 256;
const INITIAL_SLOT_INDICES = 384;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function nextCapacity(current: number, required: number): number {
  let cap = Math.max(current, 64);
  while (cap < required) {
    cap *= 2;
  }
  return cap;
}

/**
 * Generate a seamless deterministic periodic tangent-space normal map (`64x64`) for subtle
 * animated water surface ripples without requiring DOM image assets or an offscreen canvas.
 */
function createWaterNormalTexture(size = 64): THREE.DataTexture {
  const heights = new Float32Array(size * size);
  const twoPi = Math.PI * 2;

  for (let y = 0; y < size; y += 1) {
    const v = (y / size) * twoPi;
    for (let x = 0; x < size; x += 1) {
      const u = (x / size) * twoPi;
      const h =
        Math.sin(u * 2 + v * 1) * 0.35 +
        Math.cos(u * 1 - v * 3) * 0.28 +
        Math.sin(u * 4 + v * 3 + 0.9) * 0.16 +
        Math.cos(u * 3 + v * 5 - 1.2) * 0.12 +
        Math.sin(u * 6 - v * 2 + 2.1) * 0.09;
      heights[y * size + x] = h;
    }
  }

  const data = new Uint8Array(size * size * 4);
  const slopeStrength = 0.42;

  for (let y = 0; y < size; y += 1) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x += 1) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const dhdu = ((heights[y * size + xp] ?? 0) - (heights[y * size + xm] ?? 0)) * slopeStrength;
      const dhdv = ((heights[yp * size + x] ?? 0) - (heights[ym * size + x] ?? 0)) * slopeStrength;

      const nx = -dhdu;
      const ny = -dhdv;
      const nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);

      const off = (y * size + x) * 4;
      data[off] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      data[off + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      data[off + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      data[off + 3] = 255;
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

function tryAcquireWebGLContext(canvas: HTMLCanvasElement): WebGL2RenderingContext | null {
  if (typeof canvas.getContext !== "function") {
    return null;
  }
  const attrs: WebGLContextAttributes = {
    alpha: false,
    antialias: true,
    depth: true,
    stencil: false,
    powerPreference: "high-performance",
  };
  try {
    const gl2 = canvas.getContext("webgl2", attrs);
    if (gl2) {
      return gl2;
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Real-time Three.js 3D voxel terrain renderer with chunked hidden-face-culled meshing,
 * 4-corner per-vertex ambient occlusion, directional sunlight with grounded PCF shadows,
 * matte soil/stone shading, translucent shimmering water, and clean WebGL fallback/disposal.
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

  private readonly rebuildQueue = new ChunkRebuildQueue();
  private scratch = new ChunkMeshScratch(8);
  private currentChunkSize = 8;

  private webglRenderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private terrainGroup: THREE.Group | null = null;
  private waterGroup: THREE.Group | null = null;
  private sceneContext: VoxelSceneContext | null = null;

  private keyLight: THREE.DirectionalLight | null = null;
  private rimLight: THREE.DirectionalLight | null = null;
  private hemiLight: THREE.HemisphereLight | null = null;
  private fog: THREE.Fog | null = null;

  private groundMesh: THREE.Mesh | null = null;
  private groundGeometry: THREE.PlaneGeometry | null = null;
  private groundMaterial: THREE.MeshStandardMaterial | null = null;

  private buildPlateBorder: THREE.LineSegments | null = null;
  private buildPlateBorderGeometry: THREE.BufferGeometry | null = null;
  private buildPlateBorderMaterial: THREE.LineBasicMaterial | null = null;
  private buildPlateGrid: THREE.LineSegments | null = null;
  private buildPlateGridGeometry: THREE.BufferGeometry | null = null;
  private buildPlateGridMaterial: THREE.LineBasicMaterial | null = null;
  private buildPlateKey = "";

  private brushPreviewGroup: THREE.Group | null = null;
  private brushPreviewFillGeo: THREE.BufferGeometry | null = null;
  private brushPreviewFillMat: THREE.MeshBasicMaterial | null = null;
  private brushPreviewWireGeo: THREE.BufferGeometry | null = null;
  private brushPreviewWireMat: THREE.LineBasicMaterial | null = null;
  private brushPreviewMaterialId: MaterialId | null = null;

  private terrainMaterial: THREE.MeshStandardMaterial | null = null;
  private waterMaterial: THREE.MeshPhysicalMaterial | null = null;
  private waterNormalMap: THREE.DataTexture | null = null;

  private opaqueSlots: (ChunkGpuSlot | null)[] = [];
  private waterSlots: (ChunkGpuSlot | null)[] = [];
  private chunkLayoutKey = "";
  private activeOpaqueCount = 0;
  private activeWaterCount = 0;

  private readonly overlays = new Set<VoxelSceneOverlay>();
  private boulderOverlay: BoulderMeshOverlay | null = null;
  private debrisOverlay: VoxelDebrisOverlay | null = null;

  private viewportWidth: number;
  private viewportHeight: number;
  private viewportDpr: number;
  private framedWorldKey = "";
  private activeWorld: VoxelWorld | null = null;
  private elapsedSeconds = 0;
  private lastRenderMs = 0;

  private fallbackActive = false;
  private fallbackMessage: string | null = null;
  private contextLost = false;
  private disposed = false;

  private readonly rebuildChunkCallback = (
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
  ): void => {
    const world = this.activeWorld;
    if (!world) {
      return;
    }
    meshVoxelChunk(world, cx, cy, cz, this.scratch, this.palette);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.opaque, false);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.water, true);
  };

  private readonly onContextLost = (event: Event): void => {
    event.preventDefault();
    this.contextLost = true;
  };

  private readonly onContextRestored = (): void => {
    this.contextLost = false;
    this.rebuildQueue.reset();
  };

  constructor(canvas: HTMLCanvasElement, options: VoxelRendererOptions = {}) {
    this.canvas = canvas;
    this.palette = options.palette ?? DEFAULT_MATERIAL_PALETTE;
    this.maxDpr = Math.max(1, options.maxDpr ?? DEFAULT_MAX_DPR);
    if (options.onFallback) {
      this.onFallback = options.onFallback;
    }

    const defaultDpr =
      typeof window !== "undefined" && typeof window.devicePixelRatio === "number"
        ? window.devicePixelRatio
        : 1;
    this.viewportWidth = Math.max(1, Math.round(options.width ?? (canvas.clientWidth || 960)));
    this.viewportHeight = Math.max(1, Math.round(options.height ?? (canvas.clientHeight || 600)));
    this.viewportDpr = clamp(options.dpr ?? defaultDpr, 1, this.maxDpr);

    const fov = options.fov ?? DEFAULT_FOV;
    this.camera = new THREE.PerspectiveCamera(
      fov,
      this.viewportWidth / this.viewportHeight,
      0.5,
      1200,
    );

    this.frameWorld({
      width: DEFAULT_VOXEL_WORLD_WIDTH,
      height: DEFAULT_VOXEL_WORLD_HEIGHT,
      depth: DEFAULT_VOXEL_WORLD_DEPTH,
    });
    // Reset key so the first real world passed to `render()` frames and fits shadows to its exact size.
    this.framedWorldKey = "";

    this.initWebGL(options.shadowMapSize ?? DEFAULT_SHADOW_MAP_SIZE);
  }

  get isFallback(): boolean {
    return this.fallbackActive;
  }

  get fallbackReason(): string | null {
    return this.fallbackMessage;
  }

  get stats(): VoxelRendererStats {
    return {
      totalChunks: this.opaqueSlots.length,
      activeOpaqueChunks: this.activeOpaqueCount,
      activeWaterChunks: this.activeWaterCount,
      lastRebuiltChunks: this.rebuildQueue.lastRebuiltCount,
      totalRebuiltChunks: this.rebuildQueue.totalRebuiltCount,
      boulderVisible: this.boulderOverlay?.isVisible ?? false,
      activeClodInstances: this.debrisOverlay?.activeClodInstances ?? 0,
      activeEjectaInstances: this.debrisOverlay?.activeEjectaInstances ?? 0,
      activeDustInstances: this.debrisOverlay?.activeDustInstances ?? 0,
    };
  }

  frameWorld(world: Pick<VoxelWorld, "width" | "height" | "depth">): void {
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
    this.framedWorldKey = `${world.width}x${world.height}x${world.depth}`;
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

  setCameraOrbit(azimuth: number, elevation: number, distance: number, target?: Vec3Like): void {
    if (target) {
      this.cameraTarget.set(target.x, target.y, target.z);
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
    if (typeof this.canvas.getBoundingClientRect !== "function") {
      return null;
    }
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return null;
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
    if (this.sceneContext && overlay.attach) {
      overlay.attach(this.sceneContext);
    }
  }

  removeOverlay(overlay: VoxelSceneOverlay): void {
    if (!this.overlays.delete(overlay)) {
      return;
    }
    overlay.dispose();
  }

  getSceneContext(): VoxelSceneContext | null {
    return this.sceneContext;
  }

  setBrushPreview(preview: BrushPreviewState | null): void {
    if (this.disposed || !this.brushPreviewGroup) {
      return;
    }
    if (!preview) {
      this.brushPreviewGroup.visible = false;
      return;
    }

    this.brushPreviewGroup.visible = true;
    this.brushPreviewGroup.position.set(preview.x + 0.5, preview.y + 0.5, preview.z + 0.5);
    const scale = Math.max(0.65, preview.radius + 0.45);
    this.brushPreviewGroup.scale.setScalar(scale);

    if (this.brushPreviewMaterialId !== preview.material) {
      this.brushPreviewMaterialId = preview.material;
      const colorHex =
        preview.material === MaterialId.Empty
          ? ERASE_PREVIEW_HEX
          : MATERIALS[preview.material].swatch;
      this.brushPreviewFillMat?.color.set(colorHex);
      this.brushPreviewWireMat?.color.set(colorHex);
    }
  }

  resize(width: number, height: number, dpr?: number): void {
    if (this.disposed) {
      return;
    }
    const safeWidth = Math.max(1, Math.round(width));
    const safeHeight = Math.max(1, Math.round(height));
    const safeDpr = clamp(dpr ?? this.viewportDpr, 1, this.maxDpr);

    this.viewportWidth = safeWidth;
    this.viewportHeight = safeHeight;
    this.viewportDpr = safeDpr;

    this.camera.aspect = safeWidth / safeHeight;
    this.camera.updateProjectionMatrix();

    if (this.webglRenderer) {
      this.webglRenderer.setPixelRatio(safeDpr);
      this.webglRenderer.setSize(safeWidth, safeHeight, false);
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

    const worldKey = `${world.width}x${world.height}x${world.depth}`;
    if (this.framedWorldKey === "") {
      this.frameWorld(world);
    } else if (this.framedWorldKey !== worldKey) {
      this.fitSceneToWorld(world);
      this.framedWorldKey = worldKey;
    }

    if (this.fallbackActive || this.contextLost || !this.webglRenderer || !this.scene) {
      return;
    }

    this.ensureWorldChunkStorage(world);
    this.activeWorld = world;
    this.rebuildQueue.sync(world, this.rebuildChunkCallback);
    this.activeWorld = null;

    if (this.waterNormalMap) {
      this.waterNormalMap.offset.set(
        (this.elapsedSeconds * 0.032) % 1,
        (this.elapsedSeconds * 0.021) % 1,
      );
    }

    const clampedAlpha = clampRenderAlpha(alpha);
    this.boulderOverlay?.update(world, clampedAlpha, this.elapsedSeconds);
    this.debrisOverlay?.update(world, clampedAlpha, this.elapsedSeconds);

    for (const overlay of this.overlays) {
      overlay.update(world, clampedAlpha, this.elapsedSeconds);
    }

    this.webglRenderer.render(this.scene, this.camera);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    if (this.boulderOverlay) {
      this.boulderOverlay.dispose();
      this.boulderOverlay = null;
    }
    if (this.debrisOverlay) {
      this.debrisOverlay.dispose();
      this.debrisOverlay = null;
    }

    for (const overlay of this.overlays) {
      overlay.dispose();
    }
    this.overlays.clear();

    this.disposeChunkSlots();

    if (this.groundGeometry) {
      this.groundGeometry.dispose();
      this.groundGeometry = null;
    }
    if (this.groundMaterial) {
      this.groundMaterial.dispose();
      this.groundMaterial = null;
    }
    this.groundMesh = null;

    this.disposeBuildPlate();

    if (this.brushPreviewGroup) {
      this.scene?.remove(this.brushPreviewGroup);
      this.brushPreviewGroup = null;
    }
    if (this.brushPreviewFillGeo) {
      this.brushPreviewFillGeo.dispose();
      this.brushPreviewFillGeo = null;
    }
    if (this.brushPreviewFillMat) {
      this.brushPreviewFillMat.dispose();
      this.brushPreviewFillMat = null;
    }
    if (this.brushPreviewWireGeo) {
      this.brushPreviewWireGeo.dispose();
      this.brushPreviewWireGeo = null;
    }
    if (this.brushPreviewWireMat) {
      this.brushPreviewWireMat.dispose();
      this.brushPreviewWireMat = null;
    }
    this.brushPreviewMaterialId = null;

    if (this.terrainMaterial) {
      this.terrainMaterial.dispose();
      this.terrainMaterial = null;
    }
    if (this.waterMaterial) {
      this.waterMaterial.dispose();
      this.waterMaterial = null;
    }
    if (this.waterNormalMap) {
      this.waterNormalMap.dispose();
      this.waterNormalMap = null;
    }

    if (this.keyLight) {
      this.keyLight.shadow.map?.dispose();
      this.keyLight.dispose();
      this.keyLight = null;
    }
    if (this.rimLight) {
      this.rimLight.dispose();
      this.rimLight = null;
    }
    if (this.hemiLight) {
      this.hemiLight.dispose();
      this.hemiLight = null;
    }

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
    this.terrainGroup = null;
    this.waterGroup = null;
    this.sceneContext = null;
    this.fog = null;
    this.rebuildQueue.reset();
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
        antialias: true,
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
    renderer.setPixelRatio(this.viewportDpr);
    renderer.setSize(this.viewportWidth, this.viewportHeight, false);
    this.webglRenderer = renderer;

    if (typeof this.canvas.addEventListener === "function") {
      this.canvas.addEventListener("webglcontextlost", this.onContextLost);
      this.canvas.addEventListener("webglcontextrestored", this.onContextRestored);
    }

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BACKDROP_HEX);
    const fog = new THREE.Fog(BACKDROP_HEX, 180, 440);
    scene.fog = fog;
    this.scene = scene;
    this.fog = fog;

    const terrainGroup = new THREE.Group();
    terrainGroup.name = "voxel-terrain";
    const waterGroup = new THREE.Group();
    waterGroup.name = "voxel-water";
    const overlayRoot = new THREE.Group();
    overlayRoot.name = "voxel-overlays";
    scene.add(terrainGroup, waterGroup, overlayRoot);
    this.terrainGroup = terrainGroup;
    this.waterGroup = waterGroup;
    this.sceneContext = { scene, overlayRoot, camera: this.camera };

    // Grounded matte studio floor catching directional shadows and dissolving into atmospheric fog.
    const groundGeometry = new THREE.PlaneGeometry(1, 1);
    groundGeometry.rotateX(-Math.PI * 0.5);
    const groundMaterial = new THREE.MeshStandardMaterial({
      color: GROUND_HEX,
      roughness: 0.96,
      metalness: 0.0,
    });
    const groundMesh = new THREE.Mesh(groundGeometry, groundMaterial);
    groundMesh.name = "studio-ground";
    groundMesh.receiveShadow = true;
    groundMesh.castShadow = false;
    scene.add(groundMesh);
    this.groundGeometry = groundGeometry;
    this.groundMaterial = groundMaterial;
    this.groundMesh = groundMesh;

    // Three-point sculptural sunlight rig: warm cross-key sun, daylight sky/soil hemisphere, cool rim.
    const hemiLight = new THREE.HemisphereLight(SKY_FILL_HEX, GROUND_BOUNCE_HEX, 0.88);
    scene.add(hemiLight);
    this.hemiLight = hemiLight;

    const keyLight = new THREE.DirectionalLight(KEY_SUN_HEX, 2.45);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    keyLight.shadow.bias = -0.0004;
    keyLight.shadow.normalBias = 0.045;
    keyLight.shadow.radius = 2.5;
    scene.add(keyLight);
    scene.add(keyLight.target);
    this.keyLight = keyLight;

    const rimLight = new THREE.DirectionalLight(RIM_LIGHT_HEX, 0.46);
    scene.add(rimLight);
    scene.add(rimLight.target);
    this.rimLight = rimLight;

    // Distinct matte soil/stone material vs. glossy translucent rippling water material.
    this.terrainMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.91,
      metalness: 0.0,
    });

    this.waterNormalMap = createWaterNormalTexture(64);
    this.waterMaterial = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      roughness: 0.08,
      metalness: 0.04,
      clearcoat: 0.9,
      clearcoatRoughness: 0.06,
      depthWrite: false,
      normalMap: this.waterNormalMap,
      normalScale: new THREE.Vector2(0.2, 0.2),
    });

    const boulderOverlay = new BoulderMeshOverlay(this.palette);
    boulderOverlay.attach(this.sceneContext);
    this.boulderOverlay = boulderOverlay;

    const debrisOverlay = new VoxelDebrisOverlay(this.palette);
    debrisOverlay.attach(this.sceneContext);
    this.debrisOverlay = debrisOverlay;

    // Lightweight translucent 3D brush preview sphere + wireframe shell (hidden until pointer hover).
    const brushGroup = new THREE.Group();
    brushGroup.name = "brush-preview";
    brushGroup.visible = false;
    brushGroup.renderOrder = 4;

    const brushFillGeo = new THREE.IcosahedronGeometry(1, 2);
    const brushFillMat = new THREE.MeshBasicMaterial({
      color: MATERIALS[MaterialId.Sand].swatch,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    });
    const brushFillMesh = new THREE.Mesh(brushFillGeo, brushFillMat);
    brushFillMesh.renderOrder = 4;

    const brushWireBase = new THREE.IcosahedronGeometry(1, 1);
    const brushWireGeo = new THREE.WireframeGeometry(brushWireBase);
    brushWireBase.dispose();
    const brushWireMat = new THREE.LineBasicMaterial({
      color: MATERIALS[MaterialId.Sand].swatch,
      transparent: true,
      opacity: 0.62,
      depthWrite: false,
    });
    const brushWireLines = new THREE.LineSegments(brushWireGeo, brushWireMat);
    brushWireLines.renderOrder = 5;

    brushGroup.add(brushFillMesh, brushWireLines);
    scene.add(brushGroup);
    this.brushPreviewGroup = brushGroup;
    this.brushPreviewFillGeo = brushFillGeo;
    this.brushPreviewFillMat = brushFillMat;
    this.brushPreviewWireGeo = brushWireGeo;
    this.brushPreviewWireMat = brushWireMat;

    this.fitSceneToWorld({
      width: DEFAULT_VOXEL_WORLD_WIDTH,
      height: DEFAULT_VOXEL_WORLD_HEIGHT,
      depth: DEFAULT_VOXEL_WORLD_DEPTH,
    });
  }

  private fitSceneToWorld(world: Pick<VoxelWorld, "width" | "height" | "depth">): void {
    const cx = world.width * 0.5;
    const cy = world.height * 0.28;
    const cz = world.depth * 0.5;
    const span = Math.max(world.width, world.depth, world.height);

    this.camera.near = clamp(span * 0.01, 0.25, 1.0);
    this.camera.far = Math.max(300, span * 14);
    this.camera.updateProjectionMatrix();

    if (this.fog) {
      this.fog.near = span * 2.4;
      this.fog.far = span * 6.2;
    }

    if (this.groundMesh) {
      const floorSpan = span * 14;
      this.groundMesh.position.set(cx, -0.02, cz);
      this.groundMesh.scale.set(floorSpan, 1, floorSpan);
    }

    this.rebuildBuildPlate(world.width, world.depth);

    if (this.keyLight) {
      // Cross-lit from front-left-high relative to the front-right hero camera so strata walls
      // and craters catch strong directional relief and cast grounded shadows to the back-right.
      this.keyLight.position.set(cx - span * 0.65, cy + span * 1.18, cz + span * 0.72);
      this.keyLight.target.position.set(cx, cy * 0.8, cz);
      this.keyLight.target.updateMatrixWorld();

      const halfExtent = span * 0.88;
      const shadowCam = this.keyLight.shadow.camera;
      shadowCam.left = -halfExtent;
      shadowCam.right = halfExtent;
      shadowCam.top = halfExtent;
      shadowCam.bottom = -halfExtent;
      shadowCam.near = span * 0.12;
      shadowCam.far = span * 3.8;
      shadowCam.updateProjectionMatrix();
    }

    if (this.rimLight) {
      this.rimLight.position.set(cx + span * 0.85, cy + span * 0.55, cz - span * 0.8);
      this.rimLight.target.position.set(cx, cy, cz);
      this.rimLight.target.updateMatrixWorld();
    }
  }

  private rebuildBuildPlate(width: number, depth: number): void {
    if (!this.scene) {
      return;
    }
    const key = `${width}x${depth}`;
    if (this.buildPlateKey === key && this.buildPlateBorder && this.buildPlateGrid) {
      return;
    }
    this.disposeBuildPlate();
    this.buildPlateKey = key;

    // Outer perimeter border framing the [0..width] x [0..depth] buildable voxel footprint.
    const yBorder = 0.02;
    const borderPositions = new Float32Array([
      0,
      yBorder,
      0,
      width,
      yBorder,
      0,
      width,
      yBorder,
      0,
      width,
      yBorder,
      depth,
      width,
      yBorder,
      depth,
      0,
      yBorder,
      depth,
      0,
      yBorder,
      depth,
      0,
      yBorder,
      0,
    ]);
    const borderGeo = new THREE.BufferGeometry();
    borderGeo.setAttribute("position", new THREE.BufferAttribute(borderPositions, 3));
    const borderMat = new THREE.LineBasicMaterial({
      color: BUILD_PLATE_BORDER_HEX,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    const borderLines = new THREE.LineSegments(borderGeo, borderMat);
    borderLines.name = "build-plate-border";
    this.scene.add(borderLines);
    this.buildPlateBorder = borderLines;
    this.buildPlateBorderGeometry = borderGeo;
    this.buildPlateBorderMaterial = borderMat;

    // Subtle interior 8-voxel grid lines revealed on Clear (C) or bedrock excavations.
    const step = 8;
    const yGrid = 0.012;
    const gridCoords: number[] = [];
    for (let x = step; x < width; x += step) {
      gridCoords.push(x, yGrid, 0, x, yGrid, depth);
    }
    for (let z = step; z < depth; z += step) {
      gridCoords.push(0, yGrid, z, width, yGrid, z);
    }
    if (gridCoords.length > 0) {
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(gridCoords), 3));
      const gridMat = new THREE.LineBasicMaterial({
        color: BUILD_PLATE_GRID_HEX,
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });
      const gridLines = new THREE.LineSegments(gridGeo, gridMat);
      gridLines.name = "build-plate-grid";
      this.scene.add(gridLines);
      this.buildPlateGrid = gridLines;
      this.buildPlateGridGeometry = gridGeo;
      this.buildPlateGridMaterial = gridMat;
    }
  }

  private disposeBuildPlate(): void {
    if (this.buildPlateBorder) {
      this.scene?.remove(this.buildPlateBorder);
      this.buildPlateBorder = null;
    }
    if (this.buildPlateBorderGeometry) {
      this.buildPlateBorderGeometry.dispose();
      this.buildPlateBorderGeometry = null;
    }
    if (this.buildPlateBorderMaterial) {
      this.buildPlateBorderMaterial.dispose();
      this.buildPlateBorderMaterial = null;
    }
    if (this.buildPlateGrid) {
      this.scene?.remove(this.buildPlateGrid);
      this.buildPlateGrid = null;
    }
    if (this.buildPlateGridGeometry) {
      this.buildPlateGridGeometry.dispose();
      this.buildPlateGridGeometry = null;
    }
    if (this.buildPlateGridMaterial) {
      this.buildPlateGridMaterial.dispose();
      this.buildPlateGridMaterial = null;
    }
    this.buildPlateKey = "";
  }

  private ensureWorldChunkStorage(world: VoxelWorld): void {
    const layoutKey = `${world.chunksX}x${world.chunksY}x${world.chunksZ}@${world.chunkSize}`;
    if (this.currentChunkSize !== world.chunkSize) {
      this.currentChunkSize = world.chunkSize;
      this.scratch = new ChunkMeshScratch(world.chunkSize);
    }

    if (this.chunkLayoutKey !== layoutKey || this.opaqueSlots.length !== world.chunkCount) {
      this.disposeChunkSlots();
      this.chunkLayoutKey = layoutKey;
      this.opaqueSlots = new Array<ChunkGpuSlot | null>(world.chunkCount).fill(null);
      this.waterSlots = new Array<ChunkGpuSlot | null>(world.chunkCount).fill(null);
      this.activeOpaqueCount = 0;
      this.activeWaterCount = 0;
    }
  }

  private uploadChunkLayer(
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
    layer: LayerMeshBuffer,
    isWater: boolean,
  ): void {
    const slots = isWater ? this.waterSlots : this.opaqueSlots;
    const existing = slots[chunkIndex] ?? null;

    if (layer.indexCount === 0) {
      if (existing?.mesh.visible) {
        existing.mesh.visible = false;
        existing.geometry.setDrawRange(0, 0);
        if (isWater) {
          this.activeWaterCount -= 1;
        } else {
          this.activeOpaqueCount -= 1;
        }
      }
      return;
    }

    const slot = existing ?? this.createChunkSlot(cx, cy, cz, chunkIndex, layer, isWater);
    if (!slot) {
      return;
    }

    const vertCount = layer.vertexCount;
    const idxCount = layer.indexCount;
    const posFloats = vertCount * 3;
    const uvFloats = vertCount * 2;

    if (vertCount > slot.vertexCapacity) {
      const nextVertCap = nextCapacity(slot.vertexCapacity, vertCount);
      slot.vertexCapacity = nextVertCap;

      slot.positionAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.normalAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.colorAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.positionAttr.setUsage(THREE.DynamicDrawUsage);
      slot.normalAttr.setUsage(THREE.DynamicDrawUsage);
      slot.colorAttr.setUsage(THREE.DynamicDrawUsage);

      slot.geometry.setAttribute("position", slot.positionAttr);
      slot.geometry.setAttribute("normal", slot.normalAttr);
      slot.geometry.setAttribute("color", slot.colorAttr);

      if (isWater) {
        slot.uvAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 2), 2);
        slot.uvAttr.setUsage(THREE.DynamicDrawUsage);
        slot.geometry.setAttribute("uv", slot.uvAttr);
      }
    }

    if (idxCount > slot.indexCapacity) {
      const nextIdxCap = nextCapacity(slot.indexCapacity, idxCount);
      slot.indexCapacity = nextIdxCap;
      slot.indexAttr = new THREE.BufferAttribute(new Uint32Array(nextIdxCap), 1);
      slot.indexAttr.setUsage(THREE.DynamicDrawUsage);
      slot.geometry.setIndex(slot.indexAttr);
    }

    (slot.positionAttr.array as Float32Array).set(layer.positions.subarray(0, posFloats));
    slot.positionAttr.clearUpdateRanges();
    slot.positionAttr.addUpdateRange(0, posFloats);
    slot.positionAttr.needsUpdate = true;

    (slot.normalAttr.array as Float32Array).set(layer.normals.subarray(0, posFloats));
    slot.normalAttr.clearUpdateRanges();
    slot.normalAttr.addUpdateRange(0, posFloats);
    slot.normalAttr.needsUpdate = true;

    (slot.colorAttr.array as Float32Array).set(layer.colors.subarray(0, posFloats));
    slot.colorAttr.clearUpdateRanges();
    slot.colorAttr.addUpdateRange(0, posFloats);
    slot.colorAttr.needsUpdate = true;

    if (isWater && slot.uvAttr && layer.uvs) {
      (slot.uvAttr.array as Float32Array).set(layer.uvs.subarray(0, uvFloats));
      slot.uvAttr.clearUpdateRanges();
      slot.uvAttr.addUpdateRange(0, uvFloats);
      slot.uvAttr.needsUpdate = true;
    }

    (slot.indexAttr.array as Uint32Array).set(layer.indices.subarray(0, idxCount));
    slot.indexAttr.clearUpdateRanges();
    slot.indexAttr.addUpdateRange(0, idxCount);
    slot.indexAttr.needsUpdate = true;

    slot.geometry.setDrawRange(0, idxCount);

    if (!slot.mesh.visible) {
      slot.mesh.visible = true;
      if (isWater) {
        this.activeWaterCount += 1;
      } else {
        this.activeOpaqueCount += 1;
      }
    }
  }

  private createChunkSlot(
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
    layer: LayerMeshBuffer,
    isWater: boolean,
  ): ChunkGpuSlot | null {
    const group = isWater ? this.waterGroup : this.terrainGroup;
    const material = isWater ? this.waterMaterial : this.terrainMaterial;
    if (!group || !material) {
      return null;
    }

    const vertexCapacity = nextCapacity(INITIAL_SLOT_VERTICES, layer.vertexCount);
    const indexCapacity = nextCapacity(INITIAL_SLOT_INDICES, layer.indexCount);

    const geometry = new THREE.BufferGeometry();
    const positionAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const normalAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const colorAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const indexAttr = new THREE.BufferAttribute(new Uint32Array(indexCapacity), 1);

    positionAttr.setUsage(THREE.DynamicDrawUsage);
    normalAttr.setUsage(THREE.DynamicDrawUsage);
    colorAttr.setUsage(THREE.DynamicDrawUsage);
    indexAttr.setUsage(THREE.DynamicDrawUsage);

    geometry.setAttribute("position", positionAttr);
    geometry.setAttribute("normal", normalAttr);
    geometry.setAttribute("color", colorAttr);
    geometry.setIndex(indexAttr);

    let uvAttr: THREE.BufferAttribute | null = null;
    if (isWater) {
      uvAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 2), 2);
      uvAttr.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("uv", uvAttr);
    }

    // Precompute exact chunk bounding sphere once so frustum culling needs no per-edit bounds scan.
    const cs = this.currentChunkSize;
    const half = cs * 0.5;
    geometry.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(cx * cs + half, cy * cs + half, cz * cs + half),
      cs * SQRT3_HALF + 0.1,
    );

    const mesh = new THREE.Mesh(geometry, material);
    mesh.visible = false;
    mesh.castShadow = !isWater;
    mesh.receiveShadow = true;
    mesh.renderOrder = isWater ? 1 : 0;
    group.add(mesh);

    const slot: ChunkGpuSlot = {
      mesh,
      geometry,
      positionAttr,
      normalAttr,
      colorAttr,
      uvAttr,
      indexAttr,
      vertexCapacity,
      indexCapacity,
    };

    if (isWater) {
      this.waterSlots[chunkIndex] = slot;
    } else {
      this.opaqueSlots[chunkIndex] = slot;
    }

    return slot;
  }

  private disposeChunkSlots(): void {
    for (let i = 0; i < this.opaqueSlots.length; i += 1) {
      const slot = this.opaqueSlots[i];
      if (slot) {
        this.terrainGroup?.remove(slot.mesh);
        slot.geometry.dispose();
      }
    }
    for (let i = 0; i < this.waterSlots.length; i += 1) {
      const slot = this.waterSlots[i];
      if (slot) {
        this.waterGroup?.remove(slot.mesh);
        slot.geometry.dispose();
      }
    }
    this.opaqueSlots = [];
    this.waterSlots = [];
    this.chunkLayoutKey = "";
    this.activeOpaqueCount = 0;
    this.activeWaterCount = 0;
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
    if (typeof this.canvas.getContext !== "function") {
      return;
    }
    const width = Math.max(1, Math.round(this.viewportWidth * this.viewportDpr));
    const height = Math.max(1, Math.round(this.viewportHeight * this.viewportDpr));
    this.canvas.width = width;
    this.canvas.height = height;

    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = this.canvas.getContext("2d");
    } catch {
      ctx = null;
    }
    if (!ctx) {
      return;
    }

    ctx.fillStyle = "#161d27";
    ctx.fillRect(0, 0, width, height);

    ctx.fillStyle = "#e6edf3";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const scale = this.viewportDpr;
    ctx.font = `600 ${Math.round(18 * scale)}px system-ui, -apple-system, sans-serif`;
    ctx.fillText("3D WebGL Renderer Unavailable", width * 0.5, height * 0.5 - 16 * scale);

    ctx.fillStyle = "#9aa7b8";
    ctx.font = `400 ${Math.round(13 * scale)}px system-ui, -apple-system, sans-serif`;
    ctx.fillText(
      this.fallbackMessage ?? "WebGL2 context could not be initialized.",
      width * 0.5,
      height * 0.5 + 14 * scale,
      Math.max(120, width - 48 * scale),
    );
  }
}
