import {
  HERO_CAMERA_FRAMING,
  type Vec3Like,
  type VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";

export interface WorldDimensions {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
}

export interface OrbitCameraState {
  readonly azimuth: number;
  readonly elevation: number;
  readonly distance: number;
  readonly target: Vec3Like;
}

export interface OrbitCameraPreset {
  readonly homeAzimuth: number;
  readonly homeElevation: number;
  readonly homeDistance: number;
  readonly homeTarget: Vec3Like;
  readonly minDistance: number;
  readonly maxDistance: number;
}

export interface OrbitCameraOptions {
  /** Horizontal and vertical orbit sensitivity in radians per CSS pixel. */
  rotateSpeed?: number;
  /** Exponential zoom sensitivity per normalized wheel pixel. */
  zoomSpeed?: number;
  /** Exponential damping rate in 1/seconds (higher = snappier). */
  dampingRate?: number;
  /** Minimum elevation angle in radians above the horizon. */
  minElevation?: number;
  /** Maximum elevation angle in radians (just under straight overhead). */
  maxElevation?: number;
}

const DEFAULT_HERO_AZIMUTH: number = HERO_CAMERA_FRAMING.azimuth;
const DEFAULT_HERO_ELEVATION: number = HERO_CAMERA_FRAMING.elevation;
const DEFAULT_ROTATE_SPEED = 0.0065;
const DEFAULT_ZOOM_SPEED = 0.0014;
const DEFAULT_DAMPING_RATE = 14;
const DEFAULT_MIN_ELEVATION = 0.04;
const DEFAULT_MAX_ELEVATION = Math.PI * 0.48;
const MAX_WHEEL_DELTA = 240;
const SETTLE_EPSILON = 1e-4;
const TWO_PI = Math.PI * 2;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function nearestEquivalentAngle(current: number, target: number): number {
  let diff = (target - current) % TWO_PI;
  if (diff > Math.PI) {
    diff -= TWO_PI;
  } else if (diff < -Math.PI) {
    diff += TWO_PI;
  }
  return current + diff;
}

/** Build the default 3/4 hero diorama camera preset for a voxel world's dimensions. */
export function createWorldCameraPreset(world: WorldDimensions): OrbitCameraPreset {
  const span = Math.max(world.width, world.height, world.depth, 1);
  const homeDistance = span * HERO_CAMERA_FRAMING.distanceSpanRatio;
  return {
    homeAzimuth: DEFAULT_HERO_AZIMUTH,
    homeElevation: DEFAULT_HERO_ELEVATION,
    homeDistance,
    homeTarget: {
      x: world.width * 0.5,
      y: world.height * HERO_CAMERA_FRAMING.targetYRatio,
      z: world.depth * 0.5,
    },
    minDistance: Math.max(10, span * 0.35),
    maxDistance: Math.max(homeDistance * 1.5, span * 3.2),
  };
}

/**
 * Smooth spherical orbit, wheel zoom, and view-reset controller for the 3D voxel diorama.
 * Drives any {@link VoxelWorldRenderer} via `setCameraOrbit` without depending on Three.js.
 */
export class OrbitCameraController {
  private readonly rotateSpeed: number;
  private readonly zoomSpeed: number;
  private readonly dampingRate: number;
  private readonly minElevation: number;
  private readonly maxElevation: number;

  private minDistance = 12;
  private maxDistance = 260;

  private homeAzimuth = DEFAULT_HERO_AZIMUTH;
  private homeElevation = DEFAULT_HERO_ELEVATION;
  private homeDistance = 148;
  private homeTargetX = 40;
  private homeTargetY = 9;
  private homeTargetZ = 40;

  private azimuth = DEFAULT_HERO_AZIMUTH;
  private elevation = DEFAULT_HERO_ELEVATION;
  private distance = 148;
  private targetX = 40;
  private targetY = 9;
  private targetZ = 40;

  private desiredAzimuth = DEFAULT_HERO_AZIMUTH;
  private desiredElevation = DEFAULT_HERO_ELEVATION;
  private desiredDistance = 148;
  private desiredTargetX = 40;
  private desiredTargetY = 9;
  private desiredTargetZ = 40;

  private dirty = true;

  constructor(world: WorldDimensions, options: OrbitCameraOptions = {}) {
    this.rotateSpeed = options.rotateSpeed ?? DEFAULT_ROTATE_SPEED;
    this.zoomSpeed = options.zoomSpeed ?? DEFAULT_ZOOM_SPEED;
    this.dampingRate = options.dampingRate ?? DEFAULT_DAMPING_RATE;
    this.minElevation = options.minElevation ?? DEFAULT_MIN_ELEVATION;
    this.maxElevation = options.maxElevation ?? DEFAULT_MAX_ELEVATION;

    this.configureForWorld(world, true);
  }

  get current(): OrbitCameraState {
    return {
      azimuth: this.azimuth,
      elevation: this.elevation,
      distance: this.distance,
      target: { x: this.targetX, y: this.targetY, z: this.targetZ },
    };
  }

  get desired(): OrbitCameraState {
    return {
      azimuth: this.desiredAzimuth,
      elevation: this.desiredElevation,
      distance: this.desiredDistance,
      target: { x: this.desiredTargetX, y: this.desiredTargetY, z: this.desiredTargetZ },
    };
  }

  get bounds(): Readonly<{
    minElevation: number;
    maxElevation: number;
    minDistance: number;
    maxDistance: number;
  }> {
    return {
      minElevation: this.minElevation,
      maxElevation: this.maxElevation,
      minDistance: this.minDistance,
      maxDistance: this.maxDistance,
    };
  }

  get isAnimating(): boolean {
    return (
      this.dirty ||
      Math.abs(this.desiredAzimuth - this.azimuth) > SETTLE_EPSILON ||
      Math.abs(this.desiredElevation - this.elevation) > SETTLE_EPSILON ||
      Math.abs(this.desiredDistance - this.distance) > SETTLE_EPSILON ||
      Math.abs(this.desiredTargetX - this.targetX) > SETTLE_EPSILON ||
      Math.abs(this.desiredTargetY - this.targetY) > SETTLE_EPSILON ||
      Math.abs(this.desiredTargetZ - this.targetZ) > SETTLE_EPSILON
    );
  }

  /** Apply a mode-defined camera preset (home framing and zoom distance limits). */
  applyPreset(preset: OrbitCameraPreset, snap = false): void {
    this.homeAzimuth = preset.homeAzimuth;
    this.homeElevation = clamp(preset.homeElevation, this.minElevation, this.maxElevation);
    this.homeDistance = preset.homeDistance;
    this.homeTargetX = preset.homeTarget.x;
    this.homeTargetY = preset.homeTarget.y;
    this.homeTargetZ = preset.homeTarget.z;
    this.minDistance = preset.minDistance;
    this.maxDistance = preset.maxDistance;

    this.resetView(snap);
  }

  /** Recompute default hero framing and zoom limits for the given world dimensions. */
  configureForWorld(world: WorldDimensions, snap = false): void {
    this.applyPreset(createWorldCameraPreset(world), snap);
  }

  /** Move the orbit target and home azimuth with a moving subject while preserving user orbit/zoom. */
  followTarget(target: Vec3Like, homeAzimuth: number): void {
    const turn = homeAzimuth - this.homeAzimuth;
    if (
      turn === 0 &&
      target.x === this.targetX &&
      target.y === this.targetY &&
      target.z === this.targetZ
    ) {
      return;
    }
    this.homeAzimuth = homeAzimuth;
    this.homeTargetX = target.x;
    this.homeTargetY = target.y;
    this.homeTargetZ = target.z;
    this.azimuth += turn;
    this.desiredAzimuth += turn;
    this.targetX = this.desiredTargetX = target.x;
    this.targetY = this.desiredTargetY = target.y;
    this.targetZ = this.desiredTargetZ = target.z;
    this.dirty = true;
  }

  /** Apply pointer drag delta in CSS pixels to spherical orbit targets. */
  orbitByPixels(deltaX: number, deltaY: number): void {
    if (!Number.isFinite(deltaX) || !Number.isFinite(deltaY)) {
      return;
    }
    this.desiredAzimuth -= deltaX * this.rotateSpeed;
    this.desiredElevation = clamp(
      this.desiredElevation + deltaY * this.rotateSpeed,
      this.minElevation,
      this.maxElevation,
    );
    this.dirty = true;
  }

  /**
   * Apply wheel delta to zoom distance smoothly.
   * Positive `deltaY` zooms out (larger distance); negative zooms in.
   */
  zoomByDelta(deltaY: number, deltaMode = 0): void {
    if (!Number.isFinite(deltaY) || deltaY === 0) {
      return;
    }
    const modeScale = deltaMode === 1 ? 16 : deltaMode === 2 ? 120 : 1;
    const normalized = clamp(deltaY * modeScale, -MAX_WHEEL_DELTA, MAX_WHEEL_DELTA);
    const scale = Math.exp(normalized * this.zoomSpeed);
    this.desiredDistance = clamp(this.desiredDistance * scale, this.minDistance, this.maxDistance);
    this.dirty = true;
  }

  /** Return to the current scene's home view (smoothly eased by default). */
  resetView(immediate = false): void {
    this.desiredAzimuth = immediate
      ? this.homeAzimuth
      : nearestEquivalentAngle(this.azimuth, this.homeAzimuth);
    this.desiredElevation = this.homeElevation;
    this.desiredDistance = clamp(this.homeDistance, this.minDistance, this.maxDistance);
    this.desiredTargetX = this.homeTargetX;
    this.desiredTargetY = this.homeTargetY;
    this.desiredTargetZ = this.homeTargetZ;

    if (immediate) {
      this.snapToDesired();
    }
    this.dirty = true;
  }

  /** Advance frame-rate-independent damping and push the updated camera orbit to `renderer`. */
  update(dtSeconds: number, renderer: Pick<VoxelWorldRenderer, "setCameraOrbit">): boolean {
    if (!this.isAnimating) {
      return false;
    }

    const safeDt = Number.isFinite(dtSeconds) && dtSeconds > 0 ? Math.min(dtSeconds, 0.1) : 0;
    const alpha = safeDt > 0 ? 1 - Math.exp(-this.dampingRate * safeDt) : 0;

    if (alpha > 0) {
      this.azimuth += (this.desiredAzimuth - this.azimuth) * alpha;
      this.elevation += (this.desiredElevation - this.elevation) * alpha;
      this.distance += (this.desiredDistance - this.distance) * alpha;
      this.targetX += (this.desiredTargetX - this.targetX) * alpha;
      this.targetY += (this.desiredTargetY - this.targetY) * alpha;
      this.targetZ += (this.desiredTargetZ - this.targetZ) * alpha;
    }

    if (
      Math.abs(this.desiredAzimuth - this.azimuth) <= SETTLE_EPSILON &&
      Math.abs(this.desiredElevation - this.elevation) <= SETTLE_EPSILON &&
      Math.abs(this.desiredDistance - this.distance) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetX - this.targetX) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetY - this.targetY) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetZ - this.targetZ) <= SETTLE_EPSILON
    ) {
      this.snapToDesired();
      this.dirty = false;
    } else {
      this.dirty = true;
    }

    this.applyTo(renderer);
    return true;
  }

  /** Immediately write the current spherical orbit pose to `renderer`. */
  applyTo(renderer: Pick<VoxelWorldRenderer, "setCameraOrbit">): void {
    renderer.setCameraOrbit(this.azimuth, this.elevation, this.distance, {
      x: this.targetX,
      y: this.targetY,
      z: this.targetZ,
    });
  }

  private snapToDesired(): void {
    this.azimuth = this.desiredAzimuth;
    this.elevation = this.desiredElevation;
    this.distance = this.desiredDistance;
    this.targetX = this.desiredTargetX;
    this.targetY = this.desiredTargetY;
    this.targetZ = this.desiredTargetZ;
  }
}
