import {
  HERO_CAMERA_FRAMING,
  type Vec3Like,
  type VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";
import { clamp } from "../sim/math.ts";
import { PLAYER_CAMERA_TARGET_Y } from "../sim/player.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";

export interface VehicleCameraWheel {
  readonly radius: number;
  readonly forward: number;
  readonly right: number;
  readonly y: number;
}

export interface VehicleCameraSubject {
  readonly chassis: {
    readonly x: number;
    readonly y: number;
    readonly z: number;
    readonly heading: number;
  };
  readonly wheels: readonly VehicleCameraWheel[];
}

export interface OrbitCameraState {
  readonly azimuth: number;
  readonly elevation: number;
  readonly distance: number;
  readonly target: Vec3Like;
}

export interface OrbitCameraPreset {
  /** Preserve horizontal framing on tall canvases. */
  readonly framingAspect?: number;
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

const BASE_VEHICLE_WHEEL_RADIUS = 0.6;
const BASE_VEHICLE_WHEELBASE = 3;
const BASE_VEHICLE_TRACK = 2;
const BASE_VEHICLE_RIDE_HEIGHT = 1.1;
const BASE_VEHICLE_ROOF_ABOVE_CHASSIS = 1.27;
const BASE_VEHICLE_HEIGHT = BASE_VEHICLE_RIDE_HEIGHT + BASE_VEHICLE_ROOF_ABOVE_CHASSIS;

/** Baseline chase-orbit framing ratios scaled proportionally to simulated vehicle dimensions. */
export const DRIVE_CAMERA_FRAMING = {
  azimuthOffset: -0.8,
  elevation: 0.28,
  homeDistance: 9,
  minDistance: 5,
  maxDistance: 32,
} as const;

/** Third-person orbit framing for the on-foot player character (frames player + parked vehicles). */
export const PLAYER_CAMERA_FRAMING = {
  azimuthOffset: -1.78,
  elevation: 0.3,
  homeDistance: 145,
  minDistance: 42,
  maxDistance: 640,
} as const;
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
 * Compute the proportional framing scale of a vehicle relative to the baseline buggy
 * (1.2-voxel tire diameter, 3-voxel wheelbase, 2-voxel track, 1.1-voxel ride height).
 */
export function computeVehicleCameraScale(vehicle: VehicleCameraSubject): number {
  const { chassis, wheels } = vehicle;
  let radiusSum = 0;
  let radiusCount = 0;
  let maxRadius = 0;
  let hubYSum = 0;
  let minForward = Number.POSITIVE_INFINITY;
  let maxForward = Number.NEGATIVE_INFINITY;
  let minRight = Number.POSITIVE_INFINITY;
  let maxRight = Number.NEGATIVE_INFINITY;

  for (const wheel of wheels) {
    if (Number.isFinite(wheel.radius) && wheel.radius > 0) {
      radiusSum += wheel.radius;
      radiusCount += 1;
      if (wheel.radius > maxRadius) {
        maxRadius = wheel.radius;
      }
    }
    hubYSum += wheel.y;
    if (wheel.forward < minForward) minForward = wheel.forward;
    if (wheel.forward > maxForward) maxForward = wheel.forward;
    if (wheel.right < minRight) minRight = wheel.right;
    if (wheel.right > maxRight) maxRight = wheel.right;
  }

  const meanRadius = radiusCount > 0 ? radiusSum / radiusCount : BASE_VEHICLE_WHEEL_RADIUS;
  const safeMaxRadius = maxRadius > 0 ? maxRadius : meanRadius;
  const radiusScale = safeMaxRadius / BASE_VEHICLE_WHEEL_RADIUS;

  const wheelbase =
    Number.isFinite(minForward) && Number.isFinite(maxForward) ? maxForward - minForward : 0;
  const track = Number.isFinite(minRight) && Number.isFinite(maxRight) ? maxRight - minRight : 0;

  const wheelbaseScale = wheelbase > 1e-6 ? wheelbase / BASE_VEHICLE_WHEELBASE : radiusScale;
  const trackScale = track > 1e-6 ? track / BASE_VEHICLE_TRACK : radiusScale;

  const meanHubY = wheels.length > 0 ? hubYSum / wheels.length : Number.NaN;
  const rideHeight = Number.isFinite(meanHubY)
    ? Math.max(safeMaxRadius, chassis.y - (meanHubY - meanRadius))
    : BASE_VEHICLE_RIDE_HEIGHT * radiusScale;
  const heightScale =
    (rideHeight + BASE_VEHICLE_ROOF_ABOVE_CHASSIS * (meanRadius / BASE_VEHICLE_WHEEL_RADIUS)) /
    BASE_VEHICLE_HEIGHT;

  return Math.max(radiusScale, wheelbaseScale, trackScale, heightScale, 1e-3);
}

/** Build a vehicle-proportioned chase-orbit camera preset from simulated tire and hub dimensions. */
export function createVehicleCameraPreset(vehicle: VehicleCameraSubject): OrbitCameraPreset {
  const scale = computeVehicleCameraScale(vehicle);
  return {
    framingAspect: 1.2,
    // Orbit azimuth runs from +Z toward +X, opposite the vehicle's heading.
    homeAzimuth: DRIVE_CAMERA_FRAMING.azimuthOffset - vehicle.chassis.heading,
    homeElevation: DRIVE_CAMERA_FRAMING.elevation,
    homeDistance: DRIVE_CAMERA_FRAMING.homeDistance * scale,
    homeTarget: {
      x: vehicle.chassis.x,
      y: vehicle.chassis.y,
      z: vehicle.chassis.z,
    },
    minDistance: DRIVE_CAMERA_FRAMING.minDistance * scale,
    maxDistance: DRIVE_CAMERA_FRAMING.maxDistance * scale,
  };
}

/** Build a third-person orbit camera preset framing the on-foot player character. */
export function createPlayerCameraPreset(player: {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
}): OrbitCameraPreset {
  return {
    framingAspect: 1.2,
    homeAzimuth: PLAYER_CAMERA_FRAMING.azimuthOffset - player.heading,
    homeElevation: PLAYER_CAMERA_FRAMING.elevation,
    homeDistance: PLAYER_CAMERA_FRAMING.homeDistance,
    homeTarget: {
      x: player.x,
      y: player.y + PLAYER_CAMERA_TARGET_Y,
      z: player.z,
    },
    minDistance: PLAYER_CAMERA_FRAMING.minDistance,
    maxDistance: PLAYER_CAMERA_FRAMING.maxDistance,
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

  private currentAzimuth = DEFAULT_HERO_AZIMUTH;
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
  private framingAspect = 0;
  private aspect = 4 / 3;
  private fov = 38;
  private desiredFov = 38;
  private shakeAmplitude = 0;
  private shakeTime = 0;
  private terrainHeightSampler: ((x: number, z: number) => number) | null = null;
  private readonly targetScratch = { x: 0, y: 0, z: 0 };

  constructor(world: WorldDimensions, options: OrbitCameraOptions = {}) {
    this.rotateSpeed = options.rotateSpeed ?? DEFAULT_ROTATE_SPEED;
    this.zoomSpeed = options.zoomSpeed ?? DEFAULT_ZOOM_SPEED;
    this.dampingRate = options.dampingRate ?? DEFAULT_DAMPING_RATE;
    this.minElevation = options.minElevation ?? DEFAULT_MIN_ELEVATION;
    this.maxElevation = options.maxElevation ?? DEFAULT_MAX_ELEVATION;

    this.configureForWorld(world, true);
  }

  /** Current orbit azimuth in radians (allocation-free alternative to `current.azimuth`). */
  get azimuth(): number {
    return this.currentAzimuth;
  }

  get current(): OrbitCameraState {
    return {
      azimuth: this.currentAzimuth,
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
      !this.isWithinSettleEpsilon() ||
      this.shakeAmplitude > 1e-3 ||
      Math.abs(this.desiredFov - this.fov) > 0.02
    );
  }

  /** Set a target vertical FOV (degrees) smoothly damped over time (e.g., speed-reactive FOV). */
  setTargetFov(fovDegrees: number): void {
    const clamped = clamp(fovDegrees, 28, 65);
    if (Math.abs(clamped - this.desiredFov) > 0.02) {
      this.desiredFov = clamped;
      this.dirty = true;
    }
  }

  /** Trigger a short damped camera micro-shake impulse (in voxel units) on impacts or digs. */
  addImpulse(amplitude: number): void {
    if (!Number.isFinite(amplitude) || amplitude <= 0) {
      return;
    }
    this.shakeAmplitude = Math.min(3.5, Math.max(this.shakeAmplitude, amplitude));
    this.dirty = true;
  }

  /**
   * Optional terrain surface height sampler `(x, z) => topY` used to gently lift low camera
   * orbits above surrounding crater walls so the camera never clips underground.
   */
  setTerrainHeightSampler(sampler: ((x: number, z: number) => number) | null): void {
    this.terrainHeightSampler = sampler;
  }

  /** Apply a mode-defined camera preset (home framing and zoom distance limits). */
  applyPreset(preset: OrbitCameraPreset, snap = false): void {
    this.framingAspect = preset.framingAspect ?? 0;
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

  setViewportAspect(aspect: number): void {
    this.aspect = aspect;
    this.dirty = true;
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
    this.currentAzimuth += turn;
    this.desiredAzimuth += turn;
    this.targetX = this.desiredTargetX = target.x;
    this.targetY = this.desiredTargetY = target.y;
    this.targetZ = this.desiredTargetZ = target.z;
    this.dirty = true;
  }

  /**
   * Follow a moving subject's position without forcibly rotating the user's current orbit azimuth
   * (ideal for third-person on-foot exploration with camera-relative movement).
   */
  followPosition(target: Vec3Like, homeAzimuth?: number): void {
    if (homeAzimuth !== undefined) {
      this.homeAzimuth = homeAzimuth;
    }
    if (target.x === this.targetX && target.y === this.targetY && target.z === this.targetZ) {
      return;
    }
    this.homeTargetX = target.x;
    this.homeTargetY = target.y;
    this.homeTargetZ = target.z;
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
      : nearestEquivalentAngle(this.currentAzimuth, this.homeAzimuth);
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
      this.currentAzimuth += (this.desiredAzimuth - this.currentAzimuth) * alpha;
      this.elevation += (this.desiredElevation - this.elevation) * alpha;
      this.distance += (this.desiredDistance - this.distance) * alpha;
      this.targetX += (this.desiredTargetX - this.targetX) * alpha;
      this.targetY += (this.desiredTargetY - this.targetY) * alpha;
      this.targetZ += (this.desiredTargetZ - this.targetZ) * alpha;
      const fovAlpha = 1 - Math.exp(-6.5 * safeDt);
      this.fov += (this.desiredFov - this.fov) * fovAlpha;
    }

    if (this.shakeAmplitude > 1e-3 && safeDt > 0) {
      this.shakeTime += safeDt;
      this.shakeAmplitude *= Math.exp(-9.5 * safeDt);
      if (this.shakeAmplitude <= 1e-3) {
        this.shakeAmplitude = 0;
      }
    }

    if (
      this.isWithinSettleEpsilon() &&
      this.shakeAmplitude <= 1e-3 &&
      Math.abs(this.desiredFov - this.fov) <= 0.02
    ) {
      this.snapToDesired();
      this.fov = this.desiredFov;
      this.dirty = false;
    } else {
      this.dirty = true;
    }

    this.applyTo(renderer);
    return true;
  }

  /** Immediately write the current spherical orbit pose to `renderer`. */
  applyTo(renderer: Pick<VoxelWorldRenderer, "setCameraOrbit">): void {
    // Apply after zoom so rotating the device preserves the user's orbit and zoom.
    const distance = this.distance * Math.max(1, this.framingAspect / Math.max(0.3, this.aspect));
    let shakeX = 0;
    let shakeY = 0;
    let shakeZ = 0;
    if (this.shakeAmplitude > 1e-3) {
      shakeX = Math.sin(this.shakeTime * 46.0) * this.shakeAmplitude * 0.55;
      shakeY = Math.cos(this.shakeTime * 59.0) * this.shakeAmplitude * 0.8;
      shakeZ = Math.sin(this.shakeTime * 41.0 + 1.3) * this.shakeAmplitude * 0.55;
    }

    let effectiveElevation = this.elevation;
    if (this.terrainHeightSampler) {
      const cosE = Math.cos(effectiveElevation);
      const camX = this.targetX + Math.sin(this.currentAzimuth) * cosE * distance;
      const camY = this.targetY + Math.sin(effectiveElevation) * distance;
      const camZ = this.targetZ + Math.cos(this.currentAzimuth) * cosE * distance;
      const groundY = this.terrainHeightSampler(camX, camZ);
      const minCamY = groundY + 6;
      if (Number.isFinite(groundY) && camY < minCamY && distance > 2) {
        const reqSin = clamp((minCamY - this.targetY) / distance, -0.95, 0.95);
        effectiveElevation = Math.max(effectiveElevation, Math.asin(reqSin));
      }
    }

    this.targetScratch.x = this.targetX + shakeX;
    this.targetScratch.y = this.targetY + shakeY;
    this.targetScratch.z = this.targetZ + shakeZ;
    renderer.setCameraOrbit(
      this.currentAzimuth,
      effectiveElevation,
      distance,
      this.targetScratch,
      this.fov,
    );
  }

  private isWithinSettleEpsilon(): boolean {
    return (
      Math.abs(this.desiredAzimuth - this.currentAzimuth) <= SETTLE_EPSILON &&
      Math.abs(this.desiredElevation - this.elevation) <= SETTLE_EPSILON &&
      Math.abs(this.desiredDistance - this.distance) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetX - this.targetX) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetY - this.targetY) <= SETTLE_EPSILON &&
      Math.abs(this.desiredTargetZ - this.targetZ) <= SETTLE_EPSILON
    );
  }

  private snapToDesired(): void {
    this.currentAzimuth = this.desiredAzimuth;
    this.elevation = this.desiredElevation;
    this.distance = this.desiredDistance;
    this.targetX = this.desiredTargetX;
    this.targetY = this.desiredTargetY;
    this.targetZ = this.desiredTargetZ;
  }
}
