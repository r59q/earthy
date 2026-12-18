import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import type { VoxelWorldRenderer } from "../render/voxelRenderer.ts";
import { Buggy, type BuggyStart, emitBuggyTireSpray } from "../sim/buggy.ts";
import type { MaterialId } from "../sim/materials.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  createWorldCameraPreset,
  type OrbitCameraController,
  type OrbitCameraPreset,
} from "./cameraController.ts";
import { DrivingInput } from "./drivingInput.ts";

export type GameModeId = "sandbox" | "drive";

export interface GameModeCapabilities {
  /** Whether brush painting, hover preview, material selection, and brush sizing are active. */
  readonly brush: boolean;
  /** Whether clearing the world to an empty stage is supported in this mode. */
  readonly clear: boolean;
  /** Whether primary (left-button) drag orbits the camera instead of painting. */
  readonly primaryDragOrbits: boolean;
}

export interface DriveTelemetry {
  readonly speed: number;
  readonly contacts: MaterialId[];
}

export interface ResolvedWorldSizeConfig extends WorldDimensions {
  readonly chunkSize: number;
}

export interface GameModeContext {
  readonly renderer: VoxelWorldRenderer;
  readonly camera: OrbitCameraController;
  setWorld(world: VoxelWorld): boolean;
  clearInteraction(): void;
  notifyHud(): void;
}

/**
 * Explicit lifecycle and capability contract for an active Earthy game mode.
 * Centralizes mode-owned worlds, overlays, camera presets, input eligibility,
 * reset/clear behavior, and per-tick updates.
 */
export interface GameMode {
  readonly id: GameModeId;
  readonly capabilities: GameModeCapabilities;
  readonly buggy: Buggy | null;

  enter(ctx: GameModeContext): void;
  reset(ctx: GameModeContext): void;
  clear?(ctx: GameModeContext): void;
  step(ctx: GameModeContext, dtSeconds: number): void;
  exit(ctx: GameModeContext): void;
  getDriveTelemetry(): DriveTelemetry | null;
}

const SANDBOX_CAPABILITIES: GameModeCapabilities = {
  brush: true,
  clear: true,
  primaryDragOrbits: false,
};

const DRIVE_CAPABILITIES: GameModeCapabilities = {
  brush: false,
  clear: false,
  primaryDragOrbits: true,
};

const DRIVE_CAMERA_AZIMUTH_OFFSET = -0.8;
const DRIVE_CAMERA_ELEVATION = 0.28;
const DRIVE_CAMERA_DISTANCE = 9;
const DRIVE_CAMERA_MIN_DISTANCE = 5;
const DRIVE_CAMERA_MAX_DISTANCE = 32;

function createDriveCameraPreset(body: {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
}): OrbitCameraPreset {
  return {
    // Orbit azimuth runs from +Z toward +X, opposite the vehicle's heading.
    homeAzimuth: DRIVE_CAMERA_AZIMUTH_OFFSET - body.heading,
    homeElevation: DRIVE_CAMERA_ELEVATION,
    homeDistance: DRIVE_CAMERA_DISTANCE,
    homeTarget: { x: body.x, y: body.y, z: body.z },
    minDistance: DRIVE_CAMERA_MIN_DISTANCE,
    maxDistance: DRIVE_CAMERA_MAX_DISTANCE,
  };
}

/** Interactive boulder diorama and 3D voxel painting mode. */
export class SandboxGameMode implements GameMode {
  readonly id = "sandbox" as const;
  readonly capabilities = SANDBOX_CAPABILITIES;

  private readonly world: VoxelWorld;

  constructor(world: VoxelWorld) {
    this.world = world;
  }

  get buggy(): Buggy | null {
    return null;
  }

  enter(ctx: GameModeContext): void {
    const switchedWorld = ctx.setWorld(this.world);
    this.world.seedDemoScene();
    if (switchedWorld) {
      ctx.renderer.frameWorld(this.world);
    }
    ctx.camera.applyPreset(createWorldCameraPreset(this.world), true);
  }

  reset(): void {
    this.world.seedDemoScene();
  }

  clear(): void {
    this.world.clear();
  }

  step(): void {
    // World advancement is handled by EarthyGame's shared fixed step.
  }

  exit(): void {
    // No mode-owned overlays or listeners to tear down.
  }

  getDriveTelemetry(): DriveTelemetry | null {
    return null;
  }
}

interface DriveSession {
  readonly start: BuggyStart;
  readonly buggy: Buggy;
  readonly input: DrivingInput;
  readonly overlay: BuggyMeshOverlay;
}

/** Kinematic buggy driving course mode with vehicle chase-orbit camera and tire spray. */
export class DriveGameMode implements GameMode {
  readonly id = "drive" as const;
  readonly capabilities = DRIVE_CAPABILITIES;

  private readonly sandboxWorld: VoxelWorld;
  private readonly worldConfig: ResolvedWorldSizeConfig;
  private world: VoxelWorld | null = null;
  private session: DriveSession | null = null;

  constructor(sandboxWorld: VoxelWorld, worldConfig: ResolvedWorldSizeConfig) {
    this.sandboxWorld = sandboxWorld;
    this.worldConfig = worldConfig;
  }

  get buggy(): Buggy | null {
    return this.session?.buggy ?? null;
  }

  enter(ctx: GameModeContext): void {
    this.disposeSession(ctx);
    const world = this.acquireWorld();
    const switchedWorld = ctx.setWorld(world);
    const layout = world.seedDrivingCourse();
    if (switchedWorld) {
      ctx.renderer.frameWorld(world);
    }
    this.spawnBuggy(ctx, layout.start);
  }

  reset(ctx: GameModeContext): void {
    if (!this.world) {
      this.enter(ctx);
      return;
    }
    this.disposeSession(ctx);
    const layout = this.world.seedDrivingCourse();
    this.spawnBuggy(ctx, layout.start);
  }

  step(ctx: GameModeContext, dtSeconds: number): void {
    if (!this.session || !this.world) {
      return;
    }
    const { buggy, input, start } = this.session;
    buggy.step(input, dtSeconds);
    if (buggy.chassis.y < 0) {
      // Off the finite course. Recover the vehicle without rewinding the world.
      ctx.clearInteraction();
      this.spawnBuggy(ctx, start);
      ctx.notifyHud();
    } else {
      emitBuggyTireSpray(this.world, buggy, input, dtSeconds);
      ctx.camera.followTarget(buggy.chassis, DRIVE_CAMERA_AZIMUTH_OFFSET - buggy.chassis.heading);
    }
  }

  exit(ctx: GameModeContext): void {
    this.disposeSession(ctx);
    this.world = null;
  }

  getDriveTelemetry(): DriveTelemetry | null {
    if (!this.session) {
      return null;
    }
    return {
      speed: this.session.buggy.speed,
      contacts: this.session.buggy.wheels.map((wheel) => wheel.material),
    };
  }

  private acquireWorld(): VoxelWorld {
    const cfg = this.worldConfig;
    if (
      this.sandboxWorld.width === cfg.width &&
      this.sandboxWorld.height === cfg.height &&
      this.sandboxWorld.depth === cfg.depth &&
      this.sandboxWorld.chunkSize === cfg.chunkSize
    ) {
      this.world = this.sandboxWorld;
      return this.world;
    }
    this.world = new VoxelWorld(
      cfg.width,
      cfg.height,
      cfg.depth,
      this.sandboxWorld.initialSeed,
      cfg.chunkSize,
    );
    return this.world;
  }

  private spawnBuggy(ctx: GameModeContext, start: BuggyStart): void {
    this.disposeSession(ctx);
    if (!this.world) {
      return;
    }
    const buggy = new Buggy(this.world, start);
    const overlay = new BuggyMeshOverlay(buggy);
    this.session = { start, buggy, input: new DrivingInput(), overlay };
    ctx.renderer.addOverlay(overlay);
    ctx.camera.applyPreset(createDriveCameraPreset(buggy.chassis), true);
  }

  private disposeSession(ctx: GameModeContext): void {
    if (!this.session) {
      return;
    }
    this.session.input.dispose();
    ctx.renderer.removeOverlay(this.session.overlay);
    this.session = null;
  }
}
