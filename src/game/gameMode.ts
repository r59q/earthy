import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import type { VoxelWorldRenderer } from "../render/voxelRenderer.ts";
import { Buggy, type BuggyStart, emitBuggyTireSpray } from "../sim/buggy.ts";
import { BuggyTuning } from "../sim/buggyTuning.ts";
import type { MaterialId } from "../sim/materials.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { WheelTracks } from "../sim/wheelTracks.ts";
import {
  createVehicleCameraPreset,
  createWorldCameraPreset,
  DRIVE_CAMERA_FRAMING,
  type OrbitCameraController,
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
  readonly rpm: number;
  readonly gear: number;
  readonly power: number;
  readonly torque: number;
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

export type BuggyFactory = (world: VoxelWorld, start: BuggyStart, tuning: BuggyTuning) => Buggy;

const DRIVE_CAPABILITIES: GameModeCapabilities = {
  brush: false,
  clear: false,
  primaryDragOrbits: true,
};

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
  readonly tracks: WheelTracks;
  readonly input: DrivingInput;
  readonly overlay: BuggyMeshOverlay;
}

/** Keep the setup across restarts, respawns and trips to the sandbox. */
export class DriveGameMode implements GameMode {
  readonly id = "drive" as const;
  readonly capabilities = DRIVE_CAPABILITIES;
  readonly tuning = new BuggyTuning();

  private readonly sandboxWorld: VoxelWorld;
  private readonly worldConfig: ResolvedWorldSizeConfig;
  private readonly createBuggy: BuggyFactory;
  private world: VoxelWorld | null = null;
  private session: DriveSession | null = null;

  constructor(
    sandboxWorld: VoxelWorld,
    worldConfig: ResolvedWorldSizeConfig,
    createBuggy: BuggyFactory = (world, start, tuning) => new Buggy(world, start, tuning),
  ) {
    this.sandboxWorld = sandboxWorld;
    this.worldConfig = worldConfig;
    this.createBuggy = createBuggy;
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
    this.spawnBuggy(ctx, layout.start, new WheelTracks(world));
  }

  reset(ctx: GameModeContext): void {
    if (!this.world) {
      this.enter(ctx);
      return;
    }
    this.disposeSession(ctx);
    const layout = this.world.seedDrivingCourse();
    this.spawnBuggy(ctx, layout.start, new WheelTracks(this.world));
  }

  step(ctx: GameModeContext, dtSeconds: number): void {
    if (!this.session || !this.world) {
      return;
    }
    const { buggy, input, start, tracks } = this.session;
    buggy.step(input, dtSeconds, tracks.onRoll);
    if (buggy.chassis.y < 0) {
      // Off the finite course. Recover the vehicle without rewinding the world.
      ctx.clearInteraction();
      this.spawnBuggy(ctx, start, tracks);
      ctx.notifyHud();
    } else {
      emitBuggyTireSpray(this.world, buggy, input, dtSeconds);
      ctx.camera.followTarget(
        buggy.chassis,
        DRIVE_CAMERA_FRAMING.azimuthOffset - buggy.chassis.heading,
      );
    }
  }

  exit(ctx: GameModeContext): void {
    this.disposeSession(ctx);
    this.world?.resetImpact();
    this.world = null;
  }

  getDriveTelemetry(): DriveTelemetry | null {
    if (!this.session) {
      return null;
    }
    const { speed, drivetrain, wheels } = this.session.buggy;
    return {
      speed,
      rpm: drivetrain.rpm,
      gear: drivetrain.gear,
      power: drivetrain.power,
      torque: drivetrain.torque,
      contacts: wheels.map((wheel) => wheel.material),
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

  private spawnBuggy(ctx: GameModeContext, start: BuggyStart, tracks: WheelTracks): void {
    this.disposeSession(ctx);
    if (!this.world) {
      return;
    }
    const buggy = this.createBuggy(this.world, start, this.tuning);
    const overlay = new BuggyMeshOverlay(buggy);
    this.session = { start, buggy, tracks, input: new DrivingInput(), overlay };
    ctx.renderer.addOverlay(overlay);
    ctx.camera.applyPreset(createVehicleCameraPreset(buggy), true);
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
