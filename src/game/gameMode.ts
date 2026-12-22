import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import { CourseBallsOverlay } from "../render/courseBallsMesh.ts";
import { CoursePropsOverlay } from "../render/coursePropsMesh.ts";
import { SkidSteerMeshOverlay } from "../render/skidSteerMesh.ts";
import type { VoxelSceneOverlay, VoxelWorldRenderer } from "../render/voxelRenderer.ts";
import { Buggy, type BuggyStart, emitBuggyTireSpray } from "../sim/buggy.ts";
import { BuggyTuning } from "../sim/buggyTuning.ts";
import { BuggyWallImpact } from "../sim/buggyWallImpact.ts";
import { CourseBallSystem, createDefaultCourseBallSpawns } from "../sim/courseBalls.ts";
import {
  CoursePropSystem,
  type CoursePropsLayout,
  createDefaultCourseProps,
} from "../sim/courseProps.ts";
import { MaterialId } from "../sim/materials.ts";
import { SKID_STEER_TRACK_GAUGE, SKID_STEER_TRACK_LENGTH, SkidSteer } from "../sim/skidSteer.ts";
import { SkidSteerTerrain } from "../sim/skidSteerTerrain.ts";
import type { DrivingCourseLayout } from "../sim/voxelCourse.ts";
import { findSupportSurfaceY, type WorldDimensions } from "../sim/voxelTypes.ts";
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
export type DriveVehicleId = "buggy" | "skidsteer";

export interface GameModeCapabilities {
  /** Whether brush painting, hover preview, material selection, and brush sizing are active. */
  readonly brush: boolean;
  /** Whether clearing the world to an empty stage is supported in this mode. */
  readonly clear: boolean;
  /** Whether primary (left-button) drag orbits the camera instead of painting. */
  readonly primaryDragOrbits: boolean;
}

export interface DriveTelemetry {
  readonly vehicle: DriveVehicleId;
  readonly speed: number;
  readonly rpm: number;
  readonly gear: number;
  readonly power: number;
  readonly torque: number;
  readonly contacts: MaterialId[];
  /** Normalized loader scoop fill ratio in `[0, 1]` when driving the skid-steer. */
  readonly scoopFill?: number;
  /** True when the skid-steer's hydraulic scoop is physically supporting/lifting the nose. */
  readonly scoopSupporting?: boolean;
  /** World-space bucket floor pitch in degrees (`0°` = flat level, `+` curled, `-` tipped down). */
  readonly scoopPitchDeg?: number;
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

export interface DriveOverlayFactories {
  readonly createBuggyOverlay?: (buggy: Buggy) => VoxelSceneOverlay;
  readonly createSkidSteerOverlay?: (loader: SkidSteer) => VoxelSceneOverlay;
  readonly createCourseBallsOverlay?: (system: CourseBallSystem) => VoxelSceneOverlay;
  readonly createCoursePropsOverlay?: (layout: CoursePropsLayout) => VoxelSceneOverlay;
}

interface DriveSession {
  readonly start: BuggyStart;
  readonly vehicleId: DriveVehicleId;
  readonly buggy: Buggy | null;
  readonly skidSteer: SkidSteer | null;
  readonly tracks: WheelTracks;
  readonly skidSteerTerrain: SkidSteerTerrain;
  readonly wallImpact: BuggyWallImpact;
  readonly input: DrivingInput;
  readonly overlay: VoxelSceneOverlay;
}

/** Keep the setup across restarts, respawns and trips to the sandbox. */
export class DriveGameMode implements GameMode {
  readonly id = "drive" as const;
  readonly capabilities = DRIVE_CAPABILITIES;
  readonly tuning = new BuggyTuning();

  private readonly sandboxWorld: VoxelWorld;
  private readonly worldConfig: ResolvedWorldSizeConfig;
  private readonly createBuggy: BuggyFactory;
  private readonly createBuggyOverlay: (buggy: Buggy) => VoxelSceneOverlay;
  private readonly createSkidSteerOverlay: (loader: SkidSteer) => VoxelSceneOverlay;
  private readonly createCourseBallsOverlay: (system: CourseBallSystem) => VoxelSceneOverlay;
  private readonly createCoursePropsOverlay: (layout: CoursePropsLayout) => VoxelSceneOverlay;
  private activeVehicle: DriveVehicleId = "buggy";
  private world: VoxelWorld | null = null;
  private session: DriveSession | null = null;
  private ballSystem: CourseBallSystem | null = null;
  private ballsOverlay: VoxelSceneOverlay | null = null;
  private propSystem: CoursePropSystem | null = null;
  private propsOverlay: VoxelSceneOverlay | null = null;

  constructor(
    sandboxWorld: VoxelWorld,
    worldConfig: ResolvedWorldSizeConfig,
    createBuggy: BuggyFactory = (world, start, tuning) => new Buggy(world, start, tuning),
    overlayFactories: DriveOverlayFactories = {},
  ) {
    this.sandboxWorld = sandboxWorld;
    this.worldConfig = worldConfig;
    this.createBuggy = createBuggy;
    this.createBuggyOverlay =
      overlayFactories.createBuggyOverlay ?? ((buggy) => new BuggyMeshOverlay(buggy));
    this.createSkidSteerOverlay =
      overlayFactories.createSkidSteerOverlay ?? ((loader) => new SkidSteerMeshOverlay(loader));
    this.createCourseBallsOverlay =
      overlayFactories.createCourseBallsOverlay ?? ((system) => new CourseBallsOverlay(system));
    this.createCoursePropsOverlay =
      overlayFactories.createCoursePropsOverlay ?? ((layout) => new CoursePropsOverlay(layout));
  }

  get vehicle(): DriveVehicleId {
    return this.activeVehicle;
  }

  get buggy(): Buggy | null {
    return this.session?.buggy ?? null;
  }

  get skidSteer(): SkidSteer | null {
    return this.session?.skidSteer ?? null;
  }

  get balls(): CourseBallSystem | null {
    return this.ballSystem;
  }

  get props(): CoursePropSystem | null {
    return this.propSystem;
  }

  /** Swap between Buggy and Skid-steer in place without resetting the sculpted voxel terrain. */
  setVehicle(ctx: GameModeContext, vehicleId: DriveVehicleId): void {
    if (this.activeVehicle === vehicleId) {
      return;
    }
    this.activeVehicle = vehicleId;
    if (!this.session || !this.world) {
      return;
    }
    const prev = this.session;
    const prevChassis = prev.buggy?.chassis ?? prev.skidSteer?.chassis;
    // Preserve exact voxel conservation if swapping out of a loaded skid-steer bucket.
    if (prev.skidSteer && prev.skidSteer.bucket.cargoCount > 0) {
      this.depositSkidSteerCargo(this.world, prev.skidSteer);
    }
    let spawn: BuggyStart = prev.start;
    if (prevChassis) {
      const ix = Math.floor(prevChassis.x);
      const iz = Math.floor(prevChassis.z);
      if (this.world.inBounds(ix, 0, iz)) {
        const groundY = findSupportSurfaceY(this.world, ix, iz);
        if (groundY >= 0) {
          spawn = {
            x: prevChassis.x,
            y: groundY + 1,
            z: prevChassis.z,
            heading: prevChassis.heading,
          };
        }
      }
    }
    ctx.clearInteraction();
    this.spawnVehicle(ctx, prev.start, spawn, prev.tracks);
    ctx.notifyHud();
  }

  toggleVehicle(ctx: GameModeContext): void {
    this.setVehicle(ctx, this.activeVehicle === "buggy" ? "skidsteer" : "buggy");
  }

  enter(ctx: GameModeContext): void {
    const world = this.acquireWorld();
    const switchedWorld = ctx.setWorld(world);
    this.seedAndMountCourse(ctx, world, switchedWorld);
  }

  reset(ctx: GameModeContext): void {
    if (!this.world) {
      this.enter(ctx);
      return;
    }
    this.seedAndMountCourse(ctx, this.world, false);
  }

  private seedAndMountCourse(ctx: GameModeContext, world: VoxelWorld, frameWorld: boolean): void {
    const layout = world.seedDrivingCourse();
    if (frameWorld) {
      ctx.renderer.frameWorld(world);
    }
    this.mountBalls(ctx, world, layout);
    this.mountProps(ctx, world, layout);
    this.spawnVehicle(ctx, layout.start, layout.start, new WheelTracks(world));
  }

  step(ctx: GameModeContext, dtSeconds: number): void {
    if (!this.session || !this.world) {
      return;
    }
    const { buggy, skidSteer, input, start, tracks, skidSteerTerrain, wallImpact } = this.session;
    const vehicle = buggy ?? skidSteer;
    if (!vehicle) {
      return;
    }
    // Unified vehicle simulation & world-interaction pipeline shared by Buggy and SkidSteer:
    // ball rollover support -> rigid-body step + WheelTracks + wall impact -> prop/ball/spray/camera.
    this.ballSystem?.prepareBuggySupport(vehicle);
    if (skidSteer) {
      skidSteer.step(
        input,
        dtSeconds,
        tracks.onRoll,
        wallImpact.onWallImpact,
        skidSteerTerrain.onStep,
      );
    } else if (buggy) {
      buggy.step(input, dtSeconds, tracks.onRoll, wallImpact.onWallImpact);
    }
    if (vehicle.chassis.y < 0) {
      if (skidSteer && skidSteer.bucket.cargoCount > 0) {
        this.depositSkidSteerCargo(this.world, skidSteer);
      }
      // Off the finite course. Recover the vehicle without rewinding the world.
      ctx.clearInteraction();
      this.spawnVehicle(ctx, start, start, tracks);
      this.ballSystem?.step(null, dtSeconds, this.tuning.gravity);
      ctx.notifyHud();
    } else {
      this.propSystem?.resolveBuggyCollision(vehicle);
      this.ballSystem?.step(vehicle, dtSeconds, this.tuning.gravity);
      emitBuggyTireSpray(this.world, vehicle, input, dtSeconds);
      ctx.camera.followTarget(
        vehicle.chassis,
        DRIVE_CAMERA_FRAMING.azimuthOffset - vehicle.chassis.heading,
      );
    }
  }

  exit(ctx: GameModeContext): void {
    this.disposeSession(ctx);
    this.disposeBalls(ctx);
    this.disposeProps(ctx);
    this.world?.resetImpact();
    this.world = null;
  }

  getDriveTelemetry(): DriveTelemetry | null {
    if (!this.session) {
      return null;
    }
    if (this.session.buggy) {
      const { speed, drivetrain, wheels } = this.session.buggy;
      return {
        vehicle: "buggy",
        speed,
        rpm: drivetrain.rpm,
        gear: drivetrain.gear,
        power: drivetrain.power,
        torque: drivetrain.torque,
        contacts: wheels.map((wheel) => wheel.material),
      };
    }
    if (this.session.skidSteer) {
      const loader = this.session.skidSteer;
      const gear = loader.speed < -0.5 ? -1 : 1;
      return {
        vehicle: "skidsteer",
        speed: loader.speed,
        rpm: loader.rpm,
        gear,
        power: loader.power,
        torque: loader.torque,
        contacts: loader.tracks.map((corner) => corner.material),
        scoopFill: loader.bucket.cargoCount / loader.bucket.cargoCapacity,
        scoopSupporting: loader.bucket.supportingNose,
        scoopPitchDeg: Math.round((loader.bucket.worldPitch * 180) / Math.PI),
      };
    }
    return null;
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

  private spawnVehicle(
    ctx: GameModeContext,
    courseStart: BuggyStart,
    spawnAt: BuggyStart,
    tracks: WheelTracks,
  ): void {
    this.disposeSession(ctx);
    if (!this.world) {
      return;
    }
    const skidSteerTerrain = new SkidSteerTerrain(this.world);
    const wallImpact = new BuggyWallImpact(this.world);
    const input = new DrivingInput();

    if (this.activeVehicle === "skidsteer") {
      const skidSteer = new SkidSteer(this.world, spawnAt);
      const overlay = this.createSkidSteerOverlay(skidSteer);
      this.session = {
        start: courseStart,
        vehicleId: "skidsteer",
        buggy: null,
        skidSteer,
        tracks,
        skidSteerTerrain,
        wallImpact,
        input,
        overlay,
      };
      ctx.renderer.addOverlay(overlay);
      // Frame the tracked skid-steer cleanly with matching scale to the buggy chase preset.
      const halfL = SKID_STEER_TRACK_LENGTH * 0.5;
      const halfG = SKID_STEER_TRACK_GAUGE * 0.5;
      ctx.camera.applyPreset(
        createVehicleCameraPreset({
          chassis: skidSteer.chassis,
          wheels: [
            { y: skidSteer.chassis.y - 6, radius: 10, forward: halfL + 7, right: -halfG },
            { y: skidSteer.chassis.y - 6, radius: 10, forward: halfL + 7, right: halfG },
            { y: skidSteer.chassis.y - 6, radius: 10, forward: -halfL - 7, right: -halfG },
            { y: skidSteer.chassis.y - 6, radius: 10, forward: -halfL - 7, right: halfG },
          ],
        }),
        true,
      );
      return;
    }

    const buggy = this.createBuggy(this.world, spawnAt, this.tuning);
    const overlay = this.createBuggyOverlay(buggy);
    this.session = {
      start: courseStart,
      vehicleId: "buggy",
      buggy,
      skidSteer: null,
      tracks,
      skidSteerTerrain,
      wallImpact,
      input,
      overlay,
    };
    ctx.renderer.addOverlay(overlay);
    ctx.camera.applyPreset(createVehicleCameraPreset(buggy), true);
  }

  /** Return any scooped voxels back to the world terrain before swapping/respawning the skid-steer. */
  private depositSkidSteerCargo(world: VoxelWorld, loader: SkidSteer): void {
    const cargo = { material: MaterialId.Earth as MaterialId, shade: 0, localZ: 0 };
    const cx = Math.floor(loader.bucket.edgeWorldX);
    const cz = Math.floor(loader.bucket.edgeWorldZ);
    let offset = 0;
    while (loader.popCargo(cargo)) {
      const rx = cx + ((offset % 11) - 5);
      const rz = cz + ((Math.floor(offset / 11) % 11) - 5);
      offset += 1;
      if (!world.inBounds(rx, 0, rz)) continue;
      const topY = world.getSurfaceY(rx, rz);
      const py = Math.max(0, topY + 1);
      if (py < world.height) {
        world.placeDebrisVoxel(rx, py, rz, cargo.material, cargo.shade);
      }
    }
  }

  private mountBalls(ctx: GameModeContext, world: VoxelWorld, layout: DrivingCourseLayout): void {
    this.disposeBalls(ctx);
    const spawns = createDefaultCourseBallSpawns(layout);
    if (spawns.length === 0) {
      return;
    }
    const system = new CourseBallSystem(world, spawns);
    const overlay = this.createCourseBallsOverlay(system);
    this.ballSystem = system;
    this.ballsOverlay = overlay;
    ctx.renderer.addOverlay(overlay);
  }

  private disposeBalls(ctx: GameModeContext): void {
    if (this.ballsOverlay) {
      ctx.renderer.removeOverlay(this.ballsOverlay);
      this.ballsOverlay = null;
    }
    this.ballSystem = null;
  }

  private mountProps(ctx: GameModeContext, world: VoxelWorld, layout: DrivingCourseLayout): void {
    this.disposeProps(ctx);
    const propsLayout = createDefaultCourseProps(layout, world.height, world.depth, world);
    if (!propsLayout) {
      return;
    }
    const system = new CoursePropSystem(propsLayout);
    const overlay = this.createCoursePropsOverlay(propsLayout);
    this.propSystem = system;
    this.propsOverlay = overlay;
    ctx.renderer.addOverlay(overlay);
  }

  private disposeProps(ctx: GameModeContext): void {
    if (this.propsOverlay) {
      ctx.renderer.removeOverlay(this.propsOverlay);
      this.propsOverlay = null;
    }
    this.propSystem = null;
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
