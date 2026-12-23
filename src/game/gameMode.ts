import { BuggyMeshOverlay } from "../render/buggyMesh.ts";
import { CourseBallsOverlay } from "../render/courseBallsMesh.ts";
import { CoursePropsOverlay } from "../render/coursePropsMesh.ts";
import { CraterZoneOverlay } from "../render/craterZoneMesh.ts";
import { ExcavatorMeshOverlay } from "../render/excavatorMesh.ts";
import { PlayerMeshOverlay, type PlayerVehicleMounts } from "../render/playerMesh.ts";
import { SkidMarksOverlay } from "../render/skidMarksOverlay.ts";
import { SkidSteerMeshOverlay } from "../render/skidSteerMesh.ts";
import type { VoxelSceneOverlay, VoxelWorldRenderer } from "../render/voxelRenderer.ts";
import { Buggy, type BuggyStart, type DrivingCommand, emitBuggyTireSpray } from "../sim/buggy.ts";
import { BuggyTuning } from "../sim/buggyTuning.ts";
import { BuggyWallImpact } from "../sim/buggyWallImpact.ts";
import { CourseBallSystem, createDefaultCourseBallSpawns } from "../sim/courseBalls.ts";
import {
  CoursePropSystem,
  type CoursePropsLayout,
  createDefaultCourseProps,
} from "../sim/courseProps.ts";
import type { CraterMapLayout } from "../sim/craterMap.ts";
import { type CraterObjectiveState, CraterObjectiveTracker } from "../sim/craterObjective.ts";
import { createCraterMapProps } from "../sim/craterProps.ts";
import { EXCAVATOR_TRACK_GAUGE, EXCAVATOR_TRACK_LENGTH, Excavator } from "../sim/excavator.ts";
import { ExcavatorTerrain } from "../sim/excavatorTerrain.ts";
import { MaterialId } from "../sim/materials.ts";
import { PLAYER_CAMERA_TARGET_Y, PlayerCharacter, type VehicleTarget } from "../sim/player.ts";
import { SKID_STEER_TRACK_GAUGE, SKID_STEER_TRACK_LENGTH, SkidSteer } from "../sim/skidSteer.ts";
import { SkidSteerTerrain } from "../sim/skidSteerTerrain.ts";
import {
  computeVehicleParkingLayout,
  type DriveVehicleId,
  resolveVehiclePairCollision,
  VEHICLE_ENVELOPES,
  VEHICLE_LABELS,
  type VehicleParkingLayout,
} from "../sim/vehicleParking.ts";
import type { DrivingCourseLayout } from "../sim/voxelCourse.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { WheelTracks } from "../sim/wheelTracks.ts";
import {
  createPlayerCameraPreset,
  createVehicleCameraPreset,
  createWorldCameraPreset,
  DRIVE_CAMERA_FRAMING,
  type OrbitCameraController,
  type OrbitCameraPreset,
  PLAYER_CAMERA_FRAMING,
} from "./cameraController.ts";
import { DrivingInput } from "./drivingInput.ts";

export { type DriveVehicleId, VEHICLE_LABELS };
export type GameModeId = "sandbox" | "drive";
export type DriveMapId = "proving-ground" | "crater";

export interface GameModeCapabilities {
  /** Whether brush painting, hover preview, material selection, and brush sizing are active. */
  readonly brush: boolean;
  /** Whether clearing the world to an empty stage is supported in this mode. */
  readonly clear: boolean;
  /** Whether primary (left-button) drag orbits the camera instead of painting. */
  readonly primaryDragOrbits: boolean;
}

export interface DriveTelemetry {
  /** Active vehicle driving map (`"proving-ground"` or `"crater"`). */
  readonly map: DriveMapId;
  /** Currently driven vehicle, or `null` when the player is walking on foot. */
  readonly vehicle: DriveVehicleId | null;
  /** Nearest vehicle within boarding range when on foot, or `null`. */
  readonly nearbyVehicle: DriveVehicleId | null;
  readonly speed: number;
  readonly rpm: number;
  readonly gear: number;
  readonly power: number;
  readonly torque: number;
  readonly contacts: MaterialId[];
  /** Normalized loader scoop / excavator bucket fill ratio in `[0, 1]`. */
  readonly scoopFill?: number;
  /** True when the hydraulic bucket/arm is physically supporting/lifting the chassis. */
  readonly scoopSupporting?: boolean;
  /** World-space bucket pitch / retention angle in degrees (`+` curled, `-` tipped down). */
  readonly scoopPitchDeg?: number;
  /** Excavator upper-house turntable slew angle in degrees (`[-180, 180]`, `+` right). */
  readonly slewDeg?: number;
  /** Live Crater Escape mission objective progress when on the `"crater"` map. */
  readonly objective?: CraterObjectiveState | null;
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

const PARKED_VEHICLE_COMMAND: DrivingCommand = {
  throttle: 0,
  steer: 0,
  brake: 1,
  handbrake: 1,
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
  readonly createExcavatorOverlay?: (excavator: Excavator) => VoxelSceneOverlay;
  readonly createPlayerOverlay?: (
    player: PlayerCharacter,
    getVehicles: () => PlayerVehicleMounts | null,
  ) => VoxelSceneOverlay;
  readonly createCourseBallsOverlay?: (system: CourseBallSystem) => VoxelSceneOverlay;
  readonly createCoursePropsOverlay?: (layout: CoursePropsLayout) => VoxelSceneOverlay;
  readonly createCraterZoneOverlay?: (
    layout: CraterMapLayout,
    tracker: CraterObjectiveTracker,
  ) => VoxelSceneOverlay;
}

interface DriveSession {
  readonly parking: VehicleParkingLayout;
  readonly player: PlayerCharacter;
  readonly playerOverlay: VoxelSceneOverlay;
  buggy: Buggy;
  buggyOverlay: VoxelSceneOverlay;
  skidSteer: SkidSteer;
  skidSteerOverlay: VoxelSceneOverlay;
  excavator: Excavator;
  excavatorOverlay: VoxelSceneOverlay;
  skidMarksOverlay: SkidMarksOverlay;
  mountedVehicle: DriveVehicleId | null;
  nearbyVehicle: DriveVehicleId | null;
  prevBuggyVy: number;
  prevPlayerGrounded: boolean;
  prevWalkCycle: number;
  exhaustStepCounter: number;
  readonly tracks: WheelTracks;
  readonly skidSteerTerrain: SkidSteerTerrain;
  readonly excavatorTerrain: ExcavatorTerrain;
  readonly wallImpact: BuggyWallImpact;
  readonly input: DrivingInput;
  readonly targets: [VehicleTarget, VehicleTarget, VehicleTarget];
  readonly allVehicles: [Buggy, SkidSteer, Excavator];
  readonly vehicleMounts: { buggy: Buggy; skidsteer: SkidSteer; excavator: Excavator };
}

function buildSkidSteerCameraPreset(skidSteer: SkidSteer): OrbitCameraPreset {
  const halfL = SKID_STEER_TRACK_LENGTH * 0.5;
  const halfG = SKID_STEER_TRACK_GAUGE * 0.5;
  return createVehicleCameraPreset({
    chassis: skidSteer.chassis,
    wheels: [
      { y: skidSteer.chassis.y - 6, radius: 10, forward: halfL + 7, right: -halfG },
      { y: skidSteer.chassis.y - 6, radius: 10, forward: halfL + 7, right: halfG },
      { y: skidSteer.chassis.y - 6, radius: 10, forward: -halfL - 7, right: -halfG },
      { y: skidSteer.chassis.y - 6, radius: 10, forward: -halfL - 7, right: halfG },
    ],
  });
}

function buildExcavatorCameraPreset(excavator: Excavator): OrbitCameraPreset {
  const halfL = EXCAVATOR_TRACK_LENGTH * 0.5;
  const halfG = EXCAVATOR_TRACK_GAUGE * 0.5;
  return createVehicleCameraPreset({
    chassis: excavator.chassis,
    wheels: [
      { y: excavator.chassis.y - 6.5, radius: 13, forward: halfL + 16, right: -(halfG + 5) },
      { y: excavator.chassis.y - 6.5, radius: 13, forward: halfL + 16, right: halfG + 5 },
      {
        y: excavator.chassis.y - 6.5,
        radius: 13,
        forward: -(halfL + 16),
        right: -(halfG + 5),
      },
      { y: excavator.chassis.y - 6.5, radius: 13, forward: -(halfL + 16), right: halfG + 5 },
    ],
  });
}

/**
 * Interactive vehicle proving ground featuring an on-foot player character and all three
 * vehicles (Buggy, Skid-steer, Excavator) parked live in the world so the player can walk up
 * and enter or exit any machine freely.
 */
export class DriveGameMode implements GameMode {
  readonly id = "drive" as const;
  readonly capabilities = DRIVE_CAPABILITIES;
  readonly tuning = new BuggyTuning();

  private readonly sandboxWorld: VoxelWorld;
  private readonly worldConfig: ResolvedWorldSizeConfig;
  private readonly craterWorldConfig: ResolvedWorldSizeConfig;
  private readonly createBuggy: BuggyFactory;
  private readonly createBuggyOverlay: (buggy: Buggy) => VoxelSceneOverlay;
  private readonly createSkidSteerOverlay: (loader: SkidSteer) => VoxelSceneOverlay;
  private readonly createExcavatorOverlay: (excavator: Excavator) => VoxelSceneOverlay;
  private readonly createPlayerOverlay: (
    player: PlayerCharacter,
    getVehicles: () => PlayerVehicleMounts | null,
  ) => VoxelSceneOverlay;
  private readonly createCourseBallsOverlay: (system: CourseBallSystem) => VoxelSceneOverlay;
  private readonly createCoursePropsOverlay: (layout: CoursePropsLayout) => VoxelSceneOverlay;
  private readonly createCraterZoneOverlay: (
    layout: CraterMapLayout,
    tracker: CraterObjectiveTracker,
  ) => VoxelSceneOverlay;
  private activeMapId: DriveMapId;
  private world: VoxelWorld | null = null;
  private session: DriveSession | null = null;
  private ballSystem: CourseBallSystem | null = null;
  private ballsOverlay: VoxelSceneOverlay | null = null;
  private propSystem: CoursePropSystem | null = null;
  private propsOverlay: VoxelSceneOverlay | null = null;
  private craterLayoutState: CraterMapLayout | null = null;
  private craterObjectiveState: CraterObjectiveTracker | null = null;
  private craterZoneOverlay: VoxelSceneOverlay | null = null;

  private readonly playerCmdScratch = {
    moveForward: 0,
    moveRight: 0,
    jump: false,
    sprint: false,
    cameraAzimuth: 0,
  };
  private readonly playerTargetScratch = { x: 0, y: 0, z: 0 };
  private readonly objectiveFocusScratch = { x: 0, y: 0, z: 0 };

  constructor(
    sandboxWorld: VoxelWorld,
    worldConfig: ResolvedWorldSizeConfig,
    createBuggy: BuggyFactory = (world, start, tuning) => new Buggy(world, start, tuning),
    overlayFactories: DriveOverlayFactories = {},
    craterWorldConfig: ResolvedWorldSizeConfig = worldConfig,
    initialMap: DriveMapId = "proving-ground",
  ) {
    this.sandboxWorld = sandboxWorld;
    this.worldConfig = worldConfig;
    this.craterWorldConfig = craterWorldConfig;
    this.activeMapId = initialMap;
    this.createBuggy = createBuggy;
    this.createBuggyOverlay =
      overlayFactories.createBuggyOverlay ?? ((buggy) => new BuggyMeshOverlay(buggy));
    this.createSkidSteerOverlay =
      overlayFactories.createSkidSteerOverlay ?? ((loader) => new SkidSteerMeshOverlay(loader));
    this.createExcavatorOverlay =
      overlayFactories.createExcavatorOverlay ??
      ((excavator) => new ExcavatorMeshOverlay(excavator));
    this.createPlayerOverlay =
      overlayFactories.createPlayerOverlay ??
      ((player, getVehicles) => new PlayerMeshOverlay(player, getVehicles));
    this.createCourseBallsOverlay =
      overlayFactories.createCourseBallsOverlay ?? ((system) => new CourseBallsOverlay(system));
    this.createCoursePropsOverlay =
      overlayFactories.createCoursePropsOverlay ?? ((layout) => new CoursePropsOverlay(layout));
    this.createCraterZoneOverlay =
      overlayFactories.createCraterZoneOverlay ??
      ((layout, tracker) => new CraterZoneOverlay(layout, tracker));
  }

  get mapId(): DriveMapId {
    return this.activeMapId;
  }

  get craterLayout(): CraterMapLayout | null {
    return this.craterLayoutState;
  }

  get craterObjective(): CraterObjectiveTracker | null {
    return this.craterObjectiveState;
  }

  /** Switch the active Drive map (re-seeding and mounting cleanly if Drive mode is active). */
  setMap(ctx: GameModeContext, mapId: DriveMapId): boolean {
    if (this.activeMapId === mapId && this.world !== null) {
      return false;
    }
    this.activeMapId = mapId;
    if (this.world !== null) {
      this.disposeSession(ctx);
      this.disposeBalls(ctx);
      this.disposeProps(ctx);
      this.disposeCraterZone(ctx);
      this.world.resetImpact();
      const nextWorld = this.acquireWorld();
      const switchedWorld = ctx.setWorld(nextWorld);
      this.seedAndMountCourse(ctx, nextWorld, switchedWorld);
      return true;
    }
    return true;
  }

  get player(): PlayerCharacter | null {
    return this.session?.player ?? null;
  }

  get mountedVehicle(): DriveVehicleId | null {
    return this.session?.mountedVehicle ?? null;
  }

  get nearbyVehicle(): DriveVehicleId | null {
    return this.session?.nearbyVehicle ?? null;
  }

  get buggy(): Buggy | null {
    return this.session?.buggy ?? null;
  }

  get skidSteer(): SkidSteer | null {
    return this.session?.skidSteer ?? null;
  }

  get excavator(): Excavator | null {
    return this.session?.excavator ?? null;
  }

  get balls(): CourseBallSystem | null {
    return this.ballSystem;
  }

  get props(): CoursePropSystem | null {
    return this.propSystem;
  }

  /** Board a specific vehicle (or the closest vehicle within boarding reach when omitted). */
  enterVehicle(ctx: GameModeContext, vehicleId?: DriveVehicleId, immediateCamera = false): boolean {
    if (!this.session) {
      return false;
    }
    if (this.session.mountedVehicle !== null) {
      return false;
    }
    const targetId = vehicleId ?? this.session.nearbyVehicle;
    if (!targetId) {
      return false;
    }
    this.session.player.mount(targetId);
    this.session.mountedVehicle = targetId;
    this.session.nearbyVehicle = null;
    this.applyVehicleCameraPreset(ctx, targetId, immediateCamera);
    ctx.notifyHud();
    return true;
  }

  /** Step out of the currently driven vehicle onto clear ground beside it. */
  exitVehicle(ctx: GameModeContext, immediateCamera = false): boolean {
    if (!this.session || this.session.mountedVehicle === null) {
      return false;
    }
    const currentId = this.session.mountedVehicle;
    const vehicle = this.getVehicleById(this.session, currentId);
    const others = this.session.targets.filter((target) => target.id !== currentId);
    const exitPose = this.session.player.computeVehicleExitPose(currentId, vehicle, others);
    this.session.player.dismount(exitPose);
    this.session.mountedVehicle = null;
    this.session.nearbyVehicle = this.session.player.findNearestVehicle(this.session.targets);
    ctx.camera.applyPreset(createPlayerCameraPreset(this.session.player), immediateCamera);
    ctx.notifyHud();
    return true;
  }

  /** Enter the nearby vehicle if on foot, or exit the current vehicle if mounted. */
  toggleVehicleMount(ctx: GameModeContext, immediateCamera = false): boolean {
    if (!this.session) {
      return false;
    }
    if (this.session.mountedVehicle !== null) {
      return this.exitVehicle(ctx, immediateCamera);
    }
    return this.enterVehicle(ctx, undefined, immediateCamera);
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
    if (this.activeMapId === "crater") {
      this.disposeBalls(ctx);
      const layout = world.seedCraterMap();
      this.craterLayoutState = layout;
      if (frameWorld) {
        ctx.renderer.frameWorld(world);
      }
      this.mountCraterProps(ctx, world, layout);
      this.mountCraterZone(ctx, layout);
      this.spawnSession(ctx, world, layout.parking);
      this.syncCraterObjective(0);
      return;
    }

    this.disposeCraterZone(ctx);
    this.craterLayoutState = null;
    const layout = world.seedDrivingCourse();
    if (frameWorld) {
      ctx.renderer.frameWorld(world);
    }
    this.mountBalls(ctx, world, layout);
    this.mountProps(ctx, world, layout);
    const parking = computeVehicleParkingLayout(layout, world.height, world);
    this.spawnSession(ctx, world, parking);
  }

  step(ctx: GameModeContext, dtSeconds: number): void {
    const session = this.session;
    const world = this.world;
    if (!session || !world) {
      return;
    }

    const {
      buggy,
      skidSteer,
      excavator,
      player,
      input,
      tracks,
      skidSteerTerrain,
      excavatorTerrain,
      wallImpact,
      mountedVehicle,
    } = session;

    // 1. Step all three vehicles: mounted vehicle receives live player input, parked vehicles hold brakes.
    const buggyCmd = mountedVehicle === "buggy" ? input : PARKED_VEHICLE_COMMAND;
    const skidCmd = mountedVehicle === "skidsteer" ? input : PARKED_VEHICLE_COMMAND;
    const exCmd = mountedVehicle === "excavator" ? input : PARKED_VEHICLE_COMMAND;

    this.ballSystem?.prepareBuggySupport(buggy);
    buggy.step(
      buggyCmd,
      dtSeconds,
      mountedVehicle === "buggy" || Math.abs(buggy.speed) > 1 ? tracks.onRoll : undefined,
      mountedVehicle === "buggy" || Math.abs(buggy.speed) > 1 ? wallImpact.onWallImpact : undefined,
    );

    this.ballSystem?.prepareBuggySupport(skidSteer);
    skidSteer.step(
      skidCmd,
      dtSeconds,
      mountedVehicle === "skidsteer" || Math.abs(skidSteer.speed) > 1 ? tracks.onRoll : undefined,
      mountedVehicle === "skidsteer" || Math.abs(skidSteer.speed) > 1
        ? wallImpact.onWallImpact
        : undefined,
      mountedVehicle === "skidsteer" || Math.abs(skidSteer.speed) > 0.5
        ? skidSteerTerrain.onStep
        : undefined,
    );

    this.ballSystem?.prepareBuggySupport(excavator);
    excavator.step(
      exCmd,
      dtSeconds,
      mountedVehicle === "excavator" || Math.abs(excavator.speed) > 1 ? tracks.onRoll : undefined,
      mountedVehicle === "excavator" || Math.abs(excavator.speed) > 1
        ? wallImpact.onWallImpact
        : undefined,
      mountedVehicle === "excavator" || Math.abs(excavator.speed) > 0.5
        ? excavatorTerrain.onStep
        : undefined,
    );

    // 2. Resolve vehicle-to-vehicle and vehicle-to-prop collisions.
    resolveVehiclePairCollision(
      buggy,
      VEHICLE_ENVELOPES.buggy,
      skidSteer,
      VEHICLE_ENVELOPES.skidsteer,
    );
    resolveVehiclePairCollision(
      buggy,
      VEHICLE_ENVELOPES.buggy,
      excavator,
      VEHICLE_ENVELOPES.excavator,
    );
    resolveVehiclePairCollision(
      skidSteer,
      VEHICLE_ENVELOPES.skidsteer,
      excavator,
      VEHICLE_ENVELOPES.excavator,
    );

    this.propSystem?.resolveBuggyCollision(buggy);
    this.propSystem?.resolveBuggyCollision(skidSteer);
    this.propSystem?.resolveBuggyCollision(excavator);

    // 3. Recover any vehicle that fell off the finite world edge without rewinding the world.
    let recoveredMounted = false;
    if (session.buggy.chassis.y < 0) {
      this.respawnSingleVehicle(ctx, world, session, "buggy");
      recoveredMounted = recoveredMounted || session.mountedVehicle === "buggy";
    }
    if (session.skidSteer.chassis.y < 0) {
      this.respawnSingleVehicle(ctx, world, session, "skidsteer");
      recoveredMounted = recoveredMounted || session.mountedVehicle === "skidsteer";
    }
    if (session.excavator.chassis.y < 0) {
      this.respawnSingleVehicle(ctx, world, session, "excavator");
      recoveredMounted = recoveredMounted || session.mountedVehicle === "excavator";
    }

    // 4. Tire/track spray, deterministic diesel exhaust wisps, and impact/speed camera juice.
    if (session.mountedVehicle !== null && !recoveredMounted) {
      const activeVehicle = this.getVehicleById(session, session.mountedVehicle);
      emitBuggyTireSpray(world, activeVehicle, input, dtSeconds);

      if (session.mountedVehicle === "buggy") {
        const speedRatio = Math.min(1, Math.abs(buggy.speed) / 145);
        ctx.camera.setTargetFov(38 + speedRatio * 7.5);
        const landingImpact = buggy.suspension.vy - session.prevBuggyVy;
        if (landingImpact > 24) {
          ctx.camera.addImpulse(Math.min(2.2, (landingImpact - 20) * 0.045));
        }
      } else {
        ctx.camera.setTargetFov(38);
      }
    } else {
      ctx.camera.setTargetFov(38);
    }
    session.prevBuggyVy = buggy.suspension.vy;

    // Deterministic diesel exhaust puffs for heavy machines when engines are working.
    session.exhaustStepCounter += 1;
    if (
      session.mountedVehicle === "excavator" &&
      excavator.rpm > 950 &&
      session.exhaustStepCounter % (excavator.torque > 180 ? 6 : 16) === 0
    ) {
      const yaw = excavator.chassis.heading + excavator.arm.slewAngle;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const exX = excavator.chassis.x + -18.2 * cosY - 9.5 * sinY;
      const exY = excavator.chassis.y + 30.8;
      const exZ = excavator.chassis.z + -18.2 * sinY + 9.5 * cosY;
      world.spawnDust(
        exX,
        exY,
        exZ,
        (world.nextFloat() - 0.5) * 3,
        10 + world.nextFloat() * 5,
        (world.nextFloat() - 0.5) * 3,
        MaterialId.Stone,
        3,
        1.35 + world.nextFloat() * 0.5,
        24,
      );
    } else if (
      session.mountedVehicle === "skidsteer" &&
      skidSteer.rpm > 1050 &&
      session.exhaustStepCounter % (skidSteer.torque > 150 ? 6 : 16) === 0
    ) {
      const cosY = Math.cos(skidSteer.chassis.heading);
      const sinY = Math.sin(skidSteer.chassis.heading);
      const exX = skidSteer.chassis.x + -19.8 * cosY - -7.2 * sinY;
      const exY = skidSteer.chassis.y + 27.0;
      const exZ = skidSteer.chassis.z + -19.8 * sinY + -7.2 * cosY;
      world.spawnDust(
        exX,
        exY,
        exZ,
        (world.nextFloat() - 0.5) * 3,
        9 + world.nextFloat() * 4,
        (world.nextFloat() - 0.5) * 3,
        MaterialId.Stone,
        3,
        1.15 + world.nextFloat() * 0.45,
        22,
      );
    }

    // 5. Step on-foot player locomotion, collisions, footstep puffs, and vehicle proximity detection.
    if (session.mountedVehicle === null) {
      this.playerCmdScratch.moveForward = input.moveForward;
      this.playerCmdScratch.moveRight = input.moveRight;
      this.playerCmdScratch.jump = input.jump;
      this.playerCmdScratch.sprint = input.sprint;
      this.playerCmdScratch.cameraAzimuth = ctx.camera.azimuth;
      player.step(this.playerCmdScratch, dtSeconds);

      // Deterministic boot footstep & landing dust puffs on soft terrain.
      const softGround =
        player.groundMaterial === MaterialId.Earth ||
        player.groundMaterial === MaterialId.Sand ||
        player.groundMaterial === MaterialId.Grass ||
        player.groundMaterial === MaterialId.Snow ||
        player.groundMaterial === MaterialId.Clay;
      const justLanded = player.grounded && !session.prevPlayerGrounded;
      const footstepCrossed =
        player.grounded &&
        player.sprintBlend > 0.35 &&
        Math.floor(player.walkCycle / Math.PI) !== Math.floor(session.prevWalkCycle / Math.PI);
      if (softGround && (justLanded || footstepCrossed)) {
        const puffCount = justLanded ? 3 : 1;
        for (let p = 0; p < puffCount; p += 1) {
          world.spawnDust(
            player.x + (world.nextFloat() - 0.5) * 4,
            player.y + 0.8,
            player.z + (world.nextFloat() - 0.5) * 4,
            (world.nextFloat() - 0.5) * 6,
            4 + world.nextFloat() * 4,
            (world.nextFloat() - 0.5) * 6,
            player.groundMaterial,
            world.nextInt(4),
            0.85 + world.nextFloat() * 0.45,
            16,
          );
        }
      }
      session.prevPlayerGrounded = player.grounded;
      session.prevWalkCycle = player.walkCycle;

      player.resolveVehicleCollision(session.buggy, VEHICLE_ENVELOPES.buggy);
      player.resolveVehicleCollision(session.skidSteer, VEHICLE_ENVELOPES.skidsteer);
      player.resolveVehicleCollision(session.excavator, VEHICLE_ENVELOPES.excavator);
      this.propSystem?.resolvePlayerCollision(player);

      if (player.y < -20) {
        player.setPose(session.parking.player);
        ctx.camera.applyPreset(createPlayerCameraPreset(player), true);
      }

      const nextNearby = player.findNearestVehicle(session.targets);
      if (nextNearby !== session.nearbyVehicle) {
        session.nearbyVehicle = nextNearby;
        ctx.notifyHud();
      }
    } else {
      session.nearbyVehicle = null;
    }

    // 6. Advance course balls against all three vehicles and the on-foot player.
    this.ballSystem?.step(session.allVehicles, dtSeconds, this.tuning.gravity, player);

    // 6b. Update Crater Escape objective tracking (notifying HUD immediately on collection changes).
    if (this.syncCraterObjective(dtSeconds)) {
      ctx.notifyHud();
    }

    // 7. Follow the driven vehicle or on-foot player with the camera.
    if (recoveredMounted) {
      ctx.notifyHud();
    } else if (session.mountedVehicle !== null) {
      const activeVehicle = this.getVehicleById(session, session.mountedVehicle);
      ctx.camera.followTarget(
        activeVehicle.chassis,
        DRIVE_CAMERA_FRAMING.azimuthOffset - activeVehicle.chassis.heading,
      );
    } else {
      this.playerTargetScratch.x = player.x;
      this.playerTargetScratch.y = player.y + PLAYER_CAMERA_TARGET_Y;
      this.playerTargetScratch.z = player.z;
      ctx.camera.followPosition(
        this.playerTargetScratch,
        PLAYER_CAMERA_FRAMING.azimuthOffset - player.heading,
      );
    }
  }

  exit(ctx: GameModeContext): void {
    this.disposeSession(ctx);
    this.disposeBalls(ctx);
    this.disposeProps(ctx);
    this.disposeCraterZone(ctx);
    ctx.camera.setTerrainHeightSampler(null);
    ctx.camera.setTargetFov(38);
    this.craterLayoutState = null;
    this.world?.resetImpact();
    this.world = null;
  }

  getDriveTelemetry(): DriveTelemetry | null {
    const session = this.session;
    if (!session) {
      return null;
    }
    const objective = this.craterObjectiveState?.getSnapshot() ?? null;
    if (session.mountedVehicle === "buggy") {
      const { speed, drivetrain, wheels } = session.buggy;
      return {
        map: this.activeMapId,
        vehicle: "buggy",
        nearbyVehicle: null,
        speed,
        rpm: drivetrain.rpm,
        gear: drivetrain.gear,
        power: drivetrain.power,
        torque: drivetrain.torque,
        contacts: wheels.map((wheel) => wheel.material),
        objective,
      };
    }
    if (session.mountedVehicle === "skidsteer") {
      const loader = session.skidSteer;
      const gear = loader.speed < -0.5 ? -1 : 1;
      return {
        map: this.activeMapId,
        vehicle: "skidsteer",
        nearbyVehicle: null,
        speed: loader.speed,
        rpm: loader.rpm,
        gear,
        power: loader.power,
        torque: loader.torque,
        contacts: loader.tracks.map((corner) => corner.material),
        scoopFill: loader.bucket.cargoCount / loader.bucket.cargoCapacity,
        scoopSupporting: loader.bucket.supportingNose,
        scoopPitchDeg: Math.round((loader.bucket.worldPitch * 180) / Math.PI),
        objective,
      };
    }
    if (session.mountedVehicle === "excavator") {
      const ex = session.excavator;
      const gear = ex.speed < -0.5 ? -1 : 1;
      return {
        map: this.activeMapId,
        vehicle: "excavator",
        nearbyVehicle: null,
        speed: ex.speed,
        rpm: ex.rpm,
        gear,
        power: ex.power,
        torque: ex.torque,
        contacts: ex.tracks.map((corner) => corner.material),
        scoopFill: ex.arm.cargoCount / ex.arm.cargoCapacity,
        scoopSupporting: ex.arm.supportingChassis,
        scoopPitchDeg: Math.round((ex.arm.retainPitch * 180) / Math.PI),
        slewDeg: Math.round((ex.arm.slewAngle * 180) / Math.PI),
        objective,
      };
    }

    // On-foot player telemetry.
    return {
      map: this.activeMapId,
      vehicle: null,
      nearbyVehicle: session.nearbyVehicle,
      speed: session.player.speed,
      rpm: 0,
      gear: 0,
      power: 0,
      torque: 0,
      contacts: [session.player.groundMaterial],
      objective,
    };
  }

  private getVehicleById(session: DriveSession, id: DriveVehicleId): Buggy {
    if (id === "skidsteer") return session.skidSteer;
    if (id === "excavator") return session.excavator;
    return session.buggy;
  }

  private applyVehicleCameraPreset(
    ctx: GameModeContext,
    vehicleId: DriveVehicleId,
    snap: boolean,
  ): void {
    const session = this.session;
    if (!session) {
      return;
    }
    if (vehicleId === "excavator") {
      ctx.camera.applyPreset(buildExcavatorCameraPreset(session.excavator), snap);
    } else if (vehicleId === "skidsteer") {
      ctx.camera.applyPreset(buildSkidSteerCameraPreset(session.skidSteer), snap);
    } else {
      ctx.camera.applyPreset(createVehicleCameraPreset(session.buggy), snap);
    }
  }

  private acquireWorld(): VoxelWorld {
    const cfg = this.activeMapId === "crater" ? this.craterWorldConfig : this.worldConfig;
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

  private spawnSession(
    ctx: GameModeContext,
    world: VoxelWorld,
    parking: VehicleParkingLayout,
  ): void {
    this.disposeSession(ctx);

    const tracks = new WheelTracks(world);
    const skidSteerTerrain = new SkidSteerTerrain(world);
    const excavatorTerrain = new ExcavatorTerrain(world);
    const wallImpact = new BuggyWallImpact(world);
    const input = new DrivingInput();

    const buggy = this.createBuggy(world, parking.buggy, this.tuning);
    const skidSteer = new SkidSteer(world, parking.skidsteer);
    const excavator = new Excavator(world, parking.excavator);
    const player = new PlayerCharacter(world, parking.player);

    const buggyOverlay = this.createBuggyOverlay(buggy);
    const skidSteerOverlay = this.createSkidSteerOverlay(skidSteer);
    const excavatorOverlay = this.createExcavatorOverlay(excavator);
    const vehicleMounts = { buggy, skidsteer: skidSteer, excavator };
    const playerOverlay = this.createPlayerOverlay(player, () =>
      this.session ? this.session.vehicleMounts : null,
    );

    const targets: [VehicleTarget, VehicleTarget, VehicleTarget] = [
      { id: "buggy", vehicle: buggy, envelope: VEHICLE_ENVELOPES.buggy },
      { id: "skidsteer", vehicle: skidSteer, envelope: VEHICLE_ENVELOPES.skidsteer },
      { id: "excavator", vehicle: excavator, envelope: VEHICLE_ENVELOPES.excavator },
    ];
    const allVehicles: [Buggy, SkidSteer, Excavator] = [buggy, skidSteer, excavator];
    const skidMarksOverlay = new SkidMarksOverlay(() =>
      this.session ? this.session.allVehicles : [],
    );

    this.session = {
      parking,
      player,
      playerOverlay,
      buggy,
      buggyOverlay,
      skidSteer,
      skidSteerOverlay,
      excavator,
      excavatorOverlay,
      skidMarksOverlay,
      mountedVehicle: null,
      nearbyVehicle: player.findNearestVehicle(targets),
      prevBuggyVy: buggy.suspension.vy,
      prevPlayerGrounded: player.grounded,
      prevWalkCycle: player.walkCycle,
      exhaustStepCounter: 0,
      tracks,
      skidSteerTerrain,
      excavatorTerrain,
      wallImpact,
      input,
      targets,
      allVehicles,
      vehicleMounts,
    };

    ctx.renderer.addOverlay(buggyOverlay);
    ctx.renderer.addOverlay(skidSteerOverlay);
    ctx.renderer.addOverlay(excavatorOverlay);
    ctx.renderer.addOverlay(playerOverlay);
    ctx.renderer.addOverlay(skidMarksOverlay);
    ctx.camera.setTerrainHeightSampler((x, z) => {
      const ix = Math.floor(x);
      const iz = Math.floor(z);
      if (ix < 0 || ix >= world.width || iz < 0 || iz >= world.depth) {
        return Number.NEGATIVE_INFINITY;
      }
      const sy = world.getSurfaceY(ix, iz);
      return sy >= 0 ? sy + 1 : Number.NEGATIVE_INFINITY;
    });
    ctx.camera.applyPreset(createPlayerCameraPreset(player), true);
  }

  private respawnSingleVehicle(
    ctx: GameModeContext,
    world: VoxelWorld,
    session: DriveSession,
    id: DriveVehicleId,
  ): void {
    const isMounted = session.mountedVehicle === id;
    if (isMounted) {
      ctx.clearInteraction();
      session.input.resetKeys();
    }

    if (id === "skidsteer") {
      session.skidSteerTerrain.dispose();
      if (session.skidSteer.bucket.cargoCount > 0) {
        this.depositSkidSteerCargo(world, session.skidSteer);
      }
      ctx.renderer.removeOverlay(session.skidSteerOverlay);
      const next = new SkidSteer(world, session.parking.skidsteer);
      const nextOverlay = this.createSkidSteerOverlay(next);
      session.skidSteer = next;
      session.skidSteerOverlay = nextOverlay;
      session.targets[1] = {
        id: "skidsteer",
        vehicle: next,
        envelope: VEHICLE_ENVELOPES.skidsteer,
      };
      session.allVehicles[1] = next;
      session.vehicleMounts.skidsteer = next;
      ctx.renderer.addOverlay(nextOverlay);
    } else if (id === "excavator") {
      session.excavatorTerrain.dispose();
      if (session.excavator.arm.cargoCount > 0) {
        this.depositExcavatorCargo(world, session.excavator);
      }
      ctx.renderer.removeOverlay(session.excavatorOverlay);
      const next = new Excavator(world, session.parking.excavator);
      const nextOverlay = this.createExcavatorOverlay(next);
      session.excavator = next;
      session.excavatorOverlay = nextOverlay;
      session.targets[2] = {
        id: "excavator",
        vehicle: next,
        envelope: VEHICLE_ENVELOPES.excavator,
      };
      session.allVehicles[2] = next;
      session.vehicleMounts.excavator = next;
      ctx.renderer.addOverlay(nextOverlay);
    } else {
      ctx.renderer.removeOverlay(session.buggyOverlay);
      const next = this.createBuggy(world, session.parking.buggy, this.tuning);
      const nextOverlay = this.createBuggyOverlay(next);
      session.buggy = next;
      session.buggyOverlay = nextOverlay;
      session.targets[0] = { id: "buggy", vehicle: next, envelope: VEHICLE_ENVELOPES.buggy };
      session.allVehicles[0] = next;
      session.vehicleMounts.buggy = next;
      ctx.renderer.addOverlay(nextOverlay);
    }

    if (isMounted) {
      this.applyVehicleCameraPreset(ctx, id, true);
    }
  }

  /** Return any scooped voxels back to the world terrain before respawning the skid-steer. */
  private depositSkidSteerCargo(world: VoxelWorld, loader: SkidSteer): void {
    this.depositCargoPile(
      world,
      Math.floor(loader.bucket.edgeWorldX),
      Math.floor(loader.bucket.edgeWorldZ),
      (out) => loader.popCargo(out),
    );
  }

  /** Return any dug voxels back to the world terrain before respawning the excavator. */
  private depositExcavatorCargo(world: VoxelWorld, excavator: Excavator): void {
    this.depositCargoPile(
      world,
      Math.floor(excavator.arm.edgeWorldX),
      Math.floor(excavator.arm.edgeWorldZ),
      (out) => excavator.popCargo(out),
    );
  }

  private depositCargoPile(
    world: VoxelWorld,
    cx: number,
    cz: number,
    pop: (out: { material: MaterialId; shade: number; localZ: number }) => boolean,
  ): void {
    const cargo = { material: MaterialId.Earth as MaterialId, shade: 0, localZ: 0 };
    const span = 21;
    const half = 10;
    const patchSize = span * span;
    let cursor = 0;
    while (pop(cargo)) {
      let placed = false;
      for (let tries = 0; tries < patchSize * 2; tries += 1) {
        const slot = (cursor + tries) % patchSize;
        const ringBoost = tries >= patchSize ? 1 : 0;
        const ox = (slot % span) - half;
        const oz = Math.floor(slot / span) - half;
        const rx = cx + ox * (1 + ringBoost);
        const rz = cz + oz * (1 + ringBoost);
        if (!world.inBounds(rx, 0, rz)) continue;
        const topY = world.getSurfaceY(rx, rz);
        const py = Math.max(0, topY + 1);
        if (py < world.height && world.placeDebrisVoxel(rx, py, rz, cargo.material, cargo.shade)) {
          cursor = (slot + 1) % patchSize;
          placed = true;
          break;
        }
      }
      if (!placed) {
        break;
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

  private mountCraterProps(ctx: GameModeContext, world: VoxelWorld, layout: CraterMapLayout): void {
    this.disposeProps(ctx);
    const propsLayout = createCraterMapProps(layout, world);
    if (!propsLayout) {
      return;
    }
    const system = new CoursePropSystem(propsLayout);
    const overlay = this.createCoursePropsOverlay(propsLayout);
    this.propSystem = system;
    this.propsOverlay = overlay;
    ctx.renderer.addOverlay(overlay);
  }

  private mountCraterZone(ctx: GameModeContext, layout: CraterMapLayout): void {
    this.disposeCraterZone(ctx);
    const tracker = new CraterObjectiveTracker(layout.collectionZone);
    const overlay = this.createCraterZoneOverlay(layout, tracker);
    this.craterObjectiveState = tracker;
    this.craterZoneOverlay = overlay;
    ctx.renderer.addOverlay(overlay);
  }

  private disposeCraterZone(ctx: GameModeContext): void {
    if (this.craterZoneOverlay) {
      ctx.renderer.removeOverlay(this.craterZoneOverlay);
      this.craterZoneOverlay = null;
    }
    this.craterObjectiveState = null;
  }

  private syncCraterObjective(dtSeconds: number): boolean {
    const tracker = this.craterObjectiveState;
    const session = this.session;
    if (!tracker || !session) {
      return false;
    }
    if (session.mountedVehicle !== null) {
      const v = this.getVehicleById(session, session.mountedVehicle);
      this.objectiveFocusScratch.x = v.chassis.x;
      this.objectiveFocusScratch.y = v.chassis.y;
      this.objectiveFocusScratch.z = v.chassis.z;
    } else {
      this.objectiveFocusScratch.x = session.player.x;
      this.objectiveFocusScratch.y = session.player.y;
      this.objectiveFocusScratch.z = session.player.z;
    }
    return tracker.step(session.vehicleMounts, this.objectiveFocusScratch, dtSeconds);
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
    this.session.skidSteerTerrain.dispose();
    this.session.excavatorTerrain.dispose();
    this.session.input.dispose();
    ctx.renderer.removeOverlay(this.session.buggyOverlay);
    ctx.renderer.removeOverlay(this.session.skidSteerOverlay);
    ctx.renderer.removeOverlay(this.session.excavatorOverlay);
    ctx.renderer.removeOverlay(this.session.playerOverlay);
    ctx.renderer.removeOverlay(this.session.skidMarksOverlay);
    this.session = null;
  }
}
