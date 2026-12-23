import { afterEach, describe, expect, it, vi } from "vitest";
import type {
  BrushPreviewState,
  CameraPose,
  MutableRay3D,
  Ray3D,
  Vec3Like,
  VoxelRendererStats,
  VoxelSceneContext,
  VoxelSceneOverlay,
  VoxelWorldRenderer,
} from "../render/voxelRenderer.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { EarthyGame, type GameHudSnapshot } from "./earthyGame.ts";

function createMockCanvas() {
  const listeners = new Map<string, Set<EventListener>>();
  return {
    clientWidth: 960,
    clientHeight: 600,
    dataset: {} as Record<string, string>,
    getBoundingClientRect: () => ({
      left: 0,
      top: 0,
      width: 960,
      height: 600,
      right: 960,
      bottom: 600,
      x: 0,
      y: 0,
      toJSON() {
        return this;
      },
    }),
    addEventListener(type: string, listener: EventListener) {
      let set = listeners.get(type);
      if (!set) {
        set = new Set();
        listeners.set(type, set);
      }
      set.add(listener);
    },
    removeEventListener(type: string, listener: EventListener) {
      listeners.get(type)?.delete(listener);
    },
    setPointerCapture: vi.fn(),
    releasePointerCapture: vi.fn(),
    hasPointerCapture: vi.fn(() => false),
  } as unknown as HTMLCanvasElement;
}

function createMockRenderer(): VoxelWorldRenderer {
  const overlays = new Set<VoxelSceneOverlay>();
  let cameraPose = {
    position: { x: 100, y: 80, z: 100 } as Vec3Like,
    target: { x: 20, y: 5, z: 20 } as Vec3Like,
    fov: 38,
  };
  const stats: VoxelRendererStats = {
    totalChunks: 0,
    activeOpaqueChunks: 0,
    activeWaterChunks: 0,
    lastRebuiltChunks: 0,
    totalRebuiltChunks: 0,
    boulderVisible: false,
    activeClodInstances: 0,
    activeEjectaInstances: 0,
    activeDustInstances: 0,
  };

  return {
    isFallback: false,
    fallbackReason: null,
    stats,
    render(world: VoxelWorld, alpha = 1) {
      for (const overlay of overlays) overlay.update(world, alpha, 0);
    },
    resize: vi.fn(),
    dispose: vi.fn(),
    frameWorld: vi.fn(),
    setCameraPose(pose: CameraPose) {
      cameraPose = {
        position: { ...pose.position },
        target: { ...pose.target },
        fov: pose.fov ?? cameraPose.fov,
      };
    },
    setCameraOrbit(azimuth: number, elevation: number, distance: number, target?: Vec3Like) {
      const t = target ?? cameraPose.target;
      const cosE = Math.cos(elevation);
      cameraPose = {
        position: {
          x: t.x + Math.sin(azimuth) * cosE * distance,
          y: t.y + Math.sin(elevation) * distance,
          z: t.z + Math.cos(azimuth) * cosE * distance,
        },
        target: { ...t },
        fov: cameraPose.fov,
      };
    },
    getCameraPose: () => cameraPose,
    screenToRay(_ndcX: number, _ndcY: number, out?: MutableRay3D): Ray3D {
      const ray = { origin: { x: 0, y: 20, z: 0 }, direction: { x: 0, y: -1, z: 0 } };
      if (out) {
        Object.assign(out.origin, ray.origin);
        Object.assign(out.direction, ray.direction);
        return out;
      }
      return ray;
    },
    clientToRay: () => null,
    addOverlay(overlay: VoxelSceneOverlay) {
      overlays.add(overlay);
    },
    removeOverlay(overlay: VoxelSceneOverlay) {
      if (overlays.delete(overlay)) overlay.dispose();
    },
    getSceneContext: (): VoxelSceneContext | null => null,
    setBrushPreview(_preview: BrushPreviewState | null) {},
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("EarthyGame — Crater Escape map integration", () => {
  it("boots into Crater Escape, tracks objective state, and switches cleanly between Crater, Proving Ground, and Sandbox", () => {
    vi.stubGlobal("requestAnimationFrame", () => 1);
    vi.stubGlobal("cancelAnimationFrame", vi.fn());
    const browser = Object.assign(new EventTarget(), { document: new EventTarget() });
    vi.stubGlobal("window", browser);

    const snapshots: GameHudSnapshot[] = [];
    const game = new EarthyGame({
      canvas: createMockCanvas(),
      width: 32,
      height: 24,
      depth: 32,
      initialMode: "drive",
      initialDriveMap: "crater",
      driveWorld: { width: 256, height: 24, depth: 120, chunkSize: 16 },
      craterWorld: { width: 768, height: 128, depth: 768, chunkSize: 32 },
      seed: 1337,
      renderer: createMockRenderer(),
      onHudUpdate: (s) => snapshots.push(s),
    });

    try {
      game.start();
      expect(game.mode).toBe("drive");
      expect(game.driveMap).toBe("crater");
      expect(game.craterLayout).not.toBeNull();
      expect(game.craterObjective).not.toBeNull();
      expect(game.courseBalls).toBeNull();

      const snap = snapshots.at(-1);
      expect(snap?.driveMap).toBe("crater");
      expect(snap?.drive?.map).toBe("crater");
      expect(snap?.drive?.objective?.collectedCount).toBe(0);
      expect(snap?.drive?.objective?.totalCount).toBe(3);
      expect(snap?.drive?.objective?.completed).toBe(false);

      // All 3 machines are available to enter from inside the crater.
      expect(game.enterVehicle("excavator", true)).toBe(true);
      expect(game.mountedVehicle).toBe("excavator");
      expect(game.exitVehicle(true)).toBe(true);

      // Moving all 3 machines to the roadside Collection Point completes the mission on the next tick.
      const zone = game.craterLayout?.collectionZone;
      if (!zone || !game.buggy || !game.skidSteer || !game.excavator) {
        throw new Error("Missing crater vehicles or collection zone");
      }
      game.buggy.chassis.x = zone.centerX;
      game.buggy.chassis.y = zone.groundY + 14;
      game.buggy.chassis.z = zone.centerZ - 42;
      game.skidSteer.chassis.x = zone.centerX;
      game.skidSteer.chassis.y = zone.groundY + 12;
      game.skidSteer.chassis.z = zone.centerZ;
      game.excavator.chassis.x = zone.centerX;
      game.excavator.chassis.y = zone.groundY + 13;
      game.excavator.chassis.z = zone.centerZ + 44;

      game.stepOnce();
      expect(game.craterObjective?.completed).toBe(true);
      expect(snapshots.at(-1)?.drive?.objective?.collectedCount).toBe(3);
      expect(snapshots.at(-1)?.drive?.objective?.completed).toBe(true);

      // Reset restarts the crater map with 0/3 collected.
      game.resetDemo();
      expect(game.craterObjective?.collectedCount).toBe(0);
      expect(game.craterObjective?.completed).toBe(false);

      // Switch to Proving Ground: clears crater objective and uses proving-ground dimensions.
      game.setDriveMap("proving-ground");
      expect(game.driveMap).toBe("proving-ground");
      expect(game.craterLayout).toBeNull();
      expect(game.craterObjective).toBeNull();
      expect(game.world.width).toBe(256);
      expect(snapshots.at(-1)?.drive?.objective).toBeNull();

      // Switch to Sandbox and back to Crater Escape directly.
      game.setMode("sandbox");
      expect(game.mode).toBe("sandbox");
      expect(game.world.width).toBe(32);

      game.setDriveMap("crater");
      expect(game.mode).toBe("drive");
      expect(game.driveMap).toBe("crater");
      expect(game.world.width).toBe(768);
      expect(game.craterObjective?.collectedCount).toBe(0);
    } finally {
      game.dispose();
    }
  });
});
