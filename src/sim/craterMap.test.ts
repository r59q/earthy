import { describe, expect, it } from "vitest";
import { Buggy } from "./buggy.ts";
import {
  computeCraterMapLayout,
  DEFAULT_CRATER_MAP_CHUNK_SIZE,
  DEFAULT_CRATER_MAP_DEPTH,
  DEFAULT_CRATER_MAP_HEIGHT,
  DEFAULT_CRATER_MAP_WIDTH,
  sampleCraterMapSurfaceY,
  sampleCraterRoadCenterX,
  sampleCraterRoadSurfaceY,
  seedCraterMap,
} from "./craterMap.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import { CHUNK_UNIFORM } from "./voxelStorage.ts";
import { VoxelWorld } from "./voxelWorld.ts";

describe("craterMap", () => {
  it("seeds deterministically with a level crater floor, diggable earthen rim walls, Stone road, and roadside Collection Point", () => {
    const worldA = new VoxelWorld(384, 128, 384, 0x12345678, 32);
    const worldB = new VoxelWorld(384, 128, 384, 0x12345678, 32);

    const layoutA = worldA.seedCraterMap();
    const layoutB = seedCraterMap(worldB);

    expect(layoutA).toEqual(layoutB);
    expect(worldA.matchesWorld(worldB, true)).toBe(true);

    // 1. All three machines and the player spawn inside the flat crater floor at floor elevation.
    const floorGroundY = layoutA.floorSurfaceY + 1;
    for (const pose of [
      layoutA.parking.excavator,
      layoutA.parking.skidsteer,
      layoutA.parking.buggy,
      layoutA.parking.player,
    ]) {
      expect(pose.y).toBe(floorGroundY);
      const dist = Math.hypot(pose.x - layoutA.craterCenterX, pose.z - layoutA.craterCenterZ);
      expect(dist).toBeLessThan(layoutA.floorRadius);
      expect(worldA.getSurfaceY(Math.floor(pose.x), Math.floor(pose.z))).toBe(
        layoutA.floorSurfaceY,
      );
    }

    // 2. Crater rim encloses the basin in all 4 cardinal directions well above the crater floor.
    const rimCheckDist = layoutA.rimRadius + 16;
    for (const [dx, dz] of [
      [rimCheckDist, 0],
      [-rimCheckDist, 0],
      [0, rimCheckDist],
      [0, -rimCheckDist],
    ] as const) {
      const rx = Math.round(layoutA.craterCenterX + dx);
      const rz = Math.round(layoutA.craterCenterZ + dz);
      expect(worldA.getSurfaceY(rx, rz)).toBeGreaterThanOrEqual(layoutA.rimRoadSurfaceY - 4);
    }

    // 3. The entire +X digging bluff (above bedrockTopY) is strictly diggable (hardness < 0.85).
    const wallMinX = Math.floor(layoutA.craterCenterX + layoutA.floorRadius);
    const wallMaxX = Math.floor(layoutA.craterCenterX + layoutA.rimRadius + 6);
    for (let z = layoutA.craterCenterZ - 32; z <= layoutA.craterCenterZ + 32; z += 4) {
      for (let x = wallMinX; x <= wallMaxX; x += 2) {
        const topY = worldA.getSurfaceY(x, z);
        for (let y = layoutA.bedrockTopY; y <= topY; y += 1) {
          const mat = worldA.get(x, y, z);
          expect(mat).not.toBe(MaterialId.Empty);
          expect(MATERIALS[mat].hardness).toBeLessThan(0.85);
        }
      }
    }

    // 4. Sweeping highland road and roadside Collection Point pad are paved Stone at rim elevation.
    const roadX = Math.round(sampleCraterRoadCenterX(layoutA.craterCenterZ, layoutA));
    const roadY = sampleCraterRoadSurfaceY(layoutA.craterCenterZ, layoutA);
    expect(worldA.getSurfaceY(roadX, layoutA.craterCenterZ)).toBe(roadY);
    expect(worldA.get(roadX, roadY, layoutA.craterCenterZ)).toBe(MaterialId.Stone);

    const zone = layoutA.collectionZone;
    for (let z = zone.minZ + 4; z < zone.maxZ - 4; z += 12) {
      for (let x = zone.minX + 4; x < zone.maxX - 4; x += 12) {
        const sy = worldA.getSurfaceY(x, z);
        expect(sy).toBe(layoutA.rimRoadSurfaceY);
        expect(worldA.get(x, sy, z)).toBe(MaterialId.Stone);
      }
    }

    // 5. Sand pockets are repose-stable and do not avalanche on initial cellular ticks.
    const initialSnap = worldA.snapshot();
    for (let i = 0; i < 30; i += 1) {
      worldA.step(1 / 60);
    }
    expect(worldA.matchesSnapshot(initialSnap, false)).toBe(true);
  });

  it("blocks a buggy from simply driving straight out of the undug crater wall", () => {
    const world = new VoxelWorld(384, 128, 384, 0x517cc1b7, 32);
    const layout = world.seedCraterMap();
    const buggy = new Buggy(world, layout.parking.buggy);

    for (let i = 0; i < 360; i += 1) {
      buggy.step({ throttle: 1, steer: 0, brake: 0, handbrake: 0 }, 1 / 60);
    }

    // Without digging a ramp, the buggy remains well below the rim road elevation.
    expect(buggy.chassis.y).toBeLessThan(layout.rimRoadSurfaceY - 10);
  });

  it("computes the full 1536x224x1536 large crater layout with uniform buried chunks and spacious pad", () => {
    const layout = computeCraterMapLayout(
      DEFAULT_CRATER_MAP_WIDTH,
      DEFAULT_CRATER_MAP_HEIGHT,
      DEFAULT_CRATER_MAP_DEPTH,
      0x517cc1b7,
    );

    expect(layout.width).toBe(1536);
    expect(layout.height).toBe(224);
    expect(layout.depth).toBe(1536);
    expect(layout.rimRoadSurfaceY - layout.floorSurfaceY).toBeGreaterThanOrEqual(70);
    expect(layout.collectionZone.maxX - layout.collectionZone.minX).toBeGreaterThanOrEqual(180);
    expect(layout.collectionZone.maxZ - layout.collectionZone.minZ).toBeGreaterThanOrEqual(240);

    // Verify back crater rim rises substantially taller than the road rim for dramatic framing.
    const backRimY = sampleCraterMapSurfaceY(
      layout.craterCenterX - layout.rimRadius - 24,
      layout.craterCenterZ,
      layout,
    );
    expect(backRimY).toBeGreaterThan(layout.rimRoadSurfaceY + 20);

    // Verify uniform buried chunk optimization activates cleanly on a representative medium world.
    const mediumWorld = new VoxelWorld(512, 160, 512, 0x517cc1b7, DEFAULT_CRATER_MAP_CHUNK_SIZE);
    mediumWorld.seedCraterMap();
    let uniformClayChunks = 0;
    let uniformStoneChunks = 0;
    for (let i = 0; i < mediumWorld.storage.chunkCount; i += 1) {
      if (mediumWorld.storage.states[i] === CHUNK_UNIFORM) {
        if (mediumWorld.storage.uniformMaterials[i] === MaterialId.Clay) uniformClayChunks += 1;
        if (mediumWorld.storage.uniformMaterials[i] === MaterialId.Stone) uniformStoneChunks += 1;
      }
    }
    expect(uniformClayChunks).toBeGreaterThan(0);
    expect(uniformStoneChunks).toBeGreaterThan(0);
  });
});
