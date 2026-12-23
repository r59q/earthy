import { describe, expect, it } from "vitest";
import {
  computeCraterMapLayout,
  DEFAULT_CRATER_MAP_DEPTH,
  DEFAULT_CRATER_MAP_HEIGHT,
  DEFAULT_CRATER_MAP_WIDTH,
  isInsideCollectionZoneFootprint,
  sampleCraterRoadCenterX,
} from "./craterMap.ts";
import { createCraterMapProps } from "./craterProps.ts";

describe("createCraterMapProps", () => {
  it("populates trees, shrubs, boulders, roadside posts, and a 1m cube without blocking vehicles, road, dig corridor, or pad", () => {
    const layout = computeCraterMapLayout(
      DEFAULT_CRATER_MAP_WIDTH,
      DEFAULT_CRATER_MAP_HEIGHT,
      DEFAULT_CRATER_MAP_DEPTH,
      0x517cc1b7,
    );
    const propsA = createCraterMapProps(layout);
    const propsB = createCraterMapProps(layout);

    expect(propsA).not.toBeNull();
    expect(propsA).toEqual(propsB);
    if (!propsA) return;

    expect(propsA.trees.length).toBeGreaterThan(40);
    expect(propsA.posts.length).toBeGreaterThan(10);
    expect(propsA.boulders.length).toBeGreaterThan(5);
    expect(propsA.referenceCube.size).toBe(20);

    // No tree, shrub, or boulder may overlap the road, Collection Point pad, or starting machines.
    for (const prop of [...propsA.trees, ...propsA.shrubs, ...propsA.boulders]) {
      const roadCX = sampleCraterRoadCenterX(prop.z, layout);
      expect(Math.abs(prop.x - roadCX)).toBeGreaterThan(layout.road.width * 0.5);
      expect(isInsideCollectionZoneFootprint(prop.x, prop.z, layout.collectionZone, 0)).toBe(false);

      for (const pose of [
        layout.parking.buggy,
        layout.parking.skidsteer,
        layout.parking.excavator,
        layout.parking.player,
      ]) {
        expect(Math.hypot(prop.x - pose.x, prop.z - pose.z)).toBeGreaterThan(24);
      }
    }

    // Crater-side roadside posts leave a wide unobstructed entry gap directly across from the Collection Point.
    for (const post of propsA.posts) {
      const roadCX = sampleCraterRoadCenterX(post.z, layout);
      if (post.x < roadCX) {
        const blocksExitGap =
          post.z >= layout.collectionZone.minZ - 85 && post.z <= layout.collectionZone.maxZ + 85;
        expect(blocksExitGap).toBe(false);
      }
    }
  });
});
