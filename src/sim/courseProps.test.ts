import { describe, expect, it } from "vitest";
import { Buggy } from "./buggy.ts";
import { createDefaultCourseBallSpawns } from "./courseBallSpawns.ts";
import {
  CoursePropSystem,
  createDefaultCourseProps,
  REFERENCE_CUBE_SIZE_VOXELS,
} from "./courseProps.ts";
import {
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
  VOXELS_PER_METER,
} from "./voxelCourse.ts";
import { VoxelWorld } from "./voxelWorld.ts";

describe("courseProps", () => {
  it("omits scale props on compact worlds and builds true-to-scale trees and a 1x1x1m reference cube on the default course", () => {
    const compact = computeDrivingCourseLayout(480, 32, 192, 0x517cc1b7);
    expect(createDefaultCourseProps(compact, 32, 192)).toBeNull();

    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = world.seedDrivingCourse();
    const propsA = createDefaultCourseProps(layout, world.height, world.depth, world);
    const propsB = createDefaultCourseProps(layout, world.height, world.depth, world);

    expect(propsA).not.toBeNull();
    expect(propsA).toEqual(propsB);
    if (!propsA) return;

    // Reference cube is an exact 1 x 1 x 1 meter (20 x 20 x 20 voxel) block near spawn, clear of center lane.
    const { referenceCube, trees, shrubs, boulders, posts } = propsA;
    expect(referenceCube.size).toBe(REFERENCE_CUBE_SIZE_VOXELS);
    expect(referenceCube.size).toBe(VOXELS_PER_METER);
    expect(referenceCube.y).toBe(layout.corridor.surfaceY + 1);
    expect(Math.abs(referenceCube.z - layout.corridor.centerZ)).toBeGreaterThanOrEqual(42);
    expect(
      Math.hypot(referenceCube.x - layout.start.x, referenceCube.z - layout.start.z),
    ).toBeLessThan(120);

    // True-to-scale trees across all three biome styles (5m..11m tall = 100..220 voxels).
    expect(trees.length).toBeGreaterThan(25);
    const kinds = new Set(trees.map((t) => t.kind));
    expect(kinds.has("pine")).toBe(true);
    expect(kinds.has("snow_pine")).toBe(true);
    expect(kinds.has("deciduous")).toBe(true);

    for (const tree of trees) {
      const heightMeters = tree.height / VOXELS_PER_METER;
      expect(heightMeters).toBeGreaterThanOrEqual(4.8);
      expect(heightMeters).toBeLessThanOrEqual(11.0);
      expect(tree.trunkRadius).toBeGreaterThanOrEqual(0.15 * VOXELS_PER_METER);
      expect(tree.trunkRadius).toBeLessThanOrEqual(0.35 * VOXELS_PER_METER);
      expect(tree.canopyRadius).toBeGreaterThanOrEqual(1.3 * VOXELS_PER_METER);
      expect(tree.canopyRadius).toBeLessThanOrEqual(3.0 * VOXELS_PER_METER);
      // Clear of center driving strip and hill test lanes.
      expect(Math.abs(tree.z - layout.corridor.centerZ)).toBeGreaterThan(60);
      if (layout.hill && tree.x >= layout.hill.minX - 40) {
        expect(Math.abs(tree.z - (layout.corridor.centerZ - 120))).toBeGreaterThan(42);
        expect(Math.abs(tree.z - (layout.corridor.centerZ + 120))).toBeGreaterThan(42);
      }
    }

    // Also includes eye-level shrubs, boulders, and 1.2 m section marker posts.
    expect(shrubs.length).toBeGreaterThan(5);
    expect(boulders.length).toBeGreaterThanOrEqual(4);
    expect(posts.length).toBeGreaterThanOrEqual(layout.boundaries.length * 2);
    for (const post of posts) {
      expect(post.height).toBeCloseTo(1.2 * VOXELS_PER_METER, 5);
    }

    // No tree trunk or reference cube overlaps any default course ball spawn.
    const balls = createDefaultCourseBallSpawns(layout);
    for (const ball of balls) {
      expect(Math.hypot(ball.x - referenceCube.x, ball.z - referenceCube.z)).toBeGreaterThan(
        ball.radius + referenceCube.size * 0.5,
      );
      for (const tree of trees) {
        expect(Math.hypot(ball.x - tree.x, ball.z - tree.z)).toBeGreaterThan(
          ball.radius + tree.trunkRadius,
        );
      }
    }
  });

  it("blocks and deflects the buggy solidly against the 1m reference cube and tree trunks", () => {
    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = world.seedDrivingCourse();
    const propsLayout = createDefaultCourseProps(layout, world.height, world.depth, world);
    if (!propsLayout) throw new Error("Expected props layout");
    const system = new CoursePropSystem(propsLayout);
    const { referenceCube, trees } = propsLayout;

    // Drive straight into the 1x1x1m reference cube: buggy cannot pass through it.
    const cubeBuggy = new Buggy(world, {
      x: referenceCube.x - 55,
      y: referenceCube.y,
      z: referenceCube.z,
      heading: 0,
    });
    cubeBuggy.speed = 60;
    for (let t = 0; t < 60; t += 1) {
      cubeBuggy.step({ throttle: 0.6, brake: 0, steer: 0 });
      system.resolveBuggyCollision(cubeBuggy);
    }
    expect(cubeBuggy.chassis.x).toBeLessThan(referenceCube.x - referenceCube.size * 0.5);

    // Drive straight into a tree trunk on flat ground: buggy stops outside the trunk cylinder.
    const targetTree =
      trees.find((tree) => tree.x < 400 && tree.y === layout.corridor.surfaceY + 1) ?? trees[0];
    if (!targetTree) throw new Error("Expected at least one tree");
    const treeBuggy = new Buggy(world, {
      x: targetTree.x - 55,
      y: targetTree.y,
      z: targetTree.z,
      heading: 0,
    });
    treeBuggy.speed = 50;
    for (let t = 0; t < 60; t += 1) {
      treeBuggy.step({ throttle: 0.5, brake: 0, steer: 0 });
      system.resolveBuggyCollision(treeBuggy);
    }
    expect(
      Math.hypot(treeBuggy.chassis.x - targetTree.x, treeBuggy.chassis.z - targetTree.z),
    ).toBeGreaterThan(targetTree.trunkRadius + 20);
  });
});
