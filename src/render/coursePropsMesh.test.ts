import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { createDefaultCourseProps, REFERENCE_CUBE_SIZE_VOXELS } from "../sim/courseProps.ts";
import {
  computeDrivingCourseLayout,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "../sim/voxelCourse.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { CoursePropsOverlay, createReferenceCubeGeometry } from "./coursePropsMesh.ts";

describe("CoursePropsOverlay", () => {
  it("builds an exact 1x1x1m (20x20x20 vx) reference cube geometry and mounts/disposes all static props cleanly", () => {
    const cubeGeo = createReferenceCubeGeometry(REFERENCE_CUBE_SIZE_VOXELS);
    cubeGeo.computeBoundingBox();
    const box = cubeGeo.boundingBox;
    expect(box).not.toBeNull();
    if (box) {
      expect(box.max.x - box.min.x).toBeCloseTo(20, 5);
      expect(box.max.y - box.min.y).toBeCloseTo(20, 5);
      expect(box.max.z - box.min.z).toBeCloseTo(20, 5);
      expect(box.min.y).toBeCloseTo(0, 5);
      expect(box.max.y).toBeCloseTo(20, 5);
    }
    expect(cubeGeo.getAttribute("color")).toBeDefined();
    expect(cubeGeo.getAttribute("normal")).toBeDefined();
    cubeGeo.dispose();

    const layout = computeDrivingCourseLayout(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
    );
    const props = createDefaultCourseProps(
      layout,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
    );
    expect(props).not.toBeNull();
    if (!props) return;

    const overlay = new CoursePropsOverlay(props);
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    const camera = new THREE.PerspectiveCamera();
    scene.add(overlayRoot);

    overlay.attach({ scene, overlayRoot, camera });
    expect(overlayRoot.children).toContain(overlay.group);
    expect(overlay.referenceCubeMesh.castShadow).toBe(true);
    expect(overlay.referenceCubeMesh.receiveShadow).toBe(true);
    expect(overlay.staticPropsMesh.castShadow).toBe(true);
    expect(overlay.staticPropsMesh.receiveShadow).toBe(true);
    expect(overlay.referenceCubeMesh.position.x).toBeCloseTo(props.referenceCube.x, 5);
    expect(overlay.referenceCubeMesh.position.y).toBeCloseTo(props.referenceCube.y, 5);
    expect(overlay.referenceCubeMesh.position.z).toBeCloseTo(props.referenceCube.z, 5);
    expect(overlay.staticPropsMesh.geometry.getAttribute("position").count).toBeGreaterThan(1000);

    const world = new VoxelWorld(32, 16, 32, 1, 16);
    overlay.update(world, 1, 0);

    overlay.dispose();
    expect(overlayRoot.children).not.toContain(overlay.group);
    expect(overlay.group.children.length).toBe(0);
  });
});
