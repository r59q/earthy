import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const FRAME = 0x273342;
const PAINT = 0xff8126;
const METAL = 0xc3cbd0;

const BASE_WHEEL_RADIUS = 0.6;
const BASE_WHEELBASE = 3;
const BASE_TRACK = 2;
const BASE_HUB_OFFSET_Y = -0.5;
const BASE_AXLE_THICKNESS = 0.18;
const BASE_INNER_CLEARANCE_HALF_WIDTH = 0.76;
const TIRE_TREAD_HALF_WIDTH_RATIO = 0.4;
const UNIT_Z = new THREE.Vector3(0, 0, 1);

export interface BuggyChassisPose {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly bank: number;
}

export interface BuggyWheelPose {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly forward: number;
  readonly right: number;
  readonly steering: number;
  readonly roll: number;
}

export interface BuggyPoseSource {
  readonly chassis: BuggyChassisPose;
  readonly wheels: readonly BuggyWheelPose[];
}

export interface BuggyDimensions {
  readonly wheelRadius: number;
  readonly maxWheelRadius: number;
  readonly wheelbase: number;
  readonly track: number;
  readonly midX: number;
  readonly midZ: number;
  readonly hubOffsetY: number;
  readonly scaleX: number;
  readonly scaleY: number;
  readonly bodyScaleZ: number;
  readonly bodyOffsetY: number;
  readonly axleThickness: number;
}

/**
 * Derive proportional mesh build dimensions directly from a simulated buggy's
 * live tire radii, hub offsets, and chassis/hub vertical offset.
 */
export function measureBuggyDimensions(buggy: BuggyPoseSource): BuggyDimensions {
  const { chassis, wheels } = buggy;
  let radiusSum = 0;
  let radiusCount = 0;
  let maxWheelRadius = 0;
  let hubYSum = 0;
  let minForward = Number.POSITIVE_INFINITY;
  let maxForward = Number.NEGATIVE_INFINITY;
  let minRight = Number.POSITIVE_INFINITY;
  let maxRight = Number.NEGATIVE_INFINITY;

  for (const wheel of wheels) {
    if (Number.isFinite(wheel.radius) && wheel.radius > 0) {
      radiusSum += wheel.radius;
      radiusCount += 1;
      if (wheel.radius > maxWheelRadius) {
        maxWheelRadius = wheel.radius;
      }
    }
    hubYSum += wheel.y;
    if (wheel.forward < minForward) minForward = wheel.forward;
    if (wheel.forward > maxForward) maxForward = wheel.forward;
    if (wheel.right < minRight) minRight = wheel.right;
    if (wheel.right > maxRight) maxRight = wheel.right;
  }

  const wheelRadius = radiusCount > 0 ? radiusSum / radiusCount : BASE_WHEEL_RADIUS;
  const safeMaxRadius = maxWheelRadius > 0 ? maxWheelRadius : wheelRadius;
  const scaleY = wheelRadius / BASE_WHEEL_RADIUS;

  const hasLongitudinal = Number.isFinite(minForward) && Number.isFinite(maxForward);
  const rawWheelbase = hasLongitudinal ? maxForward - minForward : 0;
  const wheelbase = rawWheelbase > 1e-6 ? rawWheelbase : BASE_WHEELBASE * scaleY;
  const midX = hasLongitudinal ? (minForward + maxForward) * 0.5 : 0;

  const hasLateral = Number.isFinite(minRight) && Number.isFinite(maxRight);
  const rawTrack = hasLateral ? maxRight - minRight : 0;
  const track = rawTrack > 1e-6 ? rawTrack : BASE_TRACK * scaleY;
  const midZ = hasLateral ? (minRight + maxRight) * 0.5 : 0;

  const scaleX = wheelbase / BASE_WHEELBASE;
  const rawScaleZ = track / BASE_TRACK;
  // Keep body tub and side rails comfortably clear of the inner tire treads even on narrow tracks.
  const innerHalfTrack = track * 0.5 - TIRE_TREAD_HALF_WIDTH_RATIO * safeMaxRadius;
  const maxBodyScaleZ =
    innerHalfTrack > 0.05 ? innerHalfTrack / BASE_INNER_CLEARANCE_HALF_WIDTH : rawScaleZ;
  const bodyScaleZ = Math.min(rawScaleZ, maxBodyScaleZ);

  const rawHubOffsetY = wheels.length > 0 ? hubYSum / wheels.length - chassis.y : Number.NaN;
  const hubOffsetY = Number.isFinite(rawHubOffsetY) ? rawHubOffsetY : BASE_HUB_OFFSET_Y * scaleY;
  const bodyOffsetY = hubOffsetY - BASE_HUB_OFFSET_Y * scaleY;
  const axleThickness = BASE_AXLE_THICKNESS * Math.min(scaleX, scaleY);

  return {
    wheelRadius,
    maxWheelRadius: safeMaxRadius,
    wheelbase,
    track,
    midX,
    midZ,
    hubOffsetY,
    scaleX,
    scaleY,
    bodyScaleZ,
    bodyOffsetY,
    axleThickness,
  };
}

// Bake the colored parts once so each independently moving part takes one draw.
function colored(geometry: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
  const color = new THREE.Color(hex);
  const colors = new THREE.Float32BufferAttribute(
    new Float32Array(geometry.getAttribute("position").count * 3),
    3,
  );
  for (let i = 0; i < colors.count; i++) {
    colors.setXYZ(i, color.r, color.g, color.b);
  }
  return geometry.setAttribute("color", colors);
}

function box(x: number, y: number, z: number, color: number): THREE.BufferGeometry {
  return colored(new THREE.BoxGeometry(x, y, z), color);
}

/** Voxel units about the chassis center, nose along +X and driver's right along +Z. */
function chassisGeometry(dims: BuggyDimensions): THREE.BufferGeometry {
  const parts = [
    box(3.9, 0.22, 1.15, FRAME).translate(0, -0.34, 0),
    box(3.8, 0.36, 1.25, PAINT).translate(0, -0.08, 0),
    box(1.2, 0.22, 1.22, PAINT).rotateZ(-0.15).translate(1.3, 0.12, 0),
    box(0.82, 0.24, 1.2, FRAME).translate(-1.41, 0.18, 0),
    box(1.45, 0.1, 1.48, PAINT).translate(-0.15, 1.22, 0),
    box(0.12, 0.12, 1.44, FRAME).translate(-0.82, 1.13, 0),
    box(0.12, 0.12, 1.44, FRAME).translate(0.5, 1.13, 0),
  ];
  for (const side of [-1, 1]) {
    parts.push(
      box(0.16, 0.16, 1.44, METAL).translate(side * 1.98, -0.26, 0),
      box(0.08, 0.2, 0.29, 0xfff2ae).translate(1.92, 0, side * 0.43),
      box(0.08, 0.17, 0.3, 0xe22528).translate(-1.92, -0.06, side * 0.43),
      // Bucket seats, side rails and raked roll cage.
      box(0.2, 0.72, 0.48, FRAME)
        .rotateZ(0.16)
        .translate(-0.42, 0.43, side * 0.32),
      box(0.2, 0.2, 0.34, FRAME).translate(-0.49, 0.84, side * 0.32),
      box(1.53, 0.22, 0.14, PAINT).translate(-0.05, 0.17, side * 0.65),
      box(0.1, 1.16, 0.1, FRAME)
        .rotateZ(-0.15)
        .translate(-0.9, 0.6, side * 0.65),
      box(0.1, 1.1, 0.1, FRAME)
        .rotateZ(0.35)
        .translate(0.68, 0.65, side * 0.65),
      box(0.08, 1.02, 0.08, METAL)
        .rotateZ(-0.7)
        .translate(-1.18, 0.7, side * 0.55),
    );
  }
  const merged = mergeGeometries(parts);
  merged.scale(dims.scaleX, dims.scaleY, dims.bodyScaleZ);
  merged.translate(dims.midX, dims.bodyOffsetY, dims.midZ);
  return merged;
}

/** Unit-length axle beam along local Z; scaled and oriented per-frame between live left/right hubs. */
function axleGeometry(thickness: number): THREE.BufferGeometry {
  return box(thickness, thickness, 1, FRAME);
}

/** Unit radius, axle along Z. Both faces have a bright index mark for reading roll. */
function wheelGeometry(): THREE.BufferGeometry {
  function disc(radius: number, width: number, color: number) {
    return colored(new THREE.CylinderGeometry(radius, radius, width, 20), color).rotateX(
      Math.PI / 2,
    );
  }
  const parts = [
    disc(0.93, 0.76, 0x20232b),
    disc(0.58, 0.8, METAL),
    disc(0.46, 0.82, FRAME),
    disc(0.18, 0.9, PAINT),
  ];
  for (let i = 0; i < 20; i++) {
    parts.push(
      box(0.21, 0.1, 0.8, 0x303641)
        .translate(0, 0.945, 0)
        .rotateZ((i * Math.PI) / 10),
    );
  }
  for (let i = 0; i < 5; i++) {
    parts.push(
      box(0.12, 0.36, 0.84, i === 0 ? PAINT : METAL)
        .translate(0, 0.32, 0)
        .rotateZ((i * 2 * Math.PI) / 5),
    );
  }
  return mergeGeometries(parts);
}

export class BuggyMeshOverlay implements VoxelSceneOverlay {
  private readonly buggy: BuggyPoseSource;
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.8,
  });
  private readonly tire = wheelGeometry();
  private readonly axle: THREE.BufferGeometry;
  readonly dimensions: BuggyDimensions;
  readonly chassis: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  readonly axles: readonly [
    THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>,
    THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>,
  ];
  readonly wheels: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>[];
  private readonly invChassisQuat = new THREE.Quaternion();
  private readonly localLeft = new THREE.Vector3();
  private readonly localRight = new THREE.Vector3();
  private readonly localDir = new THREE.Vector3();
  private disposed = false;

  constructor(buggy: BuggyPoseSource) {
    this.buggy = buggy;
    this.dimensions = measureBuggyDimensions(buggy);
    this.chassis = new THREE.Mesh(chassisGeometry(this.dimensions), this.material);
    this.axle = axleGeometry(this.dimensions.axleThickness);
    this.axles = [
      new THREE.Mesh(this.axle, this.material),
      new THREE.Mesh(this.axle, this.material),
    ];
    this.chassis.add(...this.axles);
    this.wheels = buggy.wheels.map((wheel) => {
      const mesh = new THREE.Mesh(this.tire, this.material);
      mesh.scale.setScalar(wheel.radius);
      return mesh;
    });
    for (const mesh of [this.chassis, ...this.axles, ...this.wheels]) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
    this.update();
  }

  attach({ overlayRoot }: VoxelSceneContext): void {
    if (!this.disposed) {
      overlayRoot.add(this.chassis, ...this.wheels);
    }
  }

  update(): void {
    const body = this.buggy.chassis;
    this.chassis.position.copy(body);
    this.chassis.rotation.set(-body.bank, -body.heading, body.pitch, "YZX");
    this.invChassisQuat.copy(this.chassis.quaternion).invert();

    // Align front and rear axles directly between live world-space left/right hubs.
    this.alignAxle(this.axles[0], this.buggy.wheels[0], this.buggy.wheels[1], body);
    this.alignAxle(this.axles[1], this.buggy.wheels[2], this.buggy.wheels[3], body);

    // Hubs are already in world space. Keep tires upright independent of body pitch and bank.
    for (let i = 0; i < this.wheels.length; i++) {
      const wheel = this.buggy.wheels[i];
      const mesh = this.wheels[i];
      if (wheel && mesh) {
        mesh.position.copy(wheel);
        mesh.scale.setScalar(wheel.radius);
        mesh.rotation.set(0, -body.heading - wheel.steering, -wheel.roll, "YZX");
      }
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.chassis.removeFromParent();
    for (const axle of this.axles) axle.removeFromParent();
    for (const wheel of this.wheels) wheel.removeFromParent();
    this.chassis.geometry.dispose();
    this.axle.dispose();
    this.tire.dispose();
    this.material.dispose();
  }

  private alignAxle(
    axle: THREE.Mesh,
    left: BuggyWheelPose | undefined,
    right: BuggyWheelPose | undefined,
    body: BuggyChassisPose,
  ): void {
    if (!left || !right) {
      axle.scale.set(1, 1, 0);
      return;
    }
    this.localLeft
      .set(left.x - body.x, left.y - body.y, left.z - body.z)
      .applyQuaternion(this.invChassisQuat);
    this.localRight
      .set(right.x - body.x, right.y - body.y, right.z - body.z)
      .applyQuaternion(this.invChassisQuat);
    axle.position.addVectors(this.localLeft, this.localRight).multiplyScalar(0.5);
    this.localDir.subVectors(this.localRight, this.localLeft);
    const span = this.localDir.length();
    if (span > 1e-6) {
      this.localDir.divideScalar(span);
      axle.quaternion.setFromUnitVectors(UNIT_Z, this.localDir);
      axle.scale.set(1, 1, span);
    } else {
      axle.quaternion.identity();
      axle.scale.set(1, 1, 0);
    }
  }
}
