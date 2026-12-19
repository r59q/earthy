import * as THREE from "three";
import {
  antennaGeometry,
  armGeometry,
  axleGeometry,
  chassisGeometry,
  shockGeometry,
  wheelGeometry,
} from "./buggyParts.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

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
  readonly flatLength?: number;
}

export interface BuggyPoseSource {
  readonly chassis: BuggyChassisPose;
  readonly suspension?: {
    readonly antennaForward: { readonly angle: number };
    readonly antennaRight: { readonly angle: number };
  };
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

type Part = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;

/** Rotate the ground normal back into wheel space so the tread rolls through
 * the flattened contact patch, while the rim and hub remain perfectly round. */
function deformTire(mesh: Part, rest: THREE.BufferGeometry, roll: number, flat: number): void {
  const original = rest.getAttribute("position");
  const live = mesh.geometry.getAttribute("position");
  if (flat === 0) {
    live.array.set(original.array);
    live.needsUpdate = true;
    return;
  }
  const sin = Math.sin(roll);
  const cos = Math.cos(roll);
  const sag = 1 - Math.sqrt(1 - flat * flat);
  for (let i = 0; i < live.count; i++) {
    const x = original.getX(i);
    const y = original.getY(i);
    const z = original.getZ(i);
    const down = x * sin - y * cos;
    const bulge = sag * THREE.MathUtils.clamp((down - 0.62) / 0.25, 0, 1);
    const shift = Math.min(1 - down, bulge);
    live.setXYZ(i, x + shift * sin, y - shift * cos, z * (1 + bulge * 3.8));
  }
  live.needsUpdate = true;
}

interface WheelLinks {
  readonly shock: Part;
  readonly upper: THREE.Vector3;
  readonly arm: Part;
  readonly pivot: THREE.Vector3;
}

export class BuggyMeshOverlay implements VoxelSceneOverlay {
  private readonly buggy: BuggyPoseSource;
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.8,
  });
  private readonly tire = wheelGeometry();
  private readonly resources = new Set<THREE.BufferGeometry>();
  readonly dimensions: BuggyDimensions;
  readonly chassis: Part;
  readonly axles: readonly [Part, Part];
  readonly wheels: Part[];
  readonly links: WheelLinks[];
  readonly antenna: Part[];
  private readonly invChassisQuat = new THREE.Quaternion();
  private readonly localLeft = new THREE.Vector3();
  private readonly localRight = new THREE.Vector3();
  private readonly localDir = new THREE.Vector3();
  private readonly knuckle = new THREE.Vector3();
  private disposed = false;

  constructor(buggy: BuggyPoseSource) {
    this.buggy = buggy;
    const dims = measureBuggyDimensions(buggy);
    this.dimensions = dims;
    this.chassis = this.part(chassisGeometry(dims));
    const axle = axleGeometry(dims.axleThickness);
    this.axles = [this.part(axle), this.part(axle)];
    this.chassis.add(...this.axles);

    const arm = armGeometry(dims.scaleY);
    const shock = shockGeometry(dims.scaleY);
    this.links = buggy.wheels.map((wheel) => {
      const end = Math.sign(wheel.forward - dims.midX);
      const z = dims.midZ + Math.sign(wheel.right - dims.midZ) * 0.65 * dims.bodyScaleZ;
      const link = {
        arm: this.part(arm),
        shock: this.part(shock),
        upper: new THREE.Vector3(
          dims.midX + end * 1.12 * dims.scaleX,
          dims.bodyOffsetY + 0.64 * dims.scaleY,
          z,
        ),
        pivot: new THREE.Vector3(
          dims.midX + end * 0.72 * dims.scaleX,
          dims.bodyOffsetY - 0.26 * dims.scaleY,
          z,
        ),
      };
      this.chassis.add(link.arm, link.shock);
      return link;
    });

    const rod = antennaGeometry(false);
    this.antenna = [
      this.part(rod),
      this.part(rod),
      this.part(rod),
      this.part(antennaGeometry(true)),
    ];
    let parent = this.chassis;
    for (const segment of this.antenna) {
      if (parent === this.chassis) {
        segment.position.set(
          dims.midX - 1.72 * dims.scaleX,
          dims.bodyOffsetY + 0.3 * dims.scaleY,
          dims.midZ - 0.36 * dims.bodyScaleZ,
        );
        segment.scale.setScalar(dims.scaleY);
      } else {
        segment.position.y = 0.4;
      }
      parent.add(segment);
      parent = segment;
    }

    this.wheels = buggy.wheels.map(() => {
      const tire = this.tire.clone();
      const positions = tire.getAttribute("position");
      if (positions instanceof THREE.BufferAttribute) positions.setUsage(THREE.DynamicDrawUsage);
      return this.part(tire);
    });
    this.update();
  }

  private part(geometry: THREE.BufferGeometry): Part {
    this.resources.add(geometry);
    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    return mesh;
  }

  attach({ overlayRoot }: VoxelSceneContext): void {
    if (!this.disposed) overlayRoot.add(this.chassis, ...this.wheels);
  }

  update(): void {
    const { chassis: body, suspension } = this.buggy;
    this.chassis.position.copy(body);
    this.chassis.rotation.set(-body.bank, -body.heading, body.pitch, "YZX");
    this.invChassisQuat.copy(this.chassis.quaternion).invert();
    this.alignAxle(this.axles[0], 0);
    this.alignAxle(this.axles[1], 2);

    for (const segment of this.antenna) {
      segment.rotation.x = (suspension?.antennaRight.angle ?? 0) / this.antenna.length;
      segment.rotation.z = (0.12 - (suspension?.antennaForward.angle ?? 0)) / this.antenna.length;
    }

    // Hubs are already in world space. Keep tires upright independent of body pitch and bank.
    for (let i = 0; i < this.wheels.length; i++) {
      const wheel = this.buggy.wheels[i];
      const mesh = this.wheels[i];
      if (!wheel || !mesh) continue;
      const flat = (wheel.flatLength ?? 0) / wheel.radius;
      if (mesh.rotation.z !== -wheel.roll || mesh.userData.flat !== flat) {
        deformTire(mesh, this.tire, wheel.roll, flat);
        mesh.userData.flat = flat;
      }
      mesh.position.copy(wheel);
      mesh.scale.setScalar(wheel.radius);
      mesh.rotation.set(0, -body.heading - wheel.steering, -wheel.roll, "YZX");
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.chassis.removeFromParent();
    this.chassis.clear();
    for (const wheel of this.wheels) wheel.removeFromParent();
    for (const geometry of this.resources) geometry.dispose();
    this.resources.clear();
    this.tire.dispose();
    this.material.dispose();
  }

  private alignAxle(axle: Part, index: number): void {
    const { chassis, wheels } = this.buggy;
    const left = wheels[index];
    const right = wheels[index + 1];
    if (!left || !right) {
      axle.visible = false;
      return;
    }
    this.localLeft.copy(left).sub(chassis).applyQuaternion(this.invChassisQuat);
    this.localRight.copy(right).sub(chassis).applyQuaternion(this.invChassisQuat);
    this.align(axle, this.localLeft, this.localRight);
    for (let side = 0; side < 2; side++) {
      const link = this.links[index + side];
      if (!link) continue;
      this.knuckle.lerpVectors(this.localLeft, this.localRight, side === 0 ? 0.17 : 0.83);
      this.align(link.shock, link.upper, this.knuckle);
      this.align(link.arm, link.pivot, this.knuckle);
    }
  }

  private align(mesh: Part, from: THREE.Vector3, to: THREE.Vector3): void {
    mesh.position.addVectors(from, to).multiplyScalar(0.5);
    this.localDir.subVectors(to, from);
    const span = this.localDir.length();
    mesh.scale.z = span;
    if (span > 1e-6) mesh.quaternion.setFromUnitVectors(UNIT_Z, this.localDir.divideScalar(span));
  }
}
