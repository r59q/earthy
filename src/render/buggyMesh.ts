import * as THREE from "three";
import { STEERING_RATIO } from "../sim/buggySteering.ts";
import { MaterialId } from "../sim/materials.ts";
import { markAttributeUploadRange } from "./bufferAttributes.ts";
import {
  antennaGeometry,
  armGeometry,
  axleGeometry,
  chassisGeometry,
  shockGeometry,
  steeringArmGeometry,
  steeringColumnGeometry,
  steeringLinkGeometry,
  wheelGeometry,
} from "./buggyParts.ts";
import {
  createContactShadowMesh,
  createVehicleMaterial,
  dirtTintForMaterial,
  type VehicleShaderUniforms,
} from "./vehicleMaterial.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const BASE_WHEEL_RADIUS = 0.6;
const BASE_WHEELBASE = 3;
const BASE_TRACK = 2;
const BASE_HUB_OFFSET_Y = -0.5;
const BASE_AXLE_THICKNESS = 0.18;
const BASE_INNER_CLEARANCE_HALF_WIDTH = 0.76;
const TIRE_TREAD_HALF_WIDTH_RATIO = 0.4;
const STEERING_COLUMN_TILT = 0.88;
const MAX_WHEEL_CAMBER = 0.55;
const SUSPENSION_CAMBER_PER_VOXEL = 0.022;
const UNIT_X = new THREE.Vector3(1, 0, 0);
const UNIT_Y = new THREE.Vector3(0, 1, 0);
const UNIT_Z = new THREE.Vector3(0, 0, 1);

export interface BuggyChassisPose {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly heading: number;
  readonly pitch: number;
  readonly bank: number;
  readonly qx?: number;
  readonly qy?: number;
  readonly qz?: number;
  readonly qw?: number;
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
  readonly compression?: number;
  readonly material?: MaterialId;
  readonly grounded?: boolean;
  readonly brakeForce?: number;
}

export interface BuggyPoseSource {
  readonly chassis: BuggyChassisPose;
  readonly suspension?: {
    readonly antennaForward: { readonly angle: number };
    readonly antennaRight: { readonly angle: number };
  };
  readonly steering?: {
    readonly columnAngle: number;
    readonly wheelAngle: number;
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

interface DeformableTireData {
  readonly indices: Uint16Array;
  readonly uploadStart: number;
  readonly uploadCount: number;
}

/** Collect vertex indices with radial distance > 0.62 so rigid inner rim/hub/spoke vertices are skipped. */
function buildDeformableTireIndices(rest: THREE.BufferGeometry): DeformableTireData {
  const pos = rest.getAttribute("position");
  const arr = pos.array as Float32Array;
  const indices: number[] = [];
  let minIdx = Number.POSITIVE_INFINITY;
  let maxIdx = -1;
  for (let i = 0; i < pos.count; i += 1) {
    const x = arr[i * 3] ?? 0;
    const y = arr[i * 3 + 1] ?? 0;
    if (x * x + y * y > 0.62 * 0.62) {
      indices.push(i);
      if (i < minIdx) minIdx = i;
      if (i > maxIdx) maxIdx = i;
    }
  }
  const uploadStart = maxIdx >= minIdx ? minIdx * 3 : 0;
  const uploadCount = maxIdx >= minIdx ? (maxIdx - minIdx + 1) * 3 : 0;
  return {
    indices: new Uint16Array(indices),
    uploadStart,
    uploadCount,
  };
}

/** Rotate the ground normal back into wheel space so the tread rolls through
 * the flattened contact patch, while the rim and hub remain perfectly round. */
function deformTire(
  mesh: Part,
  rest: THREE.BufferGeometry,
  deform: DeformableTireData,
  roll: number,
  flat: number,
): void {
  const original = rest.getAttribute("position").array as Float32Array;
  const liveAttr = mesh.geometry.getAttribute("position") as THREE.BufferAttribute;
  const live = liveAttr.array as Float32Array;
  const deformIndices = deform.indices;
  if (flat === 0) {
    for (let k = 0; k < deformIndices.length; k += 1) {
      const base = (deformIndices[k] ?? 0) * 3;
      live[base] = original[base] ?? 0;
      live[base + 1] = original[base + 1] ?? 0;
      live[base + 2] = original[base + 2] ?? 0;
    }
    markAttributeUploadRange(liveAttr, deform.uploadCount, deform.uploadStart);
    return;
  }
  const sin = Math.sin(roll);
  const cos = Math.cos(roll);
  const sag = 1 - Math.sqrt(1 - flat * flat);
  for (let k = 0; k < deformIndices.length; k += 1) {
    const base = (deformIndices[k] ?? 0) * 3;
    const x = original[base] ?? 0;
    const y = original[base + 1] ?? 0;
    const z = original[base + 2] ?? 0;
    const down = x * sin - y * cos;
    if (down <= 0.62) {
      live[base] = x;
      live[base + 1] = y;
      live[base + 2] = z;
      continue;
    }
    const t = Math.min(1, (down - 0.62) * 4);
    const bulge = sag * t;
    const shift = Math.min(1 - down, bulge);
    live[base] = x + shift * sin;
    live[base + 1] = y - shift * cos;
    live[base + 2] = z * (1 + bulge * 3.8);
  }
  markAttributeUploadRange(liveAttr, deform.uploadCount, deform.uploadStart);
}

interface WheelLinks {
  readonly shock: Part;
  readonly upper: THREE.Vector3;
  readonly arm: Part;
  readonly pivot: THREE.Vector3;
}

export class BuggyMeshOverlay implements VoxelSceneOverlay {
  private readonly buggy: BuggyPoseSource;
  private readonly material: THREE.MeshStandardMaterial;
  private readonly vehicleUniforms: VehicleShaderUniforms;
  private readonly contactShadow: {
    mesh: THREE.Mesh;
    geometry: THREE.PlaneGeometry;
    material: THREE.MeshBasicMaterial;
  };
  private dirtAmount = 0;
  private readonly tire = wheelGeometry();
  private readonly tireDeform = buildDeformableTireIndices(this.tire);
  private readonly lastWheelFlat: Float64Array;
  private readonly lastWheelRoll: Float64Array;
  private readonly lastRigPose: Float64Array;
  private rigPoseInitialized = false;
  private readonly resources = new Set<THREE.BufferGeometry>();
  readonly dimensions: BuggyDimensions;
  readonly chassis: Part;
  readonly axles: readonly [Part, Part];
  readonly wheels: Part[];
  readonly links: WheelLinks[];
  readonly antenna: Part[];
  readonly steeringColumn: Part;
  readonly tieRod: Part;
  readonly dragLink: Part;
  readonly pitmanArm: Part;
  readonly steeringArms: readonly [Part, Part];
  private readonly pitmanPivot: THREE.Vector3;
  private readonly steeringArmLength: number;
  private readonly pitmanArmLength: number;
  private readonly invChassisQuat = new THREE.Quaternion();
  private readonly wheelQuatScratch = new THREE.Quaternion();
  private readonly wheelStepQuat = new THREE.Quaternion();
  private readonly localLeft = new THREE.Vector3();
  private readonly localRight = new THREE.Vector3();
  private readonly localDir = new THREE.Vector3();
  private readonly knuckle = new THREE.Vector3();
  private readonly frontKnuckleLeft = new THREE.Vector3();
  private readonly frontKnuckleRight = new THREE.Vector3();
  private readonly steeringArmOffset = new THREE.Vector3();
  private readonly tieLeft = new THREE.Vector3();
  private readonly tieRight = new THREE.Vector3();
  private readonly pitmanTip = new THREE.Vector3();
  private disposed = false;

  constructor(buggy: BuggyPoseSource) {
    this.buggy = buggy;
    const matBundle = createVehicleMaterial();
    this.material = matBundle.material;
    this.vehicleUniforms = matBundle.uniforms;
    const dims = measureBuggyDimensions(buggy);
    this.dimensions = dims;
    this.chassis = this.part(chassisGeometry(dims));
    this.contactShadow = createContactShadowMesh(dims.wheelbase * 1.42, dims.track * 1.28, 0.5);
    this.contactShadow.mesh.position.set(
      dims.midX,
      dims.hubOffsetY - dims.wheelRadius * 0.92,
      dims.midZ,
    );
    this.chassis.add(this.contactShadow.mesh);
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
      this.part(rod, false),
      this.part(rod, false),
      this.part(rod, false),
      this.part(antennaGeometry(true), false),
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

    const steeringScale = Math.min(dims.scaleX, dims.scaleY, dims.bodyScaleZ);
    this.steeringColumn = this.part(steeringColumnGeometry(), false);
    this.steeringColumn.position.set(
      dims.midX + 0.55 * dims.scaleX,
      dims.bodyOffsetY + 0.3 * dims.scaleY,
      dims.midZ - 0.31 * dims.bodyScaleZ,
    );
    this.steeringColumn.scale.setScalar(steeringScale);
    this.steeringColumn.rotation.set(0, 0, STEERING_COLUMN_TILT, "ZYX");

    const steeringLink = steeringLinkGeometry(steeringScale);
    const steeringArm = steeringArmGeometry(steeringScale);
    this.tieRod = this.part(steeringLink, false);
    this.dragLink = this.part(steeringLink, false);
    this.pitmanArm = this.part(steeringArm, false);
    this.steeringArms = [this.part(steeringArm, false), this.part(steeringArm, false)];
    this.pitmanPivot = new THREE.Vector3(
      dims.midX + 1.68 * dims.scaleX,
      dims.bodyOffsetY - 0.16 * dims.scaleY,
      dims.midZ - 0.34 * dims.bodyScaleZ,
    );
    this.steeringArmLength = 0.28 * steeringScale;
    this.pitmanArmLength = 0.16 * steeringScale;
    this.chassis.add(
      this.steeringColumn,
      this.tieRod,
      this.dragLink,
      this.pitmanArm,
      ...this.steeringArms,
    );

    this.lastWheelFlat = new Float64Array(buggy.wheels.length);
    this.lastWheelRoll = new Float64Array(buggy.wheels.length).fill(Number.NaN);
    this.lastRigPose = new Float64Array(14 + buggy.wheels.length * 8);

    this.wheels = buggy.wheels.map(() => {
      const tire = this.tire.clone();
      const positions = tire.getAttribute("position");
      if (positions instanceof THREE.BufferAttribute) positions.setUsage(THREE.DynamicDrawUsage);
      return this.part(tire);
    });
    this.update();
  }

  private part(geometry: THREE.BufferGeometry, castShadow = true): Part {
    this.resources.add(geometry);
    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    return mesh;
  }

  attach({ overlayRoot }: VoxelSceneContext): void {
    if (!this.disposed) overlayRoot.add(this.chassis, ...this.wheels);
  }

  update(_world?: unknown, _alpha = 1, elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    const { chassis: body, suspension, steering, wheels } = this.buggy;

    // Update dynamic brake-light glow, antenna beacon pulse, and terrain mud/sand/snow coating.
    let braking = 0;
    let dirtTint: readonly [number, number, number] | null = null;
    let wetClean = false;
    for (let i = 0; i < wheels.length; i += 1) {
      const w = wheels[i];
      if (!w) continue;
      if ((w.brakeForce ?? 0) > 12) {
        braking = 1;
      }
      if (w.grounded && w.material !== undefined) {
        const tint = dirtTintForMaterial(w.material);
        if (tint) {
          dirtTint = tint;
        } else if (w.material === MaterialId.Water || w.material === MaterialId.Stone) {
          wetClean = true;
        }
      }
    }
    this.vehicleUniforms.uBrakeBoost.value = braking;
    this.vehicleUniforms.uBeaconPulse.value = 0.5 + 0.5 * Math.sin(elapsedSeconds * 4.2);
    if (dirtTint) {
      this.dirtAmount = Math.min(0.85, this.dirtAmount + 0.008);
      this.vehicleUniforms.uDirtColor.value.lerp(
        this.localDir.set(dirtTint[0], dirtTint[1], dirtTint[2]),
        0.08,
      );
    } else if (wetClean && this.dirtAmount > 0) {
      this.dirtAmount = Math.max(0, this.dirtAmount - 0.012);
    }
    this.vehicleUniforms.uDirtAmount.value = this.dirtAmount;

    // Skip full chassis/axle/steering/wheel rig transforms when pose and wheel state are unchanged.
    const [fl, fr, rl, rr] = wheels;
    const wheelAngle =
      steering?.wheelAngle ?? (fl && fr ? (fl.steering + fr.steering) * 0.5 : (fl?.steering ?? 0));
    const columnAngle = steering?.columnAngle ?? wheelAngle * STEERING_RATIO;
    const antFwd = suspension?.antennaForward.angle ?? 0;
    const antRight = suspension?.antennaRight.angle ?? 0;

    const rp = this.lastRigPose;
    let rigChanged = !this.rigPoseInitialized;
    const checkPose = (idx: number, val: number): void => {
      if (rp[idx] !== val) {
        rp[idx] = val;
        rigChanged = true;
      }
    };
    checkPose(0, body.x);
    checkPose(1, body.y);
    checkPose(2, body.z);
    checkPose(3, body.heading);
    checkPose(4, body.pitch);
    checkPose(5, body.bank);
    checkPose(6, body.qx ?? 0);
    checkPose(7, body.qy ?? 0);
    checkPose(8, body.qz ?? 0);
    checkPose(9, body.qw ?? 1);
    checkPose(10, wheelAngle);
    checkPose(11, columnAngle);
    checkPose(12, antFwd);
    checkPose(13, antRight);
    for (let i = 0; i < this.wheels.length; i += 1) {
      const w = wheels[i];
      if (!w) continue;
      const base = 14 + i * 8;
      checkPose(base, w.x);
      checkPose(base + 1, w.y);
      checkPose(base + 2, w.z);
      checkPose(base + 3, w.radius);
      checkPose(base + 4, w.steering);
      checkPose(base + 5, w.roll);
      checkPose(base + 6, w.flatLength ?? 0);
      checkPose(base + 7, w.compression ?? 0);
    }
    if (!rigChanged) {
      return;
    }
    this.rigPoseInitialized = true;

    this.chassis.position.copy(body);
    if (
      Math.abs(body.pitch) >= 1.4 &&
      body.qx !== undefined &&
      body.qy !== undefined &&
      body.qz !== undefined &&
      body.qw !== undefined
    ) {
      this.chassis.quaternion.set(body.qx, body.qy, body.qz, body.qw).normalize();
    } else {
      this.chassis.rotation.set(-body.bank, -body.heading, body.pitch, "YZX");
    }
    this.invChassisQuat.copy(this.chassis.quaternion).invert();
    this.alignAxle(this.axles[0], 0);
    this.alignAxle(this.axles[1], 2);

    this.steeringColumn.rotation.set(0, -columnAngle, STEERING_COLUMN_TILT, "ZYX");
    this.alignSteering(wheelAngle);

    for (const segment of this.antenna) {
      segment.rotation.x = antRight / this.antenna.length;
      segment.rotation.z = (0.12 - antFwd) / this.antenna.length;
    }

    const frontAxleBank = this.measureAxleBank(fl, fr, body.heading);
    const rearAxleBank = this.measureAxleBank(rl, rr, body.heading);
    const wheelPitch = this.measureWheelPitch(fl, fr, rl, rr);

    // Hubs are already in world space. Camber each wheel to follow its live axle slope and
    // suspension articulation; when rolled past upright camber angles, follow the full 360°
    // axle roll so tipped and inverted wheels stay aligned with their axles and kingpins.
    for (let i = 0; i < this.wheels.length; i++) {
      const wheel = this.buggy.wheels[i];
      const mesh = this.wheels[i];
      if (!wheel || !mesh) continue;
      const flat = (wheel.flatLength ?? 0) / wheel.radius;
      const prevFlat = this.lastWheelFlat[i] ?? 0;
      const prevRoll = this.lastWheelRoll[i] ?? Number.NaN;
      const needsDeform = flat !== prevFlat || (flat > 0 && wheel.roll !== prevRoll);
      if (needsDeform) {
        deformTire(mesh, this.tire, this.tireDeform, wheel.roll, flat);
        this.lastWheelFlat[i] = flat;
        this.lastWheelRoll[i] = wheel.roll;
      }
      const axleBank = i < 2 ? frontAxleBank : rearAxleBank;
      const suspensionCamber =
        Math.sign(wheel.right) * (wheel.compression ?? 0) * SUSPENSION_CAMBER_PER_VOXEL;
      mesh.position.copy(wheel);
      mesh.scale.setScalar(wheel.radius);
      if (Math.abs(axleBank) <= MAX_WHEEL_CAMBER) {
        const slopeBank =
          axleBank * Math.cos(wheel.steering) - wheelPitch * Math.sin(wheel.steering);
        const camberX = THREE.MathUtils.clamp(
          -slopeBank - suspensionCamber,
          -MAX_WHEEL_CAMBER,
          MAX_WHEEL_CAMBER,
        );
        mesh.rotation.set(camberX, -body.heading - wheel.steering, -wheel.roll, "YXZ");
      } else {
        // Yaw -> axle bank -> kingpin steer -> tire spin around the rolled axle.
        const q = this.wheelQuatScratch;
        const step = this.wheelStepQuat;
        q.setFromAxisAngle(UNIT_Y, -body.heading);
        step.setFromAxisAngle(UNIT_X, -axleBank);
        q.multiply(step);
        if (wheel.steering !== 0) {
          step.setFromAxisAngle(UNIT_Y, -wheel.steering);
          q.multiply(step);
        }
        step.setFromAxisAngle(UNIT_Z, -wheel.roll);
        q.multiply(step);
        mesh.quaternion.copy(q);
      }
    }
  }

  private measureAxleBank(
    left: BuggyWheelPose | undefined,
    right: BuggyWheelPose | undefined,
    heading: number,
  ): number {
    if (!left || !right) {
      return 0;
    }
    const rightX = -Math.sin(heading);
    const rightZ = Math.cos(heading);
    const signedSpan = (right.x - left.x) * rightX + (right.z - left.z) * rightZ;
    const dy = right.y - left.y;
    return Math.hypot(signedSpan, dy) > 1e-5 ? Math.atan2(dy, signedSpan) : 0;
  }

  private measureWheelPitch(
    fl?: BuggyWheelPose,
    fr?: BuggyWheelPose,
    rl?: BuggyWheelPose,
    rr?: BuggyWheelPose,
  ): number {
    if (!fl || !fr || !rl || !rr) {
      return 0;
    }
    const frontX = (fl.x + fr.x) * 0.5;
    const frontZ = (fl.z + fr.z) * 0.5;
    const rearX = (rl.x + rr.x) * 0.5;
    const rearZ = (rl.z + rr.z) * 0.5;
    const span = Math.hypot(frontX - rearX, frontZ - rearZ);
    return span > 1e-5 ? Math.atan2((fl.y + fr.y - rl.y - rr.y) * 0.5, span) : 0;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.chassis.removeFromParent();
    this.chassis.clear();
    for (const wheel of this.wheels) wheel.removeFromParent();
    for (const geometry of this.resources) geometry.dispose();
    this.resources.clear();
    this.contactShadow.geometry.dispose();
    this.contactShadow.material.dispose();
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
    if (index === 0) {
      this.frontKnuckleLeft.lerpVectors(this.localLeft, this.localRight, 0.17);
      this.frontKnuckleRight.lerpVectors(this.localLeft, this.localRight, 0.83);
    }
    for (let side = 0; side < 2; side++) {
      const link = this.links[index + side];
      if (!link) continue;
      this.knuckle.lerpVectors(this.localLeft, this.localRight, side === 0 ? 0.17 : 0.83);
      this.align(link.shock, link.upper, this.knuckle);
      this.align(link.arm, link.pivot, this.knuckle);
    }
  }

  private alignSteering(wheelAngle: number): void {
    const hasFrontAxle = Boolean(this.buggy.wheels[0] && this.buggy.wheels[1]);
    this.tieRod.visible = hasFrontAxle;
    this.dragLink.visible = hasFrontAxle;
    this.pitmanArm.visible = hasFrontAxle;
    this.steeringArms[0].visible = hasFrontAxle;
    this.steeringArms[1].visible = hasFrontAxle;
    if (!hasFrontAxle) {
      return;
    }

    const cos = Math.cos(wheelAngle);
    const sin = Math.sin(wheelAngle);
    this.steeringArmOffset.set(cos, 0, sin).multiplyScalar(this.steeringArmLength);
    this.tieLeft.copy(this.frontKnuckleLeft).add(this.steeringArmOffset);
    this.tieRight.copy(this.frontKnuckleRight).add(this.steeringArmOffset);
    this.pitmanTip.set(
      this.pitmanPivot.x + cos * this.pitmanArmLength,
      this.pitmanPivot.y - 0.04 * this.dimensions.scaleY,
      this.pitmanPivot.z + sin * this.pitmanArmLength,
    );

    this.align(this.steeringArms[0], this.frontKnuckleLeft, this.tieLeft);
    this.align(this.steeringArms[1], this.frontKnuckleRight, this.tieRight);
    this.align(this.tieRod, this.tieLeft, this.tieRight);
    this.align(this.pitmanArm, this.pitmanPivot, this.pitmanTip);
    this.align(this.dragLink, this.pitmanTip, this.tieRight);
  }

  private align(mesh: Part, from: THREE.Vector3, to: THREE.Vector3): void {
    mesh.position.addVectors(from, to).multiplyScalar(0.5);
    this.localDir.subVectors(to, from);
    const span = this.localDir.length();
    mesh.scale.z = span;
    if (span > 1e-6) mesh.quaternion.setFromUnitVectors(UNIT_Z, this.localDir.divideScalar(span));
  }
}
