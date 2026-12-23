import * as THREE from "three";
import type { Buggy } from "../sim/buggy.ts";
import type { Excavator } from "../sim/excavator.ts";
import type { PlayerCharacter } from "../sim/player.ts";
import type { SkidSteer } from "../sim/skidSteer.ts";
import type { DriveVehicleId } from "../sim/vehicleParking.ts";
import { CALF, PlayerMotion, THIGH } from "./playerMotion.ts";
import {
  type DualMaterialPart,
  playerBootGeometry,
  playerForearmParts,
  playerHeadParts,
  playerPelvisParts,
  playerShinGeometry,
  playerThighGeometry,
  playerTorsoParts,
  playerUpperArmGeometry,
} from "./playerParts.ts";
import { createContactShadowMesh } from "./vehicleMaterial.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

type Part = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;

const LEG_OFFSET_Z = 2.32;
const TORSO_OFFSET_Y = 2.4;
const SHOULDER_OFFSET_X = 0.05;
const SHOULDER_OFFSET_Y = 8.2;
const SHOULDER_OFFSET_Z = 5.45;
const ELBOW_OFFSET_Y = -4.8;
const HEAD_OFFSET_X = 0.38;
const HEAD_OFFSET_Y = 10.15;
const UNIT_Y = new THREE.Vector3(0, 1, 0);

export interface PlayerVehicleMounts {
  readonly buggy: Buggy;
  readonly skidsteer: SkidSteer;
  readonly excavator: Excavator;
}

interface SeatConfig {
  readonly localX: number;
  readonly localY: number;
  readonly localZ: number;
  readonly scale: number;
  readonly thighAngle: number;
  readonly kneeBend: number;
  readonly upperArmAngle: number;
  readonly elbowBend: number;
  readonly torsoLean: number;
}

/** Cab seat anchors & natural 2-joint seated posture in vehicle-local (or excavator house-local) voxels. */
const SEAT_CONFIGS: Readonly<Record<DriveVehicleId, SeatConfig>> = {
  buggy: {
    localX: -3.2,
    localY: 3.4,
    localZ: -5.2,
    scale: 0.84,
    thighAngle: 1.44,
    kneeBend: -1.18,
    upperArmAngle: 0.56,
    elbowBend: 0.62,
    torsoLean: -0.1,
  },
  skidsteer: {
    localX: -1.4,
    localY: 14.5,
    localZ: 0,
    scale: 0.76,
    thighAngle: 1.42,
    kneeBend: -1.24,
    upperArmAngle: 0.44,
    elbowBend: 0.72,
    torsoLean: -0.06,
  },
  excavator: {
    localX: 2.6,
    localY: 16.8,
    localZ: -9.8,
    scale: 0.76,
    thighAngle: 1.44,
    kneeBend: -1.26,
    upperArmAngle: 0.42,
    elbowBend: 0.74,
    torsoLean: -0.06,
  },
};

export class PlayerMeshOverlay implements VoxelSceneOverlay {
  private readonly player: PlayerCharacter;
  private readonly getVehicles: () => PlayerVehicleMounts | null;
  private readonly bodyMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.74,
    metalness: 0.03,
  });
  private readonly gearMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.3,
    metalness: 0.24,
  });
  private readonly headlampMaterial = new THREE.MeshStandardMaterial({
    color: 0xfff5d4,
    emissive: 0xffe4a8,
    emissiveIntensity: 1.75,
    roughness: 0.12,
    metalness: 0.05,
  });
  private readonly headlampMesh: THREE.Mesh;
  private readonly contactShadow: {
    mesh: THREE.Mesh;
    geometry: THREE.PlaneGeometry;
    material: THREE.MeshBasicMaterial;
  };
  private readonly resources = new Set<THREE.BufferGeometry>();
  private readonly shadowParts: Part[] = [];
  private shadowCasting = true;

  readonly root = new THREE.Group();
  readonly hips = new THREE.Group();
  readonly pelvis = new THREE.Group();
  readonly torso = new THREE.Group();
  readonly head = new THREE.Group();

  /** Upper legs (hip pivots), exposed as `leftLeg` / `rightLeg`. */
  readonly leftLeg: Part;
  readonly rightLeg: Part;
  /** Lower legs (knee pivots, children of `leftLeg` / `rightLeg`). */
  readonly leftShin: Part;
  readonly rightShin: Part;
  readonly leftBoot: Part;
  readonly rightBoot: Part;

  /** Upper arms (shoulder pivots), exposed as `leftArm` / `rightArm`. */
  readonly leftArm: Part;
  readonly rightArm: Part;
  /** Forearms + gloved hands (elbow pivots, children of `leftArm` / `rightArm`). */
  readonly leftForearm = new THREE.Group();
  readonly rightForearm = new THREE.Group();

  private readonly bodyQuat = new THREE.Quaternion();
  private readonly slewQuat = new THREE.Quaternion();
  private readonly eulerScratch = new THREE.Euler(0, 0, 0, "YZX");
  private readonly seatOffset = new THREE.Vector3();
  private readonly motion = new PlayerMotion();
  private lastElapsed = 0;
  private disposed = false;

  constructor(player: PlayerCharacter, getVehicles: () => PlayerVehicleMounts | null = () => null) {
    this.player = player;
    this.motion.reset(player.heading);
    this.getVehicles = getVehicles;

    const pelvisParts = playerPelvisParts();
    const torsoParts = playerTorsoParts();
    const headParts = playerHeadParts();
    const thighGeo = playerThighGeometry();
    const shinGeo = playerShinGeometry();
    const upperArmGeo = playerUpperArmGeometry();
    const forearmParts = playerForearmParts();

    this.mountDual(this.pelvis, pelvisParts);
    this.mountDual(this.torso, torsoParts);
    this.mountDual(this.head, headParts);

    // Emissive brow headlamp lens catching subtle HDR bloom.
    const lampGeo = new THREE.SphereGeometry(0.45, 10, 8);
    lampGeo.scale(0.55, 0.7, 1.15);
    this.resources.add(lampGeo);
    this.headlampMesh = new THREE.Mesh(lampGeo, this.headlampMaterial);
    this.headlampMesh.position.set(3.46, 5.64, 0);
    this.head.add(this.headlampMesh);

    this.contactShadow = createContactShadowMesh(13.5, 11.5, 0.44);
    this.contactShadow.mesh.position.set(0, 0.12, 0);
    this.root.add(this.contactShadow.mesh);

    this.leftLeg = this.part(thighGeo, this.bodyMaterial);
    this.rightLeg = this.part(thighGeo, this.bodyMaterial);
    this.leftShin = this.part(shinGeo, this.bodyMaterial);
    this.rightShin = this.part(shinGeo, this.bodyMaterial);

    this.leftArm = this.part(upperArmGeo, this.bodyMaterial);
    this.rightArm = this.part(upperArmGeo, this.bodyMaterial);
    this.mountDual(this.leftForearm, forearmParts);
    this.mountDual(this.rightForearm, forearmParts);

    const boot = playerBootGeometry();
    this.leftBoot = this.part(boot, this.bodyMaterial);
    this.rightBoot = this.part(boot, this.bodyMaterial);
    this.leftBoot.position.y = this.rightBoot.position.y = -CALF;
    this.leftShin.add(this.leftBoot);
    this.rightShin.add(this.rightBoot);

    this.torso.position.set(0, TORSO_OFFSET_Y, 0);
    this.head.position.set(HEAD_OFFSET_X, HEAD_OFFSET_Y, 0);

    this.leftLeg.position.set(0, 0, -LEG_OFFSET_Z);
    this.rightLeg.position.set(0, 0, LEG_OFFSET_Z);
    this.leftShin.position.set(0, -THIGH, 0);
    this.rightShin.position.set(0, -THIGH, 0);
    this.leftLeg.add(this.leftShin);
    this.rightLeg.add(this.rightShin);

    this.leftArm.position.set(SHOULDER_OFFSET_X, SHOULDER_OFFSET_Y, -SHOULDER_OFFSET_Z);
    this.rightArm.position.set(SHOULDER_OFFSET_X, SHOULDER_OFFSET_Y, SHOULDER_OFFSET_Z);
    this.leftForearm.position.set(0, ELBOW_OFFSET_Y, 0);
    this.rightForearm.position.set(0, ELBOW_OFFSET_Y, 0);
    this.leftArm.add(this.leftForearm);
    this.rightArm.add(this.rightForearm);

    this.torso.add(this.head, this.leftArm, this.rightArm);
    this.hips.add(this.pelvis, this.torso, this.leftLeg, this.rightLeg);
    this.root.add(this.hips);

    this.update(undefined, 1, 0);
  }

  private part(geometry: THREE.BufferGeometry, material: THREE.MeshStandardMaterial): Part {
    this.resources.add(geometry);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    this.shadowParts.push(mesh);
    return mesh;
  }

  private setShadowCasting(enabled: boolean): void {
    if (this.shadowCasting === enabled) {
      return;
    }
    this.shadowCasting = enabled;
    for (let i = 0; i < this.shadowParts.length; i += 1) {
      const part = this.shadowParts[i];
      if (part) {
        part.castShadow = enabled;
      }
    }
  }

  private mountDual(target: THREE.Group, dual: DualMaterialPart): void {
    target.add(this.part(dual.matte, this.bodyMaterial), this.part(dual.glossy, this.gearMaterial));
  }

  attach({ overlayRoot }: VoxelSceneContext): void {
    if (!this.disposed) {
      overlayRoot.add(this.root);
    }
  }

  update(_world?: unknown, _alpha = 1, elapsedSeconds = 0): void {
    if (this.disposed || !this.root.visible) {
      return;
    }

    const dt =
      elapsedSeconds > this.lastElapsed ? Math.min(0.1, elapsedSeconds - this.lastElapsed) : 1 / 60;
    this.lastElapsed = elapsedSeconds;

    const mounted = this.player.mountedVehicle;
    if (mounted !== null) {
      const vehicles = this.getVehicles();
      const target = vehicles?.[mounted];
      if (target) {
        this.motion.reset(this.player.heading);
        this.applySeatedPose(mounted, target, vehicles);
        return;
      }
    }

    this.applyOnFootPose(elapsedSeconds, dt);
  }

  private applyOnFootPose(elapsedSeconds: number, dt: number): void {
    const p = this.player;
    this.setShadowCasting(true);
    this.root.scale.setScalar(1);
    this.root.position.set(p.x, p.y, p.z);
    this.root.quaternion.setFromAxisAngle(UNIT_Y, -p.heading);
    this.contactShadow.mesh.visible = p.grounded;
    this.motion.apply(this, p, elapsedSeconds, dt);
  }

  private applySeatedPose(
    mounted: DriveVehicleId,
    vehicle: Buggy,
    vehicles: PlayerVehicleMounts,
  ): void {
    const cfg = SEAT_CONFIGS[mounted];
    const body = vehicle.chassis;
    this.setShadowCasting(false);

    if (
      Math.abs(body.pitch) >= 1.4 &&
      body.qx !== undefined &&
      body.qy !== undefined &&
      body.qz !== undefined &&
      body.qw !== undefined
    ) {
      this.bodyQuat.set(body.qx, body.qy, body.qz, body.qw).normalize();
    } else {
      this.eulerScratch.set(-body.bank, -body.heading, body.pitch, "YZX");
      this.bodyQuat.setFromEuler(this.eulerScratch);
    }

    if (mounted === "excavator") {
      this.slewQuat.setFromAxisAngle(UNIT_Y, -vehicles.excavator.arm.slewAngle);
      this.bodyQuat.multiply(this.slewQuat);
    }

    this.seatOffset.set(cfg.localX, cfg.localY, cfg.localZ).applyQuaternion(this.bodyQuat);
    this.root.scale.setScalar(cfg.scale);
    this.root.position.set(
      body.x + this.seatOffset.x,
      body.y + this.seatOffset.y,
      body.z + this.seatOffset.z,
    );
    this.root.quaternion.copy(this.bodyQuat);
    this.contactShadow.mesh.visible = false;

    this.hips.position.set(0, 0.8, 0);
    this.pelvis.rotation.set(0, 0, 0);
    this.leftBoot.rotation.set(0, 0, -0.32);
    this.rightBoot.rotation.set(0, 0, -0.32);
    const accelLean = THREE.MathUtils.clamp(-vehicle.speed * 0.0012, -0.08, 0.08);
    this.torso.rotation.set(0, 0, cfg.torsoLean + accelLean);

    const steerYaw = mounted === "buggy" ? -(vehicle.steering.wheelAngle * 0.45) : 0;
    const headLook =
      mounted === "excavator"
        ? THREE.MathUtils.clamp(-vehicles.excavator.arm.boomAngle * 0.12, -0.18, 0.18)
        : 0;
    this.head.rotation.set(0, steerYaw, -cfg.torsoLean * 0.5 + headLook);

    this.leftLeg.rotation.set(0, 0.08, cfg.thighAngle);
    this.leftShin.rotation.set(0, 0, cfg.kneeBend);
    this.rightLeg.rotation.set(0, -0.08, cfg.thighAngle);
    this.rightShin.rotation.set(0, 0, cfg.kneeBend);

    // Arms follow live steering wheel rotation in the buggy or twin joystick gestures in heavy rigs.
    let leftArmDelta = steerYaw * 0.38;
    let rightArmDelta = -steerYaw * 0.38;
    if (mounted === "excavator") {
      leftArmDelta = THREE.MathUtils.clamp(vehicles.excavator.arm.stickAngle * 0.12, -0.18, 0.18);
      rightArmDelta = THREE.MathUtils.clamp(vehicles.excavator.arm.boomAngle * 0.14, -0.18, 0.18);
    } else if (mounted === "skidsteer") {
      const stickDrive = THREE.MathUtils.clamp(vehicles.skidsteer.speed * 0.012, -0.16, 0.16);
      leftArmDelta = stickDrive;
      rightArmDelta = THREE.MathUtils.clamp(
        vehicles.skidsteer.bucket.boomAngle * 0.15,
        -0.16,
        0.16,
      );
    }
    this.leftArm.rotation.set(0.12, 0.14, cfg.upperArmAngle + leftArmDelta);
    this.leftForearm.rotation.set(0, 0, cfg.elbowBend);
    this.rightArm.rotation.set(-0.12, -0.14, cfg.upperArmAngle + rightArmDelta);
    this.rightForearm.rotation.set(0, 0, cfg.elbowBend);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.root.removeFromParent();
    this.root.clear();
    for (const geometry of this.resources) {
      geometry.dispose();
    }
    this.resources.clear();
    this.shadowParts.length = 0;
    this.contactShadow.geometry.dispose();
    this.contactShadow.material.dispose();
    this.headlampMaterial.dispose();
    this.bodyMaterial.dispose();
    this.gearMaterial.dispose();
  }
}
