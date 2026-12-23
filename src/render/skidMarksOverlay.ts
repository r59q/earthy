import * as THREE from "three";
import type { Buggy } from "../sim/buggy.ts";
import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { createDynamicInstancedAttribute } from "./bufferAttributes.ts";
import { dirtTintForMaterial } from "./vehicleMaterial.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const MAX_SKID_INSTANCES = 900;
const MIN_STAMP_SPACING = 3.2;
const MAX_DIRT_CARRY = 1.0;
const DIRT_DECAY_PER_STAMP = 0.04;

interface WheelTrackMemory {
  lastX: number;
  lastZ: number;
  dirtCarry: number;
  dirtR: number;
  dirtG: number;
  dirtB: number;
}

function createTreadDecalTexture(): THREE.DataTexture {
  const w = 32;
  const h = 32;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y += 1) {
    const v = y / (h - 1);
    const edgeFadeV = Math.sin(v * Math.PI);
    for (let x = 0; x < w; x += 1) {
      const u = x / (w - 1);
      const edgeFadeU = Math.sin(u * Math.PI) ** 0.7;
      // Twin chevron tread lug bands with soft feathered borders.
      const centerGroove = Math.abs(u - 0.5) < 0.08 ? 0.35 : 1.0;
      const lugPattern = 0.65 + 0.35 * Math.sin((v * 4 + Math.abs(u - 0.5) * 1.4) * Math.PI * 2);
      const alpha = Math.round(
        Math.min(1, edgeFadeU * edgeFadeV * centerGroove * lugPattern) * 175,
      );
      const off = (y * w + x) * 4;
      data[off] = 255;
      data[off + 1] = 255;
      data[off + 2] = 255;
      data[off + 3] = alpha;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Ring-buffer ground-decal overlay rendering rubber brake/drift skidmarks and muddy tracked-out
 * tire prints onto non-deforming `Stone` roadways and paved pads.
 */
export class SkidMarksOverlay implements VoxelSceneOverlay {
  readonly mesh: THREE.InstancedMesh;

  private readonly getVehicles: () => readonly Buggy[];
  private readonly geometry: THREE.PlaneGeometry;
  private readonly texture: THREE.DataTexture;
  private readonly material: THREE.MeshBasicMaterial;
  private readonly matrices = new Float32Array(MAX_SKID_INSTANCES * 16);
  private readonly colors = new Float32Array(MAX_SKID_INSTANCES * 3);
  private readonly wheelState: (WheelTrackMemory | undefined)[] = [];
  private writeCursor = 0;
  private activeCount = 0;
  private disposed = false;

  constructor(getVehicles: () => readonly Buggy[]) {
    this.getVehicles = getVehicles;
    this.geometry = new THREE.PlaneGeometry(1, 1);
    this.geometry.rotateX(-Math.PI * 0.5);
    this.texture = createTreadDecalTexture();
    this.material = new THREE.MeshBasicMaterial({
      map: this.texture,
      transparent: true,
      opacity: 0.72,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -2,
      polygonOffsetUnits: -3,
    });

    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, MAX_SKID_INSTANCES);
    this.mesh.name = "tire-skid-marks";
    this.mesh.instanceMatrix = createDynamicInstancedAttribute(this.matrices, 16);
    this.mesh.instanceColor = createDynamicInstancedAttribute(this.colors, 3);
    this.mesh.count = 0;
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
  }

  get stampCount(): number {
    return this.activeCount;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.mesh.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.mesh);
    }
  }

  clear(): void {
    this.writeCursor = 0;
    this.activeCount = 0;
    this.mesh.count = 0;
    this.mesh.visible = false;
    this.wheelState.length = 0;
  }

  update(world: VoxelWorld, _alpha = 1, _elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }

    const vehicles = this.getVehicles();
    const startSlot = this.writeCursor;
    let writtenCount = 0;

    for (let v = 0; v < vehicles.length; v += 1) {
      const vehicle = vehicles[v];
      if (!vehicle) continue;
      const absSpeed = Math.abs(vehicle.speed);
      const heading = vehicle.chassis.heading;

      for (let w = 0; w < vehicle.wheels.length; w += 1) {
        const wheel = vehicle.wheels[w];
        if (!wheel?.grounded) continue;

        const key = v * 4 + w;
        let mem = this.wheelState[key];
        if (!mem) {
          mem = {
            lastX: wheel.x,
            lastZ: wheel.z,
            dirtCarry: 0,
            dirtR: 0.16,
            dirtG: 0.09,
            dirtB: 0.04,
          };
          this.wheelState[key] = mem;
        }

        const tint = dirtTintForMaterial(wheel.material);
        if (tint) {
          mem.dirtCarry = MAX_DIRT_CARRY;
          mem.dirtR = tint[0];
          mem.dirtG = tint[1];
          mem.dirtB = tint[2];
          mem.lastX = wheel.x;
          mem.lastZ = wheel.z;
          continue;
        }
        if (wheel.material === MaterialId.Water) {
          mem.dirtCarry = 0;
          continue;
        }

        // Only lay decals on hard Stone surfaces (soft soils already deform physically in voxels).
        if (wheel.material !== MaterialId.Stone) {
          continue;
        }

        const dx = wheel.x - mem.lastX;
        const dz = wheel.z - mem.lastZ;
        const dist = Math.hypot(dx, dz);
        if (dist < MIN_STAMP_SPACING) {
          continue;
        }

        const isSkidding =
          (wheel.locked && absSpeed > 4) ||
          wheel.slip > 1.8 ||
          (wheel.brakeForce > 25 && absSpeed > 8);
        const hasDirtTrack = mem.dirtCarry > 0.08 && absSpeed > 1.0;

        mem.lastX = wheel.x;
        mem.lastZ = wheel.z;

        if (!isSkidding && !hasDirtTrack) {
          continue;
        }

        const ix = Math.floor(wheel.x);
        const iz = Math.floor(wheel.z);
        const sy = world.getSurfaceY(ix, iz);
        if (sy < 0) {
          continue;
        }

        const travelAngle = Math.atan2(dz, dx);
        const yaw = dist > 0.2 ? travelAngle : heading + wheel.steering;
        const cosY = Math.cos(yaw);
        const sinY = Math.sin(yaw);
        const stampLen = Math.min(dist * 1.18, MIN_STAMP_SPACING * 2.2);
        const stampWidth = Math.max(2.2, wheel.width * 0.88);
        const cx = wheel.x - dx * 0.45;
        const cz = wheel.z - dz * 0.45;
        const cy = sy + 1.06;

        const slot = this.writeCursor;
        this.writeCursor = (this.writeCursor + 1) % MAX_SKID_INSTANCES;
        if (this.activeCount < MAX_SKID_INSTANCES) {
          this.activeCount += 1;
        }

        const mOff = slot * 16;
        this.matrices[mOff] = cosY * stampLen;
        this.matrices[mOff + 1] = 0;
        this.matrices[mOff + 2] = sinY * stampLen;
        this.matrices[mOff + 3] = 0;
        this.matrices[mOff + 4] = 0;
        this.matrices[mOff + 5] = 1;
        this.matrices[mOff + 6] = 0;
        this.matrices[mOff + 7] = 0;
        this.matrices[mOff + 8] = -sinY * stampWidth;
        this.matrices[mOff + 9] = 0;
        this.matrices[mOff + 10] = cosY * stampWidth;
        this.matrices[mOff + 11] = 0;
        this.matrices[mOff + 12] = cx;
        this.matrices[mOff + 13] = cy;
        this.matrices[mOff + 14] = cz;
        this.matrices[mOff + 15] = 1;

        const cOff = slot * 3;
        if (isSkidding) {
          this.colors[cOff] = 0.05;
          this.colors[cOff + 1] = 0.055;
          this.colors[cOff + 2] = 0.065;
        } else {
          // Tracked-out mud/sand/snow fading as tire clears on Stone.
          const fade = Math.min(1, mem.dirtCarry);
          this.colors[cOff] = mem.dirtR * (0.45 + 0.55 * fade);
          this.colors[cOff + 1] = mem.dirtG * (0.45 + 0.55 * fade);
          this.colors[cOff + 2] = mem.dirtB * (0.45 + 0.55 * fade);
          mem.dirtCarry = Math.max(0, mem.dirtCarry - DIRT_DECAY_PER_STAMP);
        }
        writtenCount += 1;
      }
    }

    if (writtenCount > 0 && this.activeCount > 0) {
      this.mesh.count = this.activeCount;
      this.mesh.visible = true;
      const matAttr = this.mesh.instanceMatrix;
      const colAttr = this.mesh.instanceColor;
      matAttr.clearUpdateRanges();
      colAttr?.clearUpdateRanges();

      if (writtenCount >= MAX_SKID_INSTANCES) {
        matAttr.addUpdateRange(0, MAX_SKID_INSTANCES * 16);
        colAttr?.addUpdateRange(0, MAX_SKID_INSTANCES * 3);
      } else if (startSlot + writtenCount <= MAX_SKID_INSTANCES) {
        matAttr.addUpdateRange(startSlot * 16, writtenCount * 16);
        colAttr?.addUpdateRange(startSlot * 3, writtenCount * 3);
      } else {
        const tail = MAX_SKID_INSTANCES - startSlot;
        const head = writtenCount - tail;
        matAttr.addUpdateRange(startSlot * 16, tail * 16);
        matAttr.addUpdateRange(0, head * 16);
        colAttr?.addUpdateRange(startSlot * 3, tail * 3);
        colAttr?.addUpdateRange(0, head * 3);
      }

      matAttr.needsUpdate = true;
      if (colAttr) {
        colAttr.needsUpdate = true;
      }
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.mesh.removeFromParent();
    this.mesh.dispose();
    this.geometry.dispose();
    this.texture.dispose();
    this.material.dispose();
    this.wheelState.length = 0;
  }
}
