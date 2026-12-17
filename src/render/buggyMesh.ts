import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { Buggy } from "../sim/buggy.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const FRAME = 0x273342;
const PAINT = 0xff8126;
const METAL = 0xc3cbd0;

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
function chassisGeometry(): THREE.BufferGeometry {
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
      box(0.18, 0.18, 1.98, FRAME).translate(side * 1.5, -0.5, 0),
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
  return mergeGeometries(parts);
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
  private readonly buggy: Buggy;
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.8,
  });
  private readonly tire = wheelGeometry();
  readonly chassis = new THREE.Mesh(chassisGeometry(), this.material);
  readonly wheels: THREE.Mesh[];
  private disposed = false;

  constructor(buggy: Buggy) {
    this.buggy = buggy;
    this.wheels = buggy.wheels.map((wheel) => {
      const mesh = new THREE.Mesh(this.tire, this.material);
      mesh.scale.setScalar(wheel.radius);
      return mesh;
    });
    for (const mesh of [this.chassis, ...this.wheels]) {
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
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
    // Hubs are already in world space. Keep tires upright independent of body pitch and bank.
    for (let i = 0; i < this.wheels.length; i++) {
      const wheel = this.buggy.wheels[i];
      const mesh = this.wheels[i];
      if (wheel && mesh) {
        mesh.position.copy(wheel);
        mesh.rotation.set(0, -body.heading - wheel.steering, -wheel.roll, "YZX");
      }
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.chassis.removeFromParent();
    for (const wheel of this.wheels) wheel.removeFromParent();
    this.chassis.geometry.dispose();
    this.tire.dispose();
    this.material.dispose();
  }
}
