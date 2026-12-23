import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { BuggyDimensions } from "./buggyMesh.ts";
import { tagVehiclePbr, VEHICLE_PBR, type VehiclePbrSpec } from "./vehicleMaterial.ts";

const FRAME = 0x303d50;
const PAINT = 0xff7621;
const METAL = 0xd2dce6;
const BLACK = 0x161e29;
const CREAM = 0xfff0cf;
const GOLD = 0xffca32;
const TAIL_RED = 0xff3138;

function defaultPbrForHex(hex: number): VehiclePbrSpec {
  if (hex === PAINT) return VEHICLE_PBR.PAINT;
  if (hex === METAL) return VEHICLE_PBR.CHROME;
  if (hex === FRAME) return VEHICLE_PBR.STEEL;
  if (hex === GOLD) return VEHICLE_PBR.GOLD_COIL;
  if (hex === CREAM) return VEHICLE_PBR.PAINT;
  if (hex === TAIL_RED) return VEHICLE_PBR.BRAKELIGHT;
  return VEHICLE_PBR.DARK_TRIM;
}

// Bake vertex colors and per-part PBR attributes once so each moving assembly takes one draw call.
function colored(
  geometry: THREE.BufferGeometry,
  hex: number,
  pbr: VehiclePbrSpec = defaultPbrForHex(hex),
): THREE.BufferGeometry {
  const color = new THREE.Color(hex);
  const colors = new THREE.Float32BufferAttribute(
    new Float32Array(geometry.getAttribute("position").count * 3),
    3,
  );
  for (let i = 0; i < colors.count; i++) colors.setXYZ(i, color.r, color.g, color.b);
  geometry.setAttribute("color", colors);
  return tagVehiclePbr(geometry, pbr);
}

function box(
  x: number,
  y: number,
  z: number,
  color: number,
  pbr?: VehiclePbrSpec,
): THREE.BufferGeometry {
  return colored(new THREE.BoxGeometry(x, y, z), color, pbr);
}

function cylinder(radius: number, length: number, color: number, sides = 10, pbr?: VehiclePbrSpec) {
  return colored(new THREE.CylinderGeometry(radius, radius, length, sides), color, pbr);
}

function disc(radius: number, width: number, color: number, sides = 12, pbr?: VehiclePbrSpec) {
  return cylinder(radius, width, color, sides, pbr).rotateX(Math.PI / 2);
}

function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge buggy part geometries");
  }
  return merged;
}

/** Nose along +X, driver's right along +Z. Leave the suspension towers exposed. */
export function chassisGeometry(dims: BuggyDimensions): THREE.BufferGeometry {
  const parts = [
    box(1.9, 0.16, 0.8, FRAME).translate(0, -0.32, 0),
    box(1.86, 0.48, 1.24, PAINT).translate(-0.06, -0.08, 0),
    box(1.05, 0.26, 0.86, PAINT).rotateZ(-0.13).translate(1.33, 0.1, 0),
    box(0.95, 0.26, 0.88, FRAME).translate(-1.39, 0.09, 0),
    box(0.89, 0.16, 0.9, PAINT).translate(-1.42, 0.28, 0),
    box(0.1, 0.26, 0.8, BLACK).translate(-1.87, 0.09, 0),
    box(1.43, 0.09, 1.46, PAINT).translate(-0.15, 1.22, 0),
    disc(0.062, 1.42, FRAME).translate(-0.8, 1.13, 0),
    disc(0.062, 1.42, FRAME).translate(0.5, 1.13, 0),
    box(0.15, 0.12, 1.15, FRAME).translate(0.4, 1.31, 0),
    // Fixed dash steering column jacket and high-mount front-left steering gearbox housing.
    cylinder(0.058, 0.2, FRAME).rotateZ(0.88).translate(0.66, 0.21, -0.31),
    box(0.24, 0.14, 0.18, FRAME).translate(1.68, -0.11, -0.34),
  ];
  for (let i = -2; i <= 2; i++) {
    parts.push(
      // Roof LED off-road lightbar pods (HDR emissive).
      box(0.04, 0.08, 0.17, CREAM, VEHICLE_PBR.HEADLIGHT).translate(0.48, 1.31, i * 0.215),
      box(0.04, 0.2, 0.04, FRAME).translate(-1.92, 0.06, i * 0.08),
      box(0.045, 0.04, 0.54, BLACK).translate(-1.4 + i * 0.12, 0.36, 0),
    );
  }
  for (const side of [-1, 1]) {
    const z = side * 0.65;
    parts.push(
      box(0.86, 0.14, 0.14, FRAME).translate(1.38, -0.09, side * 0.34),
      box(0.86, 0.14, 0.14, FRAME).translate(-1.38, -0.09, side * 0.34),
      disc(0.072, 1.18, METAL).translate(side * 1.99, -0.12, 0),
      box(0.28, 0.1, 0.12, FRAME).translate(side * 1.86, -0.12, 0),
      // Front HDR emissive headlights & rear dynamic HDR brake/tail lights.
      box(0.08, 0.19, 0.25, CREAM, VEHICLE_PBR.HEADLIGHT).translate(1.85, 0.04, side * 0.29),
      box(0.08, 0.16, 0.19, TAIL_RED, VEHICLE_PBR.BRAKELIGHT).translate(-1.94, 0.11, side * 0.33),
      box(1.44, 0.01, 0.14, CREAM).translate(-0.15, 1.268, side * 0.17),
      box(1.02, 0.02, 0.14, CREAM)
        .rotateZ(-0.13)
        .translate(1.35, 0.236, side * 0.17),
      box(0.21, 0.72, 0.5, BLACK)
        .rotateZ(0.16)
        .translate(-0.42, 0.46, side * 0.31),
      box(0.23, 0.2, 0.34, FRAME).translate(-0.49, 0.87, side * 0.31),
      box(1.6, 0.21, 0.13, PAINT).translate(-0.05, 0.19, z),
      box(1.7, 0.08, 0.08, CREAM).translate(-0.05, 0.025, z),
      cylinder(0.064, 1.78, FRAME)
        .rotateZ(Math.PI / 2)
        .translate(-0.05, -0.26, z),
      cylinder(0.063, 1.15, FRAME).rotateZ(-0.15).translate(-0.89, 0.6, z),
      cylinder(0.063, 1.16, FRAME).rotateZ(0.35).translate(0.68, 0.65, z),
      cylinder(0.048, 1.08, FRAME)
        .rotateZ(-0.68)
        .translate(-1.15, 0.73, side * 0.47),
      disc(0.067, 1.38, FRAME).translate(side * 1.12, 0.64, 0),
    );
    for (const end of [-1, 1]) {
      parts.push(
        cylinder(0.053, 0.59, FRAME)
          .rotateZ(-end * 0.54)
          .translate(end * 0.97, 0.4, z),
        disc(0.092, 0.12, METAL).translate(end * 1.12, 0.64, z),
        disc(0.05, 0.14, BLACK).translate(end * 1.12, 0.64, z),
        box(0.24, 0.075, 0.04, BLACK)
          .rotateZ(0.9)
          .translate(end * 0.085, 0.19, side * 0.7),
      );
    }
  }
  return mergeAndDispose(parts)
    .scale(dims.scaleX, dims.scaleY, dims.bodyScaleZ)
    .translate(dims.midX, dims.bodyOffsetY, dims.midZ);
}

/** All link geometries span [-0.5, 0.5] along Z before posing. */
export function axleGeometry(thickness: number): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(thickness * 0.42, 1, METAL),
    disc(thickness * 0.99, 0.23, FRAME),
    disc(thickness * 1.1, 0.075, BLACK),
    disc(thickness * 0.62, 0.12, FRAME).translate(0, 0, -0.33),
    disc(thickness * 0.62, 0.12, FRAME).translate(0, 0, 0.33),
  ]);
}

export function armGeometry(scale: number): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(0.052 * scale, 1, FRAME),
    disc(0.078 * scale, 0.19, METAL).translate(0, 0, 0.405),
  ]);
}

export function steeringColumnGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    cylinder(0.036, 0.52, METAL, 10).translate(0, -0.02, 0),
    cylinder(0.048, 0.06, BLACK, 10).translate(0, 0.08, 0),
    box(0.11, 0.03, 0.03, GOLD).translate(0, 0.08, 0),
    cylinder(0.066, 0.055, FRAME, 12).translate(0, 0.24, 0),
    cylinder(0.04, 0.064, PAINT, 10).translate(0, 0.244, 0),
    colored(new THREE.TorusGeometry(0.22, 0.032, 8, 20), BLACK, VEHICLE_PBR.RUBBER)
      .rotateX(Math.PI / 2)
      .translate(0, 0.24, 0),
    box(0.072, 0.072, 0.066, GOLD).translate(0.22, 0.24, 0),
    box(0.042, 0.026, 0.16, METAL).translate(0, 0.236, -0.13),
    box(0.042, 0.026, 0.16, METAL).translate(0, 0.236, 0.13),
    box(0.16, 0.026, 0.046, METAL).translate(-0.13, 0.236, 0),
  ]);
}

export function steeringLinkGeometry(scale: number): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(0.03 * scale, 1, METAL, 8),
    disc(0.046 * scale, 0.11, FRAME, 8).translate(0, 0, -0.445),
    disc(0.046 * scale, 0.11, FRAME, 8).translate(0, 0, 0.445),
  ]);
}

export function steeringArmGeometry(scale: number): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(0.036 * scale, 1, FRAME, 8),
    disc(0.05 * scale, 0.26, METAL, 8).translate(0, 0, 0.37),
  ]);
}

export function shockGeometry(scale: number): THREE.BufferGeometry {
  const turns = 7;
  const points: THREE.Vector3[] = [];
  for (let i = 0; i <= turns * 12; i++) {
    const t = i / (turns * 12);
    const angle = t * Math.PI * 2 * turns;
    points.push(new THREE.Vector3(0.105 * Math.cos(angle), 0.105 * Math.sin(angle), 0.8 * t - 0.4));
  }
  const coil = new THREE.TubeGeometry(
    new THREE.CatmullRomCurve3(points),
    turns * 12,
    0.025,
    7,
    false,
  );
  return mergeAndDispose([
    disc(0.035, 1, METAL),
    disc(0.061, 0.6, BLACK, 12, VEHICLE_PBR.STEEL).translate(0, 0, -0.2),
    disc(0.133, 0.065, FRAME).translate(0, 0, -0.42),
    disc(0.133, 0.065, FRAME).translate(0, 0, 0.42),
    colored(coil, GOLD, VEHICLE_PBR.GOLD_COIL),
  ]).scale(scale, scale, 1);
}

export function antennaGeometry(tip: boolean): THREE.BufferGeometry {
  const parts = [cylinder(0.017, 0.41, METAL, 6).translate(0, 0.2, 0)];
  if (tip) {
    parts.push(
      cylinder(0.043, 0.08, GOLD, 10, VEHICLE_PBR.BEACON).translate(0, 0.41, 0),
      box(0.32, 0.18, 0.025, PAINT).translate(-0.16, 0.28, 0),
      box(0.08, 0.18, 0.03, CREAM).translate(-0.22, 0.28, 0),
    );
  }
  return mergeAndDispose(parts);
}

/** Unit radius, staggered tread blocks, beadlock rims and a single painted spoke. */
export function wheelGeometry(): THREE.BufferGeometry {
  const profile = [
    new THREE.Vector2(0.6, -0.4),
    new THREE.Vector2(0.75, -0.41),
    new THREE.Vector2(0.85, -0.39),
    new THREE.Vector2(0.935, -0.34),
    new THREE.Vector2(0.935, 0.34),
    new THREE.Vector2(0.85, 0.39),
    new THREE.Vector2(0.75, 0.41),
    new THREE.Vector2(0.6, 0.4),
  ];
  const parts = [
    colored(new THREE.LatheGeometry(profile, 32), 0x212733, VEHICLE_PBR.RUBBER).rotateX(
      Math.PI / 2,
    ),
    disc(0.61, 0.815, PAINT, 24, VEHICLE_PBR.PAINT),
    disc(0.53, 0.83, BLACK, 24, VEHICLE_PBR.STEEL),
    disc(0.21, 0.91, METAL, 12, VEHICLE_PBR.CHROME),
    disc(0.13, 0.93, FRAME, 6, VEHICLE_PBR.STEEL),
  ];
  for (let i = 0; i < 20; i++) {
    for (const side of [-1, 1]) {
      parts.push(
        box(0.2, 0.1, 0.4, 0x343b47, VEHICLE_PBR.RUBBER)
          .rotateY(side * 0.23)
          .translate(0, 0.94, side * 0.19)
          .rotateZ(((i + side * 0.08) * Math.PI) / 10),
      );
    }
  }
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3;
    parts.push(
      box(
        0.115,
        0.36,
        0.855,
        i === 0 ? PAINT : METAL,
        i === 0 ? VEHICLE_PBR.PAINT : VEHICLE_PBR.CHROME,
      )
        .translate(0, 0.35, 0)
        .rotateZ(a),
      disc(0.035, 0.85, METAL, 6, VEHICLE_PBR.CHROME)
        .translate(0, 0.57, 0)
        .rotateZ(a + Math.PI / 6),
    );
  }
  return mergeAndDispose(parts);
}
