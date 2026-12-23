import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import {
  EXCAVATOR_BOOM_LENGTH,
  EXCAVATOR_BOOM_PIVOT_X,
  EXCAVATOR_BOOM_PIVOT_Y,
  EXCAVATOR_BUCKET_EDGE_X,
  EXCAVATOR_BUCKET_FLOOR_Y,
  EXCAVATOR_BUCKET_WIDTH,
  EXCAVATOR_RIDE_HEIGHT,
  EXCAVATOR_STICK_LENGTH,
  EXCAVATOR_TRACK_GAUGE,
  EXCAVATOR_TRACK_LENGTH,
  EXCAVATOR_TRACK_WIDTH,
} from "../sim/excavator.ts";
import { tagVehiclePbr, VEHICLE_PBR, type VehiclePbrSpec } from "./vehicleMaterial.ts";

const YELLOW = 0xf0b21a;
const DARK_STEEL = 0x28313b;
const RUBBER = 0x1a1f26;
const CHROME = 0xdbe4ee;
const BLACK = 0x13171d;
const CREAM = 0xfff1cc;
const RED = 0xe5343a;
const AMBER = 0xff7a1a;

function defaultPbrForHex(hex: number): VehiclePbrSpec {
  if (hex === YELLOW) return VEHICLE_PBR.PAINT;
  if (hex === CHROME) return VEHICLE_PBR.CHROME;
  if (hex === DARK_STEEL) return VEHICLE_PBR.STEEL;
  if (hex === RUBBER) return VEHICLE_PBR.RUBBER;
  if (hex === CREAM) return VEHICLE_PBR.HEADLIGHT;
  if (hex === RED) return VEHICLE_PBR.BRAKELIGHT;
  if (hex === AMBER) return VEHICLE_PBR.BEACON;
  return VEHICLE_PBR.DARK_TRIM;
}

function colored(
  geometry: THREE.BufferGeometry,
  hex: number,
  pbr: VehiclePbrSpec = defaultPbrForHex(hex),
): THREE.BufferGeometry {
  const color = new THREE.Color(hex);
  const pos = geometry.getAttribute("position");
  const colors = new THREE.Float32BufferAttribute(new Float32Array(pos.count * 3), 3);
  for (let i = 0; i < colors.count; i += 1) {
    colors.setXYZ(i, color.r, color.g, color.b);
  }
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

function cylinder(
  radius: number,
  length: number,
  color: number,
  sides = 12,
  pbr?: VehiclePbrSpec,
): THREE.BufferGeometry {
  return colored(new THREE.CylinderGeometry(radius, radius, length, sides), color, pbr);
}

function disc(
  radius: number,
  width: number,
  color: number,
  sides = 14,
  pbr?: VehiclePbrSpec,
): THREE.BufferGeometry {
  return cylinder(radius, width, color, sides, pbr).rotateX(Math.PI / 2);
}

function hydraulicHose(
  points: readonly (readonly [number, number, number])[],
  radius = 0.42,
): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(points.map(([x, y, z]) => new THREE.Vector3(x, y, z)));
  const tube = new THREE.TubeGeometry(curve, 14, radius, 6, false);
  return colored(tube, BLACK, VEHICLE_PBR.RUBBER);
}

function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge excavator part geometries");
  }
  return merged;
}

/** Heavy crawler undercarriage: X-frame carbody, slew turntable ring, and twin track assemblies. */
export function excavatorUndercarriageGeometry(): THREE.BufferGeometry {
  const halfLen = EXCAVATOR_TRACK_LENGTH * 0.5;
  const halfGauge = EXCAVATOR_TRACK_GAUGE * 0.5;
  const trackW = EXCAVATOR_TRACK_WIDTH;
  const trackCenterY = -EXCAVATOR_RIDE_HEIGHT + 6.5;

  const parts: THREE.BufferGeometry[] = [
    box(24, 5.5, 24, DARK_STEEL).translate(0, trackCenterY + 3.2, 0),
    box(11, 5.2, EXCAVATOR_TRACK_GAUGE - 4, DARK_STEEL).translate(11, trackCenterY + 2.4, 0),
    box(11, 5.2, EXCAVATOR_TRACK_GAUGE - 4, DARK_STEEL).translate(-11, trackCenterY + 2.4, 0),
    cylinder(12.2, 3.6, DARK_STEEL, 18).translate(0, 1.8, 0),
    cylinder(13.0, 1.6, BLACK, 18, VEHICLE_PBR.STEEL).translate(0, 3.6, 0),
  ];

  for (const side of [-1, 1]) {
    const zTrack = side * halfGauge;
    parts.push(
      box(EXCAVATOR_TRACK_LENGTH - 2, 6.2, trackW * 0.68, DARK_STEEL).translate(
        0,
        trackCenterY + 0.3,
        zTrack,
      ),
      box(EXCAVATOR_TRACK_LENGTH - 10, 2.2, trackW * 0.86, BLACK, VEHICLE_PBR.STEEL).translate(
        0,
        trackCenterY - 2.6,
        zTrack,
      ),
      box(EXCAVATOR_TRACK_LENGTH, 1.8, trackW, RUBBER).translate(
        0,
        -EXCAVATOR_RIDE_HEIGHT + 0.9,
        zTrack,
      ),
      box(EXCAVATOR_TRACK_LENGTH, 1.8, trackW, RUBBER).translate(
        0,
        -EXCAVATOR_RIDE_HEIGHT + 12.1,
        zTrack,
      ),
      disc(6.3, trackW, RUBBER, 16).translate(halfLen, trackCenterY, zTrack),
      disc(4.5, trackW + 0.6, DARK_STEEL, 14).translate(halfLen, trackCenterY, zTrack),
      disc(2.2, trackW + 1.2, YELLOW, 10).translate(halfLen, trackCenterY, zTrack),
      disc(6.4, trackW, RUBBER, 16).translate(-halfLen, trackCenterY, zTrack),
      disc(4.8, trackW + 0.8, DARK_STEEL, 14).translate(-halfLen, trackCenterY, zTrack),
      disc(2.9, trackW + 1.5, YELLOW, 12).translate(-halfLen, trackCenterY, zTrack),
      disc(2.1, trackW * 0.84, DARK_STEEL, 10).translate(-12, trackCenterY + 4.0, zTrack),
      disc(2.1, trackW * 0.84, DARK_STEEL, 10).translate(12, trackCenterY + 4.0, zTrack),
    );

    for (let r = 0; r < 6; r += 1) {
      const rx = -17.5 + r * 7.0;
      parts.push(
        disc(2.3, trackW * 0.88, DARK_STEEL, 10).translate(rx, trackCenterY - 3.6, zTrack),
      );
    }
  }

  return mergeAndDispose(parts);
}

/** Single triple-grouser steel crawler track shoe cleat for the animated InstancedMesh belts. */
export function excavatorCleatGeometry(): THREE.BufferGeometry {
  return box(2.6, 1.2, EXCAVATOR_TRACK_WIDTH + 0.5, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL);
}

/**
 * Translucent tinted safety-glass cab enclosure panes (front windshield, side & rear windows)
 * mounted inside the ROPS pillars of the Excavator house.
 */
export function excavatorCabGlassGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [
    // Front raked windshield pane.
    new THREE.BoxGeometry(0.45, 17.6, 12.2).rotateZ(0.18).translate(13.8, 23.0, -9.8),
    // Outer left side window pane (-Z).
    new THREE.BoxGeometry(16.2, 17.2, 0.4).translate(5.2, 23.0, -16.1),
    // Inner right cab side window facing the boom (+Z).
    new THREE.BoxGeometry(16.2, 17.2, 0.4).translate(5.2, 23.0, -3.5),
    // Rear cab window pane.
    new THREE.BoxGeometry(0.4, 15.8, 12.2).translate(-3.4, 23.5, -9.8),
  ];
  return mergeAndDispose(parts);
}

/** Rotating upper house (360° turret): swing deck, counterweight, engine hood, ROPS cab, boom cradle. */
export function excavatorHouseGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [
    box(44, 4.4, 34, DARK_STEEL).translate(-2.5, 6.6, 0),
    box(11, 12.2, 34.5, YELLOW).translate(-22.5, 13.8, 0),
    box(12.2, 3.6, 35.2, DARK_STEEL).translate(-22.8, 8.6, 0),
    box(1.5, 2.2, 4.2, RED, VEHICLE_PBR.BRAKELIGHT).translate(-28.4, 15.2, -12.0),
    box(1.5, 2.2, 4.2, RED, VEHICLE_PBR.BRAKELIGHT).translate(-28.4, 15.2, 12.0),
    box(20, 10.6, 32, YELLOW).translate(-11.5, 14.0, 0),
    box(14, 1.4, 24, BLACK).translate(-12.5, 19.6, 0),
    box(22, 9.6, 12.5, YELLOW).translate(4.5, 13.5, 10.2),
    box(12, 6.8, 1.2, BLACK).translate(5.5, 13.5, 16.8),
    cylinder(1.2, 9.5, DARK_STEEL, 10).translate(-16.5, 24.0, 9.5),
    cylinder(0.95, 2.6, BLACK, 10, VEHICLE_PBR.STEEL).rotateZ(0.55).translate(-17.4, 29.0, 9.5),
    cylinder(1.9, 3.6, BLACK, 12).translate(-10.5, 21.4, 11.2),
    cylinder(0.42, 7.0, BLACK, 8, VEHICLE_PBR.STEEL).translate(-1.5, 22.0, 15.6),
    cylinder(0.42, 7.0, BLACK, 8, VEHICLE_PBR.STEEL).translate(13.5, 22.0, 15.6),
    box(15.6, 0.85, 0.85, BLACK, VEHICLE_PBR.STEEL).translate(6.0, 25.3, 15.6),

    box(21, 5.2, 14.5, YELLOW).translate(5.5, 11.2, -9.8),
    box(19, 1.4, 13, BLACK).translate(5.5, 13.8, -9.8),
    box(6.8, 2.4, 7.8, BLACK).translate(2.5, 15.6, -9.8),
    box(2.5, 10.5, 7.8, BLACK).rotateZ(0.14).translate(-0.6, 21.2, -9.8),
    box(2.8, 2.6, 5.2, DARK_STEEL).translate(-1.4, 27.2, -9.8),
    cylinder(0.4, 5.5, BLACK, 8).rotateZ(-0.2).translate(8.2, 18.0, -13.0),
    cylinder(0.4, 5.5, BLACK, 8).rotateZ(-0.2).translate(8.2, 18.0, -6.6),
    cylinder(0.95, 20.5, DARK_STEEL, 8).rotateZ(0.18).translate(14.0, 23.2, -16.2),
    cylinder(0.95, 20.5, DARK_STEEL, 8).rotateZ(0.18).translate(14.0, 23.2, -3.4),
    cylinder(1.0, 19.8, DARK_STEEL, 8).rotateZ(-0.04).translate(-3.6, 23.2, -16.2),
    cylinder(1.0, 19.8, DARK_STEEL, 8).rotateZ(-0.04).translate(-3.6, 23.2, -3.4),
    box(19.5, 2.2, 15.2, YELLOW).translate(4.8, 33.4, -9.8),
    box(17.5, 1.2, 13.5, DARK_STEEL).translate(4.8, 32.2, -9.8),
    box(1.5, 2.0, 3.2, CREAM, VEHICLE_PBR.HEADLIGHT).translate(15.0, 32.8, -13.0),
    box(1.5, 2.0, 3.2, CREAM, VEHICLE_PBR.HEADLIGHT).translate(15.0, 32.8, -6.6),
    cylinder(1.25, 2.4, AMBER, 10, VEHICLE_PBR.BEACON).translate(-1.2, 35.6, -9.8),
    cylinder(1.5, 0.8, DARK_STEEL, 10).translate(-1.2, 34.6, -9.8),

    box(12, 8.8, 1.8, YELLOW).translate(EXCAVATOR_BOOM_PIVOT_X, 11.4, -3.8),
    box(12, 8.8, 1.8, YELLOW).translate(EXCAVATOR_BOOM_PIVOT_X, 11.4, 3.8),
    disc(2.6, 10.2, DARK_STEEL, 12).translate(EXCAVATOR_BOOM_PIVOT_X, EXCAVATOR_BOOM_PIVOT_Y, 0),
    disc(1.4, 11.2, CHROME, 10).translate(EXCAVATOR_BOOM_PIVOT_X, EXCAVATOR_BOOM_PIVOT_Y, 0),
    disc(1.8, 2.8, DARK_STEEL, 10).translate(13.0, 5.2, -5.2),
    disc(1.8, 2.8, DARK_STEEL, 10).translate(13.0, 5.2, 5.2),
  ];

  for (let i = -2; i <= 2; i += 1) {
    parts.push(box(1.4, 0.75, 16, DARK_STEEL).translate(-28.3, 14.0 + i * 1.4, 0));
  }

  return mergeAndDispose(parts);
}

/** Iconic bent goose-neck excavator main boom with curved flexible hydraulic hoses. */
export function excavatorBoomGeometry(): THREE.BufferGeometry {
  const len = EXCAVATOR_BOOM_LENGTH;
  const kneeX = len * 0.5;
  const kneeY = 8.4;

  const lowerLen = Math.hypot(kneeX, kneeY);
  const lowerAng = Math.atan2(kneeY, kneeX);
  const upperLen = Math.hypot(len - kneeX, -kneeY);
  const upperAng = Math.atan2(-kneeY, len - kneeX);

  const parts: THREE.BufferGeometry[] = [
    box(lowerLen + 2.5, 6.2, 5.4, YELLOW)
      .rotateZ(lowerAng)
      .translate(kneeX * 0.5, kneeY * 0.5, 0),
    box(upperLen + 2.5, 5.2, 4.8, YELLOW)
      .rotateZ(upperAng)
      .translate((kneeX + len) * 0.5, kneeY * 0.5, 0),
    box(8.0, 7.6, 5.8, YELLOW).translate(kneeX, kneeY - 0.5, 0),
    box(6.0, 5.2, 6.2, DARK_STEEL).translate(kneeX, kneeY - 0.8, 0),
    disc(3.2, 6.4, DARK_STEEL, 12),
    disc(2.7, 6.4, DARK_STEEL, 12).translate(len, 0, 0),
    disc(1.4, 7.4, CHROME, 10).translate(len, 0, 0),
    disc(1.7, 11.4, DARK_STEEL, 10).translate(kneeX - 2.0, kneeY - 2.2, 0),
    disc(1.0, 12.2, CHROME, 10).translate(kneeX - 2.0, kneeY - 2.2, 0),
    box(5.0, 4.4, 3.8, DARK_STEEL).translate(kneeX - 3.0, kneeY + 3.4, 0),
    disc(1.6, 4.8, CHROME, 10).translate(kneeX - 3.0, kneeY + 4.4, 0),
    box(1.8, 2.2, 1.8, CREAM, VEHICLE_PBR.HEADLIGHT).translate(
      kneeX * 0.65,
      kneeY * 0.65 + 1.2,
      -3.4,
    ),
    // Twin curved rubber hydraulic fluid hoses arching cleanly over the goose-neck elbow.
    hydraulicHose(
      [
        [1.5, 3.5, -1.5],
        [kneeX * 0.45, kneeY * 0.5 + 4.4, -1.6],
        [kneeX + 1.2, kneeY + 4.6, -1.5],
        [len * 0.78, kneeY * 0.52 + 3.8, -1.4],
        [len - 2.0, 2.8, -1.4],
      ],
      0.46,
    ),
    hydraulicHose(
      [
        [1.5, 3.5, 1.5],
        [kneeX * 0.45, kneeY * 0.5 + 4.4, 1.6],
        [kneeX + 1.2, kneeY + 4.6, 1.5],
        [len * 0.78, kneeY * 0.52 + 3.8, 1.4],
        [len - 2.0, 2.8, 1.4],
      ],
      0.46,
    ),
  ];

  return mergeAndDispose(parts);
}

/** Tapered dipper stick arm with curved hydraulic lines, lever horn, and bucket mounts. */
export function excavatorStickGeometry(): THREE.BufferGeometry {
  const len = EXCAVATOR_STICK_LENGTH;
  const parts: THREE.BufferGeometry[] = [
    box(11.5, 4.8, 4.2, YELLOW).rotateZ(-0.24).translate(-4.6, 2.0, 0),
    disc(1.9, 5.2, DARK_STEEL, 10).translate(-9.2, 3.8, 0),
    disc(1.1, 5.8, CHROME, 10).translate(-9.2, 3.8, 0),
    box(len * 0.56, 5.0, 4.2, YELLOW).translate(len * 0.25, 0.4, 0),
    box(len * 0.52, 3.8, 3.6, YELLOW).translate(len * 0.74, 0.1, 0),
    box(4.6, 4.2, 3.6, DARK_STEEL).translate(6.5, 3.6, 0),
    disc(1.4, 4.4, CHROME, 10).translate(6.5, 4.6, 0),
    disc(1.4, 5.4, DARK_STEEL, 10).translate(len - 7.5, 2.0, 0),
    disc(2.7, 5.4, DARK_STEEL, 12),
    disc(2.3, 5.6, DARK_STEEL, 12).translate(len, 0, 0),
    disc(1.2, 6.4, CHROME, 10).translate(len, 0, 0),
    hydraulicHose(
      [
        [1.0, 3.1, -2.0],
        [len * 0.36, 3.7, -2.2],
        [len * 0.75, 2.9, -1.9],
      ],
      0.38,
    ),
  ];

  return mergeAndDispose(parts);
}

/** Heavy curved steel backhoe digging bucket with wear ribs and forged digger teeth. */
export function excavatorBucketGeometry(): THREE.BufferGeometry {
  const w = EXCAVATOR_BUCKET_WIDTH;
  const floorY = EXCAVATOR_BUCKET_FLOOR_Y;
  const parts: THREE.BufferGeometry[] = [
    box(16.8, 1.5, w, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL).translate(-5.8, floorY + 0.75, 0),
    box(2.6, 1.25, w + 0.6, BLACK, VEHICLE_PBR.BUCKET_STEEL).translate(-13.8, floorY + 0.65, 0),
    box(1.8, 5.4, w, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL)
      .rotateZ(-0.42)
      .translate(3.0, floorY + 2.8, 0),
    box(1.8, 5.8, w, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL).translate(4.1, floorY + 7.2, 0),
    box(1.8, 5.0, w, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL)
      .rotateZ(0.38)
      .translate(3.1, floorY + 11.4, 0),
    box(6.4, 2.0, w, YELLOW).translate(0.0, -0.9, 0),
    box(2.2, 5.2, 2.4, YELLOW).translate(4.7, floorY + 7.2, -6.5),
    box(2.2, 5.2, 2.4, YELLOW).translate(4.7, floorY + 7.2, 0),
    box(2.2, 5.2, 2.4, YELLOW).translate(4.7, floorY + 7.2, 6.5),
    box(7.8, 3.6, 1.6, YELLOW).translate(-2.4, -0.4, -3.4),
    box(7.8, 3.6, 1.6, YELLOW).translate(-2.4, -0.4, 3.4),
    disc(1.5, 8.6, DARK_STEEL, 10).translate(-5.4, -0.8, 0),
    disc(0.9, 9.2, CHROME, 10).translate(-5.4, -0.8, 0),
  ];

  for (const side of [-1, 1]) {
    const zSide = side * (w * 0.5 - 0.75);
    parts.push(
      box(14.5, 11.8, 1.5, DARK_STEEL, VEHICLE_PBR.BUCKET_STEEL).translate(
        -4.0,
        floorY + 6.5,
        zSide,
      ),
      box(3.4, 9.8, 1.7, YELLOW)
        .rotateZ(0.34)
        .translate(-11.4, floorY + 5.8, zSide),
    );
  }

  const teethCount = 5;
  for (let i = 0; i < teethCount; i += 1) {
    const tz = -w * 0.4 + (i / (teethCount - 1)) * (w * 0.8);
    parts.push(
      box(3.6, 1.3, 1.8, YELLOW, VEHICLE_PBR.BUCKET_STEEL).translate(
        EXCAVATOR_BUCKET_EDGE_X + 0.2,
        floorY + 0.7,
        tz,
      ),
    );
  }

  return mergeAndDispose(parts);
}

/** Telescoping hydraulic cylinder barrel spanning `[-0.5, 0.5]` along `+Z` before posing. */
export function excavatorCylinderBarrelGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(1.6, 0.92, DARK_STEEL, 10),
    disc(1.85, 0.12, YELLOW, 10).translate(0, 0, -0.44),
    disc(1.8, 0.08, BLACK, 10, VEHICLE_PBR.STEEL).translate(0, 0, 0.44),
  ]);
}

/** Chrome hydraulic piston rod spanning `[-0.5, 0.5]` along `+Z` before posing. */
export function excavatorCylinderRodGeometry(): THREE.BufferGeometry {
  return disc(0.92, 1, CHROME, 10, VEHICLE_PBR.CHROME);
}

/** Heavy steel bucket curl link bar spanning `[-0.5, 0.5]` along `+Z` before posing. */
export function excavatorLinkBarGeometry(): THREE.BufferGeometry {
  return box(1.6, 1.8, 1.0, DARK_STEEL);
}
