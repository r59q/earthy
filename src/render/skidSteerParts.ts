import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import {
  SKID_STEER_BOOM_LENGTH,
  SKID_STEER_BOOM_PIVOT_X,
  SKID_STEER_BOOM_PIVOT_Y,
  SKID_STEER_BUCKET_BOTTOM_OFFSET,
  SKID_STEER_BUCKET_DEPTH,
  SKID_STEER_BUCKET_WIDTH,
  SKID_STEER_RIDE_HEIGHT,
  SKID_STEER_TRACK_GAUGE,
  SKID_STEER_TRACK_LENGTH,
  SKID_STEER_TRACK_WIDTH,
} from "../sim/skidSteer.ts";

const YELLOW = 0xf0b21a;
const DARK_STEEL = 0x28313b;
const RUBBER = 0x1a1f26;
const CHROME = 0xdbe4ee;
const BLACK = 0x13171d;
const CREAM = 0xfff1cc;
const RED = 0xe5343a;
const AMBER = 0xff7a1a;

function colored(geometry: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
  const color = new THREE.Color(hex);
  const pos = geometry.getAttribute("position");
  const colors = new THREE.Float32BufferAttribute(new Float32Array(pos.count * 3), 3);
  for (let i = 0; i < colors.count; i += 1) {
    colors.setXYZ(i, color.r, color.g, color.b);
  }
  return geometry.setAttribute("color", colors);
}

function box(x: number, y: number, z: number, color: number): THREE.BufferGeometry {
  return colored(new THREE.BoxGeometry(x, y, z), color);
}

function cylinder(radius: number, length: number, color: number, sides = 12): THREE.BufferGeometry {
  return colored(new THREE.CylinderGeometry(radius, radius, length, sides), color);
}

function disc(radius: number, width: number, color: number, sides = 14): THREE.BufferGeometry {
  return cylinder(radius, width, color, sides).rotateX(Math.PI / 2);
}

function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge skid-steer part geometries");
  }
  return merged;
}

/** Main skid-steer body, ROPS cab, engine hood, rear towers, and rubber-track undercarriage frames. */
export function skidSteerChassisGeometry(): THREE.BufferGeometry {
  const halfLen = SKID_STEER_TRACK_LENGTH * 0.5;
  const halfGauge = SKID_STEER_TRACK_GAUGE * 0.5;
  const trackW = SKID_STEER_TRACK_WIDTH;
  const trackCenterY = -SKID_STEER_RIDE_HEIGHT + 5.5;
  const parts: THREE.BufferGeometry[] = [
    // Heavy lower welded steel hull & belly skidpan (clears ground by ~6 vx).
    box(33, 9.5, 20, DARK_STEEL).translate(-2.5, -1.2, 0),
    // Main yellow lower body tub & front step plate.
    box(30, 8, 21, YELLOW).translate(-2, 7.2, 0),
    box(6, 2.2, 18, DARK_STEEL).translate(14.5, 3.6, 0),
    // Sloped rear engine hood & heavy cast counterweight bumper.
    box(15, 11, 20.5, YELLOW).rotateZ(0.22).translate(-14.5, 13.5, 0),
    box(5.5, 9, 21.5, DARK_STEEL).translate(-21.2, 4.5, 0),
    // Black rear radiator grille & exhaust stack.
    box(1.4, 7.2, 13, BLACK).translate(-21.8, 12.2, 0),
    cylinder(1.1, 7.5, DARK_STEEL, 10).translate(-18.5, 21.5, -7.2),
    cylinder(0.85, 2.2, BLACK, 10).rotateZ(0.55).translate(-19.2, 25.4, -7.2),
    // Cab floor, operator seat, headrest, and twin control joysticks.
    box(15, 1.8, 16, BLACK).translate(3.5, 11.4, 0),
    box(7, 2.6, 9, BLACK).translate(-1.5, 13.2, 0),
    box(2.8, 11, 9, BLACK).rotateZ(0.14).translate(-4.8, 19, 0),
    box(3.2, 2.8, 6.2, DARK_STEEL).translate(-5.6, 25.2, 0),
    // ROPS safety roof canopy + amber beacon light.
    box(18.5, 2.4, 19.5, YELLOW).translate(-0.5, 31.2, 0),
    box(16.5, 1.4, 17.5, DARK_STEEL).translate(-0.5, 29.8, 0),
    cylinder(1.3, 2.4, AMBER, 10).translate(-6.5, 33.4, 0),
    cylinder(1.5, 0.8, DARK_STEEL, 10).translate(-6.5, 32.3, 0),
  ];

  // Rear grille slats.
  for (let i = -2; i <= 2; i += 1) {
    parts.push(box(1.6, 0.7, 11.8, DARK_STEEL).translate(-22.1, 12.2 + i * 1.4, 0));
  }

  for (const side of [-1, 1]) {
    const zTrack = side * halfGauge;
    const zCab = side * 9.2;
    const zTower = side * 11.4;

    parts.push(
      // Undercarriage track carrier beam & rubber belt carcass.
      box(SKID_STEER_TRACK_LENGTH - 2, 5.4, trackW * 0.62, DARK_STEEL).translate(
        0,
        trackCenterY,
        zTrack,
      ),
      box(SKID_STEER_TRACK_LENGTH, 1.7, trackW, RUBBER).translate(
        0,
        -SKID_STEER_RIDE_HEIGHT + 0.9,
        zTrack,
      ),
      box(SKID_STEER_TRACK_LENGTH, 1.7, trackW, RUBBER).translate(
        0,
        -SKID_STEER_RIDE_HEIGHT + 10.1,
        zTrack,
      ),
      // Front tension idler & rear drive sprocket (with yellow hub caps).
      disc(5.4, trackW, RUBBER, 14).translate(halfLen, trackCenterY, zTrack),
      disc(4.0, trackW + 0.6, DARK_STEEL, 12).translate(halfLen, trackCenterY, zTrack),
      disc(2.1, trackW + 1.2, YELLOW, 10).translate(halfLen, trackCenterY, zTrack),
      disc(5.5, trackW, RUBBER, 14).translate(-halfLen, trackCenterY, zTrack),
      disc(4.3, trackW + 0.6, DARK_STEEL, 12).translate(-halfLen, trackCenterY, zTrack),
      disc(2.5, trackW + 1.2, YELLOW, 10).translate(-halfLen, trackCenterY, zTrack),
      // Top carrier roller.
      disc(2.1, trackW * 0.85, DARK_STEEL, 10).translate(0, trackCenterY + 3.2, zTrack),
      // Side drive motor axle boss connecting hull to track frame.
      disc(3.2, 5.2, DARK_STEEL, 10).translate(-halfLen + 5, trackCenterY + 0.8, side * 10.5),
      disc(2.6, 5.2, DARK_STEEL, 10).translate(halfLen - 5, trackCenterY + 0.4, side * 10.5),

      // Rear loader boom pivot towers.
      box(7.5, 13, 3.2, YELLOW).translate(SKID_STEER_BOOM_PIVOT_X, 13.5, zTower),
      disc(2.2, 4.0, DARK_STEEL, 12).translate(
        SKID_STEER_BOOM_PIVOT_X,
        SKID_STEER_BOOM_PIVOT_Y,
        zTower,
      ),
      disc(1.2, 4.4, CHROME, 10).translate(
        SKID_STEER_BOOM_PIVOT_X,
        SKID_STEER_BOOM_PIVOT_Y,
        zTower,
      ),
      // Lower lift-cylinder chassis anchor lug.
      disc(1.6, 3.4, DARK_STEEL, 10).translate(
        SKID_STEER_BOOM_PIVOT_X + 2,
        1.5,
        zTower + side * 1.4,
      ),

      // ROPS cab pillars (front raked A-pillars & rear B-pillars) + side mesh guards.
      cylinder(1.0, 21.5, DARK_STEEL, 8).rotateZ(0.26).translate(7.6, 20.8, zCab),
      cylinder(1.05, 20, DARK_STEEL, 8).rotateZ(-0.08).translate(-8.2, 20.5, zCab),
      box(15, 1.3, 1.2, DARK_STEEL).translate(-0.3, 19.5, zCab),
      // Twin operator joysticks.
      cylinder(0.45, 5.2, BLACK, 8)
        .rotateZ(-0.22)
        .translate(4.8, 15.6, side * 5.2),
      // Front cab work-lights & rear red tail lights.
      box(1.5, 2.2, 3.4, CREAM).translate(8.8, 30.6, side * 6.5),
      box(1.4, 2.4, 3.2, RED).translate(-23.7, 7.2, side * 7.6),
    );

    // 4 bottom bogie track rollers per side.
    for (let r = 0; r < 4; r += 1) {
      const rx = -10.5 + r * 7;
      parts.push(
        disc(2.2, trackW * 0.88, DARK_STEEL, 10).translate(rx, trackCenterY - 3.0, zTrack),
      );
    }
  }

  return mergeAndDispose(parts);
}

/** Single rubber grouser tread cleat used in the animated InstancedMesh belt loops. */
export function skidSteerCleatGeometry(): THREE.BufferGeometry {
  return box(2.4, 1.15, SKID_STEER_TRACK_WIDTH + 0.4, DARK_STEEL);
}

/**
 * Twin articulated side lift arms (boom) with cross torque tube and quick-tach coupler plate.
 * Local origin `(0, 0, 0)` is the rear boom pivot; `+X` points along the arm to the bucket hinge
 * at `(SKID_STEER_BOOM_LENGTH, 0, 0)`.
 */
export function skidSteerBoomGeometry(): THREE.BufferGeometry {
  const len = SKID_STEER_BOOM_LENGTH;
  const parts: THREE.BufferGeometry[] = [
    // Front structural cross-tube bracing both arms together.
    disc(2.1, 25.8, DARK_STEEL, 12).translate(len * 0.84, 0.2, 0),
    // Quick-tach attachment coupler plate at the front hinge.
    box(3.2, 8.8, 22, DARK_STEEL).translate(len - 0.5, 0.5, 0),
  ];

  for (const side of [-1, 1]) {
    const zArm = side * 13.0;
    parts.push(
      // Rear arm segment (rises slightly for a clean dog-leg silhouette).
      box(len * 0.62, 4.2, 2.4, YELLOW)
        .rotateZ(0.08)
        .translate(len * 0.3, 1.2, zArm),
      // Front arm segment angling down into the bucket hinge pin.
      box(len * 0.48, 3.8, 2.4, YELLOW)
        .rotateZ(-0.11)
        .translate(len * 0.77, 1.1, zArm),
      // Pivot boss & front hinge pin.
      disc(2.5, 2.9, DARK_STEEL, 12).translate(0, 0, zArm),
      disc(2.1, 3.2, DARK_STEEL, 12).translate(len, 0, zArm),
      disc(1.1, 3.6, CHROME, 10).translate(len, 0, zArm),
      // Mid-arm lift cylinder clevis boss.
      disc(1.5, 3.0, DARK_STEEL, 10).translate(len * 0.52, -0.8, zArm),
    );
  }

  return mergeAndDispose(parts);
}

/**
 * Heavy-duty front loader scoop (bucket) with beveled cutting edge, side cheek plates, and digger teeth.
 * Local origin `(0, 0, 0)` is the quick-tach hinge pin; floor sits at `y = SKID_STEER_BUCKET_BOTTOM_OFFSET`.
 */
export function skidSteerBucketGeometry(): THREE.BufferGeometry {
  const w = SKID_STEER_BUCKET_WIDTH;
  const d = SKID_STEER_BUCKET_DEPTH;
  const floorY = SKID_STEER_BUCKET_BOTTOM_OFFSET;
  const h = 11.5;

  const parts: THREE.BufferGeometry[] = [
    // Heavy flat bucket floor plate.
    box(d, 1.4, w, DARK_STEEL).translate(d * 0.5, floorY + 0.7, 0),
    // Hardened beveled front cutting lip.
    box(2.6, 1.1, w + 0.6, BLACK).translate(d + 0.4, floorY + 0.55, 0),
    // Angled back wall & upper spill guard lip.
    box(1.6, h, w, DARK_STEEL)
      .rotateZ(0.18)
      .translate(0.9, floorY + h * 0.5 + 0.5, 0),
    box(3.2, 1.5, w, YELLOW)
      .rotateZ(-0.35)
      .translate(0.6, floorY + h + 0.9, 0),
    // Reinforcing top wear bar across back.
    box(2.4, 2.2, 20, YELLOW).translate(-0.6, floorY + h * 0.55, 0),
  ];

  // Side cheek plates.
  for (const side of [-1, 1]) {
    const zSide = side * (w * 0.5 - 0.7);
    parts.push(
      box(d * 0.88, h * 0.85, 1.4, DARK_STEEL).translate(d * 0.44, floorY + h * 0.46, zSide),
      box(d * 0.45, 2.2, 1.5, YELLOW)
        .rotateZ(-0.55)
        .translate(d * 0.78, floorY + 4.4, zSide),
    );
  }

  // 6 forged steel digger teeth bolted across the front cutting edge.
  const teethCount = 6;
  for (let i = 0; i < teethCount; i += 1) {
    const tz = -w * 0.42 + (i / (teethCount - 1)) * (w * 0.84);
    parts.push(box(3.4, 1.1, 1.7, YELLOW).translate(d + 1.8, floorY + 0.55, tz));
  }

  return mergeAndDispose(parts);
}

/** Telescoping hydraulic cylinder barrel spanning `[-0.5, 0.5]` along `+Z` before posing. */
export function skidSteerCylinderBarrelGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    disc(1.45, 0.92, DARK_STEEL, 10),
    disc(1.7, 0.12, YELLOW, 10).translate(0, 0, -0.44),
    disc(1.65, 0.08, BLACK, 10).translate(0, 0, 0.44),
  ]);
}

/** Chrome hydraulic piston rod spanning `[-0.5, 0.5]` along `+Z` before posing. */
export function skidSteerCylinderRodGeometry(): THREE.BufferGeometry {
  return disc(0.82, 1, CHROME, 10);
}
