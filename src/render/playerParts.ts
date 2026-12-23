import * as THREE from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

// Cohesive studio palette harmonizing with Earthy's vehicles and terrain.
const JACKET_MAIN = 0x2a3b4e;
const JACKET_DARK = 0x1d2836;
const VEST_ORANGE = 0xff6819;
const REFLECTIVE = 0xf4f5ea;
const DENIM_MAIN = 0x334b66;
const DENIM_DARK = 0x25374d;
const KNEEPAD = 0x202730;
const BOOT_LEATHER = 0x79462a;
const BOOT_SOLE = 0x181c22;
const BOOT_TRIM = 0xac6a39;
const SKIN_BASE = 0xe7b692;
const SKIN_SHADE = 0xd69f7b;
const HAIR = 0x482b22;
const HARDHAT_MAIN = 0xffbf22;
const HARDHAT_TRIM = 0xd89216;
const VISOR_FRAME = 0x18202a;
const VISOR_LENS = 0x17657e;
const PACK_CANVAS = 0x506660;
const PACK_STRAP = 0x222a33;
const PACK_ROLL = 0x97a16a;
const STEEL = 0xb4c0cc;
const GLOVE_MAIN = 0x242b34;
const GLOVE_ACCENT = 0x3c4652;
const RADIO_BODY = 0x1a2129;

/**
 * Preserve smooth analytical vertex normals across non-indexed merging (computing normals
 * BEFORE un-indexing if absent, never overwriting smooth normals with flat per-face normals)
 * and bake a subtle studio hemisphere tint into vertex colors.
 */
function paint(
  rawGeometry: THREE.BufferGeometry,
  hex: number,
  shadeStrength = 0.08,
): THREE.BufferGeometry {
  if (!rawGeometry.getAttribute("normal")) {
    rawGeometry.computeVertexNormals();
  }
  const geometry = rawGeometry.index ? rawGeometry.toNonIndexed() : rawGeometry;
  if (geometry !== rawGeometry) {
    rawGeometry.dispose();
  }
  const pos = geometry.getAttribute("position");
  const norm = geometry.getAttribute("normal");
  const base = new THREE.Color(hex);
  const colors = new Float32Array(pos.count * 3);

  for (let i = 0; i < pos.count; i += 1) {
    const ny = norm ? norm.getY(i) : 0;
    const shade = 1 + ny * shadeStrength;
    colors[i * 3] = Math.min(1, Math.max(0, base.r * shade));
    colors[i * 3 + 1] = Math.min(1, Math.max(0, base.g * shade));
    colors[i * 3 + 2] = Math.min(1, Math.max(0, base.b * shade));
  }

  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  if (geometry.getAttribute("uv")) {
    geometry.deleteAttribute("uv");
  }
  return geometry;
}

function padded(
  x: number,
  y: number,
  z: number,
  radius: number,
  color: number,
): THREE.BufferGeometry {
  return paint(new RoundedBoxGeometry(x, y, z, 2, radius), color);
}

function ellipsoid(rx: number, ry: number, rz: number, color: number): THREE.BufferGeometry {
  return paint(new THREE.SphereGeometry(1, 18, 12).scale(rx, ry, rz), color);
}

function capsule(
  radius: number,
  length: number,
  color: number,
  capSegs = 8,
  radialSegs = 18,
  shade = 0.08,
): THREE.BufferGeometry {
  return paint(new THREE.CapsuleGeometry(radius, length, capSegs, radialSegs), color, shade);
}

function taperedTube(
  rTop: number,
  rBottom: number,
  height: number,
  color: number,
  radialSegs = 20,
): THREE.BufferGeometry {
  return paint(new THREE.CylinderGeometry(rTop, rBottom, height, radialSegs, 1), color);
}

function torus(
  radius: number,
  tube: number,
  color: number,
  radialSegs = 12,
  tubularSegs = 28,
  arc = Math.PI * 2,
  shade = 0.07,
): THREE.BufferGeometry {
  return paint(new THREE.TorusGeometry(radius, tube, radialSegs, tubularSegs, arc), color, shade);
}

function lathe(
  points: readonly (readonly [number, number])[],
  color: number,
  segments = 28,
  scaleX = 1,
  scaleZ = 1,
): THREE.BufferGeometry {
  const vecs = points.map(([r, y]) => new THREE.Vector2(r, y));
  const geo = new THREE.LatheGeometry(vecs, segments);
  if (scaleX !== 1 || scaleZ !== 1) {
    geo.scale(scaleX, 1, scaleZ);
  }

  return paint(geo, color);
}

function mergeAndDispose(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge sculpted player part geometries");
  }
  return merged;
}

export interface DualMaterialPart {
  readonly matte: THREE.BufferGeometry;
  readonly glossy: THREE.BufferGeometry;
}

/**
 * Smooth-shaded anatomical pelvis, trouser waistband, and flush leather utility belt.
 * Origin at the hip pivot, facing +X.
 */
export function playerPelvisParts(): DualMaterialPart {
  const matte: THREE.BufferGeometry[] = [
    // Smooth athletic pelvis & trouser seat tapering cleanly into the waist.
    lathe(
      [
        [0.01, -1.6],
        [3.35, -1.2],
        [4.15, -0.1],
        [4.28, 1.0],
        [3.92, 2.25],
        [3.65, 2.75],
        [0.01, 2.85],
      ],
      DENIM_MAIN,
      28,
      0.66,
      1.08,
    ),
    // Flush utility belt hugging the waistband.
    lathe(
      [
        [4.1, 1.45],
        [4.22, 1.6],
        [4.22, 2.4],
        [4.1, 2.55],
      ],
      PACK_STRAP,
      28,
      0.68,
      1.09,
    ),
  ];

  const glossy: THREE.BufferGeometry[] = [
    // Sleek brushed-steel belt buckle flush at front (+X).
    padded(0.42, 0.94, 1.8, 0.16, STEEL).translate(2.85, 2, 0),
  ];

  return {
    matte: mergeAndDispose(matte),
    glossy: mergeAndDispose(glossy),
  };
}

/**
 * Smooth-shaded athletic upper torso with natural trapezius shoulders, tailored high-vis
 * utility vest with flush reflective bands, compact chest radio, and sleek rounded backpack.
 * Origin `(0, 0, 0)` is the waist pivot (`y = 2.4` above hips), facing `+X`.
 */
export function playerTorsoParts(): DualMaterialPart {
  const matte: THREE.BufferGeometry[] = [
    // Sculpted V-taper athletic torso (slim waist -> broad upper chest -> sloped trapezius).
    lathe(
      [
        [0.01, -0.35],
        [3.58, 0.0],
        [3.8, 2.1],
        [4.28, 4.8],
        [4.68, 7.1],
        [4.5, 8.6],
        [3.45, 9.65],
        [1.95, 10.35],
        [0.01, 10.45],
      ],
      JACKET_MAIN,
      30,
      0.62,
      1.08,
    ),
    // Smooth shoulder bridge connecting the upper chest into left & right deltoids cleanly.
    capsule(1.85, 6.2, JACKET_MAIN, 8, 18)
      .rotateX(Math.PI / 2)
      .scale(0.95, 0.92, 1.0)
      .translate(0.0, 8.15, 0),
    // Tailored high-vis safety vest hugging the chest & back cleanly.
    lathe(
      [
        [3.74, 0.55],
        [3.92, 2.1],
        [4.4, 4.8],
        [4.76, 7.0],
        [4.42, 8.2],
        [3.45, 8.9],
      ],
      VEST_ORANGE,
      30,
      0.64,
      1.09,
    ),
    // Front placket follows the vest taper.
    padded(0.24, 6.55, 0.34, 0.09, JACKET_DARK).rotateZ(-0.104).translate(2.8, 3.86, 0),
    padded(0.28, 1.32, 0.34, 0.1, JACKET_DARK).rotateZ(0.18).translate(3.01, 7.61, 0),
    torus(1.82, 0.52, JACKET_DARK)
      .rotateX(Math.PI / 2)
      .translate(0.12, 9.84, 0),
    taperedTube(1.28, 1.48, 2.4, SKIN_SHADE).translate(0.16, 10.9, 0),
    // Canvas pack, flap, outer pocket and strapped bedroll.
    padded(2.85, 7.3, 6.5, 1.04, PACK_STRAP).translate(-3.42, 5.84, 0),
    padded(2.7, 7.02, 6.32, 0.83, PACK_CANVAS).translate(-3.8, 5.9, 0),
    padded(1.1, 3.18, 5.3, 0.42, JACKET_MAIN).translate(-5.09, 4.65, 0),
    padded(1.5, 2.5, 6.5, 0.59, PACK_ROLL).translate(-4.76, 8.07, 0),
    taperedTube(1.12, 1.12, 7.32, PACK_ROLL)
      .rotateX(Math.PI / 2)
      .translate(-3.82, 1.96, 0),
    padded(1.18, 2.18, 1.46, 0.25, RADIO_BODY).translate(2.61, 6.91, -2.37),
    taperedTube(0.09, 0.13, 2.4, RADIO_BODY, 10).rotateZ(0.13).translate(2.5, 9.03, -2.82),
  ];

  const glossy: THREE.BufferGeometry[] = [
    lathe(
      [
        [3.96, 2.2],
        [4.15, 3.16],
      ],
      REFLECTIVE,
      30,
      0.65,
      1.1,
    ),
    lathe(
      [
        [4.51, 5.25],
        [4.67, 6.12],
      ],
      REFLECTIVE,
      30,
      0.65,
      1.1,
    ),
    padded(0.18, 0.68, 0.43, 0.08, STEEL).translate(3.21, 6.76, 0),
    padded(0.14, 0.32, 0.84, 0.04, VISOR_LENS).translate(3.21, 7.36, -2.37),
  ];
  for (const side of [-1, 1]) {
    const z = side * 2.35;
    matte.push(
      torus(0.73, 0.11, PACK_CANVAS, 6, 16).translate(-3.82, 1.96, side * 3.65),
      torus(2.58, 0.38, PACK_STRAP, 8, 20, Math.PI)
        .scale(1.01, 1.15, 1.25)
        .translate(-0.06, 7.22, z),
      padded(0.56, 6.22, 0.94, 0.18, PACK_STRAP).rotateZ(-0.13).translate(2.17, 4.2, z),
      padded(0.48, 2.6, 0.74, 0.16, PACK_STRAP).translate(-5.52, 7.34, side * 1.97),
      taperedTube(1.17, 1.17, 0.73, PACK_STRAP)
        .rotateX(Math.PI / 2)
        .translate(-3.82, 1.96, z),
      padded(2.5, 2.05, 1.5, 0.35, JACKET_DARK).translate(-0.3, -0.24, side * 4.29),
    );
    glossy.push(
      padded(0.22, 0.7, 0.86, 0.12, STEEL).translate(-5.78, 6.68, side * 1.97),
      padded(0.2, 0.64, 1.18, 0.09, STEEL).rotateZ(-0.13).translate(2.35, 3.65, z),
      // Twin reflective chevrons on the back pocket.
      padded(0.15, 0.46, 1.86, 0.065, REFLECTIVE)
        .rotateX(side * 0.49)
        .translate(-5.66, 5.04, side * 0.74),
      padded(0.15, 0.46, 1.86, 0.065, VEST_ORANGE)
        .rotateX(side * 0.49)
        .translate(-5.66, 4.1, side * 0.74),
    );
  }
  return { matte: mergeAndDispose(matte), glossy: mergeAndDispose(glossy) };
}

/** Helmet, ear defenders and framed goggles, relative to the neck pivot. */
export function playerHeadParts(): DualMaterialPart {
  const matte = [
    padded(4.6, 4.85, 5.16, 2.03, SKIN_BASE).translate(0.39, 3.2, 0),
    padded(3.32, 4.22, 5.42, 1.42, HAIR).translate(-1.21, 3.03, 0),
    // Cropped beard, upper lip and nose.
    padded(4.76, 2.59, 4.94, 1.28, HAIR).translate(0.33, 1.79, 0),
    ellipsoid(0.32, 0.51, 1.04, SKIN_SHADE).translate(2.49, 1.89, 0),
    ellipsoid(0.13, 0.12, 0.57, HAIR).translate(2.77, 1.9, 0),
    ellipsoid(0.53, 0.45, 0.56, SKIN_SHADE).translate(2.66, 2.7, 0),
    padded(5.78, 0.69, 5.82, 0.33, VISOR_FRAME).translate(0, 3.54, 0),
    padded(1.04, 1.29, 1.32, 0.33, VISOR_FRAME).translate(2.65, 3.64, 0),
    padded(0.84, 1.08, 1.98, 0.28, VISOR_FRAME).translate(3.03, 5.64, 0),
  ];
  const glossy = [
    lathe(
      [
        [3.34, 4.51],
        [3.3, 5.19],
        [3.04, 6.06],
        [2.5, 6.82],
        [1.68, 7.29],
        [0, 7.53],
      ],
      HARDHAT_MAIN,
      36,
      1.04,
      1,
    ),
    taperedTube(3.36, 3.62, 0.41, HARDHAT_TRIM, 36).scale(1.04, 1, 1).translate(0, 4.48, 0),
    // Wide swept bill and crown reinforcement.
    taperedTube(3.18, 3.32, 0.28, HARDHAT_MAIN, 36)
      .scale(1.21, 1, 1.02)
      .rotateZ(-0.048)
      .translate(0.89, 4.53, 0),
    torus(2.89, 0.38, HARDHAT_MAIN, 10, 28, Math.PI).scale(1.06, 1, 1.72).translate(0, 4.48, 0),
    padded(0.46, 0.5, 2.7, 0.2, REFLECTIVE).translate(-3.32, 5.18, 0),
  ];
  for (const side of [-1, 1]) {
    matte.push(
      padded(1.19, 1.98, 2.72, 0.55, VISOR_FRAME)
        .rotateY(-side * 0.38)
        .translate(2.44, 3.55, side * 1.35),
      padded(2.32, 2.92, 1.12, 0.55, VISOR_FRAME)
        .rotateZ(-0.18)
        .translate(-0.31, 3.17, side * 2.86),
      padded(0.65, 1.51, 0.56, 0.22, JACKET_DARK).translate(-0.29, 4.08, side * 3.4),
      ellipsoid(0.31, 0.26, 0.74, HAIR)
        .rotateX(side * 0.21)
        .translate(2.63, 2.26, side * 0.55),
    );
    glossy.push(
      padded(0.87, 1.51, 2.32, 0.43, VISOR_LENS)
        .rotateY(-side * 0.38)
        .translate(2.79, 3.56, side * 1.49),
      padded(1.78, 2.14, 0.78, 0.38, HARDHAT_TRIM)
        .rotateZ(-0.18)
        .translate(-0.31, 3, side * 3.34),
      padded(1.1, 0.42, 0.28, 0.14, VISOR_FRAME).translate(-0.31, 2.88, side * 3.69),
      padded(1.82, 0.38, 0.33, 0.16, REFLECTIVE).translate(0, 5.23, side * 3.21),
    );
  }
  return { matte: mergeAndDispose(matte), glossy: mergeAndDispose(glossy) };
}

export function playerThighGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    ellipsoid(2.12, 1.92, 2.04, DENIM_MAIN),
    taperedTube(2.14, 1.76, 7.6, DENIM_MAIN).translate(0, -3.8, 0),
    taperedTube(1.86, 1.83, 0.76, DENIM_DARK).translate(0, -6.47, 0),
    ellipsoid(1.78, 1.69, 1.73, DENIM_DARK).translate(0, -7.6, 0),
    padded(1.42, 2.98, 2.96, 0.7, KNEEPAD).translate(1.32, -7.47, 0),
    padded(0.52, 1.93, 2.22, 0.26, GLOVE_ACCENT).translate(1.88, -7.47, 0),
  ]);
}

export function playerShinGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    lathe(
      [
        [1.46, -6.32],
        [1.75, -5.7],
        [1.61, -4.88],
        [1.84, -2.35],
        [1.62, 0],
      ],
      DENIM_MAIN,
      22,
    ),
    taperedTube(1.77, 1.69, 0.97, DENIM_DARK).translate(0, -5.53, 0),
    taperedTube(1.78, 1.8, 0.4, REFLECTIVE).translate(0, -5.22, 0),
    ellipsoid(1.56, 1.56, 1.58, BOOT_LEATHER).translate(0, -6.72, 0),
  ]);
}

/** Flat tread at -2.1 relative to the independent ankle pivot. */
export function playerBootGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    padded(5.1, 0.62, 3.44, 0.26, GLOVE_MAIN).translate(0.9, -1.6, 0),
    ...[-1.2, -0.36, 0.84, 1.9, 2.95].map((x) =>
      paint(new RoundedBoxGeometry(0.81, 0.34, 3.24, 1, 0.13), BOOT_SOLE).translate(x, -1.93, 0),
    ),

    padded(4.88, 1.95, 3.35, 0.88, BOOT_LEATHER).translate(0.84, -0.72, 0),
    padded(2.2, 1.36, 3.38, 0.63, BOOT_TRIM).translate(2.22, -0.86, 0),
    taperedTube(1.61, 1.58, 1.64, BOOT_LEATHER).translate(0, 0.12, 0),
    taperedTube(1.62, 1.65, 0.55, BOOT_TRIM).translate(0, 0.86, 0),
    padded(0.4, 1.82, 0.85, 0.18, BOOT_TRIM).translate(-1.54, 0.26, 0),
  ]);
}

export function playerUpperArmGeometry(): THREE.BufferGeometry {
  return mergeAndDispose([
    ellipsoid(1.81, 1.79, 1.75, JACKET_MAIN),
    taperedTube(1.76, 1.46, 4.8, JACKET_MAIN).translate(0, -2.4, 0),
    taperedTube(1.68, 1.62, 0.86, VEST_ORANGE).translate(0, -2.06, 0),
    taperedTube(1.62, 1.58, 0.38, REFLECTIVE).translate(0, -2.78, 0),
    ellipsoid(1.47, 1.4, 1.44, JACKET_DARK).translate(0, -4.8, 0),
  ]);
}

export function playerForearmParts(): DualMaterialPart {
  return {
    matte: mergeAndDispose([
      taperedTube(1.5, 1.21, 3.88, JACKET_MAIN).translate(0, -1.94, 0),
      taperedTube(1.27, 1.18, 0.85, GLOVE_ACCENT).translate(0, -4.02, 0),
      padded(2.61, 2.8, 2.04, 0.85, GLOVE_MAIN).rotateZ(-0.12).translate(0.09, -5.46, 0),
      capsule(0.56, 0.88, GLOVE_ACCENT).rotateZ(0.69).translate(1.04, -5.37, 0),
    ]),
    glossy: taperedTube(1.31, 1.26, 0.55, REFLECTIVE).translate(0, -3.39, 0),
  };
}
