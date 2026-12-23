import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type {
  BoulderProp,
  CoursePropsLayout,
  ShrubProp,
  TrailPostProp,
  TreeProp,
} from "../sim/courseProps.ts";
import { clamp } from "../sim/math.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { createFoliageMaterial, type FoliageShaderUniforms } from "./foliageShader.ts";
import type { LightingPresetId } from "./studioEnvironment.ts";
import type { Vec3Like, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const TRUNK_COLORS = [0x6a472e, 0x5d3e28, 0x734e35, 0x543824] as const;
const TRUNK_ROOT_DARK = 0x452d1d;
const PINE_GREENS = [
  [0x254a2e, 0x2d5836, 0x386941, 0x467b4d],
  [0x22442c, 0x2b5335, 0x35633e, 0x42744a],
  [0x284f30, 0x325e39, 0x3e6f45, 0x4c8252],
  [0x214229, 0x294e32, 0x335f3b, 0x407148],
] as const;
const DECIDUOUS_GREENS = [
  [0x416c32, 0x52813d, 0x67974c, 0x78a855],
  [0x4c7635, 0x5d8b41, 0x709f4e, 0x82b05a],
  [0x3c6731, 0x4b7a3b, 0x5f8f48, 0x72a254],
  [0x567a35, 0x698f41, 0x7ca24d, 0x8eb258],
] as const;
const SNOW_CAP_HEX = 0xedf4fb;
const ROCK_HEX = 0x78828c;
const ROCK_DARK_HEX = 0x5e6872;
const MOSS_HEX = 0x4d6b38;
const POST_WOOD_HEX = 0x7c5a3c;
const POST_BAND_HEX = 0xff7621;
const POST_CAP_HEX = 0x2c3642;

const CUBE_TILE_LIGHT = 0xf0f2f5;
const CUBE_TILE_ALT = 0xdce2ea;
const CUBE_FRAME_DARK = 0x2b3442;
const CUBE_ACCENT_ORANGE = 0xff7621;
const CUBE_GLYPH_DARK = 0x1e2530;

const ONE_METER_GLYPH_CELLS = new Set<string>([
  "1,6",
  "2,7",
  "2,6",
  "2,5",
  "2,4",
  "2,3",
  "2,2",
  "1,2",
  "3,2",
  "4,2",
  "4,3",
  "4,4",
  "4,5",
  "4,6",
  "4,7",
  "5,6",
  "6,5",
  "7,6",
  "8,2",
  "8,3",
  "8,4",
  "8,5",
  "8,6",
  "8,7",
]);

function toVertexColored(
  base: THREE.BufferGeometry,
  hex: number,
  windWeight = 0,
  preserveSmoothNormals = false,
  includeWindAttribute = true,
): THREE.BufferGeometry {
  if (preserveSmoothNormals && !base.getAttribute("normal")) {
    base.computeVertexNormals();
  }
  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");
  const pos = geo.getAttribute("position");
  const color = new THREE.Color(hex);
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i += 1) {
    const off = i * 3;
    colors[off] = color.r;
    colors[off + 1] = color.g;
    colors[off + 2] = color.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  if (includeWindAttribute) {
    const wind = new Float32Array(pos.count);
    if (windWeight !== 0) {
      wind.fill(windWeight);
    }
    geo.setAttribute("aWindWeight", new THREE.BufferAttribute(wind, 1));
  }
  if (!preserveSmoothNormals) {
    geo.computeVertexNormals();
  }
  return geo;
}

/**
 * Create a sculpted spherical-normal-transferred foliage puff so deciduous canopies and shrubs
 * read as lush, soft volumetric crowns instead of faceted polyhedra.
 */
function createCanopyPuff(
  radius: number,
  colorHex: number,
  topHighlightHex: number,
  windWeight: number,
  seed: number,
  scaleY = 0.84,
): THREE.BufferGeometry {
  const base = new THREE.IcosahedronGeometry(radius, 1);
  const pos = base.getAttribute("position") as THREE.BufferAttribute;
  const arr = pos.array as Float32Array;

  for (let i = 0; i < pos.count; i += 1) {
    const o = i * 3;
    const x = arr[o] ?? 0;
    const y = arr[o + 1] ?? 0;
    const z = arr[o + 2] ?? 0;
    const len = Math.max(1e-5, Math.hypot(x, y, z));
    const nx = x / len;
    const ny = y / len;
    const nz = z / len;
    // Gentle organic leaf-clump billowing.
    const clump =
      1.0 +
      Math.sin(nx * 4.5 + ny * 3.1 + seed) * Math.cos(nz * 4.2 - nx * 2.8 + seed * 0.7) * 0.13 +
      Math.sin(ny * 7.2 + nz * 5.8 - seed) * 0.05;
    arr[o] = x * clump;
    arr[o + 1] = y * clump * scaleY;
    arr[o + 2] = z * clump;
  }
  pos.needsUpdate = true;
  base.computeVertexNormals();

  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");

  const nPos = geo.getAttribute("position") as THREE.BufferAttribute;
  const nNorm = geo.getAttribute("normal") as THREE.BufferAttribute;
  const colors = new Float32Array(nPos.count * 3);
  const wind = new Float32Array(nPos.count);
  const baseCol = new THREE.Color(colorHex);
  const hiCol = new THREE.Color(topHighlightHex);
  const tmp = new THREE.Color();

  for (let i = 0; i < nPos.count; i += 1) {
    const px = nPos.getX(i);
    const py = nPos.getY(i);
    const pz = nPos.getZ(i);
    const rLen = Math.max(1e-5, Math.hypot(px, py / Math.max(0.2, scaleY), pz));
    // Blend 68% spherical canopy normal + 32% clumped surface normal for painterly soft lighting.
    const snx = px / rLen;
    const sny = py / Math.max(0.2, scaleY) / rLen;
    const snz = pz / rLen;
    const bx = nNorm.getX(i) * 0.32 + snx * 0.68;
    const by = nNorm.getY(i) * 0.32 + sny * 0.68;
    const bz = nNorm.getZ(i) * 0.32 + snz * 0.68;
    const bLen = Math.max(1e-5, Math.hypot(bx, by, bz));
    nNorm.setXYZ(i, bx / bLen, by / bLen, bz / bLen);

    const upT = clamp(sny * 0.5 + 0.5, 0, 1);
    const ao = 0.76 + upT * 0.28;
    tmp.lerpColors(baseCol, hiCol, upT * 0.65);
    colors[i * 3] = clamp(tmp.r * ao, 0, 1);
    colors[i * 3 + 1] = clamp(tmp.g * ao, 0, 1);
    colors[i * 3 + 2] = clamp(tmp.b * ao, 0, 1);
    wind[i] = windWeight * (0.55 + upT * 0.45);
  }

  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setAttribute("aWindWeight", new THREE.BufferAttribute(wind, 1));
  return geo;
}

/**
 * Create a scalloped drooping pine bough tier instead of a plain smooth cone so evergreen
 * silhouettes have realistic branching skirts and natural shadow breaks.
 */
function createPineTierGeometry(
  radius: number,
  height: number,
  colorHex: number,
  windWeight: number,
  seed: number,
  snowyCap = false,
): THREE.BufferGeometry {
  const radSegs = 12;
  const base = new THREE.ConeGeometry(radius, height, radSegs, 3, false);
  const pos = base.getAttribute("position") as THREE.BufferAttribute;
  const arr = pos.array as Float32Array;
  const halfH = height * 0.5;

  for (let i = 0; i < pos.count; i += 1) {
    const o = i * 3;
    const x = arr[o] ?? 0;
    const y = arr[o + 1] ?? 0;
    const z = arr[o + 2] ?? 0;
    const hFrac = clamp((y + halfH) / Math.max(1e-4, height), 0, 1);
    const skirt = 1 - hFrac;
    const ang = Math.atan2(z, x);
    // Scalloped 6-bough irregular overhang + gentle gravity droop at outer skirt tips.
    const boughWave = Math.sin(ang * 6.0 + seed) * 0.14 + Math.cos(ang * 3.0 - seed * 1.4) * 0.08;
    const radialScale = 1.0 + boughWave * skirt;
    const droop = -height * 0.09 * skirt * skirt * (0.65 + 0.35 * Math.sin(ang * 6.0 + seed));
    arr[o] = x * radialScale;
    arr[o + 1] = y + droop;
    arr[o + 2] = z * radialScale;
  }
  pos.needsUpdate = true;
  base.computeVertexNormals();

  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");

  const nPos = geo.getAttribute("position") as THREE.BufferAttribute;
  const colors = new Float32Array(nPos.count * 3);
  const wind = new Float32Array(nPos.count);
  const baseCol = new THREE.Color(colorHex);
  const snowCol = new THREE.Color(SNOW_CAP_HEX);
  const tmp = new THREE.Color();

  for (let i = 0; i < nPos.count; i += 1) {
    const py = nPos.getY(i);
    const hFrac = clamp((py + halfH) / Math.max(1e-4, height), 0, 1);
    const shade = 0.78 + hFrac * 0.28;
    if (snowyCap) {
      tmp.copy(snowCol).multiplyScalar(0.92 + hFrac * 0.1);
    } else {
      tmp.copy(baseCol).multiplyScalar(shade);
    }
    colors[i * 3] = clamp(tmp.r, 0, 1);
    colors[i * 3 + 1] = clamp(tmp.g, 0, 1);
    colors[i * 3 + 2] = clamp(tmp.b, 0, 1);
    wind[i] = windWeight * (0.35 + (1 - hFrac) * 0.65);
  }

  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setAttribute("aWindWeight", new THREE.BufferAttribute(wind, 1));
  return geo;
}

function mergeParts(parts: THREE.BufferGeometry[], includeWind = true): THREE.BufferGeometry {
  if (parts.length === 0) {
    const empty = new THREE.BufferGeometry();
    empty.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
    if (includeWind) {
      empty.setAttribute("aWindWeight", new THREE.BufferAttribute(new Float32Array(0), 1));
    }
    return empty;
  }
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge course prop geometries");
  }
  merged.computeBoundingSphere();
  return merged;
}

/**
 * Create an exact `size × size × size` calibrated 1 × 1 × 1 meter reference cube geometry
 * resting flush on `y = 0` (`y ∈ [0, size]`, `x, z ∈ [-size/2, +size/2]`).
 */
export function createReferenceCubeGeometry(size: number): THREE.BufferGeometry {
  const segs = 10;
  const base = new THREE.BoxGeometry(size, size, size, segs, segs, segs);
  const geo = base.toNonIndexed();
  base.dispose();
  geo.deleteAttribute("uv");
  geo.translate(0, size * 0.5, 0);

  const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
  const normAttr = geo.getAttribute("normal") as THREE.BufferAttribute;
  const pos = posAttr.array as Float32Array;
  const norm = normAttr.array as Float32Array;
  const colors = new Float32Array(posAttr.count * 3);

  const light = new THREE.Color(CUBE_TILE_LIGHT);
  const alt = new THREE.Color(CUBE_TILE_ALT);
  const frame = new THREE.Color(CUBE_FRAME_DARK);
  const accent = new THREE.Color(CUBE_ACCENT_ORANGE);
  const glyph = new THREE.Color(CUBE_GLYPH_DARK);

  const half = size * 0.5;
  const invSize = 1 / size;

  for (let i = 0; i < posAttr.count; i += 3) {
    const o0 = i * 3;
    const o1 = (i + 1) * 3;
    const o2 = (i + 2) * 3;
    const cx = ((pos[o0] ?? 0) + (pos[o1] ?? 0) + (pos[o2] ?? 0)) / 3;
    const cy = ((pos[o0 + 1] ?? 0) + (pos[o1 + 1] ?? 0) + (pos[o2 + 1] ?? 0)) / 3;
    const cz = ((pos[o0 + 2] ?? 0) + (pos[o1 + 2] ?? 0) + (pos[o2 + 2] ?? 0)) / 3;
    const nx = norm[o0] ?? 0;
    const ny = norm[o0 + 1] ?? 0;
    const nz = norm[o0 + 2] ?? 0;

    let col = 0;
    let row = 0;
    const isHorizontal = Math.abs(ny) > 0.5;
    if (isHorizontal) {
      col = Math.min(segs - 1, Math.max(0, Math.floor((cx + half) * invSize * segs)));
      row = Math.min(segs - 1, Math.max(0, Math.floor((cz + half) * invSize * segs)));
    } else if (Math.abs(nx) > 0.5) {
      const u = nx > 0 ? half - cz : cz + half;
      col = Math.min(segs - 1, Math.max(0, Math.floor(u * invSize * segs)));
      row = Math.min(segs - 1, Math.max(0, Math.floor(cy * invSize * segs)));
    } else {
      const u = nz > 0 ? cx + half : half - cx;
      col = Math.min(segs - 1, Math.max(0, Math.floor(u * invSize * segs)));
      row = Math.min(segs - 1, Math.max(0, Math.floor(cy * invSize * segs)));
    }

    const onBorder = col === 0 || col === segs - 1 || row === 0 || row === segs - 1;
    const isCorner = (col === 0 || col === segs - 1) && (row === 0 || row === segs - 1);
    const isMidTick = onBorder && (col === 4 || col === 5 || row === 4 || row === 5);

    let color: THREE.Color;
    if (isCorner || isMidTick) {
      color = accent;
    } else if (onBorder) {
      color = frame;
    } else if (isHorizontal && (col === 4 || col === 5) && (row === 4 || row === 5)) {
      color = accent;
    } else if (!isHorizontal && ONE_METER_GLYPH_CELLS.has(`${col},${row}`)) {
      color = glyph;
    } else {
      color = (col + row) % 2 === 0 ? light : alt;
    }

    for (let v = 0; v < 3; v += 1) {
      const cOff = (i + v) * 3;
      colors[cOff] = color.r;
      colors[cOff + 1] = color.g;
      colors[cOff + 2] = color.b;
    }
  }

  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

function appendPineTree(
  solidParts: THREE.BufferGeometry[],
  foliageParts: THREE.BufferGeometry[],
  tree: TreeProp,
): void {
  const trunkHex = TRUNK_COLORS[tree.variant % TRUNK_COLORS.length] ?? TRUNK_COLORS[0];
  const greens = PINE_GREENS[tree.variant % PINE_GREENS.length] ?? PINE_GREENS[0];
  const embed = 3;
  const trunkHeight = tree.height * 0.72 + embed;

  // Flared root collar grounding the trunk organically into soil.
  const rootFlare = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 0.92, tree.trunkRadius * 1.42, 10 + embed, 8),
    TRUNK_ROOT_DARK,
    0,
    true,
    false,
  );
  rootFlare.translate(0, (10 - embed) * 0.5, 0);
  rootFlare.rotateY(tree.yaw);
  rootFlare.translate(tree.x, tree.y, tree.z);
  solidParts.push(rootFlare);

  const trunk = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 0.28, tree.trunkRadius * 0.96, trunkHeight, 8),
    trunkHex,
    0,
    true,
    false,
  );
  trunk.translate(0, trunkHeight * 0.5 - embed, 0);
  trunk.rotateY(tree.yaw);
  trunk.translate(tree.x, tree.y, tree.z);
  solidParts.push(trunk);

  const tierCount = 5;
  const canopyBase = tree.height * 0.2;
  const canopySpan = tree.height - canopyBase;
  const isSnowy = tree.kind === "snow_pine";

  for (let t = 0; t < tierCount; t += 1) {
    const frac = t / (tierCount - 1);
    const tierRadius = tree.canopyRadius * (1.06 - frac * 0.66);
    const tierHeight = canopySpan * (0.34 - frac * 0.06);
    const tierBottom = canopyBase + frac * canopySpan * 0.72;
    const tierColor =
      greens[Math.min(greens.length - 1, Math.floor(frac * greens.length))] ?? greens[0];
    const windW = 0.28 + frac * 0.62;

    const bough = createPineTierGeometry(
      tierRadius,
      tierHeight,
      tierColor,
      windW,
      tree.yaw + t * 1.37,
      false,
    );
    bough.rotateY(tree.yaw + t * 0.62);
    bough.translate(tree.x, tree.y + tierBottom + tierHeight * 0.5, tree.z);
    foliageParts.push(bough);

    if (isSnowy) {
      const capRadius = tierRadius * 0.72;
      const capHeight = tierHeight * 0.5;
      const cap = createPineTierGeometry(
        capRadius,
        capHeight,
        SNOW_CAP_HEX,
        windW,
        tree.yaw + t * 1.37,
        true,
      );
      cap.rotateY(tree.yaw + t * 0.62);
      cap.translate(tree.x, tree.y + tierBottom + tierHeight - capHeight * 0.4, tree.z);
      foliageParts.push(cap);
    }
  }
}

function appendDeciduousTree(
  solidParts: THREE.BufferGeometry[],
  foliageParts: THREE.BufferGeometry[],
  tree: TreeProp,
): void {
  const trunkHex = TRUNK_COLORS[tree.variant % TRUNK_COLORS.length] ?? TRUNK_COLORS[0];
  const greens = DECIDUOUS_GREENS[tree.variant % DECIDUOUS_GREENS.length] ?? DECIDUOUS_GREENS[0];
  const embed = 3;
  const trunkHeight = tree.height * 0.54 + embed;

  // Flared root base + main trunk.
  const rootFlare = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 1.0, tree.trunkRadius * 1.55, 11 + embed, 8),
    TRUNK_ROOT_DARK,
    0,
    true,
    false,
  );
  rootFlare.translate(0, (11 - embed) * 0.5, 0);
  rootFlare.rotateY(tree.yaw);
  rootFlare.translate(tree.x, tree.y, tree.z);
  solidParts.push(rootFlare);

  const trunk = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 0.52, tree.trunkRadius * 1.08, trunkHeight, 8),
    trunkHex,
    0,
    true,
    false,
  );
  trunk.translate(0, trunkHeight * 0.5 - embed, 0);
  trunk.rotateY(tree.yaw);
  trunk.translate(tree.x, tree.y, tree.z);
  solidParts.push(trunk);

  // 3 visible branching primary limbs reaching up into the crown.
  const branchBaseY = tree.height * 0.44;
  for (let b = 0; b < 3; b += 1) {
    const bYaw = tree.yaw + b * ((Math.PI * 2) / 3) + 0.35;
    const bLen = tree.canopyRadius * 0.58;
    const limb = toVertexColored(
      new THREE.CylinderGeometry(tree.trunkRadius * 0.24, tree.trunkRadius * 0.44, bLen, 6),
      trunkHex,
      0.12,
      true,
      true,
    );
    limb.translate(0, bLen * 0.5, 0);
    limb.rotateZ(0.54);
    limb.rotateY(bYaw);
    limb.translate(tree.x, tree.y + branchBaseY, tree.z);
    foliageParts.push(limb);
  }

  const crownCenterY = tree.height * 0.68;
  const crownR = tree.canopyRadius;
  const puffs: ReadonlyArray<{ ox: number; oy: number; oz: number; r: number; c: number }> = [
    { ox: 0, oy: crownR * 0.38, oz: 0, r: crownR * 0.78, c: 2 },
    { ox: crownR * 0.48, oy: -crownR * 0.06, oz: crownR * 0.24, r: crownR * 0.64, c: 1 },
    { ox: -crownR * 0.46, oy: -crownR * 0.04, oz: crownR * 0.26, r: crownR * 0.62, c: 0 },
    { ox: crownR * 0.16, oy: -crownR * 0.1, oz: -crownR * 0.48, r: crownR * 0.64, c: 1 },
    { ox: -crownR * 0.34, oy: crownR * 0.16, oz: -crownR * 0.32, r: crownR * 0.58, c: 2 },
    { ox: crownR * 0.28, oy: crownR * 0.22, oz: crownR * 0.34, r: crownR * 0.52, c: 2 },
  ];

  const cosY = Math.cos(tree.yaw);
  const sinY = Math.sin(tree.yaw);
  const hiColor = greens[greens.length - 1] ?? greens[0];
  for (let p = 0; p < puffs.length; p += 1) {
    const puff = puffs[p];
    if (!puff) continue;
    const colorHex = greens[puff.c % greens.length] ?? greens[0];
    const blob = createCanopyPuff(puff.r, colorHex, hiColor, 0.82, tree.yaw + p * 1.9, 0.84);
    const rx = puff.ox * cosY - puff.oz * sinY;
    const rz = puff.ox * sinY + puff.oz * cosY;
    blob.translate(tree.x + rx, tree.y + crownCenterY + puff.oy, tree.z + rz);
    foliageParts.push(blob);
  }
}

function appendShrub(parts: THREE.BufferGeometry[], shrub: ShrubProp): void {
  const baseGreen = shrub.snowy ? 0x355c3e : 0x457536;
  const topColor = shrub.snowy ? SNOW_CAP_HEX : 0x6ea052;
  const r = shrub.radius;
  const h = shrub.height;
  const cosY = Math.cos(shrub.yaw);
  const sinY = Math.sin(shrub.yaw);

  const lobes = [
    { ox: 0, oz: 0, s: 1.02, hex: baseGreen },
    { ox: r * 0.48, oz: r * 0.18, s: 0.74, hex: baseGreen },
    { ox: -r * 0.42, oz: -r * 0.22, s: 0.78, hex: shrub.snowy ? baseGreen : 0x558842 },
  ];
  const scaleY = (h / Math.max(1, r * 1.35)) * 0.88;
  for (let i = 0; i < lobes.length; i += 1) {
    const lobe = lobes[i];
    if (!lobe) continue;
    const puff = createCanopyPuff(
      r * lobe.s * 0.68,
      lobe.hex,
      topColor,
      0.52,
      shrub.yaw + i * 2.1,
      scaleY,
    );
    const rx = lobe.ox * cosY - lobe.oz * sinY;
    const rz = lobe.ox * sinY + lobe.oz * cosY;
    puff.translate(shrub.x + rx, shrub.y + h * 0.36, shrub.z + rz);
    parts.push(puff);
  }
}

/**
 * Create a sculpted chiseled rocky boulder with cleavage facets and normal-driven moss or snow
 * dusting on upward-facing planes (replacing raw single dodecahedrons).
 */
function appendBoulder(parts: THREE.BufferGeometry[], rock: BoulderProp): void {
  const base = new THREE.IcosahedronGeometry(rock.radius, 1);
  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");

  const posAttr = geo.getAttribute("position") as THREE.BufferAttribute;
  const arr = posAttr.array as Float32Array;
  const phase = rock.yaw * 1.73;

  for (let i = 0; i < posAttr.count; i += 1) {
    const o = i * 3;
    const x = arr[o] ?? 0;
    const y = arr[o + 1] ?? 0;
    const z = arr[o + 2] ?? 0;
    const len = Math.max(1e-5, Math.hypot(x, y, z));
    const nx = x / len;
    const ny = y / len;
    const nz = z / len;
    // Chiseled quarry rock facets & subtle ridge flattening.
    let s =
      1.0 +
      Math.sin(nx * 3.8 + ny * 2.7 + phase) * Math.cos(nz * 4.1 - nx * 2.2) * 0.14 -
      Math.max(0, ny - 0.55) * 0.24;
    if (ny < -0.5) s *= 0.85;
    arr[o] = x * s * 1.12;
    arr[o + 1] = y * s * rock.heightScale;
    arr[o + 2] = z * s * 0.92;
  }
  posAttr.needsUpdate = true;
  geo.rotateY(rock.yaw);
  geo.computeVertexNormals();

  const normAttr = geo.getAttribute("normal") as THREE.BufferAttribute;
  const colors = new Float32Array(posAttr.count * 3);
  const baseCol = new THREE.Color(rock.snowy ? ROCK_DARK_HEX : ROCK_HEX);
  const darkCol = new THREE.Color(ROCK_DARK_HEX);
  const topCol = new THREE.Color(rock.snowy ? SNOW_CAP_HEX : MOSS_HEX);
  const tmp = new THREE.Color();

  for (let i = 0; i < posAttr.count; i += 3) {
    const ny = (normAttr.getY(i) + normAttr.getY(i + 1) + normAttr.getY(i + 2)) / 3;
    const py = (posAttr.getY(i) + posAttr.getY(i + 1) + posAttr.getY(i + 2)) / 3;
    const facetTint = 0.88 + ((i * 37) % 10) * 0.022;
    tmp.copy(ny < -0.1 ? darkCol : baseCol).multiplyScalar(facetTint);
    if (rock.snowy && ny > 0.52 && py > 0) {
      tmp.lerp(topCol, clamp((ny - 0.52) * 2.2, 0, 0.92));
    } else if (!rock.snowy && ny > 0.68 && py > rock.radius * rock.heightScale * 0.2) {
      tmp.lerp(topCol, clamp((ny - 0.68) * 1.4, 0, 0.45));
    }
    for (let v = 0; v < 3; v += 1) {
      const cOff = (i + v) * 3;
      colors[cOff] = clamp(tmp.r, 0, 1);
      colors[cOff + 1] = clamp(tmp.g, 0, 1);
      colors[cOff + 2] = clamp(tmp.b, 0, 1);
    }
  }

  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.translate(rock.x, rock.y + rock.radius * rock.heightScale * 0.52 - 1.5, rock.z);
  parts.push(geo);
}

function appendTrailPost(parts: THREE.BufferGeometry[], post: TrailPostProp): void {
  const embed = 2;
  const bodyH = post.height + embed;
  const shaft = toVertexColored(
    new THREE.CylinderGeometry(post.radius * 0.9, post.radius, bodyH, 8),
    POST_WOOD_HEX,
    0,
    true,
    false,
  );
  shaft.translate(post.x, post.y + bodyH * 0.5 - embed, post.z);
  parts.push(shaft);

  const band = toVertexColored(
    new THREE.CylinderGeometry(post.radius * 1.07, post.radius * 1.07, 3.6, 8),
    POST_BAND_HEX,
    0,
    true,
    false,
  );
  band.translate(post.x, post.y + post.height - 4.4, post.z);
  parts.push(band);

  const cap = toVertexColored(
    new THREE.CylinderGeometry(post.radius * 0.72, post.radius * 1.05, 1.4, 8),
    POST_CAP_HEX,
    0,
    false,
    false,
  );
  cap.translate(post.x, post.y + post.height + 0.6, post.z);
  parts.push(cap);
}

const PROP_TILE_GRID = 4;

/**
 * 3D scene overlay rendering the calibrated 1 × 1 × 1 meter reference cube and all true-to-scale
 * Drive course terrain features (sculpted pines & deciduous trees with wind sway and backlit
 * translucency, soft shrubs, chiseled boulders, trail posts), spatially tiled into a 4×4 grid
 * for tight camera & follow-shadow frustum culling with static trunks/boulders/posts separated
 * onto a plain non-swaying PBR material.
 */
export class CoursePropsOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();
  readonly referenceCubeMesh: THREE.Mesh;
  readonly staticPropsMesh: THREE.Mesh;
  readonly propMeshes: THREE.Mesh[] = [];

  private readonly cubeMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.62,
    metalness: 0.08,
  });
  private readonly solidPropsMaterial = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.88,
    metalness: 0.04,
  });
  private readonly propsMaterial: THREE.MeshStandardMaterial;
  private readonly propsUniforms: FoliageShaderUniforms;
  private readonly cubeGeometry: THREE.BufferGeometry;
  private readonly tileGeometries: THREE.BufferGeometry[] = [];
  private disposed = false;

  constructor(layout: CoursePropsLayout) {
    this.group.name = "course-props";

    const foliageBundle = createFoliageMaterial({
      roughness: 0.84,
      metalness: 0.03,
      windStrength: 0.95,
      translucency: 0.68,
    });
    this.propsMaterial = foliageBundle.material;
    this.propsUniforms = foliageBundle.uniforms;

    const { referenceCube, trees, shrubs, boulders, posts } = layout;
    this.cubeGeometry = createReferenceCubeGeometry(referenceCube.size);
    this.referenceCubeMesh = new THREE.Mesh(this.cubeGeometry, this.cubeMaterial);
    this.referenceCubeMesh.name = "reference-cube-1m";
    this.referenceCubeMesh.position.set(referenceCube.x, referenceCube.y, referenceCube.z);
    this.referenceCubeMesh.castShadow = true;
    this.referenceCubeMesh.receiveShadow = true;
    this.referenceCubeMesh.matrixAutoUpdate = false;
    this.referenceCubeMesh.updateMatrix();
    this.group.add(this.referenceCubeMesh);

    // Compute spatial bounds across all props for 4x4 frustum-cullable tiling.
    let minX = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;
    const expandBounds = (x: number, z: number) => {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    };
    for (const t of trees) expandBounds(t.x, t.z);
    for (const s of shrubs) expandBounds(s.x, s.z);
    for (const r of boulders) expandBounds(r.x, r.z);
    for (const p of posts) expandBounds(p.x, p.z);

    const spanX = Math.max(1, maxX - minX);
    const spanZ = Math.max(1, maxZ - minZ);
    const tileCount = PROP_TILE_GRID * PROP_TILE_GRID;
    const foliageTiles: THREE.BufferGeometry[][] = Array.from({ length: tileCount }, () => []);
    const solidTiles: THREE.BufferGeometry[][] = Array.from({ length: tileCount }, () => []);

    const tileIndexFor = (x: number, z: number): number => {
      const tx = Math.min(
        PROP_TILE_GRID - 1,
        Math.max(0, Math.floor(((x - minX) / spanX) * PROP_TILE_GRID)),
      );
      const tz = Math.min(
        PROP_TILE_GRID - 1,
        Math.max(0, Math.floor(((z - minZ) / spanZ) * PROP_TILE_GRID)),
      );
      return tz * PROP_TILE_GRID + tx;
    };

    for (const tree of trees) {
      const idx = tileIndexFor(tree.x, tree.z);
      const solidBucket = solidTiles[idx];
      const foliageBucket = foliageTiles[idx];
      if (!solidBucket || !foliageBucket) continue;
      if (tree.kind === "deciduous") {
        appendDeciduousTree(solidBucket, foliageBucket, tree);
      } else {
        appendPineTree(solidBucket, foliageBucket, tree);
      }
    }
    for (const shrub of shrubs) {
      const foliageBucket = foliageTiles[tileIndexFor(shrub.x, shrub.z)];
      if (foliageBucket) {
        appendShrub(foliageBucket, shrub);
      }
    }
    for (const rock of boulders) {
      const solidBucket = solidTiles[tileIndexFor(rock.x, rock.z)];
      if (solidBucket) {
        appendBoulder(solidBucket, rock);
      }
    }
    for (const post of posts) {
      const solidBucket = solidTiles[tileIndexFor(post.x, post.z)];
      if (solidBucket) {
        appendTrailPost(solidBucket, post);
      }
    }

    let representativeMesh: THREE.Mesh | null = null;
    let representativeVerts = -1;

    const mountTile = (
      parts: THREE.BufferGeometry[],
      material: THREE.MeshStandardMaterial,
      includeWind: boolean,
      name: string,
    ): void => {
      if (parts.length === 0) {
        return;
      }
      const geo = mergeParts(parts, includeWind);
      this.tileGeometries.push(geo);
      const mesh = new THREE.Mesh(geo, material);
      mesh.name = name;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      mesh.updateMatrix();
      this.group.add(mesh);
      this.propMeshes.push(mesh);
      const vertCount = geo.getAttribute("position").count;
      if (vertCount > representativeVerts) {
        representativeVerts = vertCount;
        representativeMesh = mesh;
      }
    };

    for (let t = 0; t < tileCount; t += 1) {
      const foliageParts = foliageTiles[t];
      if (foliageParts && foliageParts.length > 0) {
        mountTile(foliageParts, this.propsMaterial, true, `course-foliage-tile-${t}`);
      }
      const solidParts = solidTiles[t];
      if (solidParts && solidParts.length > 0) {
        mountTile(solidParts, this.solidPropsMaterial, false, `course-solid-tile-${t}`);
      }
    }

    if (!representativeMesh) {
      const emptyGeo = mergeParts([], true);
      this.tileGeometries.push(emptyGeo);
      representativeMesh = new THREE.Mesh(emptyGeo, this.propsMaterial);
      representativeMesh.name = "course-scale-features";
      representativeMesh.castShadow = true;
      representativeMesh.receiveShadow = true;
      representativeMesh.matrixAutoUpdate = false;
      representativeMesh.updateMatrix();
      this.group.add(representativeMesh);
      this.propMeshes.push(representativeMesh);
    }
    this.staticPropsMesh = representativeMesh;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  setLightingPreset(_preset: LightingPresetId, sunDir: Vec3Like): void {
    this.propsUniforms.uFoliageSunDir.value.set(sunDir.x, sunDir.y, sunDir.z).normalize();
  }

  update(_world: VoxelWorld, _alpha = 1, elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    this.propsUniforms.uFoliageTime.value = elapsedSeconds;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.group.removeFromParent();
    this.group.clear();
    this.propMeshes.length = 0;
    this.cubeGeometry.dispose();
    for (const geo of this.tileGeometries) {
      geo.dispose();
    }
    this.tileGeometries.length = 0;
    this.cubeMaterial.dispose();
    this.solidPropsMaterial.dispose();
    this.propsMaterial.dispose();
  }
}
