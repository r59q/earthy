import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type {
  BoulderProp,
  CoursePropsLayout,
  ShrubProp,
  TrailPostProp,
  TreeProp,
} from "../sim/courseProps.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const TRUNK_COLORS = [0x6e4b31, 0x62422b, 0x765238, 0x593c27] as const;
const PINE_GREENS = [
  [0x274c30, 0x2f5a38, 0x396a42, 0x457a4c],
  [0x24462e, 0x2c5436, 0x35643f, 0x407348],
  [0x2a5131, 0x33603a, 0x3e7045, 0x4b8050],
  [0x23442b, 0x2b5033, 0x34603c, 0x3e6f46],
] as const;
const DECIDUOUS_GREENS = [
  [0x467236, 0x558440, 0x64944a],
  [0x4f7a38, 0x5e8c42, 0x6e9d4d],
  [0x3f6b34, 0x4d7c3d, 0x5c8d48],
  [0x597e37, 0x6a9042, 0x7ba14c],
] as const;
const SNOW_CAP_HEX = 0xedf4fb;
const ROCK_HEX = 0x76808a;
const ROCK_DARK_HEX = 0x646e78;
const POST_WOOD_HEX = 0x7c5a3c;
const POST_BAND_HEX = 0xff7621;

const CUBE_TILE_LIGHT = 0xf0f2f5;
const CUBE_TILE_ALT = 0xdce2ea;
const CUBE_FRAME_DARK = 0x2b3442;
const CUBE_ACCENT_ORANGE = 0xff7621;
const CUBE_GLYPH_DARK = 0x1e2530;

/**
 * 10 × 10 cell pattern for `"1M"` centered on each vertical face of the 1 × 1 × 1 m cube
 * (each cell = 10 cm = 2 voxels). Row 0 is bottom, row 9 is top.
 */
const ONE_METER_GLYPH_CELLS = new Set<string>([
  // "1" (cols 1..3, rows 2..7)
  "1,6",
  "2,7",
  "2,6",
  "2,5",
  "2,4",
  "2,3",
  "2,2",
  "1,2",
  "3,2",
  // "M" (cols 4..8, rows 2..7)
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

function toVertexColored(base: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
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
  geo.computeVertexNormals();
  return geo;
}

function mergeParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (parts.length === 0) {
    const empty = new THREE.BufferGeometry();
    empty.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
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
 *
 * Each face is subdivided into a 10 × 10 metric grid (10 cm / 2-voxel squares) with dark border
 * framing, safety-orange 0.5 m / corner calibration ticks, and a high-contrast `"1M"` glyph on
 * every vertical face.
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
      // +X / -X vertical faces: keep "1M" reading left-to-right when viewed from outside.
      const u = nx > 0 ? half - cz : cz + half;
      col = Math.min(segs - 1, Math.max(0, Math.floor(u * invSize * segs)));
      row = Math.min(segs - 1, Math.max(0, Math.floor(cy * invSize * segs)));
    } else {
      // +Z / -Z vertical faces: keep "1M" reading left-to-right when viewed from outside.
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

function appendPineTree(parts: THREE.BufferGeometry[], tree: TreeProp): void {
  const trunkHex = TRUNK_COLORS[tree.variant % TRUNK_COLORS.length] ?? TRUNK_COLORS[0];
  const greens = PINE_GREENS[tree.variant % PINE_GREENS.length] ?? PINE_GREENS[0];
  const embed = 3;
  const trunkHeight = tree.height * 0.68 + embed;

  const trunk = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 0.35, tree.trunkRadius, trunkHeight, 7),
    trunkHex,
  );
  trunk.translate(0, trunkHeight * 0.5 - embed, 0);
  trunk.rotateY(tree.yaw);
  trunk.translate(tree.x, tree.y, tree.z);
  parts.push(trunk);

  const tierCount = 4;
  const canopyBase = tree.height * 0.24;
  const canopySpan = tree.height - canopyBase;
  const isSnowy = tree.kind === "snow_pine";

  for (let t = 0; t < tierCount; t += 1) {
    const frac = t / tierCount;
    const tierRadius = tree.canopyRadius * (1 - frac * 0.58);
    const tierHeight = canopySpan * (0.42 - frac * 0.05);
    const tierBottom = canopyBase + frac * canopySpan * 0.72;
    const tierColor = greens[Math.min(greens.length - 1, t)] ?? greens[0];

    const cone = toVertexColored(new THREE.ConeGeometry(tierRadius, tierHeight, 7), tierColor);
    cone.rotateY(tree.yaw + t * 0.45);
    cone.translate(tree.x, tree.y + tierBottom + tierHeight * 0.5, tree.z);
    parts.push(cone);

    if (isSnowy) {
      const capRadius = tierRadius * 0.66;
      const capHeight = tierHeight * 0.48;
      const cap = toVertexColored(new THREE.ConeGeometry(capRadius, capHeight, 7), SNOW_CAP_HEX);
      cap.rotateY(tree.yaw + t * 0.45);
      cap.translate(tree.x, tree.y + tierBottom + tierHeight - capHeight * 0.42, tree.z);
      parts.push(cap);
    }
  }
}

function appendDeciduousTree(parts: THREE.BufferGeometry[], tree: TreeProp): void {
  const trunkHex = TRUNK_COLORS[tree.variant % TRUNK_COLORS.length] ?? TRUNK_COLORS[0];
  const greens = DECIDUOUS_GREENS[tree.variant % DECIDUOUS_GREENS.length] ?? DECIDUOUS_GREENS[0];
  const embed = 3;
  const trunkHeight = tree.height * 0.52 + embed;

  const trunk = toVertexColored(
    new THREE.CylinderGeometry(tree.trunkRadius * 0.58, tree.trunkRadius * 1.15, trunkHeight, 7),
    trunkHex,
  );
  trunk.translate(0, trunkHeight * 0.5 - embed, 0);
  trunk.rotateY(tree.yaw);
  trunk.translate(tree.x, tree.y, tree.z);
  parts.push(trunk);

  const crownCenterY = tree.height * 0.68;
  const crownR = tree.canopyRadius;
  const puffs: ReadonlyArray<{ ox: number; oy: number; oz: number; r: number; c: number }> = [
    { ox: 0, oy: crownR * 0.34, oz: 0, r: crownR * 0.76, c: 2 },
    { ox: crownR * 0.46, oy: -crownR * 0.08, oz: crownR * 0.24, r: crownR * 0.62, c: 1 },
    { ox: -crownR * 0.44, oy: -crownR * 0.05, oz: crownR * 0.26, r: crownR * 0.6, c: 0 },
    { ox: crownR * 0.14, oy: -crownR * 0.12, oz: -crownR * 0.48, r: crownR * 0.62, c: 1 },
    { ox: -crownR * 0.32, oy: crownR * 0.14, oz: -crownR * 0.32, r: crownR * 0.56, c: 2 },
  ];

  const cosY = Math.cos(tree.yaw);
  const sinY = Math.sin(tree.yaw);
  for (const puff of puffs) {
    const colorHex = greens[puff.c % greens.length] ?? greens[0];
    const blob = toVertexColored(new THREE.IcosahedronGeometry(puff.r, 1), colorHex);
    blob.scale(1, 0.84, 1);
    const rx = puff.ox * cosY - puff.oz * sinY;
    const rz = puff.ox * sinY + puff.oz * cosY;
    blob.translate(tree.x + rx, tree.y + crownCenterY + puff.oy, tree.z + rz);
    parts.push(blob);
  }
}

function appendShrub(parts: THREE.BufferGeometry[], shrub: ShrubProp): void {
  const baseGreen = shrub.snowy ? 0x3b6344 : 0x4d7d3d;
  const topColor = shrub.snowy ? SNOW_CAP_HEX : 0x62944a;
  const r = shrub.radius;
  const h = shrub.height;
  const cosY = Math.cos(shrub.yaw);
  const sinY = Math.sin(shrub.yaw);

  const lobes = [
    { ox: 0, oz: 0, s: 1.0, hex: baseGreen },
    { ox: r * 0.48, oz: r * 0.18, s: 0.72, hex: baseGreen },
    { ox: -r * 0.42, oz: -r * 0.22, s: 0.76, hex: topColor },
  ];
  for (const lobe of lobes) {
    const puff = toVertexColored(new THREE.IcosahedronGeometry(r * lobe.s * 0.68, 1), lobe.hex);
    puff.scale(1, (h / Math.max(1, r * 1.35)) * 0.9, 1);
    const rx = lobe.ox * cosY - lobe.oz * sinY;
    const rz = lobe.ox * sinY + lobe.oz * cosY;
    puff.translate(shrub.x + rx, shrub.y + h * 0.36, shrub.z + rz);
    parts.push(puff);
  }
}

function appendBoulder(parts: THREE.BufferGeometry[], rock: BoulderProp): void {
  const body = toVertexColored(
    new THREE.DodecahedronGeometry(rock.radius, 0),
    rock.snowy ? ROCK_DARK_HEX : ROCK_HEX,
  );
  body.scale(1.12, rock.heightScale, 0.92);
  body.rotateY(rock.yaw);
  body.translate(rock.x, rock.y + rock.radius * rock.heightScale * 0.55 - 1.5, rock.z);
  parts.push(body);

  if (rock.snowy) {
    const cap = toVertexColored(
      new THREE.DodecahedronGeometry(rock.radius * 0.74, 0),
      SNOW_CAP_HEX,
    );
    cap.scale(1.05, rock.heightScale * 0.36, 0.86);
    cap.rotateY(rock.yaw);
    cap.translate(rock.x, rock.y + rock.radius * rock.heightScale * 1.08 - 1.5, rock.z);
    parts.push(cap);
  }
}

function appendTrailPost(parts: THREE.BufferGeometry[], post: TrailPostProp): void {
  const embed = 2;
  const bodyH = post.height + embed;
  const shaft = toVertexColored(
    new THREE.CylinderGeometry(post.radius * 0.92, post.radius, bodyH, 6),
    POST_WOOD_HEX,
  );
  shaft.translate(post.x, post.y + bodyH * 0.5 - embed, post.z);
  parts.push(shaft);

  const band = toVertexColored(
    new THREE.CylinderGeometry(post.radius * 1.06, post.radius * 1.06, 3.2, 6),
    POST_BAND_HEX,
  );
  band.translate(post.x, post.y + post.height - 4.2, post.z);
  parts.push(band);
}

/**
 * Static 3D scene overlay rendering the calibrated 1 × 1 × 1 meter reference cube and all
 * true-to-scale Drive course terrain features (trees, shrubs, boulders, trail posts) in just
 * two shadow-mapped draw calls with zero per-frame update overhead.
 */
export class CoursePropsOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();
  readonly referenceCubeMesh: THREE.Mesh;
  readonly staticPropsMesh: THREE.Mesh;

  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.84,
    metalness: 0.04,
  });
  private readonly cubeGeometry: THREE.BufferGeometry;
  private readonly propsGeometry: THREE.BufferGeometry;
  private disposed = false;

  constructor(layout: CoursePropsLayout) {
    this.group.name = "course-props";

    const { referenceCube, trees, shrubs, boulders, posts } = layout;
    this.cubeGeometry = createReferenceCubeGeometry(referenceCube.size);
    this.referenceCubeMesh = new THREE.Mesh(this.cubeGeometry, this.material);
    this.referenceCubeMesh.name = "reference-cube-1m";
    this.referenceCubeMesh.position.set(referenceCube.x, referenceCube.y, referenceCube.z);
    this.referenceCubeMesh.castShadow = true;
    this.referenceCubeMesh.receiveShadow = true;
    this.group.add(this.referenceCubeMesh);

    const propParts: THREE.BufferGeometry[] = [];
    for (const tree of trees) {
      if (tree.kind === "deciduous") {
        appendDeciduousTree(propParts, tree);
      } else {
        appendPineTree(propParts, tree);
      }
    }
    for (const shrub of shrubs) {
      appendShrub(propParts, shrub);
    }
    for (const rock of boulders) {
      appendBoulder(propParts, rock);
    }
    for (const post of posts) {
      appendTrailPost(propParts, post);
    }

    this.propsGeometry = mergeParts(propParts);
    this.staticPropsMesh = new THREE.Mesh(this.propsGeometry, this.material);
    this.staticPropsMesh.name = "course-scale-features";
    this.staticPropsMesh.castShadow = true;
    this.staticPropsMesh.receiveShadow = true;
    this.group.add(this.staticPropsMesh);
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  update(_world: VoxelWorld, _alpha = 1, _elapsedSeconds = 0): void {
    // All scale reference props are static after course seeding.
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.group.removeFromParent();
    this.group.clear();
    this.cubeGeometry.dispose();
    this.propsGeometry.dispose();
    this.material.dispose();
  }
}
