import * as THREE from "three";
import type { Boulder3DState, Boulder3DTransform } from "../sim/boulder3d.ts";
import { MaterialId } from "../sim/materials.ts";
import {
  clampAlpha,
  interpolatePose,
  interpolateQuaternion,
  type MutableQuat,
  type PoseSnapshot,
} from "../sim/quat.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import type {
  MutableVoxelRendererStats,
  VoxelSceneContext,
  VoxelSceneOverlay,
} from "./voxelRenderer.ts";

export {
  clampAlpha as clampRenderAlpha,
  interpolateQuaternion,
  type MutableQuat as MutableQuatLike,
};

/** Minimal structural boulder snapshot needed for smooth interpolated 3D rendering. */
export interface BoulderPoseSource extends PoseSnapshot {
  readonly radius: number;
  readonly state: Boulder3DState;
  /** Optional rigid-body interpolator (provided by {@link Boulder3D}) reused when present. */
  interpolate?(alpha: number, out: Boulder3DTransform): Boulder3DTransform;
}

/** Reusable mutable render pose written by {@link sampleBoulderRenderPose} without heap allocation. */
export interface BoulderRenderPose extends Boulder3DTransform {
  visible: boolean;
}

export interface SculptedBoulderOptions {
  /** Icosahedron subdivision detail level (default `3`, 1280 crisp faceted triangles). */
  detail?: number;
  /** Deterministic seed offset for rocky cleavage planes and mineral strata (default `1`). */
  seed?: number;
}

/**
 * Deterministic rock cleavage planes `(nx, ny, nz, cutDistance, flattenStrength)` on the unit
 * sphere that carve natural flat quarry facets and chiseled ridges onto the boulder.
 */
const CLEAVAGE_PLANES: readonly (readonly [number, number, number, number, number])[] = [
  [0.72, 0.56, 0.41, 0.78, 0.54],
  [-0.68, 0.51, 0.53, 0.79, 0.52],
  [0.18, 0.87, -0.46, 0.8, 0.48],
  [-0.81, -0.26, -0.52, 0.77, 0.58],
  [0.64, -0.45, -0.62, 0.81, 0.5],
  [-0.22, -0.84, 0.49, 0.78, 0.55],
  [0.87, -0.29, 0.39, 0.83, 0.44],
  [-0.43, 0.32, -0.84, 0.8, 0.5],
  [0.29, -0.59, 0.75, 0.82, 0.46],
  [-0.51, -0.71, -0.48, 0.84, 0.42],
];

const EPSILON = 1e-8;

/** Create a zero-initialized mutable {@link BoulderRenderPose} scratch record. */
export function createBoulderRenderPose(): BoulderRenderPose {
  return {
    visible: false,
    x: 0,
    y: 0,
    z: 0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    radius: 0,
  };
}

/**
 * Sample the smoothly interpolated 3D render pose for `boulder` at frame `alpha`.
 * Delegates to `boulder.interpolate` when available (e.g., {@link Boulder3D}) and falls back
 * to the shared {@link interpolatePose} helper for plain snapshots. Hides cleanly when `boulder`
 * is `null`/`undefined`, in the `"exited"` state, or has non-positive radius. Performs zero
 * heap allocations.
 */
export function sampleBoulderRenderPose(
  boulder: BoulderPoseSource | null | undefined,
  alpha: number | undefined,
  out: BoulderRenderPose,
): BoulderRenderPose {
  if (!boulder || boulder.state === "exited" || !(boulder.radius > 0)) {
    out.visible = false;
    return out;
  }

  const t = clampAlpha(alpha);
  out.visible = true;
  if (boulder.interpolate) {
    boulder.interpolate(t, out);
  } else {
    interpolatePose(boulder, t, out);
    out.radius = boulder.radius;
  }

  return out;
}

/**
 * Evaluate continuous deterministic rocky surface radius on the unit sphere so coincident
 * vertices across non-indexed triangles share identical positions (guaranteeing watertightness).
 */
function sampleRockyRadius(nx: number, ny: number, nz: number, seedPhase: number): number {
  // Subtle tri-axial quarry boulder asymmetry so tumbling rotation is visually unmistakable.
  const sx = nx * 1.045;
  const sy = ny * 0.94;
  const sz = nz * 0.99;
  let r = Math.hypot(sx, sy, sz);

  // Shave flat chiseled fracture faces along deterministic rock cleavage planes.
  for (let i = 0; i < CLEAVAGE_PLANES.length; i += 1) {
    const plane = CLEAVAGE_PLANES[i];
    if (!plane) {
      continue;
    }
    const px = plane[0];
    const py = plane[1];
    const pz = plane[2];
    const cut = plane[3];
    const strength = plane[4];
    const d = nx * px + ny * py + nz * pz;
    if (d > cut) {
      const excess = d - cut;
      r -= excess * strength;
    }
  }

  // Two-octave deterministic ridged rock grain for natural surface cragginess.
  const ridgeA =
    Math.sin(nx * 4.3 + ny * 3.1 + seedPhase) * Math.cos(nz * 4.7 - nx * 2.3 + seedPhase * 0.7);
  const ridgeB =
    Math.sin(ny * 8.9 - nz * 7.3 + seedPhase * 1.3) *
    Math.cos(nx * 7.7 + nz * 6.1 - seedPhase * 0.5);
  const cleft = Math.abs(Math.sin(nx * 3.4 - ny * 5.2 + nz * 2.9 + seedPhase * 0.4));

  r += ridgeA * 0.055 + ridgeB * 0.024 - (1 - cleft) * 0.038;
  return Math.max(0.78, Math.min(1.12, r));
}

/**
 * Procedurally generate a watertight, faceted, chiseled 3D rocky boulder geometry with
 * nominal unit radius (`mean ≈ 1.0`) and vertex colors derived from `MATERIALS[Stone]`
 * (plus subtle `MATERIALS[Earth]` crevice dusting) via `MaterialRenderPalette`.
 */
export function createSculptedBoulderGeometry(
  palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE,
  options: SculptedBoulderOptions = {},
): THREE.BufferGeometry {
  const detail = Math.max(1, Math.min(4, Math.round(options.detail ?? 3)));
  const seedPhase = (options.seed ?? 1) * 1.61803398875;

  const base = new THREE.IcosahedronGeometry(1, detail);
  const geometry = base.index ? base.toNonIndexed() : base;
  if (geometry !== base) {
    base.dispose();
  }
  // UVs are unused by vertex-colored matte rock shading.
  geometry.deleteAttribute("uv");

  const posAttr = geometry.getAttribute("position") as THREE.BufferAttribute;
  const posArray = posAttr.array as Float32Array;
  const vertexCount = posAttr.count;
  const radii = new Float32Array(vertexCount);

  let radiusSum = 0;
  for (let i = 0; i < vertexCount; i += 1) {
    const off = i * 3;
    const x = posArray[off] ?? 0;
    const y = posArray[off + 1] ?? 0;
    const z = posArray[off + 2] ?? 0;
    const invLen = 1 / Math.max(EPSILON, Math.hypot(x, y, z));
    const nx = x * invLen;
    const ny = y * invLen;
    const nz = z * invLen;

    const r = sampleRockyRadius(nx, ny, nz, seedPhase);
    radii[i] = r;
    radiusSum += r;

    posArray[off] = nx * r;
    posArray[off + 1] = ny * r;
    posArray[off + 2] = nz * r;
  }

  // Normalize average vertex radius to 1.0 so scaling by `boulder.radius` tracks collision closely.
  const meanRadius = vertexCount > 0 ? radiusSum / vertexCount : 1;
  const normScale = meanRadius > EPSILON ? 1 / meanRadius : 1;
  let maxRadius = 0;
  for (let i = 0; i < vertexCount; i += 1) {
    const off = i * 3;
    const x = (posArray[off] ?? 0) * normScale;
    const y = (posArray[off + 1] ?? 0) * normScale;
    const z = (posArray[off + 2] ?? 0) * normScale;
    posArray[off] = x;
    posArray[off + 1] = y;
    posArray[off + 2] = z;
    const scaledR = (radii[i] ?? 1) * normScale;
    radii[i] = scaledR;
    if (scaledR > maxRadius) {
      maxRadius = scaledR;
    }
  }
  posAttr.needsUpdate = true;

  // Flat-faceted face normals for crisp sculptural sunlight & shadow relief.
  geometry.computeVertexNormals();

  // Compute linear-RGB mineral & crevice shading strictly from `MaterialRenderPalette`.
  const lut = palette.linearRgbLut;
  const stoneOff0 = palette.colorOffset(MaterialId.Stone, 0);
  const stoneOff1 = palette.colorOffset(MaterialId.Stone, 1);
  const stoneOff2 = palette.colorOffset(MaterialId.Stone, 2);
  const stoneOff3 = palette.colorOffset(MaterialId.Stone, 3);
  const earthOff = palette.colorOffset(MaterialId.Earth, 1);

  const earthR = lut[earthOff] ?? 0.15;
  const earthG = lut[earthOff + 1] ?? 0.08;
  const earthB = lut[earthOff + 2] ?? 0.03;

  const colors = new Float32Array(vertexCount * 3);
  for (let i = 0; i < vertexCount; i += 3) {
    // Evaluate per-facet rock shade at triangle centroid so each chiseled plane reads cleanly.
    const o0 = i * 3;
    const o1 = (i + 1) * 3;
    const o2 = (i + 2) * 3;
    const cx = ((posArray[o0] ?? 0) + (posArray[o1] ?? 0) + (posArray[o2] ?? 0)) / 3;
    const cy = ((posArray[o0 + 1] ?? 0) + (posArray[o1 + 1] ?? 0) + (posArray[o2 + 1] ?? 0)) / 3;
    const cz = ((posArray[o0 + 2] ?? 0) + (posArray[o1 + 2] ?? 0) + (posArray[o2 + 2] ?? 0)) / 3;
    const avgR = ((radii[i] ?? 1) + (radii[i + 1] ?? 1) + (radii[i + 2] ?? 1)) / 3;

    // Subtle sedimentary/granite mineral banding & ridge contrast.
    const vein = Math.sin(cx * 3.8 + cy * 6.4 - cz * 2.9 + seedPhase * 0.6) * 0.5 + 0.5;
    const fleck = Math.cos(cx * 9.1 - cy * 5.3 + cz * 8.4) * 0.5 + 0.5;
    const shadeScore = vein * 0.65 + fleck * 0.35;

    let baseOff: number;
    if (shadeScore > 0.72) {
      baseOff = stoneOff2; // Lighter exposed granite facet
    } else if (shadeScore > 0.44) {
      baseOff = stoneOff0; // Mid slate rock
    } else if (shadeScore > 0.2) {
      baseOff = stoneOff1; // Deeper basalt tone
    } else {
      baseOff = stoneOff3; // Dark mineral vein
    }

    let r = lut[baseOff] ?? 0.16;
    let g = lut[baseOff + 1] ?? 0.18;
    let b = lut[baseOff + 2] ?? 0.21;

    // Baked crevice darkening & faint soil dusting in concave depressions; crisp ridge lift.
    const cavityFactor = Math.max(0, Math.min(1, (0.99 - avgR) / 0.14));
    const ridgeBoost = Math.max(0, Math.min(1, (avgR - 1.01) / 0.09));
    const ao = 1 - cavityFactor * 0.22 + ridgeBoost * 0.1;

    const dustMix = cavityFactor * 0.16;
    r = (r * (1 - dustMix) + earthR * dustMix) * ao;
    g = (g * (1 - dustMix) + earthG * dustMix) * ao;
    b = (b * (1 - dustMix) + earthB * dustMix) * ao;

    for (let v = 0; v < 3; v += 1) {
      const cOff = (i + v) * 3;
      colors[cOff] = r;
      colors[cOff + 1] = g;
      colors[cOff + 2] = b;
    }
  }

  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), maxRadius);
  return geometry;
}

/**
 * Dynamic 3D scene overlay rendering the sculpted rocky boulder with smooth `alpha`
 * position & orientation interpolation, directional shadow casting/receiving, and
 * clean GPU resource disposal.
 */
export class BoulderMeshOverlay implements VoxelSceneOverlay {
  readonly mesh: THREE.Mesh;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshStandardMaterial;
  private readonly poseScratch: BoulderRenderPose = createBoulderRenderPose();
  private disposed = false;

  constructor(
    palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE,
    options: SculptedBoulderOptions = {},
  ) {
    this.geometry = createSculptedBoulderGeometry(palette, options);
    this.material = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.89,
      metalness: 0.04,
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.name = "sculpted-boulder";
    this.mesh.visible = false;
    this.mesh.castShadow = true;
    this.mesh.receiveShadow = true;
  }

  get isVisible(): boolean {
    return this.mesh.visible;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.mesh.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.mesh);
    }
  }

  update(world: VoxelWorld, alpha: number, _elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    const pose = sampleBoulderRenderPose(world.boulder, alpha, this.poseScratch);
    if (!pose.visible) {
      this.mesh.visible = false;
      return;
    }

    this.mesh.visible = true;
    this.mesh.position.set(pose.x, pose.y, pose.z);
    this.mesh.quaternion.set(pose.qx, pose.qy, pose.qz, pose.qw);
    this.mesh.scale.setScalar(pose.radius);
  }

  collectStats(stats: MutableVoxelRendererStats): void {
    stats.boulderVisible = this.mesh.visible;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.mesh.visible = false;
    this.mesh.parent?.remove(this.mesh);
    this.geometry.dispose();
    this.material.dispose();
  }
}
