import * as THREE from "three";
import { MaterialId } from "../sim/materials.ts";
import {
  CLOD_MAX_VOXELS,
  MAX_VOXEL_CLODS,
  MAX_VOXEL_DUST,
  MAX_VOXEL_EJECTA,
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
} from "../sim/voxelDebris.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { clampRenderAlpha } from "./boulderMesh.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import type {
  MutableVoxelRendererStats,
  VoxelSceneContext,
  VoxelSceneOverlay,
} from "./voxelRenderer.ts";

/** Pre-allocated instance capacity for all constituent sub-voxels across active multi-voxel clods. */
export const MAX_CLOD_VOXEL_INSTANCES = MAX_VOXEL_CLODS * CLOD_MAX_VOXELS;

const EPSILON = 1e-8;
/** Slight plump overlap so adjacent sub-voxels in a tumbling clod weld seamlessly without cracks. */
const CLOD_OFFSET_SCALE = 1.02;
const CLOD_CUBE_SCALE = 1.05;
const DUST_SCALE_GAIN = 1.35;
const DUST_RISE_FRACTION = 0.18;

/**
 * Write a column-major 4x4 transform matrix (`scale * R_z(az) * R_y(ay) * R_x(ax)` + translation)
 * into `matrices` at `offset` with zero heap allocations.
 */
function writeEulerTransform(
  matrices: Float32Array,
  offset: number,
  px: number,
  py: number,
  pz: number,
  ax: number,
  ay: number,
  az: number,
  scale: number,
): void {
  const cx = Math.cos(ax);
  const sx = Math.sin(ax);
  const cy = Math.cos(ay);
  const sy = Math.sin(ay);
  const cz = Math.cos(az);
  const sz = Math.sin(az);

  const r00 = cy * cz;
  const r01 = sx * sy * cz - cx * sz;
  const r02 = cx * sy * cz + sx * sz;
  const r10 = cy * sz;
  const r11 = sx * sy * sz + cx * cz;
  const r12 = cx * sy * sz - sx * cz;
  const r20 = -sy;
  const r21 = sx * cy;
  const r22 = cx * cy;

  matrices[offset] = r00 * scale;
  matrices[offset + 1] = r10 * scale;
  matrices[offset + 2] = r20 * scale;
  matrices[offset + 3] = 0;

  matrices[offset + 4] = r01 * scale;
  matrices[offset + 5] = r11 * scale;
  matrices[offset + 6] = r21 * scale;
  matrices[offset + 7] = 0;

  matrices[offset + 8] = r02 * scale;
  matrices[offset + 9] = r12 * scale;
  matrices[offset + 10] = r22 * scale;
  matrices[offset + 11] = 0;

  matrices[offset + 12] = px;
  matrices[offset + 13] = py;
  matrices[offset + 14] = pz;
  matrices[offset + 15] = 1;
}

/**
 * Pack active tumbling multi-voxel clods into pre-allocated column-major 4x4 instance matrices
 * and linear-RGB instance colors. Each constituent voxel of a clod rotates rigidly around the
 * clod's `alpha`-interpolated center and shortest-arc interpolated quaternion.
 *
 * Returns the exact number of sub-voxel instances written (zero heap allocations).
 */
export function packClodInstances(
  clods: ReadonlyVoxelClodView,
  alpha: number,
  palette: MaterialRenderPalette,
  matrices: Float32Array,
  colors: Float32Array,
  maxInstances = Math.min(Math.floor(matrices.length / 16), Math.floor(colors.length / 3)),
): number {
  const clodCount = clods.count;
  if (clodCount <= 0 || maxInstances <= 0) {
    return 0;
  }

  const t = clampRenderAlpha(alpha);
  const lut = palette.linearRgbLut;
  const stride = clods.maxVoxelsPerClod;
  let written = 0;

  for (let c = 0; c < clodCount; c += 1) {
    const vCount = clods.voxelCount[c] ?? 0;
    if (vCount <= 0) {
      continue;
    }

    const px0 = clods.previousX[c] ?? 0;
    const py0 = clods.previousY[c] ?? 0;
    const pz0 = clods.previousZ[c] ?? 0;
    const cx = px0 + ((clods.x[c] ?? px0) - px0) * t;
    const cy = py0 + ((clods.y[c] ?? py0) - py0) * t;
    const cz = pz0 + ((clods.z[c] ?? pz0) - pz0) * t;

    // Shortest-arc normalized linear interpolation (NLERP) for tumbling clod orientation.
    const aqx = clods.previousQx[c] ?? 0;
    const aqy = clods.previousQy[c] ?? 0;
    const aqz = clods.previousQz[c] ?? 0;
    const aqw = clods.previousQw[c] ?? 1;

    let bqx = clods.qx[c] ?? 0;
    let bqy = clods.qy[c] ?? 0;
    let bqz = clods.qz[c] ?? 0;
    let bqw = clods.qw[c] ?? 1;

    const dot = aqx * bqx + aqy * bqy + aqz * bqz + aqw * bqw;
    if (dot < 0) {
      bqx = -bqx;
      bqy = -bqy;
      bqz = -bqz;
      bqw = -bqw;
    }

    let qx = aqx + (bqx - aqx) * t;
    let qy = aqy + (bqy - aqy) * t;
    let qz = aqz + (bqz - aqz) * t;
    let qw = aqw + (bqw - aqw) * t;
    const qLen = Math.hypot(qx, qy, qz, qw);
    if (qLen > EPSILON) {
      const invLen = 1 / qLen;
      qx *= invLen;
      qy *= invLen;
      qz *= invLen;
      qw *= invLen;
    } else {
      qx = 0;
      qy = 0;
      qz = 0;
      qw = 1;
    }

    const xx = qx * qx;
    const yy = qy * qy;
    const zz = qz * qz;
    const xy = qx * qy;
    const xz = qx * qz;
    const yz = qy * qz;
    const wx = qw * qx;
    const wy = qw * qy;
    const wz = qw * qz;

    // Rotation matrix R (columns = local X, Y, Z axes in world space).
    const r00 = 1 - 2 * (yy + zz);
    const r10 = 2 * (xy + wz);
    const r20 = 2 * (xz - wy);

    const r01 = 2 * (xy - wz);
    const r11 = 1 - 2 * (xx + zz);
    const r21 = 2 * (yz + wx);

    const r02 = 2 * (xz + wy);
    const r12 = 2 * (yz - wx);
    const r22 = 1 - 2 * (xx + yy);

    const m00 = r00 * CLOD_CUBE_SCALE;
    const m10 = r10 * CLOD_CUBE_SCALE;
    const m20 = r20 * CLOD_CUBE_SCALE;
    const m01 = r01 * CLOD_CUBE_SCALE;
    const m11 = r11 * CLOD_CUBE_SCALE;
    const m21 = r21 * CLOD_CUBE_SCALE;
    const m02 = r02 * CLOD_CUBE_SCALE;
    const m12 = r12 * CLOD_CUBE_SCALE;
    const m22 = r22 * CLOD_CUBE_SCALE;

    const base = c * stride;
    for (let k = 0; k < vCount; k += 1) {
      if (written >= maxInstances) {
        return written;
      }

      const vIdx = base + k;
      const ox = (clods.voxelOffsetX[vIdx] ?? 0) * CLOD_OFFSET_SCALE;
      const oy = (clods.voxelOffsetY[vIdx] ?? 0) * CLOD_OFFSET_SCALE;
      const oz = (clods.voxelOffsetZ[vIdx] ?? 0) * CLOD_OFFSET_SCALE;

      const mOff = written * 16;
      matrices[mOff] = m00;
      matrices[mOff + 1] = m10;
      matrices[mOff + 2] = m20;
      matrices[mOff + 3] = 0;

      matrices[mOff + 4] = m01;
      matrices[mOff + 5] = m11;
      matrices[mOff + 6] = m21;
      matrices[mOff + 7] = 0;

      matrices[mOff + 8] = m02;
      matrices[mOff + 9] = m12;
      matrices[mOff + 10] = m22;
      matrices[mOff + 11] = 0;

      matrices[mOff + 12] = cx + r00 * ox + r01 * oy + r02 * oz;
      matrices[mOff + 13] = cy + r10 * ox + r11 * oy + r12 * oz;
      matrices[mOff + 14] = cz + r20 * ox + r21 * oy + r22 * oz;
      matrices[mOff + 15] = 1;

      const mat = clods.voxelMaterial[vIdx] ?? MaterialId.Earth;
      const shade = clods.voxelShade[vIdx] ?? 0;
      const lutOff = palette.colorOffset(mat, shade);
      const cOff = written * 3;
      colors[cOff] = lut[lutOff] ?? 0;
      colors[cOff + 1] = lut[lutOff + 1] ?? 0;
      colors[cOff + 2] = lut[lutOff + 2] ?? 0;

      written += 1;
    }
  }

  return written;
}

/**
 * Pack active single-voxel ballistic ejecta/sprays into pre-allocated instance matrices and
 * linear-RGB colors. Uses swap-remove-invariant scale and smooth position-coupled tumbling so
 * landing particles never cause neighboring sprays to pop.
 */
export function packEjectaInstances(
  ejecta: ReadonlyVoxelEjectaView,
  alpha: number,
  palette: MaterialRenderPalette,
  matrices: Float32Array,
  colors: Float32Array,
  maxInstances = Math.min(Math.floor(matrices.length / 16), Math.floor(colors.length / 3)),
): number {
  const count = Math.min(ejecta.count, maxInstances);
  if (count <= 0) {
    return 0;
  }

  const t = clampRenderAlpha(alpha);
  const lut = palette.linearRgbLut;

  for (let i = 0; i < count; i += 1) {
    const px0 = ejecta.previousX[i] ?? 0;
    const py0 = ejecta.previousY[i] ?? 0;
    const pz0 = ejecta.previousZ[i] ?? 0;
    const px = px0 + ((ejecta.x[i] ?? px0) - px0) * t;
    const py = py0 + ((ejecta.y[i] ?? py0) - py0) * t;
    const pz = pz0 + ((ejecta.z[i] ?? pz0) - pz0) * t;

    const mat = ejecta.material[i] ?? MaterialId.Earth;
    const shade = (ejecta.shade[i] ?? 0) & 3;

    // Distinct finer grit scale compared to chunky multi-voxel clods (swap-remove invariant).
    const scale = palette.ejectaScale(mat, shade);

    const ax = px * 0.55 + py * 0.31 + shade * 0.7;
    const ay = py * 0.48 + pz * 0.52 + mat * 0.5;
    const az = pz * 0.44 - px * 0.37;

    writeEulerTransform(matrices, i * 16, px, py, pz, ax, ay, az, scale);

    const lutOff = palette.colorOffset(mat, shade);
    const cOff = i * 3;
    colors[cOff] = lut[lutOff] ?? 0;
    colors[cOff + 1] = lut[lutOff + 1] ?? 0;
    colors[cOff + 2] = lut[lutOff + 2] ?? 0;
  }

  return count;
}

/**
 * Pack active short-lived fine dust and water-splash puffs into pre-allocated instance matrices
 * and linear-RGB colors with smooth puff-in / fade-out lifecycle scaling.
 */
export function packDustInstances(
  dust: ReadonlyVoxelDustView,
  alpha: number,
  palette: MaterialRenderPalette,
  matrices: Float32Array,
  colors: Float32Array,
  maxInstances = Math.min(Math.floor(matrices.length / 16), Math.floor(colors.length / 3)),
): number {
  const count = dust.count;
  if (count <= 0 || maxInstances <= 0) {
    return 0;
  }

  const t = clampRenderAlpha(alpha);
  const lut = palette.linearRgbLut;
  let written = 0;

  for (let i = 0; i < count; i += 1) {
    if (written >= maxInstances) {
      break;
    }

    const age = dust.age[i] ?? 0;
    const maxAge = Math.max(1, dust.maxAge[i] ?? 1);
    const life = Math.max(0, Math.min(1, (age + t) / maxAge));

    let envelope: number;
    if (life < DUST_RISE_FRACTION) {
      envelope = 0.45 + 0.55 * (life / DUST_RISE_FRACTION);
    } else {
      envelope = (1 - life) / (1 - DUST_RISE_FRACTION);
    }

    const size = dust.size[i] ?? 0;
    const scale = size * DUST_SCALE_GAIN * envelope;
    if (!(scale > 1e-4)) {
      continue;
    }

    const px0 = dust.previousX[i] ?? 0;
    const py0 = dust.previousY[i] ?? 0;
    const pz0 = dust.previousZ[i] ?? 0;
    const px = px0 + ((dust.x[i] ?? px0) - px0) * t;
    const py = py0 + ((dust.y[i] ?? py0) - py0) * t;
    const pz = pz0 + ((dust.z[i] ?? pz0) - pz0) * t;

    const mat = dust.material[i] ?? MaterialId.Earth;
    const shade = (dust.shade[i] ?? 0) & 3;

    const ax = px * 0.42 + life * 1.6 + shade * 0.5;
    const ay = py * 0.36 + pz * 0.41;
    const az = pz * 0.38 - life * 1.2;

    writeEulerTransform(matrices, written * 16, px, py, pz, ax, ay, az, scale);

    const lutOff = palette.colorOffset(mat, shade);
    const cOff = written * 3;
    colors[cOff] = lut[lutOff] ?? 0;
    colors[cOff + 1] = lut[lutOff + 1] ?? 0;
    colors[cOff + 2] = lut[lutOff + 2] ?? 0;

    written += 1;
  }

  return written;
}

interface InstancedDebrisLayer {
  readonly mesh: THREE.InstancedMesh;
  readonly geometry: THREE.BufferGeometry;
  readonly material: THREE.MeshStandardMaterial;
  readonly colorAttr: THREE.InstancedBufferAttribute;
  readonly capacity: number;
  activeCount: number;
}

function createDebrisLayer(
  name: string,
  geometry: THREE.BufferGeometry,
  material: THREE.MeshStandardMaterial,
  capacity: number,
  castShadow: boolean,
  receiveShadow: boolean,
  renderOrder: number,
): InstancedDebrisLayer {
  const mesh = new THREE.InstancedMesh(geometry, material, capacity);
  mesh.name = name;
  mesh.count = 0;
  mesh.visible = false;
  mesh.frustumCulled = false;
  mesh.castShadow = castShadow;
  mesh.receiveShadow = receiveShadow;
  mesh.renderOrder = renderOrder;
  mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

  const colorAttr = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  colorAttr.setUsage(THREE.DynamicDrawUsage);
  mesh.instanceColor = colorAttr;

  return {
    mesh,
    geometry,
    material,
    colorAttr,
    capacity,
    activeCount: 0,
  };
}

function syncDebrisLayer(layer: InstancedDebrisLayer, instanceCount: number): void {
  layer.activeCount = instanceCount;
  if (instanceCount <= 0) {
    layer.mesh.count = 0;
    layer.mesh.visible = false;
    return;
  }

  layer.mesh.count = instanceCount;
  layer.mesh.visible = true;

  const matrixAttr = layer.mesh.instanceMatrix;
  matrixAttr.clearUpdateRanges();
  matrixAttr.addUpdateRange(0, instanceCount * 16);
  matrixAttr.needsUpdate = true;

  const colorAttr = layer.colorAttr;
  colorAttr.clearUpdateRanges();
  colorAttr.addUpdateRange(0, instanceCount * 3);
  colorAttr.needsUpdate = true;
}

function disposeDebrisLayer(layer: InstancedDebrisLayer): void {
  layer.activeCount = 0;
  layer.mesh.count = 0;
  layer.mesh.visible = false;
  layer.mesh.parent?.remove(layer.mesh);
  layer.mesh.dispose();
  layer.geometry.dispose();
  layer.material.dispose();
}

/**
 * Dynamic 3D scene overlay rendering airborne multi-voxel clods, single-voxel ejecta sprays,
 * and fine dust/splash puffs using pre-allocated GPU `InstancedMesh` buffers with zero
 * per-frame heap allocations and zero draw/upload work when resting.
 */
export class VoxelDebrisOverlay implements VoxelSceneOverlay {
  private readonly palette: MaterialRenderPalette;
  private readonly clodLayer: InstancedDebrisLayer;
  private readonly ejectaLayer: InstancedDebrisLayer;
  private readonly dustLayer: InstancedDebrisLayer;
  private disposed = false;

  constructor(palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE) {
    this.palette = palette;

    this.clodLayer = createDebrisLayer(
      "voxel-clods",
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({
        roughness: 0.91,
        metalness: 0.0,
      }),
      MAX_CLOD_VOXEL_INSTANCES,
      true,
      true,
      0,
    );

    this.ejectaLayer = createDebrisLayer(
      "voxel-ejecta",
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({
        roughness: 0.91,
        metalness: 0.0,
      }),
      MAX_VOXEL_EJECTA,
      true,
      true,
      0,
    );

    this.dustLayer = createDebrisLayer(
      "voxel-dust",
      new THREE.IcosahedronGeometry(0.55, 0),
      new THREE.MeshStandardMaterial({
        roughness: 0.98,
        metalness: 0.0,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
      }),
      MAX_VOXEL_DUST,
      false,
      true,
      2,
    );
  }

  get clodMesh(): THREE.InstancedMesh {
    return this.clodLayer.mesh;
  }

  get ejectaMesh(): THREE.InstancedMesh {
    return this.ejectaLayer.mesh;
  }

  get dustMesh(): THREE.InstancedMesh {
    return this.dustLayer.mesh;
  }

  get activeClodInstances(): number {
    return this.clodLayer.activeCount;
  }

  get activeEjectaInstances(): number {
    return this.ejectaLayer.activeCount;
  }

  get activeDustInstances(): number {
    return this.dustLayer.activeCount;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    const root = context.overlayRoot;
    if (this.clodLayer.mesh.parent !== root) {
      root.add(this.clodLayer.mesh);
    }
    if (this.ejectaLayer.mesh.parent !== root) {
      root.add(this.ejectaLayer.mesh);
    }
    if (this.dustLayer.mesh.parent !== root) {
      root.add(this.dustLayer.mesh);
    }
  }

  update(world: VoxelWorld, alpha: number, _elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }

    const t = clampRenderAlpha(alpha);

    const clods = world.clods;
    const clodInstances =
      clods.count > 0
        ? packClodInstances(
            clods,
            t,
            this.palette,
            this.clodLayer.mesh.instanceMatrix.array as Float32Array,
            this.clodLayer.colorAttr.array as Float32Array,
            this.clodLayer.capacity,
          )
        : 0;
    syncDebrisLayer(this.clodLayer, clodInstances);

    const ejecta = world.ejecta;
    const ejectaInstances =
      ejecta.count > 0
        ? packEjectaInstances(
            ejecta,
            t,
            this.palette,
            this.ejectaLayer.mesh.instanceMatrix.array as Float32Array,
            this.ejectaLayer.colorAttr.array as Float32Array,
            this.ejectaLayer.capacity,
          )
        : 0;
    syncDebrisLayer(this.ejectaLayer, ejectaInstances);

    const dust = world.dust;
    const dustInstances =
      dust.count > 0
        ? packDustInstances(
            dust,
            t,
            this.palette,
            this.dustLayer.mesh.instanceMatrix.array as Float32Array,
            this.dustLayer.colorAttr.array as Float32Array,
            this.dustLayer.capacity,
          )
        : 0;
    syncDebrisLayer(this.dustLayer, dustInstances);
  }

  collectStats(stats: MutableVoxelRendererStats): void {
    stats.activeClodInstances = this.clodLayer.activeCount;
    stats.activeEjectaInstances = this.ejectaLayer.activeCount;
    stats.activeDustInstances = this.dustLayer.activeCount;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    disposeDebrisLayer(this.clodLayer);
    disposeDebrisLayer(this.ejectaLayer);
    disposeDebrisLayer(this.dustLayer);
  }
}
