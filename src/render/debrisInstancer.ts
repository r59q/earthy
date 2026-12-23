import * as THREE from "three";
import { MaterialId } from "../sim/materials.ts";
import { clamp } from "../sim/math.ts";
import {
  clampAlpha,
  createIdentityQuat,
  interpolateQuaternion,
  type MutableQuat,
} from "../sim/quat.ts";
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
import { createDynamicInstancedAttribute, markAttributeUploadRange } from "./bufferAttributes.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import type { LightingPresetId } from "./studioEnvironment.ts";
import type {
  MutableVoxelRendererStats,
  TerrainStyle,
  Vec3Like,
  VoxelSceneContext,
  VoxelSceneOverlay,
} from "./voxelRenderer.ts";

/** Pre-allocated instance capacity for all constituent sub-voxels across active multi-voxel clods. */
export const MAX_CLOD_VOXEL_INSTANCES = MAX_VOXEL_CLODS * CLOD_MAX_VOXELS;

/** Slight plump overlap so adjacent sub-voxels in a tumbling clod weld seamlessly without cracks. */
const CLOD_OFFSET_SCALE = 1.02;
const CLOD_CUBE_SCALE = 1.05;
const DUST_SCALE_GAIN = 1.35;
const DUST_RISE_FRACTION = 0.18;

/** Pre-allocated scratch quaternion reused across synchronous `packClodInstances` calls. */
const clodQuatScratch: MutableQuat = createIdentityQuat();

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

  const t = clampAlpha(alpha);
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

    const q = interpolateQuaternion(
      clods.previousQx[c] ?? 0,
      clods.previousQy[c] ?? 0,
      clods.previousQz[c] ?? 0,
      clods.previousQw[c] ?? 1,
      clods.qx[c] ?? 0,
      clods.qy[c] ?? 0,
      clods.qz[c] ?? 0,
      clods.qw[c] ?? 1,
      t,
      clodQuatScratch,
    );
    const qx = q.qx;
    const qy = q.qy;
    const qz = q.qz;
    const qw = q.qw;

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

  const t = clampAlpha(alpha);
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

  const t = clampAlpha(alpha);
  const lut = palette.linearRgbLut;
  let written = 0;

  for (let i = 0; i < count; i += 1) {
    if (written >= maxInstances) {
      break;
    }

    const age = dust.age[i] ?? 0;
    const maxAge = Math.max(1, dust.maxAge[i] ?? 1);
    const life = clamp((age + t) / maxAge, 0, 1);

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

    // 2D view-plane billboard spin encoded directly as (cos(spin)*scale, sin(spin)*scale).
    const spin = px * 0.42 + pz * 0.38 - life * 1.2 + shade * 0.5;
    const cs = Math.cos(spin) * scale;
    const sn = Math.sin(spin) * scale;
    const mOff = written * 16;
    matrices[mOff] = cs;
    matrices[mOff + 1] = sn;
    matrices[mOff + 2] = 0;
    matrices[mOff + 3] = 0;
    matrices[mOff + 4] = -sn;
    matrices[mOff + 5] = cs;
    matrices[mOff + 6] = 0;
    matrices[mOff + 7] = 0;
    matrices[mOff + 8] = 0;
    matrices[mOff + 9] = 0;
    matrices[mOff + 10] = scale;
    matrices[mOff + 11] = 0;
    matrices[mOff + 12] = px;
    matrices[mOff + 13] = py;
    matrices[mOff + 14] = pz;
    matrices[mOff + 15] = 1;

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
  readonly material: THREE.Material;
  readonly colorAttr: THREE.InstancedBufferAttribute;
  readonly capacity: number;
  activeCount: number;
}

function createDebrisLayer(
  name: string,
  geometry: THREE.BufferGeometry,
  material: THREE.Material,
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

  const colorAttr = createDynamicInstancedAttribute(new Float32Array(capacity * 3), 3);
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

  markAttributeUploadRange(layer.mesh.instanceMatrix, instanceCount * 16);
  markAttributeUploadRange(layer.colorAttr, instanceCount * 3);
}

function disposeDebrisLayer(layer: InstancedDebrisLayer, disposeSharedResources = true): void {
  layer.activeCount = 0;
  layer.mesh.count = 0;
  layer.mesh.visible = false;
  layer.mesh.parent?.remove(layer.mesh);
  layer.mesh.dispose();
  if (disposeSharedResources) {
    layer.geometry.dispose();
    layer.material.dispose();
  }
}

/**
 * Create a smooth, organically sculpted rounded dirt-clod / pebble geometry (`~unit voxel volume`)
 * used for airborne clods and ejecta sprays in `"smooth"` terrain mode so particles visually match
 * the smoothed terrain and scooped bucket mounds instead of sharp cubes.
 */
function createOrganicClodGeometry(): THREE.BufferGeometry {
  const geo = new THREE.IcosahedronGeometry(0.62, 0);
  const pos = geo.getAttribute("position") as THREE.BufferAttribute;
  const arr = pos.array as Float32Array;
  for (let i = 0; i < pos.count; i += 1) {
    const o = i * 3;
    const x = arr[o] ?? 0;
    const y = arr[o + 1] ?? 0;
    const z = arr[o + 2] ?? 0;
    const invLen = 1 / Math.max(1e-6, Math.hypot(x, y, z));
    const nx = x * invLen;
    const ny = y * invLen;
    const nz = z * invLen;
    // Gentle deterministic lumpiness so clods look like natural soil/snow/gravel chunks.
    const lump =
      1.0 +
      Math.sin(nx * 3.7 + ny * 2.9) * Math.cos(nz * 3.3 - nx * 2.1) * 0.1 +
      Math.sin(ny * 5.1 - nz * 4.3) * 0.05;
    arr[o] = x * lump * 1.04;
    arr[o + 1] = y * lump * 0.96;
    arr[o + 2] = z * lump * 1.01;
  }
  pos.needsUpdate = true;
  geo.computeVertexNormals();
  return geo;
}

/**
 * Create a camera-facing soft volumetric smoke/dust billboard `ShaderMaterial` that reads
 * per-instance center, isotropic scale, spin phase, and linear RGB color straight from the
 * existing `InstancedMesh` buffers (`instanceMatrix` + `instanceColor`) without changing
 * `packDustInstances` data layout.
 */
function createSoftDustBillboardMaterial(): {
  material: THREE.ShaderMaterial;
  sunDirUniform: { value: THREE.Vector3 };
} {
  const sunDirUniform = { value: new THREE.Vector3(-0.92, 0.76, 0.62).normalize() };
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: {
      uSunDir: sunDirUniform,
    },
    vertexShader: `
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vSeed;
      varying float vViewDist;

      void main() {
        vUv = uv;
        #ifdef USE_INSTANCING_COLOR
          vColor = instanceColor;
        #else
          vColor = vec3(0.7, 0.65, 0.58);
        #endif

        // Read world position and pre-scaled 2D spin vector (cos(spin)*scale, sin(spin)*scale).
        vec3 instPos = instanceMatrix[3].xyz;
        vec2 cs = instanceMatrix[0].xy;
        vSeed = fract(sin(dot(floor(instPos * 0.5), vec3(12.9898, 78.233, 37.719))) * 43758.5453);

        // Rotate and scale billboard corners directly in view plane without trig ops.
        vec2 localXY = vec2(
          position.x * cs.x - position.y * cs.y,
          position.x * cs.y + position.y * cs.x
        );

        vec4 mvCenter = modelViewMatrix * vec4(instPos, 1.0);
        mvCenter.xy += localXY;
        vViewDist = -mvCenter.z;
        gl_Position = projectionMatrix * mvCenter;
      }
    `,
    fragmentShader: `
      uniform vec3 uSunDir;
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vSeed;
      varying float vViewDist;

      float puffHash(vec2 p) {
        vec3 p3 = fract(vec3(p.xyx) * 0.1031);
        p3 += dot(p3, p3.yzx + 33.33);
        return fract((p3.x + p3.y) * p3.z);
      }

      float puffNoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(puffHash(i), puffHash(i + vec2(1.0, 0.0)), u.x),
          mix(puffHash(i + vec2(0.0, 1.0)), puffHash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      void main() {
        vec2 p = vUv * 2.0 - 1.0;
        float r = length(p);
        if (r > 1.0) discard;

        // Soft multi-lobe billowing dust/mist silhouette.
        float n1 = puffNoise(vUv * 3.4 + vec2(vSeed * 11.3, vSeed * 5.7));
        float n2 = puffNoise(vUv * 6.8 - vec2(vSeed * 4.1, vSeed * 9.2));
        float wisp = n1 * 0.68 + n2 * 0.32;
        float radial = 1.0 - smoothstep(0.18, 0.98, r + (0.5 - wisp) * 0.42);
        float alpha = radial * radial * 0.62;
        // Fade gently when extremely close to camera lens so puffs never pop hard.
        alpha *= smoothstep(1.5, 8.0, vViewDist);
        if (alpha < 0.01) discard;

        // Soft volumetric hemisphere top-lighting + warm sun rim.
        float topShade = clamp(0.68 + p.y * 0.28 + (wisp - 0.5) * 0.18, 0.48, 1.18);
        vec3 lit = vColor * topShade * vec3(1.18, 1.15, 1.1) + vec3(0.04, 0.05, 0.06) * max(0.0, p.y);
        gl_FragColor = vec4(lit, alpha);
      }
    `,
  });
  return { material, sunDirUniform };
}

/**
 * Create a material-aware debris PBR material so water droplets & ice shards catch crisp
 * glossy specular highlights while earth, sand, clay, and stone clods remain tactile and matte.
 */
function createMaterialAwareDebrisMaterial(): THREE.MeshStandardMaterial {
  const material = new THREE.MeshStandardMaterial({
    roughness: 0.89,
    metalness: 0.02,
  });
  material.customProgramCacheKey = () => "earthy-debris-pbr-v1";
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      "#include <roughnessmap_fragment>",
      `#include <roughnessmap_fragment>
      {
        // Cool high-blue chroma distinguishes water splashes & ice chips from earthy soil clods.
        float coolFluid = smoothstep(0.06, 0.22, diffuseColor.b - diffuseColor.r);
        roughnessFactor = clamp(mix(roughnessFactor, 0.14, coolFluid), 0.1, 0.96);
      }`,
    );
  };
  return material;
}

/**
 * Dynamic 3D scene overlay rendering airborne multi-voxel clods, single-voxel ejecta sprays,
 * and soft camera-facing volumetric dust/splash billboards using pre-allocated GPU `InstancedMesh`
 * buffers with zero per-frame heap allocations and zero draw/upload work when resting.
 */
export class VoxelDebrisOverlay implements VoxelSceneOverlay {
  private readonly palette: MaterialRenderPalette;
  private readonly sharedBoxGeometry: THREE.BoxGeometry;
  private readonly sharedSmoothGeometry: THREE.BufferGeometry;
  private readonly ejectaSmoothGeometry: THREE.BufferGeometry;
  private readonly sharedBoxMaterial: THREE.MeshStandardMaterial;
  private readonly dustSunDirUniform: { value: THREE.Vector3 };
  private readonly clodLayer: InstancedDebrisLayer;
  private readonly ejectaLayer: InstancedDebrisLayer;
  private readonly dustLayer: InstancedDebrisLayer;
  private terrainStyle: TerrainStyle = "smooth";
  private lastWorld: VoxelWorld | null = null;
  private lastTick = -1;
  private lastAlpha = -1;
  private lastClodCount = -1;
  private lastEjectaCount = -1;
  private lastDustCount = -1;
  private disposed = false;

  constructor(palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE) {
    this.palette = palette;
    this.sharedBoxGeometry = new THREE.BoxGeometry(1, 1, 1);
    this.sharedSmoothGeometry = createOrganicClodGeometry();
    this.ejectaSmoothGeometry = new THREE.IcosahedronGeometry(0.6, 0);
    this.sharedBoxMaterial = createMaterialAwareDebrisMaterial();

    this.clodLayer = createDebrisLayer(
      "voxel-clods",
      this.sharedSmoothGeometry,
      this.sharedBoxMaterial,
      MAX_CLOD_VOXEL_INSTANCES,
      true,
      true,
      0,
    );

    this.ejectaLayer = createDebrisLayer(
      "voxel-ejecta",
      this.ejectaSmoothGeometry,
      this.sharedBoxMaterial,
      MAX_VOXEL_EJECTA,
      false,
      true,
      0,
    );

    const dustBillboard = createSoftDustBillboardMaterial();
    this.dustSunDirUniform = dustBillboard.sunDirUniform;
    this.dustLayer = createDebrisLayer(
      "voxel-dust",
      new THREE.PlaneGeometry(1.75, 1.75),
      dustBillboard.material,
      MAX_VOXEL_DUST,
      false,
      false,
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

  setTerrainStyle(style: TerrainStyle): void {
    if (this.disposed || this.terrainStyle === style) {
      return;
    }
    this.terrainStyle = style;
    this.clodLayer.mesh.geometry =
      style === "smooth" ? this.sharedSmoothGeometry : this.sharedBoxGeometry;
    this.ejectaLayer.mesh.geometry =
      style === "smooth" ? this.ejectaSmoothGeometry : this.sharedBoxGeometry;
  }

  setLightingPreset(_preset: LightingPresetId, sunDir: Vec3Like): void {
    this.dustSunDirUniform.value.set(sunDir.x, sunDir.y, sunDir.z).normalize();
  }

  update(world: VoxelWorld, alpha: number, _elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }

    const t = clampAlpha(alpha);
    const clods = world.clods;
    const ejecta = world.ejecta;
    const dust = world.dust;

    if (
      world === this.lastWorld &&
      world.tick === this.lastTick &&
      t === this.lastAlpha &&
      clods.count === this.lastClodCount &&
      ejecta.count === this.lastEjectaCount &&
      dust.count === this.lastDustCount
    ) {
      return;
    }
    this.lastWorld = world;
    this.lastTick = world.tick;
    this.lastAlpha = t;
    this.lastClodCount = clods.count;
    this.lastEjectaCount = ejecta.count;
    this.lastDustCount = dust.count;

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
    disposeDebrisLayer(this.clodLayer, false);
    disposeDebrisLayer(this.ejectaLayer, false);
    this.sharedBoxGeometry.dispose();
    this.sharedSmoothGeometry.dispose();
    this.ejectaSmoothGeometry.dispose();
    this.sharedBoxMaterial.dispose();
    disposeDebrisLayer(this.dustLayer);
  }
}
