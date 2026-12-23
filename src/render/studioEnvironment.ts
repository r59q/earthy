import * as THREE from "three";
import { clamp } from "../sim/math.ts";
import type { WorldDimensions } from "../sim/voxelTypes.ts";

export type LightingPresetId = "daylight" | "golden" | "alpine";

export const LIGHTING_PRESET_ORDER: readonly LightingPresetId[] = ["daylight", "golden", "alpine"];

export const LIGHTING_PRESET_LABELS: Readonly<Record<LightingPresetId, string>> = {
  daylight: "Daylight",
  golden: "Golden Hour",
  alpine: "Alpine Crisp",
};

export interface LightingPresetConfig {
  readonly id: LightingPresetId;
  readonly backdropHex: number;
  readonly groundHex: number;
  readonly fogHex: number;
  readonly keySunHex: number;
  readonly keySunIntensity: number;
  readonly skyFillHex: number;
  readonly groundBounceHex: number;
  readonly hemiIntensity: number;
  readonly rimLightHex: number;
  readonly rimIntensity: number;
  readonly environmentIntensity: number;
  readonly exposure: number;
  readonly sunOffset: readonly [number, number, number];
  readonly rimOffset: readonly [number, number, number];
  readonly zenithRgb: readonly [number, number, number];
  readonly horizonRgb: readonly [number, number, number];
  readonly groundSkyRgb: readonly [number, number, number];
  readonly sunDiscRgb: readonly [number, number, number];
  readonly cloudLitRgb: readonly [number, number, number];
  readonly cloudShadeRgb: readonly [number, number, number];
  readonly mistRgb: readonly [number, number, number];
  readonly mistStrength: number;
  readonly vistaPeakHex: number;
  readonly vistaBaseHex: number;
}

export const LIGHTING_PRESETS: Readonly<Record<LightingPresetId, LightingPresetConfig>> = {
  daylight: {
    id: "daylight",
    backdropHex: 0x6f98c4,
    groundHex: 0x263240,
    fogHex: 0x8bb0d4,
    keySunHex: 0xfff0d4,
    keySunIntensity: 3.15,
    skyFillHex: 0x9ac4f0,
    groundBounceHex: 0x4b3b2c,
    hemiIntensity: 0.56,
    rimLightHex: 0x8bc0ff,
    rimIntensity: 0.78,
    environmentIntensity: 0.46,
    exposure: 1.05,
    sunOffset: [-0.92, 0.76, 0.62],
    rimOffset: [0.94, 0.42, -0.82],
    zenithRgb: [0.16, 0.38, 0.74],
    horizonRgb: [0.56, 0.72, 0.88],
    groundSkyRgb: [0.18, 0.22, 0.26],
    sunDiscRgb: [2.4, 2.0, 1.4],
    cloudLitRgb: [0.98, 0.96, 0.92],
    cloudShadeRgb: [0.54, 0.64, 0.78],
    mistRgb: [0.58, 0.71, 0.84],
    mistStrength: 0.24,
    vistaPeakHex: 0x5c7188,
    vistaBaseHex: 0x3f5364,
  },
  golden: {
    id: "golden",
    backdropHex: 0xc28a62,
    groundHex: 0x2a2422,
    fogHex: 0xc99672,
    keySunHex: 0xffb874,
    keySunIntensity: 3.45,
    skyFillHex: 0x8ea4d2,
    groundBounceHex: 0x543320,
    hemiIntensity: 0.5,
    rimLightHex: 0x7aa6e8,
    rimIntensity: 0.92,
    environmentIntensity: 0.44,
    exposure: 1.08,
    sunOffset: [-1.18, 0.36, 0.58],
    rimOffset: [0.96, 0.34, -0.78],
    zenithRgb: [0.12, 0.22, 0.48],
    horizonRgb: [0.84, 0.54, 0.36],
    groundSkyRgb: [0.22, 0.16, 0.14],
    sunDiscRgb: [2.9, 1.65, 0.82],
    cloudLitRgb: [1.05, 0.78, 0.54],
    cloudShadeRgb: [0.38, 0.34, 0.46],
    mistRgb: [0.8, 0.58, 0.44],
    mistStrength: 0.32,
    vistaPeakHex: 0x765c58,
    vistaBaseHex: 0x4a3b3c,
  },
  alpine: {
    id: "alpine",
    backdropHex: 0x7fa8d2,
    groundHex: 0x263445,
    fogHex: 0xa4c4e2,
    keySunHex: 0xf4f7ff,
    keySunIntensity: 3.05,
    skyFillHex: 0xb0d4f8,
    groundBounceHex: 0x45505c,
    hemiIntensity: 0.64,
    rimLightHex: 0xa2d0ff,
    rimIntensity: 0.86,
    environmentIntensity: 0.52,
    exposure: 1.04,
    sunOffset: [-0.76, 0.92, 0.56],
    rimOffset: [0.88, 0.5, -0.86],
    zenithRgb: [0.18, 0.44, 0.82],
    horizonRgb: [0.68, 0.82, 0.94],
    groundSkyRgb: [0.24, 0.3, 0.38],
    sunDiscRgb: [2.3, 2.35, 2.5],
    cloudLitRgb: [1.0, 1.02, 1.05],
    cloudShadeRgb: [0.62, 0.74, 0.88],
    mistRgb: [0.68, 0.8, 0.92],
    mistStrength: 0.2,
    vistaPeakHex: 0x7e94ac,
    vistaBaseHex: 0x4c6278,
  },
};

const MAX_STATIC_SHADOW_SPAN = 180;
const FOLLOW_SHADOW_MIN_HALF = 76;
const FOLLOW_SHADOW_MAX_HALF = 215;
const FOLLOW_SHADOW_SNAP_STEP = 3;

interface SkyShaderUniforms {
  readonly uZenith: { value: THREE.Vector3 };
  readonly uHorizon: { value: THREE.Vector3 };
  readonly uGround: { value: THREE.Vector3 };
  readonly uSunDir: { value: THREE.Vector3 };
  readonly uSunColor: { value: THREE.Vector3 };
  readonly uCloudLit: { value: THREE.Vector3 };
  readonly uCloudShade: { value: THREE.Vector3 };
  readonly uTime: { value: number };
  readonly uCloudDensity: { value: number };
}

const SKY_DOME_VERTEX = `
  varying vec3 vWorldDir;
  void main() {
    vWorldDir = normalize(position);
    vec4 clipPos = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    // Pin sky depth to far plane (NDC z = 1.0) so Early-Z rejects all terrain-occluded sky fragments.
    gl_Position = clipPos.xyww;
  }
`;

const SKY_DOME_FRAGMENT = `
  uniform vec3 uZenith;
  uniform vec3 uHorizon;
  uniform vec3 uGround;
  uniform vec3 uSunDir;
  uniform vec3 uSunColor;
  uniform vec3 uCloudLit;
  uniform vec3 uCloudShade;
  uniform float uTime;
  uniform float uCloudDensity;
  varying vec3 vWorldDir;

  float skyHash(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
  }

  float skyNoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = skyHash(i);
    float b = skyHash(i + vec2(1.0, 0.0));
    float c = skyHash(i + vec2(0.0, 1.0));
    float d = skyHash(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
  }

  float skyFbm3(vec2 p) {
    float sum = 0.0;
    float amp = 0.555;
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    for (int i = 0; i < 3; i++) {
      sum += amp * skyNoise(p);
      p = rot * p * 2.04 + vec2(13.7, 7.3);
      amp *= 0.48;
    }
    return sum;
  }

  float skyFbm2(vec2 p) {
    mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
    float sum = 0.64 * skyNoise(p);
    p = rot * p * 2.04 + vec2(13.7, 7.3);
    sum += 0.3072 * skyNoise(p);
    return sum;
  }

  void main() {
    vec3 d = normalize(vWorldDir);
    float up = clamp(d.y, -1.0, 1.0);

    // Rayleigh-inspired vertical sky gradient with subtle atmospheric horizon band.
    vec3 col;
    if (up >= 0.0) {
      float zenithT = pow(up, 0.56);
      col = mix(uHorizon, uZenith, zenithT);
      float horizonGlow = exp(-up * 7.5);
      col += uHorizon * 0.14 * horizonGlow;
    } else {
      col = mix(uHorizon * 0.62, uGround, pow(-up, 0.45));
    }

    // Mie forward scattering halo and crisp solar disc.
    vec3 sunDir = normalize(uSunDir);
    float sunDot = max(0.0, dot(d, sunDir));
    col += uSunColor * 0.18 * pow(sunDot, 5.0) * smoothstep(-0.15, 0.25, up);
    col += uSunColor * 0.52 * pow(sunDot, 42.0) * smoothstep(-0.08, 0.12, up);
    float disc = smoothstep(0.9986, 0.9996, sunDot) * smoothstep(-0.02, 0.03, up);
    col += uSunColor * 1.45 * disc;

    // Soft drifting dual-layer volumetric-style clouds above the horizon (3+2 octaves = 20 hashes/pixel).
    if (uCloudDensity > 0.001 && up > 0.02) {
      vec2 cloudUv = d.xz / (up + 0.22);
      vec2 driftA = vec2(uTime * 0.0085, uTime * 0.0042);
      vec2 driftB = vec2(-uTime * 0.004, uTime * 0.0068);
      float nA = skyFbm3(cloudUv * 1.05 + driftA);
      float nB = skyFbm2(cloudUv * 2.15 + driftB);
      float density = smoothstep(0.46, 0.78, nA * 0.72 + nB * 0.28);
      float horizonFade = smoothstep(0.02, 0.22, up) * (1.0 - smoothstep(0.75, 0.99, up) * 0.25);
      float alpha = density * horizonFade * uCloudDensity;
      float silverLining = pow(sunDot, 7.0) * 0.55;
      float topLight = clamp(0.35 + nB * 0.65 + silverLining, 0.0, 1.35);
      vec3 cloudCol = mix(uCloudShade, uCloudLit, clamp(topLight, 0.0, 1.0)) + uSunColor * silverLining * 0.22;
      col = mix(col, cloudCol, clamp(alpha, 0.0, 0.85));
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

function createSkyUniforms(preset: LightingPresetConfig, cloudDensity: number): SkyShaderUniforms {
  const [sx, sy, sz] = preset.sunOffset;
  const sunVec = new THREE.Vector3(sx, sy, sz).normalize();
  return {
    uZenith: { value: new THREE.Vector3(...preset.zenithRgb) },
    uHorizon: { value: new THREE.Vector3(...preset.horizonRgb) },
    uGround: { value: new THREE.Vector3(...preset.groundSkyRgb) },
    uSunDir: { value: sunVec },
    uSunColor: { value: new THREE.Vector3(...preset.sunDiscRgb) },
    uCloudLit: { value: new THREE.Vector3(...preset.cloudLitRgb) },
    uCloudShade: { value: new THREE.Vector3(...preset.cloudShadeRgb) },
    uTime: { value: 0 },
    uCloudDensity: { value: cloudDensity },
  };
}

function syncSkyUniforms(uniforms: SkyShaderUniforms, preset: LightingPresetConfig): void {
  uniforms.uZenith.value.set(...preset.zenithRgb);
  uniforms.uHorizon.value.set(...preset.horizonRgb);
  uniforms.uGround.value.set(...preset.groundSkyRgb);
  uniforms.uSunDir.value.set(...preset.sunOffset).normalize();
  uniforms.uSunColor.value.set(...preset.sunDiscRgb);
  uniforms.uCloudLit.value.set(...preset.cloudLitRgb);
  uniforms.uCloudShade.value.set(...preset.cloudShadeRgb);
}

/**
 * Bake a procedural atmospheric sky-dome PMREM environment texture matched to `preset`
 * so glossy paint, chrome pistons, cab glass, ice, and water reflect the live sky & sun.
 */
function createProceduralStudioEnvironment(
  renderer: THREE.WebGLRenderer,
  preset: LightingPresetConfig,
): THREE.WebGLRenderTarget {
  const pmrem = new THREE.PMREMGenerator(renderer);

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(preset.backdropHex);

  const domeGeo = new THREE.SphereGeometry(20, 20, 14);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: true,
    depthFunc: THREE.LessEqualDepth,
    uniforms: createSkyUniforms(preset, 0.45) as unknown as Record<string, THREE.IUniform>,
    vertexShader: SKY_DOME_VERTEX,
    fragmentShader: SKY_DOME_FRAGMENT,
  });
  const dome = new THREE.Mesh(domeGeo, domeMat);
  envScene.add(dome);

  const target = pmrem.fromScene(envScene, 0.04);
  domeGeo.dispose();
  domeMat.dispose();
  pmrem.dispose();
  return target;
}

/**
 * Build a low-poly sculpted distant mountain vista ring surrounding large open-world maps
 * so terrain blends naturally into atmospheric mountain horizons instead of terminating on a void.
 */
function createHorizonVistaGeometry(
  innerRx: number,
  innerRz: number,
  outerRx: number,
  outerRz: number,
  maxPeakH: number,
  baseHex: number,
  peakHex: number,
): THREE.BufferGeometry {
  const radialSegs = 96;
  const ringSegs = 5;
  const vertsPerRing = radialSegs + 1;
  const vertCount = (ringSegs + 1) * vertsPerRing;
  const positions = new Float32Array(vertCount * 3);
  const colors = new Float32Array(vertCount * 3);
  const indices: number[] = [];

  const baseColor = new THREE.Color(baseHex);
  const peakColor = new THREE.Color(peakHex);
  const tmpColor = new THREE.Color();

  for (let r = 0; r <= ringSegs; r += 1) {
    const t = r / ringSegs;
    // Slight inward/outward profile with a rolling ridge crest around t = 0.55.
    const rx = innerRx + (outerRx - innerRx) * t;
    const rz = innerRz + (outerRz - innerRz) * t;
    const envelope = Math.sin(t * Math.PI) ** 1.15;

    for (let s = 0; s <= radialSegs; s += 1) {
      const a = (s / radialSegs) * Math.PI * 2;
      const cosA = Math.cos(a);
      const sinA = Math.sin(a);

      // Deterministic multi-harmonic alpine ridge profile.
      const ridgeA = Math.sin(a * 5.0 + 0.8) * 0.45 + 0.55;
      const ridgeB = Math.cos(a * 11.0 - 1.4) * 0.28 + 0.5;
      const ridgeC = Math.abs(Math.sin(a * 17.0 + t * 2.4)) * 0.27;
      const peak = (ridgeA * 0.55 + ridgeB * 0.3 + ridgeC * 0.25) * maxPeakH * envelope;
      // Drop inner edge smoothly below ground plane and outer edge below horizon.
      const y = r === 0 ? -18 : r === ringSegs ? -42 : peak - 8;

      const idx = r * vertsPerRing + s;
      const off = idx * 3;
      positions[off] = cosA * rx;
      positions[off + 1] = y;
      positions[off + 2] = sinA * rz;

      const hNorm = clamp((peak / Math.max(1, maxPeakH)) * 1.15, 0, 1);
      tmpColor.lerpColors(baseColor, peakColor, hNorm);
      colors[off] = tmpColor.r;
      colors[off + 1] = tmpColor.g;
      colors[off + 2] = tmpColor.b;
    }
  }

  for (let r = 0; r < ringSegs; r += 1) {
    for (let s = 0; s < radialSegs; s += 1) {
      const a = r * vertsPerRing + s;
      const b = a + 1;
      const c = (r + 1) * vertsPerRing + s;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  return geo;
}

/**
 * Owns the visible atmospheric sky dome with drifting clouds, distant mountain horizon vista,
 * grounded studio floor, atmospheric fog, procedural PMREM IBL environment, time-of-day
 * lighting presets, and zoom-adaptive directional shadow rig.
 */
export class StudioEnvironment {
  private readonly scene: THREE.Scene;
  private readonly webglRenderer: THREE.WebGLRenderer | null;
  private readonly fog: THREE.Fog;
  private readonly groundGeometry: THREE.PlaneGeometry;
  private readonly groundMaterial: THREE.MeshStandardMaterial;
  private readonly groundMesh: THREE.Mesh;
  private readonly skyGeometry: THREE.SphereGeometry;
  private readonly skyUniforms: SkyShaderUniforms;
  private readonly skyMaterial: THREE.ShaderMaterial;
  private readonly skyMesh: THREE.Mesh;
  private readonly vistaMaterial: THREE.MeshStandardMaterial;
  private vistaMesh: THREE.Mesh | null = null;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private readonly envCache = new Map<LightingPresetId, THREE.WebGLRenderTarget>();
  private presetId: LightingPresetId = "daylight";
  private lastWorld: WorldDimensions | null = null;
  private followShadows = false;
  private lastFocusX = Number.NaN;
  private lastFocusY = Number.NaN;
  private lastFocusZ = Number.NaN;
  private lastShadowHalf = Number.NaN;
  private readonly sunDirScratch = new THREE.Vector3();
  private disposed = false;

  constructor(
    scene: THREE.Scene,
    shadowMapSize: number,
    webglRenderer?: THREE.WebGLRenderer,
    initialPreset: LightingPresetId = "daylight",
  ) {
    this.scene = scene;
    this.webglRenderer = webglRenderer ?? null;
    this.presetId = initialPreset;
    const preset = LIGHTING_PRESETS[initialPreset];

    scene.background = new THREE.Color(preset.backdropHex);
    this.fog = new THREE.Fog(preset.fogHex, 180, 440);
    scene.fog = this.fog;

    // Visible atmospheric sky dome with Rayleigh/Mie scattering and drifting clouds.
    // Rendered after all opaque terrain/props (renderOrder = 10) at clip far-plane depth
    // (LessEqualDepth) so Early-Z rejects terrain-occluded pixels while staying behind transparent water.
    this.skyGeometry = new THREE.SphereGeometry(1, 28, 18);
    this.skyUniforms = createSkyUniforms(preset, 0.56);
    this.skyMaterial = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: true,
      depthFunc: THREE.LessEqualDepth,
      fog: false,
      uniforms: this.skyUniforms as unknown as Record<string, THREE.IUniform>,
      vertexShader: SKY_DOME_VERTEX,
      fragmentShader: SKY_DOME_FRAGMENT,
    });
    this.skyMesh = new THREE.Mesh(this.skyGeometry, this.skyMaterial);
    this.skyMesh.name = "sky-dome";
    this.skyMesh.frustumCulled = false;
    this.skyMesh.renderOrder = 10;
    this.skyMesh.scale.setScalar(900);
    scene.add(this.skyMesh);

    const envTarget = this.getOrBakeEnvironment(preset);
    if (envTarget && this.webglRenderer) {
      scene.environment = envTarget.texture;
      scene.environmentIntensity = preset.environmentIntensity;
      this.webglRenderer.toneMappingExposure = preset.exposure;
    }

    // Grounded matte studio floor catching directional shadows and dissolving into horizon fog.
    this.groundGeometry = new THREE.PlaneGeometry(1, 1);
    this.groundGeometry.rotateX(-Math.PI * 0.5);
    this.groundMaterial = new THREE.MeshStandardMaterial({
      color: preset.groundHex,
      roughness: 0.96,
      metalness: 0.0,
    });
    this.groundMesh = new THREE.Mesh(this.groundGeometry, this.groundMaterial);
    this.groundMesh.name = "studio-ground";
    this.groundMesh.receiveShadow = true;
    this.groundMesh.castShadow = false;
    scene.add(this.groundMesh);

    this.vistaMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.96,
      metalness: 0.0,
      flatShading: true,
    });

    // Sculptural three-point raking sunlight rig.
    this.hemiLight = new THREE.HemisphereLight(
      preset.skyFillHex,
      preset.groundBounceHex,
      preset.hemiIntensity,
    );
    scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(preset.keySunHex, preset.keySunIntensity);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    this.keyLight.shadow.bias = -0.00035;
    this.keyLight.shadow.normalBias = 0.045;
    this.keyLight.shadow.radius = 2.2;
    scene.add(this.keyLight);
    scene.add(this.keyLight.target);

    this.rimLight = new THREE.DirectionalLight(preset.rimLightHex, preset.rimIntensity);
    scene.add(this.rimLight);
    scene.add(this.rimLight.target);

    this.sunDirScratch.set(...preset.sunOffset).normalize();
  }

  getLightingPreset(): LightingPresetId {
    return this.presetId;
  }

  getPresetConfig(): LightingPresetConfig {
    return LIGHTING_PRESETS[this.presetId];
  }

  getSunDirection(out = new THREE.Vector3()): THREE.Vector3 {
    return out.copy(this.sunDirScratch);
  }

  setLightingPreset(presetId: LightingPresetId): void {
    if (this.disposed || this.presetId === presetId) {
      return;
    }
    this.presetId = presetId;
    const preset = LIGHTING_PRESETS[presetId];

    if (this.scene.background instanceof THREE.Color) {
      this.scene.background.setHex(preset.backdropHex);
    } else {
      this.scene.background = new THREE.Color(preset.backdropHex);
    }
    this.fog.color.setHex(preset.fogHex);
    this.groundMaterial.color.setHex(preset.groundHex);

    this.hemiLight.color.setHex(preset.skyFillHex);
    this.hemiLight.groundColor.setHex(preset.groundBounceHex);
    this.hemiLight.intensity = preset.hemiIntensity;

    this.keyLight.color.setHex(preset.keySunHex);
    this.keyLight.intensity = preset.keySunIntensity;

    this.rimLight.color.setHex(preset.rimLightHex);
    this.rimLight.intensity = preset.rimIntensity;

    this.sunDirScratch.set(...preset.sunOffset).normalize();
    syncSkyUniforms(this.skyUniforms, preset);

    const envTarget = this.getOrBakeEnvironment(preset);
    if (envTarget && this.webglRenderer) {
      this.scene.environment = envTarget.texture;
      this.scene.environmentIntensity = preset.environmentIntensity;
      this.webglRenderer.toneMappingExposure = preset.exposure;
    }

    if (this.lastWorld) {
      this.lastFocusX = Number.NaN;
      this.lastShadowHalf = Number.NaN;
      this.fitToWorld(this.lastWorld);
    }
  }

  fitToWorld(world: WorldDimensions): void {
    if (this.disposed) {
      return;
    }
    this.lastWorld = { width: world.width, height: world.height, depth: world.depth };
    const preset = LIGHTING_PRESETS[this.presetId];
    const [kx, ky, kz] = preset.sunOffset;
    const [rx, ry, rz] = preset.rimOffset;

    const cx = world.width * 0.5;
    const cy = world.height * 0.28;
    const cz = world.depth * 0.5;
    const span = Math.max(world.width, world.depth, world.height);

    const isLargeOpenWorld = span > MAX_STATIC_SHADOW_SPAN;
    this.fog.near = isLargeOpenWorld ? span * 0.95 : span * 2.4;
    this.fog.far = isLargeOpenWorld ? span * 3.4 : span * 6.2;

    const floorSpan = span * 16;
    this.groundMesh.position.set(cx, -0.02, cz);
    this.groundMesh.scale.set(floorSpan, 1, floorSpan);

    // Scale sky dome well inside camera far plane so it never clips.
    const skyRadius = Math.max(400, span * 7.5);
    this.skyMesh.scale.setScalar(skyRadius);
    this.skyMesh.position.set(cx, cy, cz);

    this.rebuildHorizonVista(world, isLargeOpenWorld);

    this.followShadows = isLargeOpenWorld;
    this.lastFocusX = Number.NaN;
    this.lastFocusY = Number.NaN;
    this.lastFocusZ = Number.NaN;
    this.lastShadowHalf = Number.NaN;

    const shadowCam = this.keyLight.shadow.camera;
    if (this.followShadows) {
      this.updateShadowFocus(cx, cy, cz, 145);
    } else {
      this.keyLight.position.set(cx + span * kx, cy + span * ky, cz + span * kz);
      this.keyLight.target.position.set(cx, cy * 0.8, cz);
      this.keyLight.target.updateMatrixWorld();

      const halfExtent = span * 0.88;
      shadowCam.left = -halfExtent;
      shadowCam.right = halfExtent;
      shadowCam.top = halfExtent;
      shadowCam.bottom = -halfExtent;
      shadowCam.near = span * 0.12;
      shadowCam.far = span * 3.8;
      shadowCam.updateProjectionMatrix();
    }

    this.rimLight.position.set(cx + span * rx, cy + span * ry, cz + span * rz);
    this.rimLight.target.position.set(cx, cy, cz);
    this.rimLight.target.updateMatrixWorld();
  }

  /** Advance drifting sky clouds and keep the sky dome centered on the live camera. */
  updateFrame(elapsedSeconds: number, cameraPos: THREE.Vector3): void {
    if (this.disposed) {
      return;
    }
    this.skyUniforms.uTime.value = elapsedSeconds;
    this.skyMesh.position.copy(cameraPos);
  }

  /**
   * Recenter and adapt the dynamic shadow frustum near the active camera target on large worlds
   * (texel-snapped to prevent shadow-edge shimmer, tightening automatically when zoomed in).
   */
  updateShadowFocus(x: number, y: number, z: number, cameraDistance = 145): void {
    if (this.disposed || !this.followShadows) {
      return;
    }
    const rawHalf = clamp(cameraDistance * 1.12, FOLLOW_SHADOW_MIN_HALF, FOLLOW_SHADOW_MAX_HALF);
    const halfExtent = Math.round(rawHalf / 16) * 16;
    const snap = Math.max(FOLLOW_SHADOW_SNAP_STEP, Math.round(halfExtent / 48));
    const sx = Math.round(x / snap) * snap;
    const sy = Math.round(y / snap) * snap;
    const sz = Math.round(z / snap) * snap;
    if (
      sx === this.lastFocusX &&
      sy === this.lastFocusY &&
      sz === this.lastFocusZ &&
      halfExtent === this.lastShadowHalf
    ) {
      return;
    }

    const preset = LIGHTING_PRESETS[this.presetId];
    const [kx, ky, kz] = preset.sunOffset;

    if (halfExtent !== this.lastShadowHalf) {
      this.lastShadowHalf = halfExtent;
      const shadowCam = this.keyLight.shadow.camera;
      shadowCam.left = -halfExtent;
      shadowCam.right = halfExtent;
      shadowCam.top = halfExtent;
      shadowCam.bottom = -halfExtent;
      shadowCam.near = 12;
      shadowCam.far = halfExtent * 4.8;
      shadowCam.updateProjectionMatrix();
    }

    this.lastFocusX = sx;
    this.lastFocusY = sy;
    this.lastFocusZ = sz;
    const dist = halfExtent * 1.65;
    this.keyLight.position.set(sx + dist * kx, sy + dist * ky, sz + dist * kz);
    this.keyLight.target.position.set(sx, sy, sz);
    this.keyLight.target.updateMatrixWorld();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    this.disposeHorizonVista();
    this.vistaMaterial.dispose();

    this.scene.remove(this.skyMesh);
    this.skyGeometry.dispose();
    this.skyMaterial.dispose();

    this.scene.remove(this.groundMesh);
    this.groundGeometry.dispose();
    this.groundMaterial.dispose();

    this.scene.remove(this.keyLight, this.keyLight.target);
    this.keyLight.shadow.map?.dispose();
    this.keyLight.dispose();

    this.scene.remove(this.rimLight, this.rimLight.target);
    this.rimLight.dispose();

    this.scene.remove(this.hemiLight);
    this.hemiLight.dispose();

    if (this.envCache.size > 0) {
      this.scene.environment = null;
      for (const target of this.envCache.values()) {
        target.dispose();
      }
      this.envCache.clear();
    }

    this.scene.fog = null;
    this.scene.background = null;
  }

  private getOrBakeEnvironment(preset: LightingPresetConfig): THREE.WebGLRenderTarget | null {
    if (!this.webglRenderer) {
      return null;
    }
    const cached = this.envCache.get(preset.id);
    if (cached) {
      return cached;
    }
    const baked = createProceduralStudioEnvironment(this.webglRenderer, preset);
    this.envCache.set(preset.id, baked);
    return baked;
  }

  private rebuildHorizonVista(world: WorldDimensions, enabled: boolean): void {
    this.disposeHorizonVista();
    if (!enabled) {
      return;
    }
    const preset = LIGHTING_PRESETS[this.presetId];
    const halfW = world.width * 0.5;
    const halfD = world.depth * 0.5;
    const innerRx = Math.hypot(halfW, halfD) * 0.96;
    const innerRz = Math.hypot(halfW, halfD) * 0.96;
    const outerRx = innerRx * 2.55;
    const outerRz = innerRz * 2.55;
    const maxPeakH = Math.max(world.height * 1.45, Math.min(world.width, world.depth) * 0.24);

    const geo = createHorizonVistaGeometry(
      innerRx,
      innerRz,
      outerRx,
      outerRz,
      maxPeakH,
      preset.vistaBaseHex,
      preset.vistaPeakHex,
    );
    const mesh = new THREE.Mesh(geo, this.vistaMaterial);
    mesh.name = "horizon-vista";
    mesh.position.set(halfW, 0, halfD);
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    this.scene.add(mesh);
    this.vistaMesh = mesh;
  }

  private disposeHorizonVista(): void {
    if (this.vistaMesh) {
      this.scene.remove(this.vistaMesh);
      this.vistaMesh.geometry.dispose();
      this.vistaMesh = null;
    }
  }
}
