import * as THREE from "three";
import { MaterialId } from "../sim/materials.ts";

export interface VehiclePbrSpec {
  readonly roughness: number;
  readonly metalness: number;
  /** Emissive channel: 0 = non-emissive, 1 = brake/tail, 2 = beacon, 3 = headlight/worklight. */
  readonly emissiveCode: number;
  /** Susceptibility to mud/sand/snow dust coating (`0..1`). */
  readonly dirtMask: number;
}

export const VEHICLE_PBR = {
  PAINT: { roughness: 0.32, metalness: 0.14, emissiveCode: 0, dirtMask: 0.26 },
  STEEL: { roughness: 0.44, metalness: 0.68, emissiveCode: 0, dirtMask: 0.52 },
  CHROME: { roughness: 0.12, metalness: 0.94, emissiveCode: 0, dirtMask: 0.08 },
  RUBBER: { roughness: 0.94, metalness: 0.0, emissiveCode: 0, dirtMask: 0.92 },
  DARK_TRIM: { roughness: 0.68, metalness: 0.12, emissiveCode: 0, dirtMask: 0.32 },
  BUCKET_STEEL: { roughness: 0.36, metalness: 0.78, emissiveCode: 0, dirtMask: 0.88 },
  GOLD_COIL: { roughness: 0.28, metalness: 0.55, emissiveCode: 0, dirtMask: 0.25 },
  HEADLIGHT: { roughness: 0.14, metalness: 0.08, emissiveCode: 3, dirtMask: 0.0 },
  BRAKELIGHT: { roughness: 0.18, metalness: 0.08, emissiveCode: 1, dirtMask: 0.0 },
  BEACON: { roughness: 0.16, metalness: 0.1, emissiveCode: 2, dirtMask: 0.0 },
} as const satisfies Record<string, VehiclePbrSpec>;

export interface VehicleShaderUniforms {
  readonly uDirtColor: { value: THREE.Vector3 };
  readonly uDirtAmount: { value: number };
  readonly uBrakeBoost: { value: number };
  readonly uBeaconPulse: { value: number };
  readonly uHeadlightIntensity: { value: number };
}

/**
 * Attach per-vertex `aPbr` (`roughness`, `metalness`, `emissiveCode`, `dirtMask`) onto `geometry`
 * so merged single-draw-call vehicle parts render with authentic multi-material PBR finishes.
 */
export function tagVehiclePbr(
  geometry: THREE.BufferGeometry,
  spec: VehiclePbrSpec,
): THREE.BufferGeometry {
  const count = geometry.getAttribute("position").count;
  const data = new Float32Array(count * 4);
  for (let i = 0; i < count; i += 1) {
    const o = i * 4;
    data[o] = spec.roughness;
    data[o + 1] = spec.metalness;
    data[o + 2] = spec.emissiveCode;
    data[o + 3] = spec.dirtMask;
  }
  geometry.setAttribute("aPbr", new THREE.BufferAttribute(data, 4));
  return geometry;
}

const VEHICLE_VERTEX_PARS = `
attribute vec4 aPbr;
varying vec4 vVehiclePbr;
varying vec3 vVehicleLocalPos;
`;

const VEHICLE_VERTEX_BEGIN = `
vVehiclePbr = aPbr;
vVehicleLocalPos = position;
`;

const VEHICLE_FRAGMENT_PARS = `
uniform vec3 uDirtColor;
uniform float uDirtAmount;
uniform float uBrakeBoost;
uniform float uBeaconPulse;
uniform float uHeadlightIntensity;
varying vec4 vVehiclePbr;
varying vec3 vVehicleLocalPos;

float vehicleHash(vec3 p) {
  vec3 q = fract(p * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

float vehicleNoise(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(vehicleHash(i), vehicleHash(i + vec3(1,0,0)), u.x),
        mix(vehicleHash(i + vec3(0,1,0)), vehicleHash(i + vec3(1,1,0)), u.x), u.y),
    mix(mix(vehicleHash(i + vec3(0,0,1)), vehicleHash(i + vec3(1,0,1)), u.x),
        mix(vehicleHash(i + vec3(0,1,1)), vehicleHash(i + vec3(1,1,1)), u.x), u.y),
    u.z
  );
}
`;

const VEHICLE_FRAGMENT_COLOR = `
float vDirtBlend = 0.0;
if (uDirtAmount > 0.005 && vVehiclePbr.w > 0.01) {
  float blotch = vehicleNoise(vVehicleLocalPos * 0.45) * 0.65 + vehicleNoise(vVehicleLocalPos * 1.4) * 0.35;
  vDirtBlend = clamp(uDirtAmount * vVehiclePbr.w * smoothstep(0.24, 0.86, blotch + uDirtAmount * 0.35), 0.0, 0.72);
  diffuseColor.rgb = mix(diffuseColor.rgb, uDirtColor, vDirtBlend);
}
`;

const VEHICLE_FRAGMENT_ROUGHNESS = `
roughnessFactor = clamp(mix(vVehiclePbr.x, 0.94, vDirtBlend), 0.08, 0.98);
`;

const VEHICLE_FRAGMENT_METALNESS = `
metalnessFactor = clamp(mix(vVehiclePbr.y, 0.02, vDirtBlend), 0.0, 0.98);
`;

const VEHICLE_FRAGMENT_EMISSIVE = `
if (vVehiclePbr.z > 0.5) {
  if (vVehiclePbr.z > 2.5) {
    // Headlights / cab LED work lights (HDR > 1.6 triggers selective optical bloom).
    totalEmissiveRadiance += diffuseColor.rgb * (2.35 * uHeadlightIntensity);
  } else if (vVehiclePbr.z > 1.5) {
    // Pulsing amber construction roof beacon.
    totalEmissiveRadiance += vec3(1.0, 0.44, 0.04) * (0.55 + 2.75 * uBeaconPulse);
  } else {
    // Tail lights / dynamic brake lights.
    totalEmissiveRadiance += vec3(1.0, 0.08, 0.06) * (0.5 + 2.25 * uBrakeBoost);
  }
}
`;

export interface VehicleMaterialBundle {
  readonly material: THREE.MeshStandardMaterial;
  readonly uniforms: VehicleShaderUniforms;
}

/**
 * Create a single-draw-call multi-PBR vehicle `MeshStandardMaterial` supporting glossy paint,
 * chrome hydraulic rods, brushed steel, matte rubber, dynamic mud/sand/snow weathering, and
 * HDR emissive headlights, brake lights, and pulsing roof beacons.
 */
export function createVehicleMaterial(): VehicleMaterialBundle {
  const uniforms: VehicleShaderUniforms = {
    uDirtColor: { value: new THREE.Vector3(0.18, 0.1, 0.05) },
    uDirtAmount: { value: 0.0 },
    uBrakeBoost: { value: 0.0 },
    uBeaconPulse: { value: 0.5 },
    uHeadlightIntensity: { value: 1.0 },
  };

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 1.0,
    metalness: 1.0,
  });

  material.customProgramCacheKey = () => "earthy-vehicle-pbr-v1";
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uDirtColor = uniforms.uDirtColor;
    shader.uniforms.uDirtAmount = uniforms.uDirtAmount;
    shader.uniforms.uBrakeBoost = uniforms.uBrakeBoost;
    shader.uniforms.uBeaconPulse = uniforms.uBeaconPulse;
    shader.uniforms.uHeadlightIntensity = uniforms.uHeadlightIntensity;

    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", `#include <common>\n${VEHICLE_VERTEX_PARS}`)
      .replace("#include <begin_vertex>", `#include <begin_vertex>\n${VEHICLE_VERTEX_BEGIN}`);

    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", `#include <common>\n${VEHICLE_FRAGMENT_PARS}`)
      .replace("#include <color_fragment>", `#include <color_fragment>\n${VEHICLE_FRAGMENT_COLOR}`)
      .replace(
        "#include <roughnessmap_fragment>",
        `#include <roughnessmap_fragment>\n${VEHICLE_FRAGMENT_ROUGHNESS}`,
      )
      .replace(
        "#include <metalnessmap_fragment>",
        `#include <metalnessmap_fragment>\n${VEHICLE_FRAGMENT_METALNESS}`,
      )
      .replace(
        "#include <emissivemap_fragment>",
        `#include <emissivemap_fragment>\n${VEHICLE_FRAGMENT_EMISSIVE}`,
      );
  };

  return { material, uniforms };
}

/** Create translucent reflective tinted safety glass for enclosed heavy-equipment cabs. */
export function createCabGlassMaterial(): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: 0x1d2f3e,
    roughness: 0.08,
    metalness: 0.12,
    transparent: true,
    opacity: 0.34,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

let sharedContactShadowTexture: THREE.DataTexture | null = null;

function getContactShadowTexture(): THREE.DataTexture {
  if (sharedContactShadowTexture) {
    return sharedContactShadowTexture;
  }
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    const ny = (y / (size - 1)) * 2 - 1;
    for (let x = 0; x < size; x += 1) {
      const nx = (x / (size - 1)) * 2 - 1;
      const r = Math.hypot(nx, ny);
      const falloff = Math.max(0, 1 - r);
      const alpha = Math.round(falloff * falloff * 180);
      const off = (y * size + x) * 4;
      data[off] = 8;
      data[off + 1] = 10;
      data[off + 2] = 14;
      data[off + 3] = alpha;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  sharedContactShadowTexture = tex;
  return tex;
}

/**
 * Create a soft projected elliptical contact-shadow quad to ground vehicles and characters
 * visually when parked or moving over bright sunlit terrain.
 */
export function createContactShadowMesh(
  lengthX: number,
  widthZ: number,
  opacity = 0.56,
): { mesh: THREE.Mesh; geometry: THREE.PlaneGeometry; material: THREE.MeshBasicMaterial } {
  const geometry = new THREE.PlaneGeometry(lengthX, widthZ);
  geometry.rotateX(-Math.PI * 0.5);
  const material = new THREE.MeshBasicMaterial({
    map: getContactShadowTexture(),
    transparent: true,
    opacity,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -2,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = "contact-shadow";
  mesh.renderOrder = 1;
  return { mesh, geometry, material };
}

/** Return linear-RGB mud/sand/snow dust coating color for a terrain material, or `null` if clean. */
export function dirtTintForMaterial(
  material: MaterialId,
): readonly [number, number, number] | null {
  switch (material) {
    case MaterialId.Earth:
    case MaterialId.Grass:
      return [0.16, 0.085, 0.036];
    case MaterialId.Clay:
      return [0.34, 0.11, 0.072];
    case MaterialId.Sand:
      return [0.68, 0.46, 0.17];
    case MaterialId.Snow:
    case MaterialId.PackedSnow:
      return [0.85, 0.9, 0.96];
    default:
      return null;
  }
}
