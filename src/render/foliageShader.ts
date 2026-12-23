import * as THREE from "three";

export interface FoliageShaderUniforms {
  readonly uFoliageTime: { value: number };
  readonly uFoliageSunDir: { value: THREE.Vector3 };
  readonly uWindStrength: { value: number };
  readonly uTranslucency: { value: number };
}

export interface PatchedFoliageProgram {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, THREE.IUniform>;
}

const FOLIAGE_VERTEX_PARS = `
attribute float aWindWeight;
uniform float uFoliageTime;
uniform float uWindStrength;
uniform vec3 uFoliageSunDir;
varying float vFoliageWind;
varying vec3 vFoliageSunViewDir;
`;

const FOLIAGE_VERTEX_BEGIN = `
vFoliageWind = aWindWeight;
vFoliageSunViewDir = normalize((viewMatrix * vec4(normalize(uFoliageSunDir), 0.0)).xyz);
if (aWindWeight > 0.001 && uWindStrength > 0.001) {
  vec4 fWorld = vec4(transformed, 1.0);
  #ifdef USE_INSTANCING
    fWorld = instanceMatrix * fWorld;
  #endif
  fWorld = modelMatrix * fWorld;
  float gustA = sin(uFoliageTime * 1.65 + fWorld.x * 0.045 + fWorld.z * 0.032);
  float gustB = cos(uFoliageTime * 2.75 + fWorld.x * 0.11 - fWorld.z * 0.085);
  float sway = (gustA * 0.68 + gustB * 0.32) * aWindWeight * uWindStrength;
  float crossSway = sin(uFoliageTime * 1.3 + fWorld.z * 0.06) * aWindWeight * uWindStrength * 0.45;
  transformed.x += sway;
  transformed.z += crossSway;
}
`;

const FOLIAGE_FRAGMENT_PARS = `
uniform float uTranslucency;
varying float vFoliageWind;
varying vec3 vFoliageSunViewDir;
`;

const FOLIAGE_FRAGMENT_LIGHTS_END = `
if (vFoliageWind > 0.05 && uTranslucency > 0.001) {
  float backlit = pow(max(0.0, dot(geometryViewDir, -vFoliageSunViewDir)), 3.0);
  float wrapSun = max(0.0, dot(geometryNormal, vFoliageSunViewDir) * 0.5 + 0.5);
  vec3 sssTint = diffuseColor.rgb * vec3(1.35, 1.42, 0.72);
  reflectedLight.directDiffuse += sssTint * (backlit * 0.65 + wrapSun * 0.16) * vFoliageWind * uTranslucency;
}
`;

/**
 * Patch a Three.js `MeshStandardMaterial` with vertex-weighted wind sway (`aWindWeight`)
 * and warm sunlit backlit foliage subsurface translucency.
 */
export function patchFoliageShaderProgram(
  shader: PatchedFoliageProgram,
  uniforms: FoliageShaderUniforms,
): void {
  shader.uniforms.uFoliageTime = uniforms.uFoliageTime;
  shader.uniforms.uFoliageSunDir = uniforms.uFoliageSunDir;
  shader.uniforms.uWindStrength = uniforms.uWindStrength;
  shader.uniforms.uTranslucency = uniforms.uTranslucency;

  shader.vertexShader = shader.vertexShader
    .replace("#include <common>", `#include <common>\n${FOLIAGE_VERTEX_PARS}`)
    .replace("#include <begin_vertex>", `#include <begin_vertex>\n${FOLIAGE_VERTEX_BEGIN}`);

  shader.fragmentShader = shader.fragmentShader
    .replace("#include <common>", `#include <common>\n${FOLIAGE_FRAGMENT_PARS}`)
    .replace(
      "#include <lights_fragment_end>",
      `#include <lights_fragment_end>\n${FOLIAGE_FRAGMENT_LIGHTS_END}`,
    );
}

export interface FoliageMaterialBundle {
  readonly material: THREE.MeshStandardMaterial;
  readonly uniforms: FoliageShaderUniforms;
}

export interface FoliageMaterialOptions {
  readonly roughness?: number;
  readonly metalness?: number;
  readonly windStrength?: number;
  readonly translucency?: number;
  readonly doubleSided?: boolean;
}

/** Create a vertex-colored PBR foliage material with organic wind sway and backlit translucency. */
export function createFoliageMaterial(options: FoliageMaterialOptions = {}): FoliageMaterialBundle {
  const uniforms: FoliageShaderUniforms = {
    uFoliageTime: { value: 0 },
    uFoliageSunDir: { value: new THREE.Vector3(-0.92, 0.76, 0.62).normalize() },
    uWindStrength: { value: options.windStrength ?? 0.55 },
    uTranslucency: { value: options.translucency ?? 0.65 },
  };

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: options.roughness ?? 0.82,
    metalness: options.metalness ?? 0.02,
    side: options.doubleSided ? THREE.DoubleSide : THREE.FrontSide,
  });

  material.customProgramCacheKey = () =>
    options.doubleSided ? "earthy-foliage-pbr-ds-v1" : "earthy-foliage-pbr-v1";
  material.onBeforeCompile = (shader) => {
    patchFoliageShaderProgram(shader, uniforms);
  };

  return { material, uniforms };
}
