import * as THREE from "three";

export interface TerrainShaderUniforms {
  readonly uTerrainDetailStrength: { value: number };
}

export interface PatchedShaderProgram {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, THREE.IUniform>;
}

const VERTEX_PARS_INJECTION = `
attribute float aRoughness;
varying vec3 vTerrainLocalPos;
varying vec3 vTerrainLocalNormal;
varying vec3 vTerrainNormalMat0;
varying vec3 vTerrainNormalMat1;
varying vec3 vTerrainNormalMat2;
varying float vTerrainRoughness;
`;

const VERTEX_BEGIN_INJECTION = `
vTerrainLocalPos = transformed;
vTerrainLocalNormal = normalize(objectNormal);
vTerrainNormalMat0 = normalMatrix[0];
vTerrainNormalMat1 = normalMatrix[1];
vTerrainNormalMat2 = normalMatrix[2];
vTerrainRoughness = aRoughness;
`;

const FRAGMENT_PARS_INJECTION = `
uniform float uTerrainDetailStrength;
varying vec3 vTerrainLocalPos;
varying vec3 vTerrainLocalNormal;
varying vec3 vTerrainNormalMat0;
varying vec3 vTerrainNormalMat1;
varying vec3 vTerrainNormalMat2;
varying float vTerrainRoughness;

float earthyHash31(vec3 p) {
  vec3 q = fract(p * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

float earthyNoise3D(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float n000 = earthyHash31(i);
  float n100 = earthyHash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = earthyHash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = earthyHash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = earthyHash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = earthyHash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = earthyHash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = earthyHash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, u.x);
  float nx10 = mix(n010, n110, u.x);
  float nx01 = mix(n001, n101, u.x);
  float nx11 = mix(n011, n111, u.x);
  float nxy0 = mix(nx00, nx10, u.y);
  float nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
}

// Evaluate 3D value noise and its exact analytical gradient (x = value, yzw = dN/dp) in one 8-hash lookup.
vec4 earthyNoise3DGrad(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  vec3 du = 6.0 * f * (1.0 - f);
  float a = earthyHash31(i);
  float b = earthyHash31(i + vec3(1.0, 0.0, 0.0));
  float c = earthyHash31(i + vec3(0.0, 1.0, 0.0));
  float d = earthyHash31(i + vec3(1.0, 1.0, 0.0));
  float e = earthyHash31(i + vec3(0.0, 0.0, 1.0));
  float f1 = earthyHash31(i + vec3(1.0, 0.0, 1.0));
  float g = earthyHash31(i + vec3(0.0, 1.0, 1.0));
  float h = earthyHash31(i + vec3(1.0, 1.0, 1.0));
  float k1 = b - a;
  float k2 = c - a;
  float k3 = e - a;
  float k4 = a - b - c + d;
  float k5 = a - c - e + g;
  float k6 = a - b - e + f1;
  float k7 = -a + b + c - d + e - f1 - g + h;
  float val = a + k1 * u.x + k2 * u.y + k3 * u.z + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x + k7 * u.x * u.y * u.z;
  vec3 grad = du * vec3(
    k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
    k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
    k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
  );
  return vec4(val, grad);
}
`;

const FRAGMENT_COLOR_INJECTION = `
float earthyViewDist = length(vViewPosition);
float earthyFadeBroad = 1.0 - smoothstep(260.0, 760.0, earthyViewDist);
float earthyFadeMed = 1.0 - smoothstep(140.0, 460.0, earthyViewDist);
float earthyFadeFine = 1.0 - smoothstep(46.0, 185.0, earthyViewDist);
float earthyRoughMask = smoothstep(0.24, 0.62, vTerrainRoughness);
float earthyDetail = uTerrainDetailStrength;
vec3 earthyFinePos = vTerrainLocalPos * 1.85;
float earthyNoiseBroad = (earthyDetail > 0.001 && earthyFadeBroad > 0.001)
  ? earthyNoise3D(vTerrainLocalPos * 0.065)
  : 0.5;
float earthyNoiseMed = (earthyDetail > 0.001 && earthyFadeMed > 0.001)
  ? earthyNoise3D(vTerrainLocalPos * 0.27)
  : 0.5;
vec4 earthyNoiseFineGrad = (earthyDetail > 0.001 && earthyFadeFine > 0.001)
  ? earthyNoise3DGrad(earthyFinePos)
  : vec4(0.5, 0.0, 0.0, 0.0);
float earthyNoiseFine = earthyNoiseFineGrad.x;
if (earthyDetail > 0.001) {
  float broadMod = (earthyNoiseBroad - 0.5) * 0.16 * earthyFadeBroad;
  float medMod = (earthyNoiseMed - 0.5) * 0.15 * earthyFadeMed;
  float fineMod = (earthyNoiseFine - 0.5) * 0.13 * earthyFadeFine * (0.28 + 0.72 * earthyRoughMask);
  float strata = earthyFadeMed > 0.001
    ? (earthyNoise3D(vec3(vTerrainLocalPos.x * 0.085, vTerrainLocalPos.y * 0.52, vTerrainLocalPos.z * 0.085)) - 0.5) * 0.09 * earthyFadeMed
    : 0.0;
  // Subtle slope contrast: steeper walls read slightly richer/deeper than sunlit flat crests.
  vec3 wnCol = normalize(vTerrainLocalNormal);
  float slopeDepth = (1.0 - abs(wnCol.y)) * 0.06;
  diffuseColor.rgb *= clamp(1.0 + (broadMod + medMod + fineMod + strata - slopeDepth) * earthyDetail, 0.72, 1.26);
}
`;

const FRAGMENT_ROUGHNESS_INJECTION = `
roughnessFactor = clamp(
  vTerrainRoughness + ((earthyNoiseMed - 0.5) * 0.12 + (earthyNoiseBroad - 0.5) * 0.08) * earthyDetail * earthyFadeMed,
  0.12,
  0.98
);
`;

const FRAGMENT_NORMAL_INJECTION = `
if (earthyDetail > 0.001 && earthyFadeFine > 0.001) {
  vec3 gradW = earthyNoiseFineGrad.yzw;
  // Add a secondary medium-scale analytical undulation normal so broad sunlit plains have tactile relief.
  vec3 gradM = earthyNoise3DGrad(vTerrainLocalPos * 0.42).yzw;
  vec3 combinedGrad = gradW * 0.78 + gradM * 0.52;
  vec3 wn = normalize(vTerrainLocalNormal);
  vec3 tangentGrad = combinedGrad - wn * dot(combinedGrad, wn);
  float bumpStrength = 0.145 * earthyDetail * earthyFadeFine * (0.14 + 0.86 * earthyRoughMask);
  vec3 viewGrad =
    vTerrainNormalMat0 * tangentGrad.x +
    vTerrainNormalMat1 * tangentGrad.y +
    vTerrainNormalMat2 * tangentGrad.z;
  normal = normalize(normal - viewGrad * bumpStrength);
}
`;

/**
 * Patch a Three.js `MeshStandardMaterial` shader program in place with per-vertex PBR roughness
 * (`aRoughness`) and distance-attenuated 3D procedural soil/stone/snow micro-grain and normal relief.
 */
export function patchTerrainShaderProgram(
  shader: PatchedShaderProgram,
  uniforms: TerrainShaderUniforms,
): void {
  shader.uniforms.uTerrainDetailStrength = uniforms.uTerrainDetailStrength;

  shader.vertexShader = shader.vertexShader
    .replace("#include <common>", `#include <common>\n${VERTEX_PARS_INJECTION}`)
    .replace("#include <begin_vertex>", `#include <begin_vertex>\n${VERTEX_BEGIN_INJECTION}`);

  shader.fragmentShader = shader.fragmentShader
    .replace("#include <common>", `#include <common>\n${FRAGMENT_PARS_INJECTION}`)
    .replace("#include <color_fragment>", `#include <color_fragment>\n${FRAGMENT_COLOR_INJECTION}`)
    .replace(
      "#include <roughnessmap_fragment>",
      `#include <roughnessmap_fragment>\n${FRAGMENT_ROUGHNESS_INJECTION}`,
    )
    .replace(
      "#include <normal_fragment_maps>",
      `#include <normal_fragment_maps>\n${FRAGMENT_NORMAL_INJECTION}`,
    );
}

export interface TerrainMaterialBundle {
  readonly material: THREE.MeshStandardMaterial;
  readonly uniforms: TerrainShaderUniforms;
}

/**
 * Create the shared terrain PBR material with per-vertex material roughness and toggleable
 * world-space procedural organic micro-detail (zero texture fetches, full Three.js shadow/fog PBR).
 */
export function createTerrainMaterial(initialDetailStrength = 1.0): TerrainMaterialBundle {
  const uniforms: TerrainShaderUniforms = {
    uTerrainDetailStrength: { value: initialDetailStrength },
  };

  const material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 1.0,
    metalness: 0.0,
  });

  material.customProgramCacheKey = () => "earthy-terrain-pbr-v1";
  material.onBeforeCompile = (shader) => {
    patchTerrainShaderProgram(shader, uniforms);
  };

  return { material, uniforms };
}
