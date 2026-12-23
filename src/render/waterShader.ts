import * as THREE from "three";

export interface WaterShaderUniforms {
  readonly uWaterTime: { value: number };
  readonly uWaterSunDir: { value: THREE.Vector3 };
}

export interface PatchedWaterProgram {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, THREE.IUniform>;
}

const WATER_VERTEX_PARS = `
uniform float uWaterTime;
uniform vec3 uWaterSunDir;
varying vec3 vWaterWorldPos;
varying vec3 vWaterWorldNormal;
varying vec3 vWaterSunViewDir;
varying float vWaterBankProximity;
`;

const WATER_VERTEX_BEGIN = `
vec3 wPos = position;
vec3 wNorm = normalize(objectNormal);
float isTopFace = smoothstep(0.45, 0.85, wNorm.y);
// Subtle gentle surface wave undulation on exposed upward-facing water surfaces.
float waveA = sin(wPos.x * 0.42 + uWaterTime * 1.85 + wPos.z * 0.24);
float waveB = cos(wPos.z * 0.51 - uWaterTime * 1.45 + wPos.x * 0.19);
float waveAmp = (waveA * 0.55 + waveB * 0.45) * 0.055 * isTopFace;
transformed.y += waveAmp;
vWaterWorldPos = transformed;
vWaterWorldNormal = wNorm;
vWaterSunViewDir = normalize((viewMatrix * vec4(normalize(uWaterSunDir), 0.0)).xyz);
// Approximate bank proximity from vertex AO darkening baked into vertex colors.
#ifdef USE_COLOR
  float cLuma = dot(color.rgb, vec3(0.299, 0.587, 0.114));
  vWaterBankProximity = clamp((0.36 - cLuma) * 3.2, 0.0, 1.0);
#else
  vWaterBankProximity = 0.0;
#endif
`;

const WATER_FRAGMENT_PARS = `
uniform float uWaterTime;
varying vec3 vWaterWorldPos;
varying vec3 vWaterWorldNormal;
varying vec3 vWaterSunViewDir;
varying float vWaterBankProximity;

float waterHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float waterNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(waterHash(i), waterHash(i + vec2(1.0, 0.0)), u.x),
    mix(waterHash(i + vec2(0.0, 1.0)), waterHash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

// Analytical 2D value noise + gradient (x = value, yz = dN/dp) in 4 hashes instead of 12 finite-difference hashes.
vec3 waterNoiseGrad2D(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  vec2 du = 6.0 * f * (1.0 - f);
  float a = waterHash(i);
  float b = waterHash(i + vec2(1.0, 0.0));
  float c = waterHash(i + vec2(0.0, 1.0));
  float d = waterHash(i + vec2(1.0, 1.0));
  float k1 = b - a;
  float k2 = c - a;
  float k3 = a - b - c + d;
  float val = a + k1 * u.x + k2 * u.y + k3 * u.x * u.y;
  vec2 grad = du * vec2(k1 + k3 * u.y, k2 + k3 * u.x);
  return vec3(val, grad);
}
`;

const WATER_FRAGMENT_NORMAL_AND_COLOR = `
{
  // Dual-layer counter-scrolling analytical ripple normals (8 hashes/pixel vs 24 finite-difference).
  vec2 pA = vWaterWorldPos.xz * 0.34 + vec2(uWaterTime * 0.32, uWaterTime * 0.19);
  vec2 pB = vWaterWorldPos.xz * 0.62 + vec2(-uWaterTime * 0.24, uWaterTime * 0.29);
  vec2 gradA = waterNoiseGrad2D(pA).yz;
  vec2 gradB = waterNoiseGrad2D(pB).yz;
  vec2 grad = (gradA * 0.65 + gradB * 0.45) * 0.112;
  float topMask = smoothstep(0.35, 0.85, abs(vWaterWorldNormal.y));
  vec3 rippleViewGrad = mat3(viewMatrix) * vec3(grad.x, 0.0, grad.y);
  normal = normalize(normal + rippleViewGrad * 0.32 * topMask);

  vec3 viewDir = normalize(vViewPosition);
  float ndotv = clamp(abs(dot(normal, viewDir)), 0.0, 1.0);
  // Schlick Fresnel: clearer straight down, reflective & opaque at grazing angles.
  float fresnel = 0.04 + 0.96 * pow(1.0 - ndotv, 4.0);
  diffuseColor.a = clamp(mix(0.56, 0.94, fresnel) + vWaterBankProximity * 0.12, 0.48, 0.96);

  // Subtle animated shoreline foam shimmer along terrain bank contacts (skipped on open water).
  if (vWaterBankProximity > 0.01) {
    float foamNoise = waterNoise(vWaterWorldPos.xz * 1.1 + vec2(uWaterTime * 0.22, -uWaterTime * 0.18));
    float foamLine = smoothstep(0.42, 0.85, vWaterBankProximity * 0.72 + foamNoise * 0.45) * vWaterBankProximity;
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.86, 0.94, 0.98), clamp(foamLine * 0.58, 0.0, 0.65));
  }

  // Crisp turquoise shallow tint vs deeper marine absorption.
  diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.82, 1.06, 1.12), fresnel * 0.35);
}
`;

const WATER_FRAGMENT_LIGHTS_END = `
{
  // Crisp sun sparkle specular glints on ripple crests (reusing vertex sun view dir & geometry vectors).
  vec3 halfVec = normalize(vWaterSunViewDir + geometryViewDir);
  float specGlint = pow(max(0.0, dot(geometryNormal, halfVec)), 180.0);
  reflectedLight.directSpecular += vec3(1.4, 1.32, 1.18) * specGlint * 0.85;
}
`;

/**
 * Patch a Three.js `MeshPhysicalMaterial` shader program with dual-layer counter-scrolling
 * ripples, gentle vertex waves, Schlick Fresnel opacity, shoreline foam, and sun sparkle glints.
 */
export function patchWaterShaderProgram(
  shader: PatchedWaterProgram,
  uniforms: WaterShaderUniforms,
): void {
  shader.uniforms.uWaterTime = uniforms.uWaterTime;
  shader.uniforms.uWaterSunDir = uniforms.uWaterSunDir;

  shader.vertexShader = shader.vertexShader
    .replace("#include <common>", `#include <common>\n${WATER_VERTEX_PARS}`)
    .replace("#include <begin_vertex>", `#include <begin_vertex>\n${WATER_VERTEX_BEGIN}`);

  shader.fragmentShader = shader.fragmentShader
    .replace("#include <common>", `#include <common>\n${WATER_FRAGMENT_PARS}`)
    .replace(
      "#include <normal_fragment_maps>",
      `#include <normal_fragment_maps>\n${WATER_FRAGMENT_NORMAL_AND_COLOR}`,
    )
    .replace(
      "#include <lights_fragment_end>",
      `#include <lights_fragment_end>\n${WATER_FRAGMENT_LIGHTS_END}`,
    );
}

export interface WaterMaterialBundle {
  readonly material: THREE.MeshPhysicalMaterial;
  readonly uniforms: WaterShaderUniforms;
}

/** Create the shared translucent physical water material with custom procedural shader upgrades. */
export function createWaterMaterial(normalMap: THREE.DataTexture): WaterMaterialBundle {
  const uniforms: WaterShaderUniforms = {
    uWaterTime: { value: 0 },
    uWaterSunDir: { value: new THREE.Vector3(-0.92, 0.76, 0.62).normalize() },
  };

  // clearcoat: 0 strips Three.js's USE_CLEARCOAT second GGX BRDF + IBL lookup while
  // keeping ShaderLib.physical compatibility, Fresnel reflection, and crisp sun glints.
  const material = new THREE.MeshPhysicalMaterial({
    vertexColors: true,
    transparent: true,
    opacity: 0.74,
    roughness: 0.06,
    metalness: 0.04,
    clearcoat: 0,
    depthWrite: false,
    normalMap,
    normalScale: new THREE.Vector2(0.22, 0.22),
  });

  material.customProgramCacheKey = () => "earthy-water-pbr-v1";
  material.onBeforeCompile = (shader) => {
    patchWaterShaderProgram(shader, uniforms);
  };

  return { material, uniforms };
}
