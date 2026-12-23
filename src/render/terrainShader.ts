import * as THREE from "three";

export interface TerrainShaderUniforms {
  readonly uTerrainDetailStrength: { value: number };
  readonly uTerrainTime: { value: number };
  readonly uTerrainSunDir: { value: THREE.Vector3 };
  readonly uTerrainMistColor: { value: THREE.Vector3 };
  readonly uTerrainMistStrength: { value: number };
}

export interface PatchedShaderProgram {
  vertexShader: string;
  fragmentShader: string;
  uniforms: Record<string, THREE.IUniform>;
}

const VERTEX_PARS_INJECTION = `
attribute float aRoughness;
attribute vec4 aTerrainMeta;
uniform vec3 uTerrainSunDir;
varying vec3 vTerrainLocalPos;
varying vec3 vTerrainLocalNormal;
varying vec3 vTerrainSunViewDir;
varying float vTerrainRoughness;
varying vec4 vTerrainMeta;
`;

const VERTEX_BEGIN_INJECTION = `
vTerrainLocalPos = transformed;
vTerrainLocalNormal = normalize(objectNormal);
vTerrainSunViewDir = normalize((viewMatrix * vec4(normalize(uTerrainSunDir), 0.0)).xyz);
vTerrainRoughness = aRoughness;
vTerrainMeta = aTerrainMeta;
`;

const FRAGMENT_PARS_INJECTION = `
uniform float uTerrainDetailStrength;
uniform float uTerrainTime;
uniform vec3 uTerrainMistColor;
uniform float uTerrainMistStrength;
varying vec3 vTerrainLocalPos;
varying vec3 vTerrainLocalNormal;
varying vec3 vTerrainSunViewDir;
varying float vTerrainRoughness;
varying vec4 vTerrainMeta;

float earthyHash31(vec3 p) {
  vec3 q = fract(p * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

vec2 earthyHash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

vec3 earthyHash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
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

// Fast 2D cellular edge distance for rock fracture crevices and ice veins.
float earthyVoronoiEdge2D(vec2 p) {
  vec2 n = floor(p);
  vec2 f = fract(p);
  float md1 = 8.0;
  float md2 = 8.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 g = vec2(float(i), float(j));
      vec2 o = earthyHash22(n + g);
      vec2 r = g + o * 0.85 - f;
      float d = dot(r, r);
      if (d < md1) {
        md2 = md1;
        md1 = d;
      } else if (d < md2) {
        md2 = d;
      }
    }
  }
  return sqrt(md2) - sqrt(md1);
}
`;

const FRAGMENT_COLOR_INJECTION = `
float earthyViewDist = length(vViewPosition);
float earthyFadeBroad = 1.0 - smoothstep(260.0, 760.0, earthyViewDist);
float earthyFadeMed = 1.0 - smoothstep(140.0, 460.0, earthyViewDist);
float earthyFadeFine = 1.0 - smoothstep(46.0, 185.0, earthyViewDist);
float earthyRoughMask = smoothstep(0.24, 0.62, vTerrainRoughness);
float earthyDetail = uTerrainDetailStrength;
float earthyMatId = vTerrainMeta.x;
float earthyAo = clamp(vTerrainMeta.y, 0.15, 1.0);
float earthyWet = clamp(vTerrainMeta.z, 0.0, 1.0);
float earthySubmerged = clamp(vTerrainMeta.w, 0.0, 1.0);

vec3 wn = normalize(vTerrainLocalNormal);
float isSand = 0.0;
float isStone = 0.0;
float isClay = 0.0;
float isEarth = 0.0;
float isGrass = 0.0;
float isSnow = 0.0;
float isIce = 0.0;
float sandRipplePhase = 0.0;
float sandUpMask = 0.0;

float earthyNoiseBroad = 0.5;
vec4 earthyNoiseMedGrad = vec4(0.5, 0.0, 0.0, 0.0);
vec4 earthyNoiseFineGrad = vec4(0.5, 0.0, 0.0, 0.0);
float earthyNoiseMed = 0.5;

if (earthyDetail > 0.001 && earthyFadeBroad > 0.001) {
  // Smooth material class weights (compatible with both integer IDs and blended soil edges).
  isSand = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 1.0));
  isStone = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 3.0));
  isClay = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 4.0));
  isEarth = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 5.0));
  isGrass = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 6.0));
  isSnow = 1.0 - smoothstep(0.35, 1.35, abs(earthyMatId - 7.5));
  isIce = 1.0 - smoothstep(0.35, 0.85, abs(earthyMatId - 9.0));

  earthyNoiseBroad = earthyNoise3D(vTerrainLocalPos * 0.065);
  if (earthyFadeMed > 0.001) {
    // Share a single analytical medium-scale 3D noise for both color/roughness and relief normals.
    earthyNoiseMedGrad = earthyNoise3DGrad(vTerrainLocalPos * 0.34);
    earthyNoiseMed = earthyNoiseMedGrad.x;
  }
  if (earthyFadeFine > 0.001) {
    earthyNoiseFineGrad = earthyNoise3DGrad(vTerrainLocalPos * 1.85);
  }
  float earthyNoiseFine = earthyNoiseFineGrad.x;

  float broadMod = (earthyNoiseBroad - 0.5) * 0.16 * earthyFadeBroad;
  float medMod = (earthyNoiseMed - 0.5) * 0.15 * earthyFadeMed;
  float fineMod = (earthyNoiseFine - 0.5) * 0.13 * earthyFadeFine * (0.28 + 0.72 * earthyRoughMask);
  float slopeWall = 1.0 - abs(wn.y);
  float strata = (earthyFadeMed > 0.001 && (slopeWall > 0.06 || isStone > 0.01))
    ? (earthyNoise3D(vec3(vTerrainLocalPos.x * 0.085, vTerrainLocalPos.y * 0.52, vTerrainLocalPos.z * 0.085)) - 0.5) * (0.09 + 0.09 * isStone) * earthyFadeMed
    : 0.0;
  float slopeDepth = slopeWall * 0.06;
  diffuseColor.rgb *= clamp(1.0 + (broadMod + medMod + fineMod + strata - slopeDepth) * earthyDetail, 0.72, 1.26);

  // Grass: lush meadow/clover hue shifts and warm sunlit blade crests.
  if (isGrass > 0.02 && earthyFadeMed > 0.01) {
    vec3 warmMeadow = vec3(1.07, 1.04, 0.86);
    vec3 coolClover = vec3(0.88, 1.05, 0.94);
    vec3 grassTint = mix(coolClover, warmMeadow, smoothstep(0.28, 0.72, earthyNoiseBroad));
    diffuseColor.rgb *= mix(vec3(1.0), grassTint, isGrass * earthyFadeMed * 0.55);
  }

  // Stone: cellular fracture crevices and subtle upward-facing lichen/moss dusting.
  if (isStone > 0.01 && earthyFadeFine > 0.01) {
    vec2 rockUv = abs(wn.y) > 0.6 ? vTerrainLocalPos.xz * 0.22 : vec2(vTerrainLocalPos.x + vTerrainLocalPos.z, vTerrainLocalPos.y) * 0.22;
    float crackEdge = earthyVoronoiEdge2D(rockUv);
    float crackDark = smoothstep(0.0, 0.14, crackEdge);
    diffuseColor.rgb *= mix(1.0, 0.76 + 0.24 * crackDark, isStone * earthyFadeFine * 0.65);
    float mossMask = smoothstep(0.65, 0.95, wn.y) * smoothstep(0.55, 0.82, earthyNoiseBroad) * isStone * earthyFadeMed;
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.11, 0.17, 0.07), mossMask * 0.35);
  }

  // Sand: wind-sculpted ripple shading (phase & slope mask reused in normal perturbation).
  if (isSand > 0.02 && earthyFadeFine > 0.001) {
    sandRipplePhase = vTerrainLocalPos.x * 1.15 + vTerrainLocalPos.z * 0.52 + earthyNoiseMed * 3.4;
    sandUpMask = smoothstep(0.45, 0.9, wn.y);
    float rippleShade = sin(sandRipplePhase) * 0.055 * sandUpMask;
    diffuseColor.rgb *= 1.0 + rippleShade * isSand * earthyFadeFine;
  }

  // Snow & Packed Snow: cool cyan-blue subsurface scattering in concave AO shadows.
  if (isSnow > 0.02) {
    float shadowPocket = clamp(1.0 - earthyAo, 0.0, 1.0);
    vec3 coolSubsurface = vec3(0.74, 0.88, 1.06);
    diffuseColor.rgb *= mix(vec3(1.0), coolSubsurface, isSnow * shadowPocket * 0.52);
  }

  // Ice: internal crystalline fracture veins and deep glacial cyan tint.
  if (isIce > 0.01 && earthyFadeFine > 0.01) {
    float iceCrack = 1.0 - smoothstep(0.0, 0.09, earthyVoronoiEdge2D(vTerrainLocalPos.xz * 0.3 + vTerrainLocalPos.y * 0.15));
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.75, 0.93, 1.0), iceCrack * isIce * earthyFadeFine * 0.42);
  }

  // Earth & Clay: slightly richer dark damp tint on steeper freshly excavated walls.
  float isSoil = max(isEarth, isClay);
  if (isSoil > 0.02) {
    float freshWall = smoothstep(0.2, 0.75, slopeWall);
    diffuseColor.rgb *= mix(1.0, 0.9, freshWall * isSoil * 0.45);
  }
}

// Shoreline wetness darkening near Water voxels.
if (earthyWet > 0.01) {
  diffuseColor.rgb *= mix(1.0, 0.62, earthyWet);
}

// Animated dual-layer underwater caustics projected onto submerged opaque terrain.
if (earthySubmerged > 0.01 && earthyFadeMed > 0.01) {
  vec2 cUvA = vTerrainLocalPos.xz * 0.24 + vec2(uTerrainTime * 0.16, uTerrainTime * 0.11);
  vec2 cUvB = vTerrainLocalPos.xz * 0.31 + vec2(-uTerrainTime * 0.13, uTerrainTime * 0.17);
  float cA = sin(cUvA.x * 4.5 + sin(cUvA.y * 3.8)) * cos(cUvA.y * 4.1 - cos(cUvA.x * 3.2));
  float cB = cos(cUvB.x * 3.9 - sin(cUvB.y * 4.4)) * sin(cUvB.y * 3.6 + cos(cUvB.x * 4.0));
  float caustic = smoothstep(0.28, 0.92, (cA * 0.5 + cB * 0.5) * 0.5 + 0.5);
  float upMask = smoothstep(0.15, 0.75, wn.y);
  diffuseColor.rgb += vec3(0.14, 0.28, 0.34) * caustic * upMask * earthySubmerged * earthyFadeMed;
}
`;

const FRAGMENT_ROUGHNESS_INJECTION = `
{
  float baseR = vTerrainRoughness + ((earthyNoiseMed - 0.5) * 0.12 + (earthyNoiseBroad - 0.5) * 0.08) * earthyDetail * earthyFadeMed;
  // Wet shoreline sheen drops roughness significantly; freshly dug clay/earth walls carry faint moisture.
  float freshCutDamp = max(isEarth, isClay) * smoothstep(0.25, 0.8, 1.0 - abs(wn.y)) * 0.12;
  baseR -= freshCutDamp;
  baseR = mix(baseR, 0.14, earthyWet);
  roughnessFactor = clamp(baseR, 0.1, 0.98);
}
`;

const FRAGMENT_NORMAL_INJECTION = `
if (earthyDetail > 0.001 && earthyFadeFine > 0.001) {
  vec3 gradW = earthyNoiseFineGrad.yzw;
  // Reuse medium-scale analytical undulation gradient computed during color pass.
  vec3 gradM = earthyNoiseMedGrad.yzw;
  vec3 combinedGrad = gradW * 0.78 + gradM * 0.62;

  // Sand directional wind-ripple micro-normal perturbation (reusing phase & slope mask).
  if (isSand > 0.02) {
    float rippleSlope = cos(sandRipplePhase) * 0.85 * isSand * sandUpMask;
    combinedGrad += vec3(rippleSlope * 1.15, 0.0, rippleSlope * 0.52);
  }

  vec3 tangentGrad = combinedGrad - wn * dot(combinedGrad, wn);
  float bumpStrength = (0.145 + 0.045 * isStone + 0.03 * isGrass) * earthyDetail * earthyFadeFine * (0.14 + 0.86 * earthyRoughMask);
  // Terrain chunks sit at identity model transform, so mat3(viewMatrix) maps directly to view space.
  vec3 viewGrad = mat3(viewMatrix) * tangentGrad;
  normal = normalize(normal - viewGrad * bumpStrength);
}
`;

const FRAGMENT_LIGHTS_END_INJECTION = `
{
  // Attenuate indirect IBL specular inside deep crevices/ruts using separate baked AO.
  float specAo = mix(0.25, 1.0, earthyAo * earthyAo);
  reflectedLight.indirectSpecular *= specAo;

  // View-dependent crystalline snow & quartz sand micro-sparkle glints.
  float sparkleMat = max(isSnow, isSand * 0.45);
  if (sparkleMat > 0.02 && earthyFadeFine > 0.05) {
    vec3 halfVec = normalize(geometryViewDir + vTerrainSunViewDir);
    vec3 cell = floor(vTerrainLocalPos * 3.8);
    vec3 randN = normalize(earthyHash33(cell) * 2.0 - 1.0);
    float glint = pow(max(0.0, dot(normalize(geometryNormal + randN * 0.65), halfVec)), 96.0);
    float mask = step(0.84, earthyHash31(cell + vec3(7.1, 3.3, 1.9)));
    reflectedLight.directSpecular += vec3(1.15, 1.22, 1.32) * glint * mask * sparkleMat * earthyFadeFine * 0.9;
  }

  // Glacial Fresnel sky-sheen on exposed Ice.
  if (isIce > 0.02) {
    float ndv = clamp(dot(geometryNormal, geometryViewDir), 0.0, 1.0);
    float iceFresnel = pow(1.0 - ndv, 3.5);
    reflectedLight.indirectSpecular += vec3(0.28, 0.52, 0.72) * iceFresnel * isIce * specAo * 0.55;
  }
}
`;

const FRAGMENT_FOG_INJECTION = `
if (uTerrainMistStrength > 0.001) {
  // Subtle low-elevation crater/valley aerial perspective haze.
  float distT = smoothstep(85.0, 520.0, earthyViewDist);
  float lowBand = 1.0 - smoothstep(14.0, 115.0, vTerrainLocalPos.y);
  float mistFactor = clamp(distT * lowBand * uTerrainMistStrength, 0.0, 0.38);
  gl_FragColor.rgb = mix(gl_FragColor.rgb, uTerrainMistColor, mistFactor);
}
`;

/**
 * Patch a Three.js `MeshStandardMaterial` shader program in place with per-vertex PBR roughness
 * (`aRoughness`), per-material procedural shading (`aTerrainMeta`), specular AO occlusion,
 * shoreline wetness, underwater caustics, snow/sand glints, and valley aerial mist.
 */
export function patchTerrainShaderProgram(
  shader: PatchedShaderProgram,
  uniforms: TerrainShaderUniforms,
): void {
  shader.uniforms.uTerrainDetailStrength = uniforms.uTerrainDetailStrength;
  shader.uniforms.uTerrainTime = uniforms.uTerrainTime;
  shader.uniforms.uTerrainSunDir = uniforms.uTerrainSunDir;
  shader.uniforms.uTerrainMistColor = uniforms.uTerrainMistColor;
  shader.uniforms.uTerrainMistStrength = uniforms.uTerrainMistStrength;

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
    )
    .replace(
      "#include <lights_fragment_end>",
      `#include <lights_fragment_end>\n${FRAGMENT_LIGHTS_END_INJECTION}`,
    )
    .replace("#include <fog_fragment>", `#include <fog_fragment>\n${FRAGMENT_FOG_INJECTION}`);
}

export interface TerrainMaterialBundle {
  readonly material: THREE.MeshStandardMaterial;
  readonly uniforms: TerrainShaderUniforms;
}

/**
 * Create the shared terrain PBR material with per-vertex roughness, per-material procedural
 * micro-detail, specular AO, shoreline wetness, caustics, and atmospheric valley mist.
 */
export function createTerrainMaterial(initialDetailStrength = 1.0): TerrainMaterialBundle {
  const uniforms: TerrainShaderUniforms = {
    uTerrainDetailStrength: { value: initialDetailStrength },
    uTerrainTime: { value: 0 },
    uTerrainSunDir: { value: new THREE.Vector3(-0.92, 0.76, 0.62).normalize() },
    uTerrainMistColor: { value: new THREE.Vector3(0.58, 0.71, 0.84) },
    uTerrainMistStrength: { value: 0.24 },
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
