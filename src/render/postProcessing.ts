import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import type { LightingPresetId } from "./studioEnvironment.ts";

export interface PostGradeParams {
  readonly vignetteStrength: number;
  readonly saturation: number;
  readonly contrast: number;
  readonly warmTint: readonly [number, number, number];
  readonly bloomStrength: number;
  readonly bloomThreshold: number;
}

export const POST_GRADE_BY_PRESET: Readonly<Record<LightingPresetId, PostGradeParams>> = {
  daylight: {
    vignetteStrength: 0.22,
    saturation: 1.06,
    contrast: 1.04,
    warmTint: [1.01, 1.0, 0.99],
    bloomStrength: 0.28,
    bloomThreshold: 1.62,
  },
  golden: {
    vignetteStrength: 0.28,
    saturation: 1.1,
    contrast: 1.06,
    warmTint: [1.04, 1.0, 0.95],
    bloomStrength: 0.34,
    bloomThreshold: 1.56,
  },
  alpine: {
    vignetteStrength: 0.2,
    saturation: 1.03,
    contrast: 1.05,
    warmTint: [0.98, 1.0, 1.03],
    bloomStrength: 0.26,
    bloomThreshold: 1.66,
  },
};

const EARTHY_GRADE_SHADER = {
  name: "EarthyFilmicGradeOutputShader",
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uVignetteStrength: { value: 0.22 },
    uSaturation: { value: 1.06 },
    uContrast: { value: 1.04 },
    uWarmTint: { value: new THREE.Vector3(1.01, 1.0, 0.99) },
    uDitherSeed: { value: 0.0 },
  },
  vertexShader: `
    varying vec2 vUv;
    void main() {
      vUv = uv;
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    uniform sampler2D tDiffuse;
    uniform float uVignetteStrength;
    uniform float uSaturation;
    uniform float uContrast;
    uniform vec3 uWarmTint;
    uniform float uDitherSeed;
    varying vec2 vUv;

    float earthyInterleavedNoise(vec2 p) {
      vec3 magic = vec3(0.06711056, 0.00583715, 52.9829189);
      return fract(magic.z * fract(dot(p, magic.xy)));
    }

    void main() {
      vec4 texel = texture2D(tDiffuse, vUv);
      vec3 col = texel.rgb;

      // Subtle preset color tint and luminance-preserving saturation boost (HDR linear space).
      col *= uWarmTint;
      float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
      col = mix(vec3(luma), col, uSaturation);

      // Gentle S-curve midtone contrast without crushing shadows or blowing out HDR emissives.
      vec3 pivot = vec3(0.18);
      col = max(vec3(0.0), pivot + (col - pivot) * uContrast);

      // Soft optical corner vignette.
      vec2 centered = vUv * 2.0 - 1.0;
      float distSq = dot(centered, centered);
      float vig = clamp(1.0 - distSq * uVignetteStrength * 0.48, 0.62, 1.0);
      col *= vig;

      // Fused ACESFilmic tone mapping + linear-to-sRGB output (eliminates separate OutputPass).
      // ShaderMaterial automatically prepends tonemapping_pars_fragment & colorspace_pars_fragment
      // and uploads renderer.toneMappingExposure when rendering to the default framebuffer.
      gl_FragColor = vec4(col, texel.a);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>

      // Subtle sub-LSB dither in display sRGB space to eliminate sky-dome & fog banding.
      float dither = (earthyInterleavedNoise(gl_FragCoord.xy + vec2(uDitherSeed * 17.0, 0.0)) - 0.5) / 255.0;
      gl_FragColor.rgb = clamp(gl_FragColor.rgb + dither, 0.0, 1.0);
    }
  `,
};

/**
 * Hardware-MSAA WebGL2 post-processing pipeline:
 * 1. HDR RenderPass into a single 4× MSAA HalfFloat render target
 * 2. Selective half-resolution HDR UnrealBloomPass (threshold > 1.0; toggleable via setBloomEnabled)
 * 3. Fused filmic grading, vignette, ACESFilmic tone mapping, sRGB output, and anti-banding dither
 */
export class PostProcessingPipeline {
  private readonly composer: EffectComposer;
  private readonly renderTarget: THREE.WebGLRenderTarget;
  private readonly auxRenderTarget: THREE.WebGLRenderTarget;
  private readonly renderPass: RenderPass;
  private readonly bloomPass: UnrealBloomPass;
  private readonly gradePass: ShaderPass;
  private currentWidth: number;
  private currentHeight: number;
  private currentDpr: number;
  private disposed = false;

  constructor(
    renderer: THREE.WebGLRenderer,
    scene: THREE.Scene,
    camera: THREE.Camera,
    width: number,
    height: number,
    dpr: number,
    preset: LightingPresetId = "daylight",
  ) {
    const safeW = Math.max(1, Math.round(width));
    const safeH = Math.max(1, Math.round(height));
    const safeDpr = Math.max(1, dpr);
    this.currentWidth = safeW;
    this.currentHeight = safeH;
    this.currentDpr = safeDpr;

    const physW = Math.max(1, Math.round(safeW * safeDpr));
    const physH = Math.max(1, Math.round(safeH * safeDpr));

    const maxSamples = renderer.capabilities.maxSamples ?? 0;
    const samples = maxSamples >= 4 ? 4 : maxSamples >= 2 ? 2 : 0;

    this.renderTarget = new THREE.WebGLRenderTarget(physW, physH, {
      type: THREE.HalfFloatType,
      samples,
    });
    this.renderTarget.texture.name = "EarthyPost.msaaHdr";

    this.composer = new EffectComposer(renderer, this.renderTarget);
    // Replace EffectComposer's cloned 4× MSAA renderTarget2 with a lightweight non-MSAA target
    // and pin readBuffer to the single MSAA+depth target: RenderPass and UnrealBloomPass write
    // directly into readBuffer (needsSwap = false), and the fused final pass renders straight to screen.
    this.composer.renderTarget2.dispose();
    this.auxRenderTarget = new THREE.WebGLRenderTarget(physW, physH, {
      type: THREE.HalfFloatType,
      samples: 0,
      depthBuffer: false,
      stencilBuffer: false,
    });
    this.auxRenderTarget.texture.name = "EarthyPost.aux";
    this.composer.renderTarget2 = this.auxRenderTarget;
    this.composer.readBuffer = this.renderTarget;
    this.composer.writeBuffer = this.auxRenderTarget;

    // Sync composer logical size cleanly without triggering dpr² intermediate FBO allocations.
    this.composer.setSize(safeW, safeH);
    if (Math.abs(renderer.getPixelRatio() - safeDpr) > 1e-4) {
      this.composer.setPixelRatio(safeDpr);
    }

    const bloomW = Math.max(1, Math.floor(safeW * 0.5));
    const bloomH = Math.max(1, Math.floor(safeH * 0.5));

    this.renderPass = new RenderPass(scene, camera);
    this.bloomPass = new UnrealBloomPass(new THREE.Vector2(bloomW, bloomH), 0.28, 0.42, 1.62);
    // Keep UnrealBloomPass consistently at half logical resolution whenever EffectComposer resizes passes.
    const origBloomSetSize = this.bloomPass.setSize.bind(this.bloomPass);
    this.bloomPass.setSize = (effectiveW: number, effectiveH: number) => {
      const logicalW = Math.max(1, Math.round(effectiveW / this.currentDpr));
      const logicalH = Math.max(1, Math.round(effectiveH / this.currentDpr));
      origBloomSetSize(
        Math.max(1, Math.floor(logicalW * 0.5)),
        Math.max(1, Math.floor(logicalH * 0.5)),
      );
    };

    this.gradePass = new ShaderPass(EARTHY_GRADE_SHADER);
    this.gradePass.needsSwap = false;

    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(this.gradePass);

    this.setLightingPreset(preset);
  }

  setLightingPreset(preset: LightingPresetId): void {
    if (this.disposed) {
      return;
    }
    const cfg = POST_GRADE_BY_PRESET[preset];
    this.bloomPass.strength = cfg.bloomStrength;
    this.bloomPass.threshold = cfg.bloomThreshold;

    const uniforms = this.gradePass.uniforms as Record<string, THREE.IUniform>;
    const uVig = uniforms.uVignetteStrength;
    const uSat = uniforms.uSaturation;
    const uCon = uniforms.uContrast;
    const uTint = uniforms.uWarmTint;
    if (uVig) uVig.value = cfg.vignetteStrength;
    if (uSat) uSat.value = cfg.saturation;
    if (uCon) uCon.value = cfg.contrast;
    if (uTint && uTint.value instanceof THREE.Vector3) {
      uTint.value.set(cfg.warmTint[0], cfg.warmTint[1], cfg.warmTint[2]);
    }
  }

  setPreset(preset: LightingPresetId): void {
    this.setLightingPreset(preset);
  }

  setBloomEnabled(enabled: boolean): void {
    if (this.disposed) {
      return;
    }
    this.bloomPass.enabled = enabled;
  }

  resize(width: number, height: number, dpr: number): void {
    if (this.disposed) {
      return;
    }
    const safeW = Math.max(1, Math.round(width));
    const safeH = Math.max(1, Math.round(height));
    const safeDpr = Math.max(1, dpr);
    if (
      safeW === this.currentWidth &&
      safeH === this.currentHeight &&
      safeDpr === this.currentDpr
    ) {
      return;
    }
    const dprChanged = Math.abs(safeDpr - this.currentDpr) > 1e-4;
    const sizeChanged = safeW !== this.currentWidth || safeH !== this.currentHeight;
    this.currentWidth = safeW;
    this.currentHeight = safeH;
    this.currentDpr = safeDpr;

    if (dprChanged) {
      this.composer.setPixelRatio(safeDpr);
    }
    if (sizeChanged || !dprChanged) {
      this.composer.setSize(safeW, safeH);
    }
  }

  render(elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    const uniforms = this.gradePass.uniforms as Record<string, THREE.IUniform>;
    const uSeed = uniforms.uDitherSeed;
    if (uSeed) {
      uSeed.value = elapsedSeconds % 64;
    }
    this.composer.render();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.bloomPass.dispose();
    this.gradePass.dispose();
    this.renderPass.dispose();
    this.composer.dispose();
    this.renderTarget.dispose();
    this.auxRenderTarget.dispose();
  }
}
