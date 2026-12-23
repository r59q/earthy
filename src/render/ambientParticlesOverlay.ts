import * as THREE from "three";
import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import type { LightingPresetId } from "./studioEnvironment.ts";
import type { Vec3Like, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const PARTICLE_COUNT = 220;
const BOX_SPAN = 220;
const BOX_HEIGHT = 110;
const COMPACT_WORLD_SPAN = 180;

function seededRand(index: number, salt: number): number {
  let h = (Math.imul(index + 1, 374761393) ^ Math.imul(salt, 668265263)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 0xffffffff;
}

/**
 * Zero-upload GPU ambient atmosphere overlay rendering sunlit floating dust motes in earthy
 * biomes and softly drifting snow flurries when near snowy terrain, seamlessly wrapped around
 * the active camera.
 */
export class AmbientParticlesOverlay implements VoxelSceneOverlay {
  readonly points: THREE.Points;
  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.ShaderMaterial;
  private readonly uniforms: {
    readonly uTime: { value: number };
    readonly uCenter: { value: THREE.Vector3 };
    readonly uSnowBlend: { value: number };
    readonly uMoteColor: { value: THREE.Vector3 };
    readonly uBoxSize: { value: THREE.Vector3 };
  };
  private camera: THREE.PerspectiveCamera | null = null;
  private snowBlend = 0;
  private disposed = false;

  constructor() {
    const positions = new Float32Array(PARTICLE_COUNT * 3);
    const seeds = new Float32Array(PARTICLE_COUNT * 2);

    for (let i = 0; i < PARTICLE_COUNT; i += 1) {
      positions[i * 3] = seededRand(i, 1) * BOX_SPAN;
      positions[i * 3 + 1] = seededRand(i, 2) * BOX_HEIGHT;
      positions[i * 3 + 2] = seededRand(i, 3) * BOX_SPAN;
      seeds[i * 2] = 0.65 + seededRand(i, 4) * 0.95; // size & speed scale
      seeds[i * 2 + 1] = seededRand(i, 5) * Math.PI * 2; // phase
    }

    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    this.geometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 2));

    this.uniforms = {
      uTime: { value: 0 },
      uCenter: { value: new THREE.Vector3(0, 40, 0) },
      uSnowBlend: { value: 0 },
      uMoteColor: { value: new THREE.Vector3(1.0, 0.92, 0.78) },
      uBoxSize: { value: new THREE.Vector3(BOX_SPAN, BOX_HEIGHT, BOX_SPAN) },
    };

    this.material = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: this.uniforms as unknown as Record<string, THREE.IUniform>,
      vertexShader: `
        attribute vec2 aSeed;
        uniform float uTime;
        uniform vec3 uCenter;
        uniform float uSnowBlend;
        uniform vec3 uBoxSize;
        varying float vAlpha;
        varying float vSnow;

        void main() {
          float scale = aSeed.x;
          float phase = aSeed.y;
          vSnow = uSnowBlend;

          // Gentle wind drift for dust motes, steadier downward float for snow flurries.
          vec3 drift = vec3(
            uTime * mix(2.2, 4.8, uSnowBlend) * scale + sin(uTime * 0.7 + phase) * 3.5,
            -uTime * mix(0.35, 9.5, uSnowBlend) * scale + cos(uTime * 0.5 + phase) * 1.4,
            uTime * mix(1.4, 2.2, uSnowBlend) * scale + cos(uTime * 0.65 + phase) * 3.0
          );

          vec3 wrapped = mod(position + drift - uCenter + uBoxSize * 0.5, uBoxSize) - uBoxSize * 0.5;
          vec3 worldPos = uCenter + wrapped;
          vec4 mvPosition = modelViewMatrix * vec4(worldPos, 1.0);
          float dist = max(1.0, -mvPosition.z);

          // Soft fade near box edges and camera near plane.
          vec3 edgeDist = 1.0 - abs(wrapped) / (uBoxSize * 0.5);
          float boxFade = smoothstep(0.0, 0.25, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));
          float nearFade = smoothstep(10.0, 30.0, dist);
          vAlpha = boxFade * nearFade * mix(0.14, 0.48, uSnowBlend);

          float basePx = mix(1.8, 3.6, uSnowBlend) * scale;
          gl_PointSize = clamp(basePx * (120.0 / dist), 1.0, 4.5);
          gl_Position = projectionMatrix * mvPosition;
        }
      `,
      fragmentShader: `
        uniform vec3 uMoteColor;
        varying float vAlpha;
        varying float vSnow;

        void main() {
          vec2 c = gl_PointCoord * 2.0 - 1.0;
          float r = dot(c, c);
          if (r > 1.0) discard;
          float soft = pow(1.0 - r, 2.2);
          vec3 col = mix(uMoteColor, vec3(0.95, 0.98, 1.0), vSnow);
          gl_FragColor = vec4(col, soft * vAlpha);
        }
      `,
    });

    this.points = new THREE.Points(this.geometry, this.material);
    this.points.name = "ambient-atmosphere-particles";
    this.points.frustumCulled = false;
    this.points.renderOrder = 3;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    this.camera = context.camera;
    if (this.points.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.points);
    }
  }

  setLightingPreset(preset: LightingPresetId, _sunDir: Vec3Like): void {
    if (preset === "golden") {
      this.uniforms.uMoteColor.value.set(1.05, 0.82, 0.56);
    } else if (preset === "alpine") {
      this.uniforms.uMoteColor.value.set(0.92, 0.96, 1.02);
    } else {
      this.uniforms.uMoteColor.value.set(1.0, 0.93, 0.8);
    }
  }

  update(world: VoxelWorld, _alpha = 1, elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    this.uniforms.uTime.value = elapsedSeconds;
    const cx = this.camera ? this.camera.position.x : world.width * 0.5;
    const cy = this.camera ? this.camera.position.y : world.height * 0.5;
    const cz = this.camera ? this.camera.position.z : world.depth * 0.5;
    this.uniforms.uCenter.value.set(cx, Math.max(20, cy), cz);

    // Smoothly transition into snow flurries when over snowy/icy biomes.
    const ix = Math.max(0, Math.min(world.width - 1, Math.floor(cx)));
    const iz = Math.max(0, Math.min(world.depth - 1, Math.floor(cz)));
    const sy = world.getSurfaceY(ix, iz);
    const mat = sy >= 0 ? world.get(ix, sy, iz) : MaterialId.Empty;
    const targetSnow =
      mat === MaterialId.Snow || mat === MaterialId.PackedSnow || mat === MaterialId.Ice ? 1 : 0;
    this.snowBlend += (targetSnow - this.snowBlend) * 0.04;
    this.uniforms.uSnowBlend.value = this.snowBlend;

    // Keep compact studio sandboxes crisp unless snowy flurries are active.
    const isCompact = Math.max(world.width, world.depth) <= COMPACT_WORLD_SPAN;
    this.points.visible = !isCompact || targetSnow > 0 || this.snowBlend > 0.05;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.points.removeFromParent();
    this.geometry.dispose();
    this.material.dispose();
    this.camera = null;
  }
}
