import * as THREE from "three";
import type { WorldDimensions } from "../sim/voxelTypes.ts";

const BACKDROP_HEX = 0x182130;
const GROUND_HEX = 0x202a3a;
const KEY_SUN_HEX = 0xffeed0;
const SKY_FILL_HEX = 0x8eb8e8;
const GROUND_BOUNCE_HEX = 0x3b2d23;
const RIM_LIGHT_HEX = 0x8bc0ff;

const KEY_OFFSET_X = -0.92;
const KEY_OFFSET_Y = 0.76;
const KEY_OFFSET_Z = 0.62;

const MAX_STATIC_SHADOW_SPAN = 180;
const FOLLOW_SHADOW_HALF_EXTENT = 160;
const FOLLOW_SHADOW_SNAP_STEP = 4;

/**
 * Bake a lightweight procedural studio sky-dome PMREM environment texture (warm sun highlight,
 * cool daylight sky, soft atmospheric horizon, and warm ground bounce) so glossy ice, water,
 * painted vehicles, and terrain micro-specular catch realistic reflections without external HDRs.
 */
function createProceduralStudioEnvironment(renderer: THREE.WebGLRenderer): THREE.WebGLRenderTarget {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x1f2d42);

  const domeGeo = new THREE.SphereGeometry(20, 16, 12);
  const domeMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float up = clamp(d.y, -1.0, 1.0);
        vec3 zenith = vec3(0.24, 0.42, 0.72);
        vec3 horizon = vec3(0.56, 0.68, 0.82);
        vec3 ground = vec3(0.14, 0.12, 0.11);
        vec3 col = up >= 0.0
          ? mix(horizon, zenith, pow(up, 0.65))
          : mix(horizon * 0.45, ground, pow(-up, 0.5));
        vec3 sunDir = normalize(vec3(-0.92, 0.76, 0.62));
        float sunDot = max(0.0, dot(d, sunDir));
        col += vec3(1.8, 1.5, 1.1) * pow(sunDot, 24.0);
        col += vec3(0.45, 0.36, 0.26) * pow(sunDot, 4.0);
        vec3 rimDir = normalize(vec3(0.94, 0.42, -0.82));
        col += vec3(0.28, 0.42, 0.65) * pow(max(0.0, dot(d, rimDir)), 8.0);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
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
 * Owns the grounded matte studio floor, atmospheric fog, procedural studio IBL environment,
 * and three-point directional sunlight rig for the 3D voxel diorama, scaling cleanly to any
 * world dimensions and disposing its own GPU resources.
 */
export class StudioEnvironment {
  private readonly scene: THREE.Scene;
  private readonly fog: THREE.Fog;
  private readonly groundGeometry: THREE.PlaneGeometry;
  private readonly groundMaterial: THREE.MeshStandardMaterial;
  private readonly groundMesh: THREE.Mesh;
  private readonly hemiLight: THREE.HemisphereLight;
  private readonly keyLight: THREE.DirectionalLight;
  private readonly rimLight: THREE.DirectionalLight;
  private envRenderTarget: THREE.WebGLRenderTarget | null = null;
  private followShadows = false;
  private lastFocusX = Number.NaN;
  private lastFocusY = Number.NaN;
  private lastFocusZ = Number.NaN;
  private disposed = false;

  constructor(scene: THREE.Scene, shadowMapSize: number, webglRenderer?: THREE.WebGLRenderer) {
    this.scene = scene;
    scene.background = new THREE.Color(BACKDROP_HEX);
    this.fog = new THREE.Fog(BACKDROP_HEX, 180, 440);
    scene.fog = this.fog;

    if (webglRenderer) {
      this.envRenderTarget = createProceduralStudioEnvironment(webglRenderer);
      scene.environment = this.envRenderTarget.texture;
      scene.environmentIntensity = 0.42;
    }

    // Grounded matte studio floor catching directional shadows and dissolving into atmospheric fog.
    this.groundGeometry = new THREE.PlaneGeometry(1, 1);
    this.groundGeometry.rotateX(-Math.PI * 0.5);
    this.groundMaterial = new THREE.MeshStandardMaterial({
      color: GROUND_HEX,
      roughness: 0.96,
      metalness: 0.0,
    });
    this.groundMesh = new THREE.Mesh(this.groundGeometry, this.groundMaterial);
    this.groundMesh.name = "studio-ground";
    this.groundMesh.receiveShadow = true;
    this.groundMesh.castShadow = false;
    scene.add(this.groundMesh);

    // Sculptural three-point raking sunlight rig: warm 34° cross-key sun, restrained cool sky /
    // warm earth hemisphere fill for rich shadow depth, and crisp cool rim separation.
    this.hemiLight = new THREE.HemisphereLight(SKY_FILL_HEX, GROUND_BOUNCE_HEX, 0.5);
    scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(KEY_SUN_HEX, 3.15);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    this.keyLight.shadow.bias = -0.0004;
    this.keyLight.shadow.normalBias = 0.05;
    this.keyLight.shadow.radius = 2.4;
    scene.add(this.keyLight);
    scene.add(this.keyLight.target);

    this.rimLight = new THREE.DirectionalLight(RIM_LIGHT_HEX, 0.82);
    scene.add(this.rimLight);
    scene.add(this.rimLight.target);
  }

  fitToWorld(world: WorldDimensions): void {
    if (this.disposed) {
      return;
    }
    const cx = world.width * 0.5;
    const cy = world.height * 0.28;
    const cz = world.depth * 0.5;
    const span = Math.max(world.width, world.depth, world.height);

    this.fog.near = span * 2.4;
    this.fog.far = span * 6.2;

    const floorSpan = span * 14;
    this.groundMesh.position.set(cx, -0.02, cz);
    this.groundMesh.scale.set(floorSpan, 1, floorSpan);

    this.followShadows = span > MAX_STATIC_SHADOW_SPAN;
    this.lastFocusX = Number.NaN;
    this.lastFocusY = Number.NaN;
    this.lastFocusZ = Number.NaN;

    const shadowCam = this.keyLight.shadow.camera;
    if (this.followShadows) {
      // Keep a tight, high-texel-density shadow frustum around the active view/vehicle on large courses.
      shadowCam.left = -FOLLOW_SHADOW_HALF_EXTENT;
      shadowCam.right = FOLLOW_SHADOW_HALF_EXTENT;
      shadowCam.top = FOLLOW_SHADOW_HALF_EXTENT;
      shadowCam.bottom = -FOLLOW_SHADOW_HALF_EXTENT;
      shadowCam.near = 16;
      shadowCam.far = FOLLOW_SHADOW_HALF_EXTENT * 4.5;
      shadowCam.updateProjectionMatrix();
      this.updateShadowFocus(cx, cy, cz);
    } else {
      // Cross-lit from front-left at a sculptural 34° raking angle so hills, ruts, craters,
      // and strata catch crisp sunlit crests and deep grounded shadows to the back-right.
      this.keyLight.position.set(
        cx + span * KEY_OFFSET_X,
        cy + span * KEY_OFFSET_Y,
        cz + span * KEY_OFFSET_Z,
      );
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

    this.rimLight.position.set(cx + span * 0.94, cy + span * 0.42, cz - span * 0.82);
    this.rimLight.target.position.set(cx, cy, cz);
    this.rimLight.target.updateMatrixWorld();
  }

  /** Recenter the dynamic shadow frustum near the active camera target on large worlds (texel-snapped). */
  updateShadowFocus(x: number, y: number, z: number): void {
    if (this.disposed || !this.followShadows) {
      return;
    }
    const sx = Math.round(x / FOLLOW_SHADOW_SNAP_STEP) * FOLLOW_SHADOW_SNAP_STEP;
    const sy = Math.round(y / FOLLOW_SHADOW_SNAP_STEP) * FOLLOW_SHADOW_SNAP_STEP;
    const sz = Math.round(z / FOLLOW_SHADOW_SNAP_STEP) * FOLLOW_SHADOW_SNAP_STEP;
    if (sx === this.lastFocusX && sy === this.lastFocusY && sz === this.lastFocusZ) {
      return;
    }
    this.lastFocusX = sx;
    this.lastFocusY = sy;
    this.lastFocusZ = sz;
    const dist = FOLLOW_SHADOW_HALF_EXTENT * 1.55;
    this.keyLight.position.set(
      sx + dist * KEY_OFFSET_X,
      sy + dist * KEY_OFFSET_Y,
      sz + dist * KEY_OFFSET_Z,
    );
    this.keyLight.target.position.set(sx, sy, sz);
    this.keyLight.target.updateMatrixWorld();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;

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

    if (this.envRenderTarget) {
      this.scene.environment = null;
      this.envRenderTarget.dispose();
      this.envRenderTarget = null;
    }

    this.scene.fog = null;
    this.scene.background = null;
  }
}
