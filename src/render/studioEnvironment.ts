import * as THREE from "three";

export interface WorldDimensions {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
}

const BACKDROP_HEX = 0x1a2230;
const GROUND_HEX = 0x242e3e;
const KEY_SUN_HEX = 0xfff3de;
const SKY_FILL_HEX = 0xc4ddf8;
const GROUND_BOUNCE_HEX = 0x66503e;
const RIM_LIGHT_HEX = 0x94bce8;

/**
 * Owns the grounded matte studio floor, atmospheric fog, and three-point directional sunlight
 * rig for the 3D voxel diorama, scaling cleanly to any world dimensions and disposing its own
 * GPU resources.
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
  private disposed = false;

  constructor(scene: THREE.Scene, shadowMapSize: number) {
    this.scene = scene;
    scene.background = new THREE.Color(BACKDROP_HEX);
    this.fog = new THREE.Fog(BACKDROP_HEX, 180, 440);
    scene.fog = this.fog;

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

    // Three-point sculptural sunlight rig: warm cross-key sun, daylight sky/soil hemisphere, cool rim.
    this.hemiLight = new THREE.HemisphereLight(SKY_FILL_HEX, GROUND_BOUNCE_HEX, 0.88);
    scene.add(this.hemiLight);

    this.keyLight = new THREE.DirectionalLight(KEY_SUN_HEX, 2.45);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(shadowMapSize, shadowMapSize);
    this.keyLight.shadow.bias = -0.0004;
    this.keyLight.shadow.normalBias = 0.045;
    this.keyLight.shadow.radius = 2.5;
    scene.add(this.keyLight);
    scene.add(this.keyLight.target);

    this.rimLight = new THREE.DirectionalLight(RIM_LIGHT_HEX, 0.46);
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

    // Cross-lit from front-left-high relative to the front-right hero camera so strata walls
    // and craters catch strong directional relief and cast grounded shadows to the back-right.
    this.keyLight.position.set(cx - span * 0.65, cy + span * 1.18, cz + span * 0.72);
    this.keyLight.target.position.set(cx, cy * 0.8, cz);
    this.keyLight.target.updateMatrixWorld();

    const halfExtent = span * 0.88;
    const shadowCam = this.keyLight.shadow.camera;
    shadowCam.left = -halfExtent;
    shadowCam.right = halfExtent;
    shadowCam.top = halfExtent;
    shadowCam.bottom = -halfExtent;
    shadowCam.near = span * 0.12;
    shadowCam.far = span * 3.8;
    shadowCam.updateProjectionMatrix();

    this.rimLight.position.set(cx + span * 0.85, cy + span * 0.55, cz - span * 0.8);
    this.rimLight.target.position.set(cx, cy, cz);
    this.rimLight.target.updateMatrixWorld();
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

    this.scene.fog = null;
  }
}
