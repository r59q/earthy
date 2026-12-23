import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { OrbitCameraController } from "../game/cameraController.ts";
import { Buggy } from "../sim/buggy.ts";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { AmbientParticlesOverlay } from "./ambientParticlesOverlay.ts";
import { createFoliageMaterial, patchFoliageShaderProgram } from "./foliageShader.ts";
import { GroundCoverOverlay } from "./groundCoverOverlay.ts";
import { POST_GRADE_BY_PRESET } from "./postProcessing.ts";
import { SkidMarksOverlay } from "./skidMarksOverlay.ts";
import { LIGHTING_PRESET_ORDER, StudioEnvironment } from "./studioEnvironment.ts";
import { createTerrainMaterial, patchTerrainShaderProgram } from "./terrainShader.ts";
import {
  createCabGlassMaterial,
  createContactShadowMesh,
  createVehicleMaterial,
  dirtTintForMaterial,
  tagVehiclePbr,
  VEHICLE_PBR,
} from "./vehicleMaterial.ts";
import { createWaterNormalTexture } from "./voxelChunkGpuStore.ts";
import { createWaterMaterial, patchWaterShaderProgram } from "./waterShader.ts";

describe("Visual fidelity upgrades", () => {
  it("supports lighting presets, visible sky dome, and distant horizon vista on large worlds", () => {
    const scene = new THREE.Scene();
    const env = new StudioEnvironment(scene, 1024);

    expect(scene.getObjectByName("sky-dome")).toBeDefined();
    expect(env.getLightingPreset()).toBe("daylight");

    // Compact sandbox world omits distant horizon vista ring.
    env.fitToWorld({ width: 80, height: 64, depth: 80 });
    expect(scene.getObjectByName("horizon-vista")).toBeUndefined();

    // Large open world creates the distant mountain horizon vista ring.
    env.fitToWorld({ width: 1536, height: 224, depth: 1536 });
    expect(scene.getObjectByName("horizon-vista")).toBeDefined();

    // Switching presets updates sun direction and fog color cleanly.
    const daySun = env.getSunDirection(new THREE.Vector3());
    for (const preset of LIGHTING_PRESET_ORDER) {
      expect(POST_GRADE_BY_PRESET[preset]).toBeDefined();
    }
    env.setLightingPreset("golden");
    expect(env.getLightingPreset()).toBe("golden");
    const goldenSun = env.getSunDirection(new THREE.Vector3());
    expect(goldenSun.y).toBeLessThan(daySun.y);

    env.updateFrame(2.5, new THREE.Vector3(100, 50, 120));
    env.updateShadowFocus(120, 40, 130, 80);

    env.dispose();
    expect(scene.getObjectByName("sky-dome")).toBeUndefined();
    expect(scene.getObjectByName("horizon-vista")).toBeUndefined();
  });

  it("patches terrainShader with per-material detail, wetness, caustics, and AO specular occlusion", () => {
    const { material, uniforms } = createTerrainMaterial(1.0);
    const mockShader = {
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
      uniforms: {} as Record<string, THREE.IUniform>,
    };
    patchTerrainShaderProgram(mockShader, uniforms);

    expect(mockShader.vertexShader).toContain("attribute vec4 aTerrainMeta;");
    expect(mockShader.fragmentShader).toContain("earthyVoronoiEdge2D");
    expect(mockShader.fragmentShader).toContain("earthyWet");
    expect(mockShader.fragmentShader).toContain("earthySubmerged");
    expect(mockShader.fragmentShader).toContain("reflectedLight.indirectSpecular *= specAo;");
    material.dispose();
  });

  it("patches waterShader with dual-layer ripples, Fresnel opacity, foam, and sun glints", () => {
    const normalMap = createWaterNormalTexture(16);
    const { material, uniforms } = createWaterMaterial(normalMap);
    const mockShader = {
      vertexShader: THREE.ShaderLib.physical.vertexShader,
      fragmentShader: THREE.ShaderLib.physical.fragmentShader,
      uniforms: {} as Record<string, THREE.IUniform>,
    };
    patchWaterShaderProgram(mockShader, uniforms);

    expect(mockShader.uniforms.uWaterTime).toBe(uniforms.uWaterTime);
    expect(mockShader.vertexShader).toContain("vWaterBankProximity");
    expect(mockShader.fragmentShader).toContain("fresnel");
    expect(mockShader.fragmentShader).toContain("foamLine");
    expect(mockShader.fragmentShader).toContain("specGlint");
    material.dispose();
    normalMap.dispose();
  });

  it("patches foliageShader with wind sway and backlit subsurface translucency", () => {
    const { material, uniforms } = createFoliageMaterial({ doubleSided: true });
    const mockShader = {
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
      uniforms: {} as Record<string, THREE.IUniform>,
    };
    patchFoliageShaderProgram(mockShader, uniforms);

    expect(mockShader.vertexShader).toContain("attribute float aWindWeight;");
    expect(mockShader.fragmentShader).toContain("uTranslucency");
    expect(mockShader.fragmentShader).toContain("backlit");
    material.dispose();
  });

  it("tags vehicle PBR attributes, builds cab glass and contact shadows, and resolves dirt tints", () => {
    const box = tagVehiclePbr(new THREE.BoxGeometry(1, 1, 1), VEHICLE_PBR.CHROME);
    const pbr = box.getAttribute("aPbr");
    expect(pbr).toBeDefined();
    expect(pbr.itemSize).toBe(4);
    expect(pbr.getX(0)).toBeCloseTo(VEHICLE_PBR.CHROME.roughness, 4);
    expect(pbr.getY(0)).toBeCloseTo(VEHICLE_PBR.CHROME.metalness, 4);
    box.dispose();

    const bundle = createVehicleMaterial();
    expect(bundle.material.customProgramCacheKey()).toBe("earthy-vehicle-pbr-v1");
    bundle.material.dispose();

    const glass = createCabGlassMaterial();
    expect(glass.transparent).toBe(true);
    glass.dispose();

    const shadow = createContactShadowMesh(10, 8, 0.5);
    expect(shadow.mesh.name).toBe("contact-shadow");
    shadow.geometry.dispose();
    shadow.material.dispose();

    expect(dirtTintForMaterial(MaterialId.Earth)).not.toBeNull();
    expect(dirtTintForMaterial(MaterialId.Sand)).not.toBeNull();
    expect(dirtTintForMaterial(MaterialId.Snow)).not.toBeNull();
    expect(dirtTintForMaterial(MaterialId.Stone)).toBeNull();
  });

  it("scatters terrain-reactive instanced grass tufts & pebbles and clears them when terrain is excavated", () => {
    const world = new VoxelWorld(48, 16, 48, 42, 16);
    for (let z = 0; z < 48; z += 1) {
      for (let x = 0; x < 48; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
        world.set(x, 1, z, x < 32 ? MaterialId.Grass : MaterialId.Earth);
      }
    }

    const overlay = new GroundCoverOverlay();
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    const camera = new THREE.PerspectiveCamera();
    camera.position.set(24, 24, 24);
    scene.add(overlayRoot);

    overlay.attach({ scene, overlayRoot, camera });
    overlay.update(world, 1, 0.5);
    const initialGrass = overlay.grassCount;
    expect(initialGrass).toBeGreaterThan(20);
    expect(overlay.pebbleCount).toBeGreaterThan(0);

    // Excavating all Grass cells removes grass tufts cleanly on next terrain-mutation rescan.
    for (let z = 0; z < 48; z += 1) {
      for (let x = 0; x < 32; x += 1) {
        world.set(x, 1, z, MaterialId.Stone);
      }
    }
    world.step(1 / 60);
    overlay.update(world, 1, 1.0);
    expect(overlay.grassCount).toBe(0);

    overlay.dispose();
    expect(overlayRoot.children).toHaveLength(0);
  });

  it("stamps tire skidmarks and muddy tracked-out prints onto Stone surfaces and disposes cleanly", () => {
    const world = new VoxelWorld(128, 16, 64, 7, 16);
    for (let z = 0; z < 64; z += 1) {
      for (let x = 0; x < 128; x += 1) {
        world.set(x, 0, z, MaterialId.Stone);
        world.set(x, 1, z, x < 50 ? MaterialId.Earth : MaterialId.Stone);
      }
    }
    const buggy = new Buggy(world, { x: 40, y: 2, z: 32, heading: 0 });
    const overlay = new SkidMarksOverlay(() => [buggy]);
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    scene.add(overlayRoot);
    overlay.attach({ scene, overlayRoot, camera: new THREE.PerspectiveCamera() });

    // Drive from Earth onto Stone so muddy tires lay tracked-out prints onto the Stone road.
    for (let i = 0; i < 60; i += 1) {
      buggy.step({ throttle: 1, brake: 0, steer: 0 }, 1 / 60);
      overlay.update(world, 1, i / 60);
    }
    expect(overlay.stampCount).toBeGreaterThan(0);

    overlay.clear();
    expect(overlay.stampCount).toBe(0);
    overlay.dispose();
    expect(overlayRoot.children).toHaveLength(0);
  });

  it("updates ambient dust/snow particles cleanly and supports camera FOV, micro-shake, and terrain push-in", () => {
    const world = new VoxelWorld(48, 24, 48, 13, 16);
    for (let z = 0; z < 48; z += 1) {
      for (let x = 0; x < 48; x += 1) {
        world.set(x, 0, z, MaterialId.Snow);
      }
    }

    const particles = new AmbientParticlesOverlay();
    const scene = new THREE.Scene();
    const overlayRoot = new THREE.Group();
    const camera = new THREE.PerspectiveCamera();
    camera.position.set(24, 18, 24);
    scene.add(overlayRoot);

    particles.attach({ scene, overlayRoot, camera });
    particles.setLightingPreset("alpine", { x: -0.6, y: 0.7, z: 0.4 });
    particles.update(world, 1, 1.0);
    expect(overlayRoot.children).toContain(particles.points);
    particles.dispose();
    expect(overlayRoot.children).toHaveLength(0);

    // Camera juice: speed-reactive FOV, damped impulse shake, and terrain push-in.
    const camCtrl = new OrbitCameraController({ width: 80, height: 64, depth: 80 });
    const setCameraOrbit = vi.fn();
    camCtrl.setTargetFov(45);
    camCtrl.addImpulse(1.5);
    camCtrl.setTerrainHeightSampler(() => 60);
    expect(camCtrl.isAnimating).toBe(true);
    for (let i = 0; i < 20; i += 1) {
      camCtrl.update(1 / 60, { setCameraOrbit });
    }
    const lastCall = setCameraOrbit.mock.calls.at(-1);
    expect(lastCall).toBeDefined();
    // FOV smoothly moved toward 45° from 38°.
    expect(lastCall?.[4]).toBeGreaterThan(40);
    // Elevation lifted above the terrain floor at y=60.
    expect(lastCall?.[1]).toBeGreaterThan(0.4);
  });
});
