import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { createTerrainMaterial, patchTerrainShaderProgram } from "./terrainShader.ts";

describe("terrainShader — PBR organic detail injection", () => {
  it("injects per-vertex roughness, world-space procedural grain, and micro-normal relief into Three.js standard shaders", () => {
    const { material, uniforms } = createTerrainMaterial(1.0);
    expect(material.vertexColors).toBe(true);
    expect(material.roughness).toBe(1.0);
    expect(material.customProgramCacheKey()).toBe("earthy-terrain-pbr-v1");
    expect(uniforms.uTerrainDetailStrength.value).toBe(1.0);

    const mockShader = {
      vertexShader: THREE.ShaderLib.standard.vertexShader,
      fragmentShader: THREE.ShaderLib.standard.fragmentShader,
      uniforms: {} as Record<string, THREE.IUniform>,
    };

    patchTerrainShaderProgram(mockShader, uniforms);

    expect(mockShader.uniforms.uTerrainDetailStrength).toBe(uniforms.uTerrainDetailStrength);
    expect(mockShader.vertexShader).toContain("attribute float aRoughness;");
    expect(mockShader.vertexShader).toContain("varying vec3 vTerrainLocalPos;");
    expect(mockShader.vertexShader).toContain("vTerrainRoughness = aRoughness;");

    expect(mockShader.fragmentShader).toContain("uniform float uTerrainDetailStrength;");
    expect(mockShader.fragmentShader).toContain("float earthyNoise3D(vec3 p)");
    expect(mockShader.fragmentShader).toContain("roughnessFactor = clamp(");
    expect(mockShader.fragmentShader).toContain(
      "vec3 tangentGrad = combinedGrad - wn * dot(combinedGrad, wn);",
    );

    material.dispose();
  });
});
