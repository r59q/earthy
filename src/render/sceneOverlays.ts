import * as THREE from "three";
import { MATERIALS, MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import type { BrushPreviewState, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const BUILD_PLATE_BORDER_HEX = 0x6f84a0;
const BUILD_PLATE_GRID_HEX = 0x4d5e75;
const ERASE_PREVIEW_HEX = 0xe86a58;

/**
 * Scene overlay rendering the subtle perimeter border and 8-voxel interior reference grid
 * framing the `[0..width] x [0..depth]` buildable voxel footprint.
 */
export class BuildPlateOverlay implements VoxelSceneOverlay {
  private readonly group = new THREE.Group();
  private borderLines: THREE.LineSegments | null = null;
  private borderGeometry: THREE.BufferGeometry | null = null;
  private borderMaterial: THREE.LineBasicMaterial | null = null;
  private gridLines: THREE.LineSegments | null = null;
  private gridGeometry: THREE.BufferGeometry | null = null;
  private gridMaterial: THREE.LineBasicMaterial | null = null;
  private currentWidth = -1;
  private currentDepth = -1;
  private disposed = false;

  constructor(initialWidth?: number, initialDepth?: number) {
    this.group.name = "build-plate";
    if (initialWidth !== undefined && initialDepth !== undefined) {
      this.syncDimensions(initialWidth, initialDepth);
    }
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  setVisible(visible: boolean): void {
    if (!this.disposed) {
      this.group.visible = visible;
    }
  }

  get visible(): boolean {
    return this.group.visible;
  }

  update(world: VoxelWorld, _alpha: number, _elapsedSeconds: number): void {
    if (this.disposed) {
      return;
    }
    this.syncDimensions(world.width, world.depth);
  }

  syncDimensions(width: number, depth: number): void {
    if (this.disposed) {
      return;
    }
    if (this.currentWidth === width && this.currentDepth === depth && this.borderLines) {
      return;
    }
    this.disposeGeometry();
    this.currentWidth = width;
    this.currentDepth = depth;

    // Outer perimeter border framing the [0..width] x [0..depth] buildable voxel footprint.
    const yBorder = 0.02;
    const borderPositions = new Float32Array([
      0,
      yBorder,
      0,
      width,
      yBorder,
      0,
      width,
      yBorder,
      0,
      width,
      yBorder,
      depth,
      width,
      yBorder,
      depth,
      0,
      yBorder,
      depth,
      0,
      yBorder,
      depth,
      0,
      yBorder,
      0,
    ]);
    const borderGeo = new THREE.BufferGeometry();
    borderGeo.setAttribute("position", new THREE.BufferAttribute(borderPositions, 3));
    if (!this.borderMaterial) {
      this.borderMaterial = new THREE.LineBasicMaterial({
        color: BUILD_PLATE_BORDER_HEX,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
      });
    }
    const borderLines = new THREE.LineSegments(borderGeo, this.borderMaterial);
    borderLines.name = "build-plate-border";
    this.group.add(borderLines);
    this.borderLines = borderLines;
    this.borderGeometry = borderGeo;

    // Subtle interior 8-voxel grid lines revealed on Clear (C) or bedrock excavations.
    const step = 8;
    const yGrid = 0.012;
    const gridCoords: number[] = [];
    for (let x = step; x < width; x += step) {
      gridCoords.push(x, yGrid, 0, x, yGrid, depth);
    }
    for (let z = step; z < depth; z += step) {
      gridCoords.push(0, yGrid, z, width, yGrid, z);
    }
    if (gridCoords.length > 0) {
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(gridCoords), 3));
      if (!this.gridMaterial) {
        this.gridMaterial = new THREE.LineBasicMaterial({
          color: BUILD_PLATE_GRID_HEX,
          transparent: true,
          opacity: 0.22,
          depthWrite: false,
        });
      }
      const gridLines = new THREE.LineSegments(gridGeo, this.gridMaterial);
      gridLines.name = "build-plate-grid";
      this.group.add(gridLines);
      this.gridLines = gridLines;
      this.gridGeometry = gridGeo;
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.disposeGeometry();
    if (this.borderMaterial) {
      this.borderMaterial.dispose();
      this.borderMaterial = null;
    }
    if (this.gridMaterial) {
      this.gridMaterial.dispose();
      this.gridMaterial = null;
    }
    this.group.parent?.remove(this.group);
  }

  private disposeGeometry(): void {
    if (this.borderLines) {
      this.group.remove(this.borderLines);
      this.borderLines = null;
    }
    if (this.borderGeometry) {
      this.borderGeometry.dispose();
      this.borderGeometry = null;
    }
    if (this.gridLines) {
      this.group.remove(this.gridLines);
      this.gridLines = null;
    }
    if (this.gridGeometry) {
      this.gridGeometry.dispose();
      this.gridGeometry = null;
    }
    this.currentWidth = -1;
    this.currentDepth = -1;
  }
}

/**
 * Scene overlay rendering the translucent 3D brush preview sphere and wireframe shell.
 */
export class BrushPreviewOverlay implements VoxelSceneOverlay {
  readonly group: THREE.Group;
  private readonly fillGeo: THREE.BufferGeometry;
  private readonly fillMat: THREE.ShaderMaterial;
  private readonly fillColorUniform = { value: new THREE.Color(MATERIALS[MaterialId.Sand].swatch) };
  private readonly fillTimeUniform = { value: 0 };
  private readonly wireGeo: THREE.BufferGeometry;
  private readonly wireMat: THREE.LineBasicMaterial;
  private readonly ringGeo: THREE.RingGeometry;
  private readonly ringMat: THREE.MeshBasicMaterial;
  private currentMaterialId: MaterialId | null = null;
  private disposed = false;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = "brush-preview";
    this.group.visible = false;
    this.group.renderOrder = 4;

    this.fillGeo = new THREE.IcosahedronGeometry(1, 2);
    this.fillMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      uniforms: {
        uColor: this.fillColorUniform,
        uTime: this.fillTimeUniform,
      },
      vertexShader: `
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        void main() {
          vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
          vViewPos = -mvPos.xyz;
          vNormalView = normalize(normalMatrix * normal);
          gl_Position = projectionMatrix * mvPos;
        }
      `,
      fragmentShader: `
        uniform vec3 uColor;
        uniform float uTime;
        varying vec3 vNormalView;
        varying vec3 vViewPos;
        void main() {
          vec3 n = normalize(vNormalView);
          vec3 v = normalize(vViewPos);
          float fresnel = pow(1.0 - abs(dot(n, v)), 2.2);
          float pulse = 0.88 + 0.12 * sin(uTime * 4.5);
          float alpha = clamp((0.06 + fresnel * 0.44) * pulse, 0.04, 0.55);
          gl_FragColor = vec4(uColor * (1.1 + fresnel * 0.45), alpha);
        }
      `,
    });
    const fillMesh = new THREE.Mesh(this.fillGeo, this.fillMat);
    fillMesh.renderOrder = 4;

    const wireBase = new THREE.IcosahedronGeometry(1, 1);
    this.wireGeo = new THREE.WireframeGeometry(wireBase);
    wireBase.dispose();
    this.wireMat = new THREE.LineBasicMaterial({
      color: MATERIALS[MaterialId.Sand].swatch,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    });
    const wireLines = new THREE.LineSegments(this.wireGeo, this.wireMat);
    wireLines.renderOrder = 5;

    this.ringGeo = new THREE.RingGeometry(0.94, 1.02, 32);
    this.ringGeo.rotateX(-Math.PI * 0.5);
    this.ringMat = new THREE.MeshBasicMaterial({
      color: MATERIALS[MaterialId.Sand].swatch,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
    });
    const ringMesh = new THREE.Mesh(this.ringGeo, this.ringMat);
    ringMesh.renderOrder = 5;

    this.group.add(fillMesh, wireLines, ringMesh);
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  setPreview(preview: BrushPreviewState | null): void {
    if (this.disposed) {
      return;
    }
    if (!preview) {
      this.group.visible = false;
      return;
    }

    this.group.visible = true;
    this.group.position.set(preview.x + 0.5, preview.y + 0.5, preview.z + 0.5);
    const scale = Math.max(0.65, preview.radius + 0.45);
    this.group.scale.setScalar(scale);

    if (this.currentMaterialId !== preview.material) {
      this.currentMaterialId = preview.material;
      const colorHex =
        preview.material === MaterialId.Empty
          ? ERASE_PREVIEW_HEX
          : MATERIALS[preview.material].swatch;
      this.fillColorUniform.value.set(colorHex);
      this.wireMat.color.set(colorHex);
      this.ringMat.color.set(colorHex);
    }
  }

  update(_world: VoxelWorld, _alpha: number, elapsedSeconds: number): void {
    this.fillTimeUniform.value = elapsedSeconds;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.group.visible = false;
    this.group.parent?.remove(this.group);
    this.fillGeo.dispose();
    this.fillMat.dispose();
    this.wireGeo.dispose();
    this.wireMat.dispose();
    this.ringGeo.dispose();
    this.ringMat.dispose();
    this.currentMaterialId = null;
  }
}
