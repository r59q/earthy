import * as THREE from "three";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import type { MaterialRenderPalette } from "./materialPalette.ts";
import {
  ChunkMeshScratch,
  ChunkRebuildQueue,
  type LayerMeshBuffer,
  meshVoxelChunk,
} from "./voxelMesher.ts";

interface ChunkGpuSlot {
  readonly mesh: THREE.Mesh;
  readonly geometry: THREE.BufferGeometry;
  positionAttr: THREE.BufferAttribute;
  normalAttr: THREE.BufferAttribute;
  colorAttr: THREE.BufferAttribute;
  uvAttr: THREE.BufferAttribute | null;
  indexAttr: THREE.BufferAttribute;
  vertexCapacity: number;
  indexCapacity: number;
}

const SQRT3_HALF = Math.sqrt(3) * 0.5;
const INITIAL_SLOT_VERTICES = 256;
const INITIAL_SLOT_INDICES = 384;

function nextCapacity(current: number, required: number): number {
  let cap = Math.max(current, 64);
  while (cap < required) {
    cap *= 2;
  }
  return cap;
}

/**
 * Generate a seamless deterministic periodic tangent-space normal map (`64x64`) for subtle
 * animated water surface ripples without requiring DOM image assets or an offscreen canvas.
 */
export function createWaterNormalTexture(size = 64): THREE.DataTexture {
  const heights = new Float32Array(size * size);
  const twoPi = Math.PI * 2;

  for (let y = 0; y < size; y += 1) {
    const v = (y / size) * twoPi;
    for (let x = 0; x < size; x += 1) {
      const u = (x / size) * twoPi;
      const h =
        Math.sin(u * 2 + v * 1) * 0.35 +
        Math.cos(u * 1 - v * 3) * 0.28 +
        Math.sin(u * 4 + v * 3 + 0.9) * 0.16 +
        Math.cos(u * 3 + v * 5 - 1.2) * 0.12 +
        Math.sin(u * 6 - v * 2 + 2.1) * 0.09;
      heights[y * size + x] = h;
    }
  }

  const data = new Uint8Array(size * size * 4);
  const slopeStrength = 0.42;

  for (let y = 0; y < size; y += 1) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    for (let x = 0; x < size; x += 1) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const dhdu = ((heights[y * size + xp] ?? 0) - (heights[y * size + xm] ?? 0)) * slopeStrength;
      const dhdv = ((heights[yp * size + x] ?? 0) - (heights[ym * size + x] ?? 0)) * slopeStrength;

      const nx = -dhdu;
      const ny = -dhdv;
      const nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);

      const off = (y * size + x) * 4;
      data[off] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      data[off + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      data[off + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      data[off + 3] = 255;
    }
  }

  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.needsUpdate = true;
  return texture;
}

/**
 * Owns terrain & water chunk GPU slots, dynamic vertex/index buffers, matte terrain and
 * shimmering water materials, and dirty-chunk rebuild synchronization.
 */
export class VoxelChunkGpuStore {
  private readonly palette: MaterialRenderPalette;
  private readonly terrainGroup: THREE.Group;
  private readonly waterGroup: THREE.Group;
  private readonly terrainMaterial: THREE.MeshStandardMaterial;
  private readonly waterMaterial: THREE.MeshPhysicalMaterial;
  private readonly waterNormalMap: THREE.DataTexture;

  private readonly rebuildQueue = new ChunkRebuildQueue();
  private scratch = new ChunkMeshScratch(8);
  private currentChunkSize = 8;

  private opaqueSlots: (ChunkGpuSlot | null)[] = [];
  private waterSlots: (ChunkGpuSlot | null)[] = [];
  private chunkLayoutKey = "";
  private activeOpaqueCount = 0;
  private activeWaterCount = 0;
  private activeWorld: VoxelWorld | null = null;
  private disposed = false;

  private readonly rebuildChunkCallback = (
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
  ): void => {
    const world = this.activeWorld;
    if (!world) {
      return;
    }
    meshVoxelChunk(world, cx, cy, cz, this.scratch, this.palette);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.opaque, false);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.water, true);
  };

  constructor(scene: THREE.Scene, palette: MaterialRenderPalette) {
    this.palette = palette;

    this.terrainGroup = new THREE.Group();
    this.terrainGroup.name = "voxel-terrain";
    this.waterGroup = new THREE.Group();
    this.waterGroup.name = "voxel-water";
    scene.add(this.terrainGroup, this.waterGroup);

    // Distinct matte soil/stone material vs. glossy translucent rippling water material.
    this.terrainMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.91,
      metalness: 0.0,
    });

    this.waterNormalMap = createWaterNormalTexture(64);
    this.waterMaterial = new THREE.MeshPhysicalMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.72,
      roughness: 0.08,
      metalness: 0.04,
      clearcoat: 0.9,
      clearcoatRoughness: 0.06,
      depthWrite: false,
      normalMap: this.waterNormalMap,
      normalScale: new THREE.Vector2(0.2, 0.2),
    });
  }

  get totalChunks(): number {
    return this.opaqueSlots.length;
  }

  get activeOpaqueChunks(): number {
    return this.activeOpaqueCount;
  }

  get activeWaterChunks(): number {
    return this.activeWaterCount;
  }

  get lastRebuiltChunks(): number {
    return this.rebuildQueue.lastRebuiltCount;
  }

  get totalRebuiltChunks(): number {
    return this.rebuildQueue.totalRebuiltCount;
  }

  /** Synchronize dirty voxel chunks to GPU buffers and advance animated water ripples. */
  sync(world: VoxelWorld, elapsedSeconds: number): void {
    if (this.disposed) {
      return;
    }
    this.ensureWorldChunkStorage(world);
    this.activeWorld = world;
    this.rebuildQueue.sync(world, this.rebuildChunkCallback);
    this.activeWorld = null;

    this.waterNormalMap.offset.set((elapsedSeconds * 0.032) % 1, (elapsedSeconds * 0.021) % 1);
  }

  /** Reset the dirty-chunk tracking queue (e.g. after WebGL context restoration). */
  resetQueue(): void {
    this.rebuildQueue.reset();
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.disposeChunkSlots();
    this.terrainGroup.parent?.remove(this.terrainGroup);
    this.waterGroup.parent?.remove(this.waterGroup);
    this.terrainMaterial.dispose();
    this.waterMaterial.dispose();
    this.waterNormalMap.dispose();
    this.rebuildQueue.reset();
  }

  private ensureWorldChunkStorage(world: VoxelWorld): void {
    const layoutKey = `${world.chunksX}x${world.chunksY}x${world.chunksZ}@${world.chunkSize}`;
    if (this.currentChunkSize !== world.chunkSize) {
      this.currentChunkSize = world.chunkSize;
      this.scratch = new ChunkMeshScratch(world.chunkSize);
    }

    if (this.chunkLayoutKey !== layoutKey || this.opaqueSlots.length !== world.chunkCount) {
      this.disposeChunkSlots();
      this.chunkLayoutKey = layoutKey;
      this.opaqueSlots = new Array<ChunkGpuSlot | null>(world.chunkCount).fill(null);
      this.waterSlots = new Array<ChunkGpuSlot | null>(world.chunkCount).fill(null);
      this.activeOpaqueCount = 0;
      this.activeWaterCount = 0;
    }
  }

  private uploadChunkLayer(
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
    layer: LayerMeshBuffer,
    isWater: boolean,
  ): void {
    const slots = isWater ? this.waterSlots : this.opaqueSlots;
    const existing = slots[chunkIndex] ?? null;

    if (layer.indexCount === 0) {
      if (existing?.mesh.visible) {
        existing.mesh.visible = false;
        existing.geometry.setDrawRange(0, 0);
        if (isWater) {
          this.activeWaterCount -= 1;
        } else {
          this.activeOpaqueCount -= 1;
        }
      }
      return;
    }

    const slot = existing ?? this.createChunkSlot(cx, cy, cz, chunkIndex, layer, isWater);

    const vertCount = layer.vertexCount;
    const idxCount = layer.indexCount;
    const posFloats = vertCount * 3;
    const uvFloats = vertCount * 2;

    if (vertCount > slot.vertexCapacity) {
      const nextVertCap = nextCapacity(slot.vertexCapacity, vertCount);
      slot.vertexCapacity = nextVertCap;

      slot.positionAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.normalAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.colorAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 3), 3);
      slot.positionAttr.setUsage(THREE.DynamicDrawUsage);
      slot.normalAttr.setUsage(THREE.DynamicDrawUsage);
      slot.colorAttr.setUsage(THREE.DynamicDrawUsage);

      slot.geometry.setAttribute("position", slot.positionAttr);
      slot.geometry.setAttribute("normal", slot.normalAttr);
      slot.geometry.setAttribute("color", slot.colorAttr);

      if (isWater) {
        slot.uvAttr = new THREE.BufferAttribute(new Float32Array(nextVertCap * 2), 2);
        slot.uvAttr.setUsage(THREE.DynamicDrawUsage);
        slot.geometry.setAttribute("uv", slot.uvAttr);
      }
    }

    if (idxCount > slot.indexCapacity) {
      const nextIdxCap = nextCapacity(slot.indexCapacity, idxCount);
      slot.indexCapacity = nextIdxCap;
      slot.indexAttr = new THREE.BufferAttribute(new Uint32Array(nextIdxCap), 1);
      slot.indexAttr.setUsage(THREE.DynamicDrawUsage);
      slot.geometry.setIndex(slot.indexAttr);
    }

    (slot.positionAttr.array as Float32Array).set(layer.positions.subarray(0, posFloats));
    slot.positionAttr.clearUpdateRanges();
    slot.positionAttr.addUpdateRange(0, posFloats);
    slot.positionAttr.needsUpdate = true;

    (slot.normalAttr.array as Float32Array).set(layer.normals.subarray(0, posFloats));
    slot.normalAttr.clearUpdateRanges();
    slot.normalAttr.addUpdateRange(0, posFloats);
    slot.normalAttr.needsUpdate = true;

    (slot.colorAttr.array as Float32Array).set(layer.colors.subarray(0, posFloats));
    slot.colorAttr.clearUpdateRanges();
    slot.colorAttr.addUpdateRange(0, posFloats);
    slot.colorAttr.needsUpdate = true;

    if (isWater && slot.uvAttr && layer.uvs) {
      (slot.uvAttr.array as Float32Array).set(layer.uvs.subarray(0, uvFloats));
      slot.uvAttr.clearUpdateRanges();
      slot.uvAttr.addUpdateRange(0, uvFloats);
      slot.uvAttr.needsUpdate = true;
    }

    (slot.indexAttr.array as Uint32Array).set(layer.indices.subarray(0, idxCount));
    slot.indexAttr.clearUpdateRanges();
    slot.indexAttr.addUpdateRange(0, idxCount);
    slot.indexAttr.needsUpdate = true;

    slot.geometry.setDrawRange(0, idxCount);

    if (!slot.mesh.visible) {
      slot.mesh.visible = true;
      if (isWater) {
        this.activeWaterCount += 1;
      } else {
        this.activeOpaqueCount += 1;
      }
    }
  }

  private createChunkSlot(
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
    layer: LayerMeshBuffer,
    isWater: boolean,
  ): ChunkGpuSlot {
    const group = isWater ? this.waterGroup : this.terrainGroup;
    const material = isWater ? this.waterMaterial : this.terrainMaterial;

    const vertexCapacity = nextCapacity(INITIAL_SLOT_VERTICES, layer.vertexCount);
    const indexCapacity = nextCapacity(INITIAL_SLOT_INDICES, layer.indexCount);

    const geometry = new THREE.BufferGeometry();
    const positionAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const normalAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const colorAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 3), 3);
    const indexAttr = new THREE.BufferAttribute(new Uint32Array(indexCapacity), 1);

    positionAttr.setUsage(THREE.DynamicDrawUsage);
    normalAttr.setUsage(THREE.DynamicDrawUsage);
    colorAttr.setUsage(THREE.DynamicDrawUsage);
    indexAttr.setUsage(THREE.DynamicDrawUsage);

    geometry.setAttribute("position", positionAttr);
    geometry.setAttribute("normal", normalAttr);
    geometry.setAttribute("color", colorAttr);
    geometry.setIndex(indexAttr);

    let uvAttr: THREE.BufferAttribute | null = null;
    if (isWater) {
      uvAttr = new THREE.BufferAttribute(new Float32Array(vertexCapacity * 2), 2);
      uvAttr.setUsage(THREE.DynamicDrawUsage);
      geometry.setAttribute("uv", uvAttr);
    }

    // Precompute exact chunk bounding sphere once so frustum culling needs no per-edit bounds scan.
    const cs = this.currentChunkSize;
    const half = cs * 0.5;
    geometry.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(cx * cs + half, cy * cs + half, cz * cs + half),
      cs * SQRT3_HALF + 0.1,
    );

    const mesh = new THREE.Mesh(geometry, material);
    mesh.visible = false;
    mesh.castShadow = !isWater;
    mesh.receiveShadow = true;
    mesh.renderOrder = isWater ? 1 : 0;
    group.add(mesh);

    const slot: ChunkGpuSlot = {
      mesh,
      geometry,
      positionAttr,
      normalAttr,
      colorAttr,
      uvAttr,
      indexAttr,
      vertexCapacity,
      indexCapacity,
    };

    if (isWater) {
      this.waterSlots[chunkIndex] = slot;
    } else {
      this.opaqueSlots[chunkIndex] = slot;
    }

    return slot;
  }

  private disposeChunkSlots(): void {
    for (let i = 0; i < this.opaqueSlots.length; i += 1) {
      const slot = this.opaqueSlots[i];
      if (slot) {
        this.terrainGroup.remove(slot.mesh);
        slot.geometry.dispose();
      }
    }
    for (let i = 0; i < this.waterSlots.length; i += 1) {
      const slot = this.waterSlots[i];
      if (slot) {
        this.waterGroup.remove(slot.mesh);
        slot.geometry.dispose();
      }
    }
    this.opaqueSlots = [];
    this.waterSlots = [];
    this.chunkLayoutKey = "";
    this.activeOpaqueCount = 0;
    this.activeWaterCount = 0;
  }
}
