import * as THREE from "three";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { createDynamicAttribute, updateChangedRange } from "./bufferAttributes.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import type { MeshLayer } from "./terrainBatch.ts";
import { createTerrainMaterial, type TerrainShaderUniforms } from "./terrainShader.ts";
import { TerrainUpdates } from "./terrainUpdates.ts";
import {
  ChunkMeshScratch,
  ChunkRebuildQueue,
  type ChunkRebuildSyncOptions,
  meshVoxelChunk,
} from "./voxelMesher.ts";
import { createWaterMaterial, type WaterShaderUniforms } from "./waterShader.ts";

export type TerrainStyle = "smooth" | "blocky";

interface ChunkGpuSlot {
  readonly mesh: THREE.Mesh;
  geometry: THREE.BufferGeometry;
  positionAttr: THREE.BufferAttribute;
  normalAttr: THREE.BufferAttribute;
  colorAttr: THREE.BufferAttribute;
  roughnessAttr: THREE.BufferAttribute | null;
  terrainMetaAttr: THREE.BufferAttribute | null;
  uvAttr: THREE.BufferAttribute | null;
  indexAttr: THREE.BufferAttribute;
  vertexCapacity: number;
  indexCapacity: number;
  prevVertexCount: number;
  prevIndexCount: number;
  usesUint32Index: boolean;
}

const SQRT3_HALF = Math.sqrt(3) * 0.5;
const INITIAL_SLOT_VERTICES = 256;
const INITIAL_SLOT_INDICES = 384;
const UINT16_MAX_VERTICES = 65535;
const MAX_WORKER_BATCH_CHUNKS = 8;

interface ChunkVertexAttributes {
  readonly positionAttr: THREE.BufferAttribute;
  readonly normalAttr: THREE.BufferAttribute;
  readonly colorAttr: THREE.BufferAttribute;
  readonly roughnessAttr: THREE.BufferAttribute | null;
  readonly terrainMetaAttr: THREE.BufferAttribute | null;
  readonly uvAttr: THREE.BufferAttribute | null;
}

function attachChunkVertexAttributes(
  geometry: THREE.BufferGeometry,
  vertexCapacity: number,
  isWater: boolean,
): ChunkVertexAttributes {
  const positionAttr = createDynamicAttribute(new Float32Array(vertexCapacity * 3), 3);
  const normalAttr = createDynamicAttribute(new Float32Array(vertexCapacity * 3), 3);
  const colorAttr = createDynamicAttribute(new Float32Array(vertexCapacity * 3), 3);

  geometry.setAttribute("position", positionAttr);
  geometry.setAttribute("normal", normalAttr);
  geometry.setAttribute("color", colorAttr);

  let roughnessAttr: THREE.BufferAttribute | null = null;
  let terrainMetaAttr: THREE.BufferAttribute | null = null;
  let uvAttr: THREE.BufferAttribute | null = null;
  if (isWater) {
    uvAttr = createDynamicAttribute(new Float32Array(vertexCapacity * 2), 2);
    geometry.setAttribute("uv", uvAttr);
  } else {
    roughnessAttr = createDynamicAttribute(new Float32Array(vertexCapacity), 1);
    geometry.setAttribute("aRoughness", roughnessAttr);
    terrainMetaAttr = createDynamicAttribute(new Float32Array(vertexCapacity * 4), 4);
    geometry.setAttribute("aTerrainMeta", terrainMetaAttr);
  }

  return { positionAttr, normalAttr, colorAttr, roughnessAttr, terrainMetaAttr, uvAttr };
}

function attachChunkIndexAttribute(
  geometry: THREE.BufferGeometry,
  indexCapacity: number,
  useUint32: boolean,
): THREE.BufferAttribute {
  const indexArray = useUint32 ? new Uint32Array(indexCapacity) : new Uint16Array(indexCapacity);
  const indexAttr = createDynamicAttribute(indexArray, 1);
  geometry.setIndex(indexAttr);
  return indexAttr;
}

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
  private readonly terrainShaderUniforms: TerrainShaderUniforms;
  private waterMaterial: THREE.MeshPhysicalMaterial | null = null;
  private waterShaderUniforms: WaterShaderUniforms | null = null;
  private waterNormalMap: THREE.DataTexture | null = null;
  private terrainStyle: TerrainStyle;

  private updates: TerrainUpdates | null = null;
  private workerDisabled = false;
  private trackedWorld: VoxelWorld | null = null;
  private lastRebuilt = 0;
  private totalRebuilt = 0;
  private readonly rebuildQueue = new ChunkRebuildQueue();
  private scratch = new ChunkMeshScratch(8);
  private currentChunkSize = 8;

  private opaqueSlots: (ChunkGpuSlot | null)[] = [];
  private waterSlots: (ChunkGpuSlot | null)[] = [];
  private layoutChunksX = 0;
  private layoutChunksY = 0;
  private layoutChunksZ = 0;
  private layoutChunkSize = 0;
  private activeOpaqueCount = 0;
  private activeWaterCount = 0;
  private disposed = false;

  private readonly meshOptions = { cullBottomBoundary: true, greedy: true };

  private readonly rebuildChunkCallback = (
    cx: number,
    cy: number,
    cz: number,
    chunkIndex: number,
  ): void => {
    const world = this.trackedWorld;
    if (!world) {
      return;
    }
    const mesh = this.terrainStyle === "smooth" ? meshSmoothVoxelChunk : meshVoxelChunk;
    mesh(world, cx, cy, cz, this.scratch, this.palette, this.meshOptions);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.opaque, false);
    this.uploadChunkLayer(cx, cy, cz, chunkIndex, this.scratch.water, true);
  };

  constructor(
    scene: THREE.Scene,
    palette: MaterialRenderPalette,
    initialStyle: TerrainStyle = "smooth",
  ) {
    this.palette = palette;
    this.terrainStyle = initialStyle;

    this.terrainGroup = new THREE.Group();
    this.terrainGroup.name = "voxel-terrain";
    this.terrainGroup.matrixAutoUpdate = false;
    this.terrainGroup.updateMatrix();
    this.waterGroup = new THREE.Group();
    this.waterGroup.name = "voxel-water";
    this.waterGroup.matrixAutoUpdate = false;
    this.waterGroup.updateMatrix();
    scene.add(this.terrainGroup, this.waterGroup);

    // Distinct matte/mineral PBR terrain material with optional procedural micro-detail;
    // glossy translucent water material is created lazily on first water chunk.
    const terrainBundle = createTerrainMaterial(initialStyle === "smooth" ? 1.0 : 0.0);
    this.terrainMaterial = terrainBundle.material;
    this.terrainShaderUniforms = terrainBundle.uniforms;
  }

  getTerrainStyle(): TerrainStyle {
    return this.terrainStyle;
  }

  setTerrainStyle(style: TerrainStyle): void {
    if (this.disposed || this.terrainStyle === style) {
      return;
    }
    this.terrainStyle = style;
    this.terrainShaderUniforms.uTerrainDetailStrength.value = style === "smooth" ? 1.0 : 0.0;
    this.resetQueue();
  }

  setEnvironmentAtmosphere(
    sunDir: THREE.Vector3,
    mistRgb: readonly [number, number, number],
    mistStrength: number,
  ): void {
    this.terrainShaderUniforms.uTerrainSunDir.value.copy(sunDir);
    this.terrainShaderUniforms.uTerrainMistColor.value.set(mistRgb[0], mistRgb[1], mistRgb[2]);
    this.terrainShaderUniforms.uTerrainMistStrength.value = mistStrength;
    if (this.waterShaderUniforms) {
      this.waterShaderUniforms.uWaterSunDir.value.copy(sunDir);
    }
  }

  private getOrCreateWaterMaterial(): THREE.MeshPhysicalMaterial {
    if (this.waterMaterial) {
      return this.waterMaterial;
    }
    this.waterNormalMap = createWaterNormalTexture(64);
    const bundle = createWaterMaterial(this.waterNormalMap);
    this.waterMaterial = bundle.material;
    this.waterShaderUniforms = bundle.uniforms;
    this.waterShaderUniforms.uWaterSunDir.value.copy(
      this.terrainShaderUniforms.uTerrainSunDir.value,
    );
    return this.waterMaterial;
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
    return this.lastRebuilt;
  }

  get totalRebuiltChunks(): number {
    return this.totalRebuilt;
  }

  /** Synchronize dirty voxel chunks to GPU buffers and advance animated water ripples. */
  sync(world: VoxelWorld, elapsedSeconds: number, options?: ChunkRebuildSyncOptions): void {
    if (this.disposed) {
      return;
    }
    this.ensureWorldChunkStorage(world);
    this.lastRebuilt = this.syncTerrain(world, options);
    this.totalRebuilt += this.lastRebuilt;

    this.terrainShaderUniforms.uTerrainTime.value = elapsedSeconds;
    if (this.activeWaterCount > 0) {
      if (this.waterNormalMap) {
        this.waterNormalMap.offset.set((elapsedSeconds * 0.032) % 1, (elapsedSeconds * 0.021) % 1);
      }
      if (this.waterShaderUniforms) {
        this.waterShaderUniforms.uWaterTime.value = elapsedSeconds;
      }
    }
  }

  private syncTerrain(world: VoxelWorld, options?: ChunkRebuildSyncOptions): number {
    // Bootstrap and resets replace the entire map. Never publish old worker results over them.
    if (
      this.trackedWorld !== world ||
      (this.updates && world.dirtyChunkCount === world.chunkCount)
    ) {
      this.resetQueue();
      this.trackedWorld = world;
      const built = this.rebuildQueue.sync(world, this.rebuildChunkCallback);
      if (
        world.chunkSize === 32 &&
        !this.workerDisabled &&
        this.palette === DEFAULT_MATERIAL_PALETTE &&
        typeof Worker !== "undefined"
      ) {
        try {
          this.updates = new TerrainUpdates(world);
        } catch {
          this.workerDisabled = true;
        }
      }
      return built;
    }
    const updates = this.updates;
    if (!updates) return this.rebuildQueue.sync(world, this.rebuildChunkCallback, options);
    if (updates.failed) {
      // Retry the exact edits on the main thread if worker startup or processing failed.
      this.rebuildQueue.retry(updates.chunks);
      updates.dispose();
      this.updates = null;
      this.workerDisabled = true;
      return this.rebuildQueue.sync(world, this.rebuildChunkCallback, options);
    }

    let built = 0;
    const result = updates.result;
    if (result) {
      // Publish every neighbor from the same snapshot before drawing the next frame.
      for (const index of updates.chunks) {
        const cx = index % world.chunksX;
        const cy = Math.floor(index / (world.chunksX * world.chunksZ));
        const cz = Math.floor(index / world.chunksX) % world.chunksZ;
        this.uploadChunkLayer(cx, cy, cz, index, result.layers[built * 2] ?? null, false);
        this.uploadChunkLayer(cx, cy, cz, index, result.layers[built * 2 + 1] ?? null, true);
        built++;
      }
      updates.release(result);
    }
    if (
      updates.chunks.length === 0 &&
      (world.dirtyChunkCount > 0 || this.rebuildQueue.pendingChunkCount > 0)
    ) {
      const workerMaxRebuilds =
        options?.maxRebuilds !== undefined && options.maxRebuilds > 0
          ? Math.min(options.maxRebuilds, MAX_WORKER_BATCH_CHUNKS)
          : MAX_WORKER_BATCH_CHUNKS;
      const workerOptions: ChunkRebuildSyncOptions = options
        ? { ...options, maxRebuilds: workerMaxRebuilds }
        : { maxRebuilds: workerMaxRebuilds };
      if (this.rebuildQueue.sync(world, updates.collect, workerOptions) > 0) {
        updates.submit(world, this.terrainStyle);
      }
    }
    return built;
  }

  /** Reset the dirty-chunk tracking queue (e.g. after WebGL context restoration). */
  resetQueue(): void {
    this.updates?.dispose();
    this.updates = null;
    this.trackedWorld = null;
    this.lastRebuilt = 0;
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
    this.waterMaterial?.dispose();
    this.waterMaterial = null;
    this.waterNormalMap?.dispose();
    this.waterNormalMap = null;
    this.resetQueue();
  }

  private ensureWorldChunkStorage(world: VoxelWorld): void {
    if (this.currentChunkSize !== world.chunkSize) {
      this.currentChunkSize = world.chunkSize;
      this.scratch = new ChunkMeshScratch(world.chunkSize);
    }

    if (
      this.layoutChunksX !== world.chunksX ||
      this.layoutChunksY !== world.chunksY ||
      this.layoutChunksZ !== world.chunksZ ||
      this.layoutChunkSize !== world.chunkSize ||
      this.opaqueSlots.length !== world.chunkCount
    ) {
      this.disposeChunkSlots();
      this.layoutChunksX = world.chunksX;
      this.layoutChunksY = world.chunksY;
      this.layoutChunksZ = world.chunksZ;
      this.layoutChunkSize = world.chunkSize;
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
    layer: MeshLayer | null,
    isWater: boolean,
  ): void {
    const slots = isWater ? this.waterSlots : this.opaqueSlots;
    const existing = slots[chunkIndex] ?? null;

    if (!layer || layer.indexCount === 0) {
      if (existing) {
        existing.prevVertexCount = 0;
        existing.prevIndexCount = 0;
        if (existing.mesh.visible) {
          existing.mesh.visible = false;
          existing.geometry.setDrawRange(0, 0);
          if (isWater) {
            this.activeWaterCount -= 1;
          } else {
            this.activeOpaqueCount -= 1;
          }
        }
      }
      return;
    }

    const slot = existing ?? this.createChunkSlot(cx, cy, cz, chunkIndex, layer, isWater);

    const vertCount = layer.vertexCount;
    const idxCount = layer.indexCount;
    const posFloats = vertCount * 3;
    const uvFloats = vertCount * 2;

    const needsUint32 = vertCount > UINT16_MAX_VERTICES;
    if (
      vertCount > slot.vertexCapacity ||
      idxCount > slot.indexCapacity ||
      (needsUint32 && !slot.usesUint32Index)
    ) {
      const nextVertCap =
        vertCount > slot.vertexCapacity
          ? nextCapacity(slot.vertexCapacity, vertCount)
          : slot.vertexCapacity;
      const nextIdxCap =
        idxCount > slot.indexCapacity
          ? nextCapacity(slot.indexCapacity, idxCount)
          : slot.indexCapacity;
      const useUint32 = nextVertCap > UINT16_MAX_VERTICES;

      // Replace the entire BufferGeometry and dispose the old one so replaced WebGL VBOs never leak.
      const oldGeometry = slot.geometry;
      const nextGeometry = new THREE.BufferGeometry();
      const attrs = attachChunkVertexAttributes(nextGeometry, nextVertCap, isWater);
      const indexAttr = attachChunkIndexAttribute(nextGeometry, nextIdxCap, useUint32);
      nextGeometry.boundingSphere = oldGeometry.boundingSphere;
      slot.mesh.geometry = nextGeometry;
      oldGeometry.dispose();

      slot.geometry = nextGeometry;
      slot.vertexCapacity = nextVertCap;
      slot.indexCapacity = nextIdxCap;
      slot.prevVertexCount = 0;
      slot.prevIndexCount = 0;
      slot.usesUint32Index = useUint32;
      slot.positionAttr = attrs.positionAttr;
      slot.normalAttr = attrs.normalAttr;
      slot.colorAttr = attrs.colorAttr;
      slot.roughnessAttr = attrs.roughnessAttr;
      slot.terrainMetaAttr = attrs.terrainMetaAttr;
      slot.uvAttr = attrs.uvAttr;
      slot.indexAttr = indexAttr;
    }

    const prevVertCount = slot.prevVertexCount;
    const prevPosFloats = prevVertCount * 3;
    updateChangedRange(slot.positionAttr, layer.positions, posFloats, prevPosFloats);
    updateChangedRange(slot.normalAttr, layer.normals, posFloats, prevPosFloats);
    updateChangedRange(slot.colorAttr, layer.colors, posFloats, prevPosFloats);

    if (!isWater && slot.roughnessAttr && layer.roughness) {
      updateChangedRange(slot.roughnessAttr, layer.roughness, vertCount, prevVertCount);
    }
    if (!isWater && slot.terrainMetaAttr && layer.terrainMeta) {
      updateChangedRange(slot.terrainMetaAttr, layer.terrainMeta, vertCount * 4, prevVertCount * 4);
    }

    if (isWater && slot.uvAttr && layer.uvs) {
      updateChangedRange(slot.uvAttr, layer.uvs, uvFloats, prevVertCount * 2);
    }

    updateChangedRange(slot.indexAttr, layer.indices, idxCount, slot.prevIndexCount);

    slot.prevVertexCount = vertCount;
    slot.prevIndexCount = idxCount;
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
    layer: MeshLayer,
    isWater: boolean,
  ): ChunkGpuSlot {
    const group = isWater ? this.waterGroup : this.terrainGroup;
    const material = isWater ? this.getOrCreateWaterMaterial() : this.terrainMaterial;

    // Reserve modest headroom on dense terrain chunks so initial tire ruts don't immediately reallocate VBOs.
    const desiredVerts =
      !isWater && layer.vertexCount >= 512
        ? Math.ceil(layer.vertexCount * 1.35)
        : layer.vertexCount;
    const desiredIndices =
      !isWater && layer.indexCount >= 2048 ? Math.ceil(layer.indexCount * 1.35) : layer.indexCount;
    const vertexCapacity = nextCapacity(INITIAL_SLOT_VERTICES, desiredVerts);
    const indexCapacity = nextCapacity(INITIAL_SLOT_INDICES, desiredIndices);
    const usesUint32Index = vertexCapacity > UINT16_MAX_VERTICES;

    const geometry = new THREE.BufferGeometry();
    const { positionAttr, normalAttr, colorAttr, roughnessAttr, terrainMetaAttr, uvAttr } =
      attachChunkVertexAttributes(geometry, vertexCapacity, isWater);
    const indexAttr = attachChunkIndexAttribute(geometry, indexCapacity, usesUint32Index);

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
    mesh.matrixAutoUpdate = false;
    mesh.updateMatrix();
    group.add(mesh);

    const slot: ChunkGpuSlot = {
      mesh,
      geometry,
      positionAttr,
      normalAttr,
      colorAttr,
      roughnessAttr,
      terrainMetaAttr,
      uvAttr,
      indexAttr,
      vertexCapacity,
      indexCapacity,
      prevVertexCount: 0,
      prevIndexCount: 0,
      usesUint32Index,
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
    this.layoutChunksX = 0;
    this.layoutChunksY = 0;
    this.layoutChunksZ = 0;
    this.layoutChunkSize = 0;
    this.activeOpaqueCount = 0;
    this.activeWaterCount = 0;
  }
}
