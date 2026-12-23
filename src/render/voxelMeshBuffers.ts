const MAX_INITIAL_OPAQUE_QUADS = 4096;
const MAX_INITIAL_WATER_QUADS = 512;

/**
 * Reusable geometry buffer container for one render layer (opaque terrain or translucent water).
 * Buffers are grown only on demand and reused across chunk rebuilds to eliminate per-frame GC churn.
 */
export class LayerMeshBuffer {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  roughness: Float32Array | null;
  /** Packed per-vertex terrain metadata `(materialId, ao, wetness, underwater)` for opaque layers. */
  terrainMeta: Float32Array | null;
  uvs: Float32Array | null;
  indices: Uint32Array;

  vertexCount = 0;
  indexCount = 0;

  private vertexCapacity: number;
  private indexCapacity: number;
  private readonly includeUvs: boolean;
  private readonly includeRoughness: boolean;

  constructor(initialQuadCapacity: number, includeUvs: boolean, includeRoughness = false) {
    const quads = Math.max(16, initialQuadCapacity);
    this.includeUvs = includeUvs;
    this.includeRoughness = includeRoughness;
    this.vertexCapacity = quads * 4;
    this.indexCapacity = quads * 6;
    this.positions = new Float32Array(this.vertexCapacity * 3);
    this.normals = new Float32Array(this.vertexCapacity * 3);
    this.colors = new Float32Array(this.vertexCapacity * 3);
    this.roughness = includeRoughness ? new Float32Array(this.vertexCapacity) : null;
    this.terrainMeta = includeRoughness ? new Float32Array(this.vertexCapacity * 4) : null;
    this.uvs = includeUvs ? new Float32Array(this.vertexCapacity * 2) : null;
    this.indices = new Uint32Array(this.indexCapacity);
  }

  reset(): void {
    this.vertexCount = 0;
    this.indexCount = 0;
  }

  ensureVertexCapacity(additionalVertices = 1): void {
    const neededVerts = this.vertexCount + additionalVertices;
    if (neededVerts <= this.vertexCapacity) {
      return;
    }

    let nextVertCap = this.vertexCapacity;
    while (nextVertCap < neededVerts) {
      nextVertCap *= 2;
    }

    const nextPositions = new Float32Array(nextVertCap * 3);
    nextPositions.set(this.positions.subarray(0, this.vertexCount * 3));
    this.positions = nextPositions;

    const nextNormals = new Float32Array(nextVertCap * 3);
    nextNormals.set(this.normals.subarray(0, this.vertexCount * 3));
    this.normals = nextNormals;

    const nextColors = new Float32Array(nextVertCap * 3);
    nextColors.set(this.colors.subarray(0, this.vertexCount * 3));
    this.colors = nextColors;

    if (this.includeRoughness && this.roughness) {
      const nextRoughness = new Float32Array(nextVertCap);
      nextRoughness.set(this.roughness.subarray(0, this.vertexCount));
      this.roughness = nextRoughness;
    }

    if (this.includeRoughness && this.terrainMeta) {
      const nextMeta = new Float32Array(nextVertCap * 4);
      nextMeta.set(this.terrainMeta.subarray(0, this.vertexCount * 4));
      this.terrainMeta = nextMeta;
    }

    if (this.includeUvs && this.uvs) {
      const nextUvs = new Float32Array(nextVertCap * 2);
      nextUvs.set(this.uvs.subarray(0, this.vertexCount * 2));
      this.uvs = nextUvs;
    }

    this.vertexCapacity = nextVertCap;
  }

  ensureIndexCapacity(additionalIndices = 6): void {
    const neededIndices = this.indexCount + additionalIndices;
    if (neededIndices <= this.indexCapacity) {
      return;
    }

    let nextIdxCap = this.indexCapacity;
    while (nextIdxCap < neededIndices) {
      nextIdxCap *= 2;
    }

    const nextIndices = new Uint32Array(nextIdxCap);
    nextIndices.set(this.indices.subarray(0, this.indexCount));
    this.indices = nextIndices;
    this.indexCapacity = nextIdxCap;
  }

  ensureQuadCapacity(additionalQuads = 1): void {
    this.ensureVertexCapacity(additionalQuads * 4);
    this.ensureIndexCapacity(additionalQuads * 6);
  }
}

/**
 * Pre-allocated scratch buffers reused across all chunk remeshing passes.
 * For `chunkSize <= 8` (Sandbox), sizes for worst-case 3D checkerboards with zero growth;
 * for larger chunks (e.g. `chunkSize = 32` Drive), starts lean and grows on demand.
 */
export class ChunkMeshScratch {
  readonly opaque: LayerMeshBuffer;
  readonly water: LayerMeshBuffer;
  /** Reusable per-slice greedy-meshing mask buffer (grown lazily on demand). */
  greedyMask: Int32Array = new Int32Array(0);

  constructor(chunkSize = 8) {
    const voxelsPerChunk = Math.max(1, chunkSize * chunkSize * chunkSize);
    const worstCaseQuads = Math.max(24, voxelsPerChunk * 3 + chunkSize * chunkSize * 6);
    const opaqueQuads =
      chunkSize <= 8 ? worstCaseQuads : Math.min(worstCaseQuads, MAX_INITIAL_OPAQUE_QUADS);
    const waterQuads =
      chunkSize <= 8 ? worstCaseQuads : Math.min(worstCaseQuads, MAX_INITIAL_WATER_QUADS);
    this.opaque = new LayerMeshBuffer(opaqueQuads, false, true);
    this.water = new LayerMeshBuffer(waterQuads, true, false);
  }

  ensureGreedyMaskSize(size: number): Int32Array {
    if (this.greedyMask.length < size) {
      this.greedyMask = new Int32Array(size);
    }
    return this.greedyMask;
  }

  reset(): void {
    this.opaque.reset();
    this.water.reset();
  }
}
