import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";

/**
 * Linear-space brightness multipliers for voxel AO levels 0 (deepest corner) through 3 (open).
 * Tuned for physically based lighting + ACES tone mapping so crater walls and strata crevices
 * read crisply without crushing shadowed pockets to pure black.
 */
export const VOXEL_AO_CURVE: readonly [number, number, number, number] = [0.36, 0.56, 0.78, 1.0];

const WATER_UV_SCALE = 0.125;

interface FaceCornerOffsets {
  /** Local vertex position in `[0, 1]^3`. */
  readonly vx: number;
  readonly vy: number;
  readonly vz: number;
  /** First edge neighbor offset in the face's neighbor plane (`pos + N + su*U`). */
  readonly s1x: number;
  readonly s1y: number;
  readonly s1z: number;
  /** Second edge neighbor offset in the face's neighbor plane (`pos + N + sv*V`). */
  readonly s2x: number;
  readonly s2y: number;
  readonly s2z: number;
  /** Diagonal corner neighbor offset in the face's neighbor plane (`pos + N + su*U + sv*V`). */
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
}

interface FaceDescriptor {
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  /** Axis index for world-space U coordinate (0=x, 1=y, 2=z). */
  readonly uAxis: 0 | 1 | 2;
  /** Axis index for world-space V coordinate (0=x, 1=y, 2=z). */
  readonly vAxis: 0 | 1 | 2;
  /** Four corners in CCW front-facing order (`(v1-v0) x (v3-v0) = N`). */
  readonly corners: readonly [
    FaceCornerOffsets,
    FaceCornerOffsets,
    FaceCornerOffsets,
    FaceCornerOffsets,
  ];
}

function buildFaceDescriptor(
  nx: number,
  ny: number,
  nz: number,
  ux: number,
  uy: number,
  uz: number,
  vx: number,
  vy: number,
  vz: number,
  uAxis: 0 | 1 | 2,
  vAxis: 0 | 1 | 2,
): FaceDescriptor {
  const makeCorner = (su: -1 | 1, sv: -1 | 1): FaceCornerOffsets => ({
    vx: 0.5 + 0.5 * nx + 0.5 * su * ux + 0.5 * sv * vx,
    vy: 0.5 + 0.5 * ny + 0.5 * su * uy + 0.5 * sv * vy,
    vz: 0.5 + 0.5 * nz + 0.5 * su * uz + 0.5 * sv * vz,
    s1x: nx + su * ux,
    s1y: ny + su * uy,
    s1z: nz + su * uz,
    s2x: nx + sv * vx,
    s2y: ny + sv * vy,
    s2z: nz + sv * vz,
    cx: nx + su * ux + sv * vx,
    cy: ny + su * uy + sv * vy,
    cz: nz + su * uz + sv * vz,
  });

  return {
    nx,
    ny,
    nz,
    uAxis,
    vAxis,
    corners: [makeCorner(-1, -1), makeCorner(1, -1), makeCorner(1, 1), makeCorner(-1, 1)],
  };
}

/**
 * Six cardinal cube faces with exact right-handed tangent frames (`U x V = N`).
 * Every face's 4 corners are CCW when viewed from outside the voxel.
 */
const FACES: readonly FaceDescriptor[] = [
  // +X: U = (0, 0, -1), V = (0, 1, 0) -> U x V = (+1, 0, 0)
  buildFaceDescriptor(1, 0, 0, 0, 0, -1, 0, 1, 0, 2, 1),
  // -X: U = (0, 0, +1), V = (0, 1, 0) -> U x V = (-1, 0, 0)
  buildFaceDescriptor(-1, 0, 0, 0, 0, 1, 0, 1, 0, 2, 1),
  // +Y: U = (+1, 0, 0), V = (0, 0, -1) -> U x V = (0, +1, 0)
  buildFaceDescriptor(0, 1, 0, 1, 0, 0, 0, 0, -1, 0, 2),
  // -Y: U = (+1, 0, 0), V = (0, 0, +1) -> U x V = (0, -1, 0)
  buildFaceDescriptor(0, -1, 0, 1, 0, 0, 0, 0, 1, 0, 2),
  // +Z: U = (+1, 0, 0), V = (0, +1, 0) -> U x V = (0, 0, +1)
  buildFaceDescriptor(0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1),
  // -Z: U = (-1, 0, 0), V = (0, +1, 0) -> U x V = (0, 0, -1)
  buildFaceDescriptor(0, 0, -1, -1, 0, 0, 0, 1, 0, 0, 1),
];

/**
 * Compute standard 4-level voxel ambient occlusion (0 = fully occluded corner, 3 = open).
 * When both edge-adjacent neighbors are solid, the diagonal corner cannot admit light.
 */
export function computeCornerAo(side1: boolean, side2: boolean, corner: boolean): 0 | 1 | 2 | 3 {
  if (side1 && side2) {
    return 0;
  }
  const occluders = (side1 ? 1 : 0) + (side2 ? 1 : 0) + (corner ? 1 : 0);
  return (3 - occluders) as 0 | 1 | 2 | 3;
}

/**
 * Reusable geometry buffer container for one render layer (opaque terrain or translucent water).
 * Buffers are grown only on demand and reused across chunk rebuilds to eliminate per-frame GC churn.
 */
export class LayerMeshBuffer {
  positions: Float32Array;
  normals: Float32Array;
  colors: Float32Array;
  uvs: Float32Array | null;
  indices: Uint32Array;

  vertexCount = 0;
  indexCount = 0;

  private vertexCapacity: number;
  private indexCapacity: number;
  private readonly includeUvs: boolean;

  constructor(initialQuadCapacity: number, includeUvs: boolean) {
    const quads = Math.max(16, initialQuadCapacity);
    this.includeUvs = includeUvs;
    this.vertexCapacity = quads * 4;
    this.indexCapacity = quads * 6;
    this.positions = new Float32Array(this.vertexCapacity * 3);
    this.normals = new Float32Array(this.vertexCapacity * 3);
    this.colors = new Float32Array(this.vertexCapacity * 3);
    this.uvs = includeUvs ? new Float32Array(this.vertexCapacity * 2) : null;
    this.indices = new Uint32Array(this.indexCapacity);
  }

  reset(): void {
    this.vertexCount = 0;
    this.indexCount = 0;
  }

  ensureQuadCapacity(additionalQuads = 1): void {
    const neededVerts = this.vertexCount + additionalQuads * 4;
    const neededIndices = this.indexCount + additionalQuads * 6;
    if (neededVerts <= this.vertexCapacity && neededIndices <= this.indexCapacity) {
      return;
    }

    let nextVertCap = this.vertexCapacity;
    while (nextVertCap < neededVerts) {
      nextVertCap *= 2;
    }
    let nextIdxCap = this.indexCapacity;
    while (nextIdxCap < neededIndices) {
      nextIdxCap *= 2;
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

    if (this.includeUvs && this.uvs) {
      const nextUvs = new Float32Array(nextVertCap * 2);
      nextUvs.set(this.uvs.subarray(0, this.vertexCount * 2));
      this.uvs = nextUvs;
    }

    const nextIndices = new Uint32Array(nextIdxCap);
    nextIndices.set(this.indices.subarray(0, this.indexCount));
    this.indices = nextIndices;

    this.vertexCapacity = nextVertCap;
    this.indexCapacity = nextIdxCap;
  }
}

/**
 * Pre-allocated scratch buffers reused across all chunk remeshing passes.
 * Sizing for `chunkSize = 8` (default) covers even pathological checkerboard chunks without reallocating.
 */
export class ChunkMeshScratch {
  readonly opaque: LayerMeshBuffer;
  readonly water: LayerMeshBuffer;

  constructor(chunkSize = 8) {
    const voxelsPerChunk = Math.max(1, chunkSize * chunkSize * chunkSize);
    // Worst-case exposed faces in a chunk is bounded by ~3 * chunkSize^3 (3D checkerboard)
    // plus outer boundary faces; allocating for 3 * voxels + 6 * chunkSize^2 guarantees zero growth.
    const maxQuads = Math.max(24, voxelsPerChunk * 3 + chunkSize * chunkSize * 6);
    this.opaque = new LayerMeshBuffer(maxQuads, false);
    this.water = new LayerMeshBuffer(maxQuads, true);
  }

  reset(): void {
    this.opaque.reset();
    this.water.reset();
  }
}

function readCellOrEmpty(world: VoxelWorld, x: number, y: number, z: number): number {
  if (x < 0 || x >= world.width || y < 0 || y >= world.height || z < 0 || z >= world.depth) {
    return MaterialId.Empty;
  }
  return world.cells[y * world.strideY + z * world.strideZ + x] ?? MaterialId.Empty;
}

function axisCoord(axis: 0 | 1 | 2, x: number, y: number, z: number): number {
  if (axis === 0) return x;
  if (axis === 1) return y;
  return z;
}

/**
 * Mesh a single chunk `(cx, cy, cz)` of `world` into reusable opaque terrain and translucent water buffers.
 *
 * Visibility & culling rules:
 * - Out-of-bounds world coordinates are treated as `Empty` (air) so the diorama's outer cutaway strata render.
 * - Opaque voxels emit a face whenever the neighbor is `Empty` or `Water` (keeping submerged terrain visible).
 * - Water voxels emit a face ONLY when the neighbor is `Empty` (culling water-water interior faces and
 *   preventing coplanar z-fighting against opaque terrain walls).
 * - Opaque faces compute 4-corner per-vertex voxel AO and flip the quad diagonal based on AO anisotropy.
 */
export function meshVoxelChunk(
  world: VoxelWorld,
  cx: number,
  cy: number,
  cz: number,
  scratch: ChunkMeshScratch,
  palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE,
): void {
  scratch.reset();

  if (!world.inChunkBounds(cx, cy, cz)) {
    return;
  }

  const cs = world.chunkSize;
  const minX = cx * cs;
  const maxX = Math.min(world.width, minX + cs);
  const minY = cy * cs;
  const maxY = Math.min(world.height, minY + cs);
  const minZ = cz * cs;
  const maxZ = Math.min(world.depth, minZ + cs);

  const { cells, shades, strideY, strideZ, width, height, depth } = world;
  const lastX = width - 1;
  const lastY = height - 1;
  const lastZ = depth - 1;
  const rgbLut = palette.linearRgbLut;
  const opaqueBuf = scratch.opaque;
  const waterBuf = scratch.water;

  for (let y = minY; y < maxY; y += 1) {
    const yOffset = y * strideY;
    const interiorY = y > 0 && y < lastY;
    for (let z = minZ; z < maxZ; z += 1) {
      const rowOffset = yOffset + z * strideZ;
      const interiorYZ = interiorY && z > 0 && z < lastZ;
      for (let x = minX; x < maxX; x += 1) {
        const idx = rowOffset + x;
        const mat = cells[idx] ?? MaterialId.Empty;
        if (mat === MaterialId.Empty) {
          continue;
        }

        const isLiquid = palette.isLiquid(mat);
        const isOpaque = !isLiquid && palette.isOpaque(mat);
        if (!isOpaque && !isLiquid) {
          continue;
        }

        // Fast-path: buried interior opaque voxels have all 6 faces culled.
        if (
          isOpaque &&
          interiorYZ &&
          x > 0 &&
          x < lastX &&
          palette.isOpaque(cells[idx + strideY] ?? 0) &&
          palette.isOpaque(cells[idx - strideY] ?? 0) &&
          palette.isOpaque(cells[idx + 1] ?? 0) &&
          palette.isOpaque(cells[idx - 1] ?? 0) &&
          palette.isOpaque(cells[idx + strideZ] ?? 0) &&
          palette.isOpaque(cells[idx - strideZ] ?? 0)
        ) {
          continue;
        }

        const shade = shades[idx] ?? 0;
        const colorBase = palette.colorOffset(mat, shade);
        const baseR = rgbLut[colorBase] ?? 0;
        const baseG = rgbLut[colorBase + 1] ?? 0;
        const baseB = rgbLut[colorBase + 2] ?? 0;

        for (let f = 0; f < FACES.length; f += 1) {
          const face = FACES[f];
          if (!face) {
            continue;
          }

          const nx = face.nx;
          const ny = face.ny;
          const nz = face.nz;
          const adjX = x + nx;
          const adjY = y + ny;
          const adjZ = z + nz;
          const neighbor = readCellOrEmpty(world, adjX, adjY, adjZ);

          if (isOpaque) {
            // Cull only when adjacent voxel is also opaque; stay visible against air and translucent water.
            if (palette.isOpaque(neighbor)) {
              continue;
            }

            opaqueBuf.ensureQuadCapacity(1);
            const vStart = opaqueBuf.vertexCount;
            const posOut = opaqueBuf.positions;
            const normOut = opaqueBuf.normals;
            const colOut = opaqueBuf.colors;
            const idxOut = opaqueBuf.indices;

            const corners = face.corners;
            let ao0 = 3;
            let ao1 = 3;
            let ao2 = 3;
            let ao3 = 3;

            for (let c = 0; c < 4; c += 1) {
              const corner = corners[c];
              if (!corner) {
                continue;
              }
              const s1 = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.s1x, y + corner.s1y, z + corner.s1z),
              );
              const s2 = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.s2x, y + corner.s2y, z + corner.s2z),
              );
              const diag = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.cx, y + corner.cy, z + corner.cz),
              );
              const aoLevel = computeCornerAo(s1, s2, diag);
              if (c === 0) ao0 = aoLevel;
              else if (c === 1) ao1 = aoLevel;
              else if (c === 2) ao2 = aoLevel;
              else ao3 = aoLevel;

              const aoFactor = VOXEL_AO_CURVE[aoLevel] ?? 1.0;
              const vOff = (vStart + c) * 3;
              posOut[vOff] = x + corner.vx;
              posOut[vOff + 1] = y + corner.vy;
              posOut[vOff + 2] = z + corner.vz;

              normOut[vOff] = nx;
              normOut[vOff + 1] = ny;
              normOut[vOff + 2] = nz;

              colOut[vOff] = baseR * aoFactor;
              colOut[vOff + 1] = baseG * aoFactor;
              colOut[vOff + 2] = baseB * aoFactor;
            }

            // Anisotropy-aware diagonal selection: connect the brighter diagonal to avoid sawtooth shading.
            const iStart = opaqueBuf.indexCount;
            if (ao0 + ao2 >= ao1 + ao3) {
              idxOut[iStart] = vStart;
              idxOut[iStart + 1] = vStart + 1;
              idxOut[iStart + 2] = vStart + 2;
              idxOut[iStart + 3] = vStart;
              idxOut[iStart + 4] = vStart + 2;
              idxOut[iStart + 5] = vStart + 3;
            } else {
              idxOut[iStart] = vStart + 1;
              idxOut[iStart + 1] = vStart + 2;
              idxOut[iStart + 2] = vStart + 3;
              idxOut[iStart + 3] = vStart + 1;
              idxOut[iStart + 4] = vStart + 3;
              idxOut[iStart + 5] = vStart;
            }

            opaqueBuf.vertexCount = vStart + 4;
            opaqueBuf.indexCount = iStart + 6;
          } else {
            // Water emits faces ONLY against air/out-of-bounds:
            // - Water-to-water faces are culled internally.
            // - Water-to-opaque faces are culled because the opaque terrain face already renders cleanly.
            if (neighbor !== MaterialId.Empty) {
              continue;
            }

            // Estimate shallow-vs-deep optical tint (red attenuates faster than blue in deeper water).
            let waterDepth = 0;
            if (ny > 0) {
              for (let d = 1; d <= 4; d += 1) {
                const belowY = y - d;
                if (
                  belowY < 0 ||
                  !palette.isLiquid(cells[belowY * strideY + z * strideZ + x] ?? 0)
                ) {
                  break;
                }
                waterDepth += 1;
              }
            } else {
              for (let d = 1; d <= 4; d += 1) {
                const aboveY = y + d;
                if (
                  aboveY >= height ||
                  !palette.isLiquid(cells[aboveY * strideY + z * strideZ + x] ?? 0)
                ) {
                  break;
                }
                waterDepth += 1;
              }
            }

            const depthT = waterDepth * 0.25;
            const surfaceBoost = ny > 0 ? 1.07 : 0.96;
            const tintR = surfaceBoost * (1.0 - depthT * 0.28);
            const tintG = surfaceBoost * (1.0 - depthT * 0.16);
            const tintB = surfaceBoost * (1.0 - depthT * 0.06);

            waterBuf.ensureQuadCapacity(1);
            const vStart = waterBuf.vertexCount;
            const posOut = waterBuf.positions;
            const normOut = waterBuf.normals;
            const colOut = waterBuf.colors;
            const uvOut = waterBuf.uvs;
            const idxOut = waterBuf.indices;

            const corners = face.corners;
            let ao0 = 3;
            let ao1 = 3;
            let ao2 = 3;
            let ao3 = 3;

            for (let c = 0; c < 4; c += 1) {
              const corner = corners[c];
              if (!corner) {
                continue;
              }
              const s1 = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.s1x, y + corner.s1y, z + corner.s1z),
              );
              const s2 = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.s2x, y + corner.s2y, z + corner.s2z),
              );
              const diag = palette.isAoOccluder(
                readCellOrEmpty(world, x + corner.cx, y + corner.cy, z + corner.cz),
              );
              const aoLevel = computeCornerAo(s1, s2, diag);
              if (c === 0) ao0 = aoLevel;
              else if (c === 1) ao1 = aoLevel;
              else if (c === 2) ao2 = aoLevel;
              else ao3 = aoLevel;

              // Softer shoreline contact AO for translucent water so banks read cleanly.
              const rawAo = VOXEL_AO_CURVE[aoLevel] ?? 1.0;
              const waterAo = 0.65 + 0.35 * rawAo;

              const wx = x + corner.vx;
              const wy = y + corner.vy;
              const wz = z + corner.vz;

              const vOff = (vStart + c) * 3;
              posOut[vOff] = wx;
              posOut[vOff + 1] = wy;
              posOut[vOff + 2] = wz;

              normOut[vOff] = nx;
              normOut[vOff + 1] = ny;
              normOut[vOff + 2] = nz;

              colOut[vOff] = Math.min(1, baseR * tintR * waterAo);
              colOut[vOff + 1] = Math.min(1, baseG * tintG * waterAo);
              colOut[vOff + 2] = Math.min(1, baseB * tintB * waterAo);

              if (uvOut) {
                const uvOff = (vStart + c) * 2;
                uvOut[uvOff] = axisCoord(face.uAxis, wx, wy, wz) * WATER_UV_SCALE;
                uvOut[uvOff + 1] = axisCoord(face.vAxis, wx, wy, wz) * WATER_UV_SCALE;
              }
            }

            const iStart = waterBuf.indexCount;
            if (ao0 + ao2 >= ao1 + ao3) {
              idxOut[iStart] = vStart;
              idxOut[iStart + 1] = vStart + 1;
              idxOut[iStart + 2] = vStart + 2;
              idxOut[iStart + 3] = vStart;
              idxOut[iStart + 4] = vStart + 2;
              idxOut[iStart + 5] = vStart + 3;
            } else {
              idxOut[iStart] = vStart + 1;
              idxOut[iStart + 1] = vStart + 2;
              idxOut[iStart + 2] = vStart + 3;
              idxOut[iStart + 3] = vStart + 1;
              idxOut[iStart + 4] = vStart + 3;
              idxOut[iStart + 5] = vStart;
            }

            waterBuf.vertexCount = vStart + 4;
            waterBuf.indexCount = iStart + 6;
          }
        }
      }
    }
  }
}

/**
 * Pure, DOM-free incremental dirty-chunk rebuild scheduler synchronized with `VoxelWorld`.
 *
 * - On the first frame for a given world (or when dimensions change), schedules a full chunk build
 *   and clears any pending dirty flags on `world`.
 * - On subsequent frames, consumes `world.consumeDirtyChunks(...)` with zero allocations.
 * - Expands diagonal AO neighbor chunks whenever two or three orthogonal face neighbors of a dirty
 *   chunk are also dirty (an edge or corner voxel edit), preserving 100% accurate cross-chunk AO
 *   without altering `VoxelWorld`'s dirty-chunk tracking semantics.
 */
export class ChunkRebuildQueue {
  private trackedWorld: VoxelWorld | null = null;
  private chunksX = 0;
  private chunksY = 0;
  private chunksZ = 0;
  private chunkCount = 0;

  private rawDirtyMask: Uint8Array = new Uint8Array(0);
  private finalMask: Uint8Array = new Uint8Array(0);
  private rawDirtyList: Int32Array = new Int32Array(0);
  private rebuildList: Int32Array = new Int32Array(0);

  private rawCount = 0;
  private rebuildCount = 0;
  private lastRebuilt = 0;
  private totalRebuilt = 0;

  private readonly collectDirtyChunk = (
    _cx: number,
    _cy: number,
    _cz: number,
    chunkIndex: number,
  ): void => {
    this.rawDirtyMask[chunkIndex] = 1;
    this.finalMask[chunkIndex] = 1;
    this.rawDirtyList[this.rawCount] = chunkIndex;
    this.rawCount += 1;
    this.rebuildList[this.rebuildCount] = chunkIndex;
    this.rebuildCount += 1;
  };

  private enqueueIfUnmarked(nx: number, ny: number, nz: number): void {
    const nIdx = (ny * this.chunksZ + nz) * this.chunksX + nx;
    if (this.finalMask[nIdx] === 0) {
      this.finalMask[nIdx] = 1;
      this.rebuildList[this.rebuildCount] = nIdx;
      this.rebuildCount += 1;
    }
  }

  get lastRebuiltCount(): number {
    return this.lastRebuilt;
  }

  get totalRebuiltCount(): number {
    return this.totalRebuilt;
  }

  reset(): void {
    this.trackedWorld = null;
    this.lastRebuilt = 0;
  }

  /**
   * Collect every chunk that requires remeshing for this frame and invoke `onRebuild` for each.
   * Returns the number of chunks rebuilt (zero allocations in steady state).
   */
  sync(
    world: VoxelWorld,
    onRebuild: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): number {
    const needsFullBuild =
      this.trackedWorld !== world ||
      this.chunksX !== world.chunksX ||
      this.chunksY !== world.chunksY ||
      this.chunksZ !== world.chunksZ;

    if (needsFullBuild) {
      this.trackedWorld = world;
      this.chunksX = world.chunksX;
      this.chunksY = world.chunksY;
      this.chunksZ = world.chunksZ;
      this.chunkCount = world.chunkCount;

      if (this.rawDirtyMask.length < this.chunkCount) {
        this.rawDirtyMask = new Uint8Array(this.chunkCount);
        this.finalMask = new Uint8Array(this.chunkCount);
        this.rawDirtyList = new Int32Array(this.chunkCount);
        this.rebuildList = new Int32Array(this.chunkCount);
      } else {
        this.rawDirtyMask.fill(0, 0, this.chunkCount);
        this.finalMask.fill(0, 0, this.chunkCount);
      }

      world.clearDirtyChunks();

      let idx = 0;
      for (let cy = 0; cy < this.chunksY; cy += 1) {
        for (let cz = 0; cz < this.chunksZ; cz += 1) {
          for (let cx = 0; cx < this.chunksX; cx += 1) {
            onRebuild(cx, cy, cz, idx);
            idx += 1;
          }
        }
      }

      this.lastRebuilt = this.chunkCount;
      this.totalRebuilt += this.chunkCount;
      return this.chunkCount;
    }

    if (world.dirtyChunkCount === 0) {
      this.lastRebuilt = 0;
      return 0;
    }

    const rawMask = this.rawDirtyMask;
    const finalMask = this.finalMask;
    const rawList = this.rawDirtyList;
    const rebuildList = this.rebuildList;
    this.rawCount = 0;
    this.rebuildCount = 0;

    world.consumeDirtyChunks(this.collectDirtyChunk);

    const cxCount = this.chunksX;
    const cyCount = this.chunksY;
    const czCount = this.chunksZ;
    const layerStride = cxCount * czCount;

    // Expand diagonal edge/corner AO neighbors when orthogonal face neighbors of a chunk are dirty.
    for (let i = 0; i < this.rawCount; i += 1) {
      const idx = rawList[i] ?? 0;
      const cy = Math.floor(idx / layerStride);
      const rem = idx - cy * layerStride;
      const cz = Math.floor(rem / cxCount);
      const cx = rem - cz * cxCount;

      const hasNegX = cx > 0 && rawMask[idx - 1] !== 0;
      const hasPosX = cx + 1 < cxCount && rawMask[idx + 1] !== 0;
      const hasNegY = cy > 0 && rawMask[idx - layerStride] !== 0;
      const hasPosY = cy + 1 < cyCount && rawMask[idx + layerStride] !== 0;
      const hasNegZ = cz > 0 && rawMask[idx - cxCount] !== 0;
      const hasPosZ = cz + 1 < czCount && rawMask[idx + cxCount] !== 0;

      // XY edge diagonals
      if (hasNegX && hasNegY) this.enqueueIfUnmarked(cx - 1, cy - 1, cz);
      if (hasPosX && hasNegY) this.enqueueIfUnmarked(cx + 1, cy - 1, cz);
      if (hasNegX && hasPosY) this.enqueueIfUnmarked(cx - 1, cy + 1, cz);
      if (hasPosX && hasPosY) this.enqueueIfUnmarked(cx + 1, cy + 1, cz);

      // XZ edge diagonals
      if (hasNegX && hasNegZ) this.enqueueIfUnmarked(cx - 1, cy, cz - 1);
      if (hasPosX && hasNegZ) this.enqueueIfUnmarked(cx + 1, cy, cz - 1);
      if (hasNegX && hasPosZ) this.enqueueIfUnmarked(cx - 1, cy, cz + 1);
      if (hasPosX && hasPosZ) this.enqueueIfUnmarked(cx + 1, cy, cz + 1);

      // YZ edge diagonals
      if (hasNegY && hasNegZ) this.enqueueIfUnmarked(cx, cy - 1, cz - 1);
      if (hasPosY && hasNegZ) this.enqueueIfUnmarked(cx, cy + 1, cz - 1);
      if (hasNegY && hasPosZ) this.enqueueIfUnmarked(cx, cy - 1, cz + 1);
      if (hasPosY && hasPosZ) this.enqueueIfUnmarked(cx, cy + 1, cz + 1);

      // XYZ 3D corner diagonals
      if (hasNegX && hasNegY && hasNegZ) this.enqueueIfUnmarked(cx - 1, cy - 1, cz - 1);
      if (hasPosX && hasNegY && hasNegZ) this.enqueueIfUnmarked(cx + 1, cy - 1, cz - 1);
      if (hasNegX && hasPosY && hasNegZ) this.enqueueIfUnmarked(cx - 1, cy + 1, cz - 1);
      if (hasPosX && hasPosY && hasNegZ) this.enqueueIfUnmarked(cx + 1, cy + 1, cz - 1);
      if (hasNegX && hasNegY && hasPosZ) this.enqueueIfUnmarked(cx - 1, cy - 1, cz + 1);
      if (hasPosX && hasNegY && hasPosZ) this.enqueueIfUnmarked(cx + 1, cy - 1, cz + 1);
      if (hasNegX && hasPosY && hasPosZ) this.enqueueIfUnmarked(cx - 1, cy + 1, cz + 1);
      if (hasPosX && hasPosY && hasPosZ) this.enqueueIfUnmarked(cx + 1, cy + 1, cz + 1);
    }

    for (let i = 0; i < this.rawCount; i += 1) {
      rawMask[rawList[i] ?? 0] = 0;
    }

    for (let i = 0; i < this.rebuildCount; i += 1) {
      const idx = rebuildList[i] ?? 0;
      finalMask[idx] = 0;
      const cy = Math.floor(idx / layerStride);
      const rem = idx - cy * layerStride;
      const cz = Math.floor(rem / cxCount);
      const cx = rem - cz * cxCount;
      onRebuild(cx, cy, cz, idx);
    }

    this.lastRebuilt = this.rebuildCount;
    this.totalRebuilt += this.rebuildCount;
    return this.rebuildCount;
  }
}
