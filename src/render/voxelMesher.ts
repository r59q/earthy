import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import type { ChunkMeshScratch, LayerMeshBuffer } from "./voxelMeshBuffers.ts";

export { ChunkRebuildQueue, type ChunkRebuildSyncOptions } from "./chunkRebuildQueue.ts";
export { ChunkMeshScratch, LayerMeshBuffer } from "./voxelMeshBuffers.ts";

/** Read-only subset shared by live worlds and terrain snapshots in the meshing worker. */
export type MeshWorld = Pick<
  VoxelWorld,
  | "width"
  | "height"
  | "depth"
  | "chunkSize"
  | "chunksX"
  | "chunksY"
  | "chunksZ"
  | "storage"
  | "hasLiquidVoxels"
  | "getCell"
  | "getShade"
  | "inChunkBounds"
  | "isChunkEmpty"
  | "isChunkUniformOpaque"
>;

export type VoxelAoCurve = readonly [number, number, number, number];

/**
 * Linear-space brightness multipliers for voxel AO levels 0 (deepest corner) through 3 (open).
 * Tuned for physically based lighting + ACES tone mapping so crater walls and strata crevices
 * read crisply without crushing shadowed pockets to pure black.
 */
export const VOXEL_AO_CURVE: VoxelAoCurve = [0.36, 0.56, 0.78, 1.0];

/**
 * Softer shoreline contact AO curve for translucent water so banks read cleanly without dark bands.
 */
export const WATER_AO_CURVE: VoxelAoCurve = [
  0.65 + 0.35 * VOXEL_AO_CURVE[0],
  0.65 + 0.35 * VOXEL_AO_CURVE[1],
  0.65 + 0.35 * VOXEL_AO_CURVE[2],
  0.65 + 0.35 * VOXEL_AO_CURVE[3],
];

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
  readonly ux: number;
  readonly uy: number;
  readonly uz: number;
  readonly vx: number;
  readonly vy: number;
  readonly vz: number;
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
    ux,
    uy,
    uz,
    vx,
    vy,
    vz,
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

export interface MeshChunkOptions {
  /** Omit `-Y` faces on `y = 0` voxels resting flush against an opaque studio floor. */
  readonly cullBottomBoundary?: boolean;
  /** Merge coplanar opaque faces sharing material, shade, and uniform 4-corner AO into larger quads. */
  readonly greedy?: boolean;
}

function readCellOrEmpty(world: MeshWorld, x: number, y: number, z: number): number {
  return world.getCell(x, y, z);
}

function readLocalOrWorldCell(
  world: MeshWorld,
  chunkCells: Uint8Array | null | undefined,
  uniformMat: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  cs: number,
  chunkArea: number,
  x: number,
  y: number,
  z: number,
): number {
  if (x >= minX && x < maxX && y >= minY && y < maxY && z >= minZ && z < maxZ) {
    if (!chunkCells) {
      return uniformMat;
    }
    return chunkCells[(y - minY) * chunkArea + (z - minZ) * cs + (x - minX)] ?? MaterialId.Empty;
  }
  return world.getCell(x, y, z);
}

function axisCoord(axis: 0 | 1 | 2, x: number, y: number, z: number): number {
  if (axis === 0) return x;
  if (axis === 1) return y;
  return z;
}

/**
 * Emit a single CCW-wound face quad with 4-corner voxel AO, AO-anisotropy-aware diagonal selection,
 * and optional world-aligned UVs into `out` without allocating.
 */
function emitFaceQuad(
  world: MeshWorld,
  palette: MaterialRenderPalette,
  out: LayerMeshBuffer,
  face: FaceDescriptor,
  x: number,
  y: number,
  z: number,
  r: number,
  g: number,
  b: number,
  roughness: number,
  aoCurve: VoxelAoCurve,
  uvScale: number,
  materialId = 0,
  wet = 0,
  submerged = 0,
): void {
  out.ensureQuadCapacity(1);
  const vStart = out.vertexCount;
  const posOut = out.positions;
  const normOut = out.normals;
  const colOut = out.colors;
  const roughOut = out.roughness;
  const metaOut = out.terrainMeta;
  const uvOut = uvScale !== 0 ? out.uvs : null;
  const idxOut = out.indices;

  const { nx, ny, nz, ux, uy, uz, vx, vy, vz, uAxis, vAxis, corners } = face;
  const px = x + nx;
  const py = y + ny;
  const pz = z + nz;
  // Read the 4 shared cardinal edge neighbors in the 3x3 face-neighbor plane once each,
  // and short-circuit diagonal corner reads whenever both adjacent edges are already solid.
  const negU = palette.isAoOccluder(readCellOrEmpty(world, px - ux, py - uy, pz - uz));
  const posU = palette.isAoOccluder(readCellOrEmpty(world, px + ux, py + uy, pz + uz));
  const negV = palette.isAoOccluder(readCellOrEmpty(world, px - vx, py - vy, pz - vz));
  const posV = palette.isAoOccluder(readCellOrEmpty(world, px + vx, py + vy, pz + vz));

  const ao0 =
    negU && negV
      ? 0
      : computeCornerAo(
          negU,
          negV,
          palette.isAoOccluder(readCellOrEmpty(world, px - ux - vx, py - uy - vy, pz - uz - vz)),
        );
  const ao1 =
    posU && negV
      ? 0
      : computeCornerAo(
          posU,
          negV,
          palette.isAoOccluder(readCellOrEmpty(world, px + ux - vx, py + uy - vy, pz + uz - vz)),
        );
  const ao2 =
    posU && posV
      ? 0
      : computeCornerAo(
          posU,
          posV,
          palette.isAoOccluder(readCellOrEmpty(world, px + ux + vx, py + uy + vy, pz + uz + vz)),
        );
  const ao3 =
    negU && posV
      ? 0
      : computeCornerAo(
          negU,
          posV,
          palette.isAoOccluder(readCellOrEmpty(world, px - ux + vx, py - uy + vy, pz - uz + vz)),
        );

  for (let c = 0; c < 4; c += 1) {
    const corner = corners[c];
    if (!corner) {
      continue;
    }
    const aoLevel = c === 0 ? ao0 : c === 1 ? ao1 : c === 2 ? ao2 : ao3;

    const aoFactor = aoCurve[aoLevel] ?? 1.0;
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

    colOut[vOff] = Math.min(1, r * aoFactor);
    colOut[vOff + 1] = Math.min(1, g * aoFactor);
    colOut[vOff + 2] = Math.min(1, b * aoFactor);

    if (roughOut) {
      roughOut[vStart + c] = roughness;
    }
    if (metaOut) {
      const mOff = (vStart + c) * 4;
      metaOut[mOff] = materialId;
      metaOut[mOff + 1] = aoFactor;
      metaOut[mOff + 2] = wet;
      metaOut[mOff + 3] = submerged;
    }

    if (uvOut) {
      const uvOff = (vStart + c) * 2;
      uvOut[uvOff] = axisCoord(uAxis, wx, wy, wz) * uvScale;
      uvOut[uvOff + 1] = axisCoord(vAxis, wx, wy, wz) * uvScale;
    }
  }

  // Anisotropy-aware diagonal selection: connect the brighter diagonal to avoid sawtooth shading.
  const iStart = out.indexCount;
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

  out.vertexCount = vStart + 4;
  out.indexCount = iStart + 6;
}

/**
 * Emit a merged axis-aligned opaque quad spanning `spanU × spanV` voxels along the face's
 * right-handed `(U, V)` tangent axes with uniform corner AO and CCW winding.
 */
function emitGreedyOpaqueQuad(
  out: LayerMeshBuffer,
  faceIndex: number,
  x: number,
  y: number,
  z: number,
  spanU: number,
  spanV: number,
  r: number,
  g: number,
  b: number,
  roughness: number,
  ao0: number,
  ao1: number,
  ao2: number,
  ao3: number,
  materialId = 0,
): void {
  const face = FACES[faceIndex];
  if (!face) {
    return;
  }
  out.ensureQuadCapacity(1);
  const vStart = out.vertexCount;
  const posOut = out.positions;
  const normOut = out.normals;
  const colOut = out.colors;
  const roughOut = out.roughness;
  const metaOut = out.terrainMeta;
  const idxOut = out.indices;

  // Base corner (u0, v0) and tangent extents matching buildFaceDescriptor's CCW order.
  // Corner order: c0=(-U,-V), c1=(+U,-V), c2=(+U,+V), c3=(-U,+V).
  let p0x = x;
  let p0y = y;
  let p0z = z;
  let ux = 0;
  const uy = 0;
  let uz = 0;
  const vx = 0;
  let vy = 0;
  let vz = 0;
  switch (faceIndex) {
    case 0: // +X: plane x+1, U=(0,0,-1), V=(0,1,0) -> c0=(x+1, y, z+1)
      p0x = x + 1;
      p0y = y;
      p0z = z + 1;
      uz = -spanU;
      vy = spanV;
      break;
    case 1: // -X: plane x, U=(0,0,+1), V=(0,1,0) -> c0=(x, y, z)
      uz = spanU;
      vy = spanV;
      break;
    case 2: // +Y: plane y+1, U=(+1,0,0), V=(0,0,-1) -> c0=(x, y+1, z+1)
      p0y = y + 1;
      p0z = z + 1;
      ux = spanU;
      vz = -spanV;
      break;
    case 3: // -Y: plane y, U=(+1,0,0), V=(0,0,+1) -> c0=(x, y, z)
      ux = spanU;
      vz = spanV;
      break;
    case 4: // +Z: plane z+1, U=(+1,0,0), V=(0,1,0) -> c0=(x, y, z+1)
      p0z = z + 1;
      ux = spanU;
      vy = spanV;
      break;
    default: // -Z: plane z, U=(-1,0,0), V=(0,1,0) -> c0=(x+1, y, z)
      p0x = x + 1;
      ux = -spanU;
      vy = spanV;
      break;
  }

  const { nx, ny, nz } = face;
  const f0 = VOXEL_AO_CURVE[ao0] ?? 1;
  const f1 = VOXEL_AO_CURVE[ao1] ?? 1;
  const f2 = VOXEL_AO_CURVE[ao2] ?? 1;
  const f3 = VOXEL_AO_CURVE[ao3] ?? 1;

  // c0 = p0, c1 = p0 + U, c2 = p0 + U + V, c3 = p0 + V
  for (let c = 0; c < 4; c += 1) {
    const hasU = c === 1 || c === 2 ? 1 : 0;
    const hasV = c === 2 || c === 3 ? 1 : 0;
    const vOff = (vStart + c) * 3;
    posOut[vOff] = p0x + ux * hasU + vx * hasV;
    posOut[vOff + 1] = p0y + uy * hasU + vy * hasV;
    posOut[vOff + 2] = p0z + uz * hasU + vz * hasV;
    normOut[vOff] = nx;
    normOut[vOff + 1] = ny;
    normOut[vOff + 2] = nz;
    const f = c === 0 ? f0 : c === 1 ? f1 : c === 2 ? f2 : f3;
    colOut[vOff] = Math.min(1, r * f);
    colOut[vOff + 1] = Math.min(1, g * f);
    colOut[vOff + 2] = Math.min(1, b * f);
    if (roughOut) {
      roughOut[vStart + c] = roughness;
    }
    if (metaOut) {
      const mOff = (vStart + c) * 4;
      metaOut[mOff] = materialId;
      metaOut[mOff + 1] = f;
      metaOut[mOff + 2] = 0;
      metaOut[mOff + 3] = 0;
    }
  }

  const iStart = out.indexCount;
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

  out.vertexCount = vStart + 4;
  out.indexCount = iStart + 6;
}

/**
 * Mesh opaque faces of a chunk using 2D slice greedy merging for coplanar faces sharing
 * identical `(material, shade, ao0..ao3)`. Only uniform-AO faces (`ao0 === ao1 === ao2 === ao3`)
 * merge across multiple voxels so corner AO gradients remain 100% identical to per-voxel meshing.
 */
let greedySliceStateScratch = new Uint8Array(64);

function ensureGreedySliceState(spanY: number): Uint8Array {
  if (greedySliceStateScratch.length < spanY) {
    greedySliceStateScratch = new Uint8Array(spanY);
  }
  return greedySliceStateScratch;
}

function meshOpaqueGreedy(
  world: MeshWorld,
  cx: number,
  cy: number,
  cz: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  scratch: ChunkMeshScratch,
  palette: MaterialRenderPalette,
  cullBottomBoundary: boolean,
): boolean {
  const storage = world.storage;
  const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
  const chunkCells = storage.cells[chunkIdx];
  const chunkShades = storage.shades[chunkIdx];
  const uniformMat = storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty;
  const cs = storage.chunkSize;
  const chunkArea = storage.chunkArea;
  const opaqueMask = palette.opaqueMask;
  const liquidMask = palette.liquidMask;
  const rgbLut = palette.linearRgbLut;
  const opaqueBuf = scratch.opaque;

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;
  const maxPlaneArea = Math.max(spanX * spanY, spanX * spanZ, spanY * spanZ);
  const mask = scratch.ensureGreedyMaskSize(maxPlaneArea);

  // Precompute per-Y-slice occupancy state (`0` = no opaque, `1` = mixed, `2` = full opaque)
  // and per-chunk liquid presence in a single linear pass so empty sky slices, buried solid slices,
  // and non-liquid chunks are skipped cleanly.
  let minOpaqueLy = 0;
  let maxOpaqueLy = spanY - 1;
  let sliceState: Uint8Array | null = null;
  let chunkHasLiquid = false;
  if (chunkCells) {
    sliceState = ensureGreedySliceState(spanY);
    const sliceCells = spanX * spanZ;
    minOpaqueLy = spanY;
    maxOpaqueLy = -1;
    for (let ly = 0; ly < spanY; ly += 1) {
      const yOff = ly * chunkArea;
      let opaqueCount = 0;
      for (let lz = 0; lz < spanZ; lz += 1) {
        const rowOff = yOff + lz * cs;
        for (let lx = 0; lx < spanX; lx += 1) {
          const mat = chunkCells[rowOff + lx] ?? MaterialId.Empty;
          if (mat !== MaterialId.Empty) {
            if ((opaqueMask[mat] ?? 0) !== 0) {
              opaqueCount += 1;
            } else if ((liquidMask[mat] ?? 0) !== 0) {
              chunkHasLiquid = true;
            }
          }
        }
      }
      if (opaqueCount === 0) {
        sliceState[ly] = 0;
      } else {
        sliceState[ly] = opaqueCount === sliceCells ? 2 : 1;
        if (ly < minOpaqueLy) minOpaqueLy = ly;
        if (ly > maxOpaqueLy) maxOpaqueLy = ly;
      }
    }
    if (maxOpaqueLy < minOpaqueLy) {
      return chunkHasLiquid;
    }
  } else {
    if ((liquidMask[uniformMat] ?? 0) !== 0) {
      return true;
    }
    if ((opaqueMask[uniformMat] ?? 0) === 0) {
      return false;
    }
  }

  // Zero mask once; Pass 2 clears every non-zero cell in the populated sub-rect after each slice.
  mask.fill(0, 0, maxPlaneArea);

  // Face index order: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z.
  // For each face, sweep slice axis D, and greedy-merge across (V outer, U inner) in positive local indices.
  for (let faceIndex = 0; faceIndex < 6; faceIndex += 1) {
    const face = FACES[faceIndex];
    if (!face) continue;

    let dMin = 0;
    let dMax = 0;
    let uLen = 0;
    let vLen = 0;
    if (faceIndex === 0 || faceIndex === 1) {
      dMin = minX;
      dMax = maxX;
      uLen = spanZ;
      vLen = spanY;
    } else if (faceIndex === 2 || faceIndex === 3) {
      dMin = minY;
      dMax = maxY;
      uLen = spanX;
      vLen = spanZ;
    } else {
      dMin = minZ;
      dMax = maxZ;
      uLen = spanX;
      vLen = spanY;
    }

    const { nx, ny, nz, ux, uy, uz, vx, vy, vz } = face;
    const neighborDelta = ny * chunkArea + nz * cs + nx;
    const boundarySliceD = faceIndex === 0 || faceIndex === 2 || faceIndex === 4 ? dMax - 1 : dMin;
    const adjCx = cx + nx;
    const adjCy = cy + ny;
    const adjCz = cz + nz;
    const adjInBounds = world.inChunkBounds(adjCx, adjCy, adjCz);
    const adjUniformOpaque =
      adjInBounds && world.isChunkUniformOpaque(adjCx, adjCy, adjCz, opaqueMask);
    const adjEmpty = !adjInBounds || world.isChunkEmpty(adjCx, adjCy, adjCz);

    const sliceStart = chunkCells ? dMin : boundarySliceD;
    const sliceEnd = chunkCells ? dMax : boundarySliceD + 1;
    const isYFace = faceIndex === 2 || faceIndex === 3;
    const viStart = !isYFace && sliceState ? minOpaqueLy : 0;
    const viEnd = !isYFace && sliceState ? maxOpaqueLy + 1 : vLen;

    for (let d = sliceStart; d < sliceEnd; d += 1) {
      if (cullBottomBoundary && faceIndex === 3 && d === 0) {
        continue;
      }
      const isBoundarySlice = d === boundarySliceD;
      if (isBoundarySlice && adjUniformOpaque) {
        continue;
      }
      if (isYFace && sliceState) {
        const ly = d - minY;
        if (sliceState[ly] === 0) {
          continue;
        }
        if (!isBoundarySlice && sliceState[ly + ny] === 2) {
          continue;
        }
      }

      let minUi = uLen;
      let maxUi = -1;
      let minVi = vLen;
      let maxVi = -1;

      // Pass 1: build face key mask on this slice and track tight populated bounds.
      for (let vi = viStart; vi < viEnd; vi += 1) {
        if (!isYFace && sliceState) {
          const st = sliceState[vi] ?? 0;
          if (st === 0 || (!isBoundarySlice && st === 2)) {
            continue;
          }
        }
        const rowBase = vi * uLen;
        for (let ui = 0; ui < uLen; ui += 1) {
          let x: number;
          let y: number;
          let z: number;
          if (faceIndex === 0 || faceIndex === 1) {
            x = d;
            y = minY + vi;
            z = faceIndex === 0 ? maxZ - 1 - ui : minZ + ui;
          } else if (faceIndex === 2 || faceIndex === 3) {
            x = minX + ui;
            y = d;
            z = faceIndex === 2 ? maxZ - 1 - vi : minZ + vi;
          } else {
            x = faceIndex === 5 ? maxX - 1 - ui : minX + ui;
            y = minY + vi;
            z = d;
          }

          const localIdx = (y - minY) * chunkArea + (z - minZ) * cs + (x - minX);
          const mat = chunkCells ? (chunkCells[localIdx] ?? MaterialId.Empty) : uniformMat;
          if (mat === MaterialId.Empty || (opaqueMask[mat] ?? 0) === 0) {
            continue;
          }
          let neighbor: number;
          if (!isBoundarySlice && chunkCells) {
            neighbor = chunkCells[localIdx + neighborDelta] ?? MaterialId.Empty;
          } else if (adjEmpty) {
            neighbor = MaterialId.Empty;
          } else {
            neighbor = readCellOrEmpty(world, x + nx, y + ny, z + nz);
          }
          if ((opaqueMask[neighbor] ?? 0) !== 0) {
            continue;
          }

          // Read the 4 cardinal edge neighbors in the 3x3 face-neighbor plane once each,
          // and skip diagonal corner reads when both adjacent edges are already solid.
          const px = x + nx;
          const py = y + ny;
          const pz = z + nz;
          const negU =
            (opaqueMask[
              readLocalOrWorldCell(
                world,
                chunkCells,
                uniformMat,
                minX,
                maxX,
                minY,
                maxY,
                minZ,
                maxZ,
                cs,
                chunkArea,
                px - ux,
                py - uy,
                pz - uz,
              )
            ] ?? 0) !== 0;
          const posU =
            (opaqueMask[
              readLocalOrWorldCell(
                world,
                chunkCells,
                uniformMat,
                minX,
                maxX,
                minY,
                maxY,
                minZ,
                maxZ,
                cs,
                chunkArea,
                px + ux,
                py + uy,
                pz + uz,
              )
            ] ?? 0) !== 0;
          const negV =
            (opaqueMask[
              readLocalOrWorldCell(
                world,
                chunkCells,
                uniformMat,
                minX,
                maxX,
                minY,
                maxY,
                minZ,
                maxZ,
                cs,
                chunkArea,
                px - vx,
                py - vy,
                pz - vz,
              )
            ] ?? 0) !== 0;
          const posV =
            (opaqueMask[
              readLocalOrWorldCell(
                world,
                chunkCells,
                uniformMat,
                minX,
                maxX,
                minY,
                maxY,
                minZ,
                maxZ,
                cs,
                chunkArea,
                px + vx,
                py + vy,
                pz + vz,
              )
            ] ?? 0) !== 0;

          const ao0 =
            negU && negV
              ? 0
              : computeCornerAo(
                  negU,
                  negV,
                  (opaqueMask[
                    readLocalOrWorldCell(
                      world,
                      chunkCells,
                      uniformMat,
                      minX,
                      maxX,
                      minY,
                      maxY,
                      minZ,
                      maxZ,
                      cs,
                      chunkArea,
                      px - ux - vx,
                      py - uy - vy,
                      pz - uz - vz,
                    )
                  ] ?? 0) !== 0,
                );
          const ao1 =
            posU && negV
              ? 0
              : computeCornerAo(
                  posU,
                  negV,
                  (opaqueMask[
                    readLocalOrWorldCell(
                      world,
                      chunkCells,
                      uniformMat,
                      minX,
                      maxX,
                      minY,
                      maxY,
                      minZ,
                      maxZ,
                      cs,
                      chunkArea,
                      px + ux - vx,
                      py + uy - vy,
                      pz + uz - vz,
                    )
                  ] ?? 0) !== 0,
                );
          const ao2 =
            posU && posV
              ? 0
              : computeCornerAo(
                  posU,
                  posV,
                  (opaqueMask[
                    readLocalOrWorldCell(
                      world,
                      chunkCells,
                      uniformMat,
                      minX,
                      maxX,
                      minY,
                      maxY,
                      minZ,
                      maxZ,
                      cs,
                      chunkArea,
                      px + ux + vx,
                      py + uy + vy,
                      pz + uz + vz,
                    )
                  ] ?? 0) !== 0,
                );
          const ao3 =
            negU && posV
              ? 0
              : computeCornerAo(
                  negU,
                  posV,
                  (opaqueMask[
                    readLocalOrWorldCell(
                      world,
                      chunkCells,
                      uniformMat,
                      minX,
                      maxX,
                      minY,
                      maxY,
                      minZ,
                      maxZ,
                      cs,
                      chunkArea,
                      px - ux + vx,
                      py - uy + vy,
                      pz - uz + vz,
                    )
                  ] ?? 0) !== 0,
                );

          const shade = chunkShades ? (chunkShades[localIdx] ?? 0) & 3 : 0;
          // Pack non-zero key: bit 0 = 1 (occupied), bits 1..2 = shade, bits 3..10 = mat, bits 11..18 = ao0..ao3.
          const key =
            1 | (shade << 1) | (mat << 3) | (ao0 << 11) | (ao1 << 13) | (ao2 << 15) | (ao3 << 17);
          mask[rowBase + ui] = key;
          if (ui < minUi) minUi = ui;
          if (ui > maxUi) maxUi = ui;
          if (vi < minVi) minVi = vi;
          if (vi > maxVi) maxVi = vi;
        }
      }

      if (maxVi < minVi) {
        continue;
      }

      // Pass 2: greedily expand rectangles across the populated [minUi..maxUi] x [minVi..maxVi] rect.
      const uLimit = maxUi + 1;
      const vLimit = maxVi + 1;
      for (let vi = minVi; vi <= maxVi; vi += 1) {
        const rowBase = vi * uLen;
        for (let ui = minUi; ui < uLimit; ) {
          const key = mask[rowBase + ui] ?? 0;
          if (key === 0) {
            ui += 1;
            continue;
          }

          const shade = (key >>> 1) & 3;
          const mat = (key >>> 3) & 0xff;
          const ao0 = (key >>> 11) & 3;
          const ao1 = (key >>> 13) & 3;
          const ao2 = (key >>> 15) & 3;
          const ao3 = (key >>> 17) & 3;
          const uniformAo = ao0 === ao1 && ao1 === ao2 && ao2 === ao3;

          let w = 1;
          let h = 1;
          if (uniformAo) {
            while (ui + w < uLimit && mask[rowBase + ui + w] === key) {
              w += 1;
            }
            outer: while (vi + h < vLimit) {
              const nextRow = (vi + h) * uLen + ui;
              for (let k = 0; k < w; k += 1) {
                if (mask[nextRow + k] !== key) {
                  break outer;
                }
              }
              h += 1;
            }
            for (let dv = 0; dv < h; dv += 1) {
              const clearRow = (vi + dv) * uLen + ui;
              for (let du = 0; du < w; du += 1) {
                mask[clearRow + du] = 0;
              }
            }
          } else {
            mask[rowBase + ui] = 0;
          }

          let x: number;
          let y: number;
          let z: number;
          if (faceIndex === 0 || faceIndex === 1) {
            x = d;
            y = minY + vi;
            z = faceIndex === 0 ? maxZ - 1 - ui : minZ + ui;
          } else if (faceIndex === 2 || faceIndex === 3) {
            x = minX + ui;
            y = d;
            z = faceIndex === 2 ? maxZ - 1 - vi : minZ + vi;
          } else {
            x = faceIndex === 5 ? maxX - 1 - ui : minX + ui;
            y = minY + vi;
            z = d;
          }

          const colorBase = palette.colorOffset(mat, shade);
          emitGreedyOpaqueQuad(
            opaqueBuf,
            faceIndex,
            x,
            y,
            z,
            w,
            h,
            rgbLut[colorBase] ?? 0,
            rgbLut[colorBase + 1] ?? 0,
            rgbLut[colorBase + 2] ?? 0,
            palette.roughnessOf(mat),
            ao0,
            ao1,
            ao2,
            ao3,
            mat,
          );

          ui += w;
        }
      }
    }
  }

  return chunkHasLiquid;
}

/**
 * Mesh a single chunk `(cx, cy, cz)` of `world` into reusable opaque terrain and translucent water buffers.
 *
 * Visibility & culling rules:
 * - Out-of-bounds world coordinates are treated as `Empty` (air) so the diorama's outer cutaway strata render.
 * - Opaque voxels emit a face whenever the neighbor is `Empty` or `Water` (keeping submerged terrain visible).
 * - Water voxels emit a face ONLY when the neighbor is `Empty` (culling water-water interior faces and
 *   preventing coplanar z-fighting against opaque terrain walls).
 * - Emitted faces compute 4-corner per-vertex voxel AO (using a softer shoreline curve for water)
 *   and flip the quad diagonal based on AO anisotropy.
 */
export function meshVoxelChunk(
  world: MeshWorld,
  cx: number,
  cy: number,
  cz: number,
  scratch: ChunkMeshScratch,
  palette: MaterialRenderPalette = DEFAULT_MATERIAL_PALETTE,
  options?: MeshChunkOptions,
): void {
  scratch.reset();

  if (!world.inChunkBounds(cx, cy, cz) || world.isChunkEmpty(cx, cy, cz)) {
    return;
  }

  const cullBottomBoundary = options?.cullBottomBoundary ?? false;
  const useGreedyOpaque = options?.greedy ?? false;
  const opaqueMask = palette.opaqueMask;

  // O(1) skip for completely buried interior uniform solid chunks (e.g. deep bedrock inside hills).
  if (
    world.isChunkUniformOpaque(cx, cy, cz, opaqueMask) &&
    cx > 0 &&
    cx + 1 < world.chunksX &&
    cz > 0 &&
    cz + 1 < world.chunksZ &&
    cy + 1 < world.chunksY &&
    (cy > 0 || cullBottomBoundary) &&
    world.isChunkUniformOpaque(cx - 1, cy, cz, opaqueMask) &&
    world.isChunkUniformOpaque(cx + 1, cy, cz, opaqueMask) &&
    world.isChunkUniformOpaque(cx, cy, cz - 1, opaqueMask) &&
    world.isChunkUniformOpaque(cx, cy, cz + 1, opaqueMask) &&
    world.isChunkUniformOpaque(cx, cy + 1, cz, opaqueMask) &&
    (cy === 0 || world.isChunkUniformOpaque(cx, cy - 1, cz, opaqueMask))
  ) {
    return;
  }

  const cs = world.chunkSize;
  const minX = cx * cs;
  const maxX = Math.min(world.width, minX + cs);
  const minY = cy * cs;
  const maxY = Math.min(world.height, minY + cs);
  const minZ = cz * cs;
  const maxZ = Math.min(world.depth, minZ + cs);

  if (useGreedyOpaque) {
    const chunkHasLiquid = meshOpaqueGreedy(
      world,
      cx,
      cy,
      cz,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
      scratch,
      palette,
      cullBottomBoundary,
    );
    if (!world.hasLiquidVoxels || !chunkHasLiquid) {
      return;
    }
  }

  const storage = world.storage;
  const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
  const chunkCells = storage.cells[chunkIdx];
  const chunkShades = storage.shades[chunkIdx];
  const uniformMat = storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty;
  const chunkArea = storage.chunkArea;
  const { width, height, depth } = world;
  const lastX = width - 1;
  const lastY = height - 1;
  const lastZ = depth - 1;
  const rgbLut = palette.linearRgbLut;
  const liquidMask = palette.liquidMask;
  const opaqueBuf = scratch.opaque;
  const waterBuf = scratch.water;

  for (let y = minY; y < maxY; y += 1) {
    const localYOff = (y - minY) * chunkArea;
    const interiorY = y > 0 && y < lastY;
    for (let z = minZ; z < maxZ; z += 1) {
      const localRowOff = localYOff + (z - minZ) * cs;
      const interiorYZ = interiorY && z > 0 && z < lastZ;
      for (let x = minX; x < maxX; x += 1) {
        const localIdx = localRowOff + (x - minX);
        const mat = chunkCells ? (chunkCells[localIdx] ?? MaterialId.Empty) : uniformMat;
        if (mat === MaterialId.Empty) {
          continue;
        }

        const isLiquid = (liquidMask[mat] ?? 0) !== 0;
        if (useGreedyOpaque && !isLiquid) {
          continue;
        }
        const isOpaque = !isLiquid && (opaqueMask[mat] ?? 0) !== 0;
        if (!isOpaque && !isLiquid) {
          continue;
        }

        // Fast-path: buried interior opaque voxels have all 6 faces culled.
        if (
          isOpaque &&
          interiorYZ &&
          x > 0 &&
          x < lastX &&
          (opaqueMask[world.getCell(x, y + 1, z)] ?? 0) !== 0 &&
          (opaqueMask[world.getCell(x, y - 1, z)] ?? 0) !== 0 &&
          (opaqueMask[world.getCell(x + 1, y, z)] ?? 0) !== 0 &&
          (opaqueMask[world.getCell(x - 1, y, z)] ?? 0) !== 0 &&
          (opaqueMask[world.getCell(x, y, z + 1)] ?? 0) !== 0 &&
          (opaqueMask[world.getCell(x, y, z - 1)] ?? 0) !== 0
        ) {
          continue;
        }

        const shade = chunkShades ? (chunkShades[localIdx] ?? 0) : 0;
        const colorBase = palette.colorOffset(mat, shade);
        const baseR = rgbLut[colorBase] ?? 0;
        const baseG = rgbLut[colorBase + 1] ?? 0;
        const baseB = rgbLut[colorBase + 2] ?? 0;

        for (let f = 0; f < FACES.length; f += 1) {
          const face = FACES[f];
          if (!face) {
            continue;
          }

          const ny = face.ny;
          if (cullBottomBoundary && ny < 0 && y === 0) {
            continue;
          }
          const neighbor = readCellOrEmpty(world, x + face.nx, y + ny, z + face.nz);

          if (isOpaque) {
            // Cull only when adjacent voxel is also opaque; stay visible against air and translucent water.
            if ((opaqueMask[neighbor] ?? 0) !== 0) {
              continue;
            }

            const isNeighborLiquid = (liquidMask[neighbor] ?? 0) !== 0;
            emitFaceQuad(
              world,
              palette,
              opaqueBuf,
              face,
              x,
              y,
              z,
              baseR,
              baseG,
              baseB,
              palette.roughnessOf(mat),
              VOXEL_AO_CURVE,
              0,
              mat,
              isNeighborLiquid ? 1 : 0,
              isNeighborLiquid && ny > 0 ? 1 : 0,
            );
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
                if (belowY < 0 || (liquidMask[world.getCell(x, belowY, z)] ?? 0) === 0) {
                  break;
                }
                waterDepth += 1;
              }
            } else {
              for (let d = 1; d <= 4; d += 1) {
                const aboveY = y + d;
                if (aboveY >= height || (liquidMask[world.getCell(x, aboveY, z)] ?? 0) === 0) {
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

            emitFaceQuad(
              world,
              palette,
              waterBuf,
              face,
              x,
              y,
              z,
              baseR * tintR,
              baseG * tintG,
              baseB * tintB,
              0.08,
              WATER_AO_CURVE,
              WATER_UV_SCALE,
            );
          }
        }
      }
    }
  }
}
