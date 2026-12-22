import { MaterialId } from "../sim/materials.ts";
import { CHUNK_EMPTY, CHUNK_UNIFORM } from "../sim/voxelStorage.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE, type MaterialRenderPalette } from "./materialPalette.ts";
import type { ChunkMeshScratch, LayerMeshBuffer } from "./voxelMeshBuffers.ts";
import type { MeshChunkOptions } from "./voxelMesher.ts";

const PAD = 2;
const POSITION_SMOOTH_PASSES = 4;
const NORMAL_SMOOTH_PASSES = 4;
const AO_SMOOTH_PASSES = 1;
const SHEET_SMOOTH_WEIGHT = 0.58;
const CORNER_SMOOTH_WEIGHT = 0.28;
const NORMAL_BILATERAL_WEIGHT = 0.95;
const COARSE_NORMAL_NEIGHBOR_MIN_DOT = 0.48;
const SPLIT_NORMAL_REUSE_DOT = 0.999;
const WATER_UV_SCALE = 0.125;
const MIXED_MATERIAL = 255;

/**
 * 12 cube edges of a `2x2x2` dual cell with corner index `bit = (dy << 2) | (dz << 1) | dx`.
 */
const DUAL_CELL_EDGES: readonly (readonly [number, number])[] = [
  // X-edges
  [0, 1],
  [2, 3],
  [4, 5],
  [6, 7],
  // Y-edges
  [0, 4],
  [1, 5],
  [2, 6],
  [3, 7],
  // Z-edges
  [0, 2],
  [1, 3],
  [4, 6],
  [5, 7],
];

/**
 * Precomputed Surface Nets vertex offset `[ox, oy, oz]` in `[0, 1]^3` relative to
 * `(gx + 0.5, gy + 0.5, gz + 0.5)` for every 8-bit occupancy mask `0..255`.
 */
const SURFACE_NET_OFFSET_LUT = new Float32Array(256 * 3);

/**
 * Precomputed coarse outward normal `[nx, ny, nz]` for every 8-bit occupancy mask `0..255`
 * (used as fallback when a smooth gradient is degenerate).
 */
const SURFACE_NET_NORMAL_LUT = new Float32Array(256 * 3);

for (let mask = 1; mask < 255; mask += 1) {
  let sx = 0;
  let sy = 0;
  let sz = 0;
  let edgeCount = 0;

  for (let e = 0; e < DUAL_CELL_EDGES.length; e += 1) {
    const pair = DUAL_CELL_EDGES[e];
    if (!pair) continue;
    const c0 = pair[0];
    const c1 = pair[1];
    const b0 = (mask >>> c0) & 1;
    const b1 = (mask >>> c1) & 1;
    if (b0 !== b1) {
      sx += ((c0 & 1) + (c1 & 1)) * 0.5;
      sy += (((c0 >>> 2) & 1) + ((c1 >>> 2) & 1)) * 0.5;
      sz += (((c0 >>> 1) & 1) + ((c1 >>> 1) & 1)) * 0.5;
      edgeCount += 1;
    }
  }

  const off = mask * 3;
  if (edgeCount > 0) {
    const inv = 1 / edgeCount;
    SURFACE_NET_OFFSET_LUT[off] = sx * inv;
    SURFACE_NET_OFFSET_LUT[off + 1] = sy * inv;
    SURFACE_NET_OFFSET_LUT[off + 2] = sz * inv;
  } else {
    SURFACE_NET_OFFSET_LUT[off] = 0.5;
    SURFACE_NET_OFFSET_LUT[off + 1] = 0.5;
    SURFACE_NET_OFFSET_LUT[off + 2] = 0.5;
  }

  // Coarse outward normal points from solid corners toward empty corners.
  let nx = 0;
  let ny = 0;
  let nz = 0;
  for (let c = 0; c < 8; c += 1) {
    const solid = (mask >>> c) & 1;
    const sign = solid ? -1 : 1;
    nx += (c & 1 ? 1 : -1) * sign;
    ny += (c & 4 ? 1 : -1) * sign;
    nz += (c & 2 ? 1 : -1) * sign;
  }
  const len = Math.hypot(nx, ny, nz);
  if (len > 1e-6) {
    SURFACE_NET_NORMAL_LUT[off] = nx / len;
    SURFACE_NET_NORMAL_LUT[off + 1] = ny / len;
    SURFACE_NET_NORMAL_LUT[off + 2] = nz / len;
  } else {
    SURFACE_NET_NORMAL_LUT[off] = 0;
    SURFACE_NET_NORMAL_LUT[off + 1] = 1;
    SURFACE_NET_NORMAL_LUT[off + 2] = 0;
  }
}

/**
 * 4-tap symmetric Gaussian smoothing weights `[1, 3, 3, 1]` and derivative weights `[-1, -3, 3, 1]`
 * for evaluating exact, cross-chunk-identical smooth normals and hemisphere AO on a `4x4x4` voxel
 * stencil centered on each dual cell `(gx + 1, gy + 1, gz + 1)`.
 */
const GAUSS_W = [1, 3, 3, 1] as const;
const GAUSS_DW = [-1, -3, 3, 1] as const;
const STENCIL_OFFSET = [-1.5, -0.5, 0.5, 1.5] as const;

/** Precomputed 64-entry stencil tables for zero-overhead `4x4x4` smooth gradient & hemisphere AO. */
const STENCIL_WX = new Float32Array(64);
const STENCIL_WY = new Float32Array(64);
const STENCIL_WZ = new Float32Array(64);
const STENCIL_OX = new Float32Array(64);
const STENCIL_OY = new Float32Array(64);
const STENCIL_OZ = new Float32Array(64);
const STENCIL_AO_W = new Float32Array(64);
/** Precomputed AO contribution for exact `+Y` normal `(0, 1, 0)` (zero for `sy < 2`). */
const STENCIL_UP_AO = new Float32Array(64);
let TOTAL_HEMISPHERE_AO_WEIGHT = 0;

{
  let idx = 0;
  for (let dy = 0; dy < 4; dy += 1) {
    const wy = GAUSS_W[dy] ?? 1;
    const dwy = GAUSS_DW[dy] ?? 0;
    const oy = STENCIL_OFFSET[dy] ?? 0;
    for (let dz = 0; dz < 4; dz += 1) {
      const wz = GAUSS_W[dz] ?? 1;
      const dwz = GAUSS_DW[dz] ?? 0;
      const oz = STENCIL_OFFSET[dz] ?? 0;
      for (let dx = 0; dx < 4; dx += 1) {
        const wx = GAUSS_W[dx] ?? 1;
        const dwx = GAUSS_DW[dx] ?? 0;
        const ox = STENCIL_OFFSET[dx] ?? 0;

        // Negative gradient points from solid (1) toward air (0).
        STENCIL_WX[idx] = -dwx * wy * wz;
        STENCIL_WY[idx] = -wx * dwy * wz;
        STENCIL_WZ[idx] = -wx * wy * dwz;

        const dist = Math.hypot(ox, oy, oz);
        const invDist = 1 / dist;
        STENCIL_OX[idx] = ox * invDist;
        STENCIL_OY[idx] = oy * invDist;
        STENCIL_OZ[idx] = oz * invDist;
        // Closer surrounding voxels contribute stronger ambient occlusion.
        const aoW = 1 / (dist * dist);
        STENCIL_AO_W[idx] = aoW;
        // Reference full-hemisphere weight for normal (0, 1, 0) to normalize AO to [0, 1].
        if (oy > 0) {
          const oyNorm = oy * invDist;
          TOTAL_HEMISPHERE_AO_WEIGHT += oyNorm * aoW;
          if (oyNorm > 0.24) {
            STENCIL_UP_AO[idx] = (oyNorm - 0.1) * aoW;
          }
        }
        idx += 1;
      }
    }
  }
}

const INV_HEMISPHERE_AO_WEIGHT =
  TOTAL_HEMISPHERE_AO_WEIGHT > 1e-6 ? 1 / TOTAL_HEMISPHERE_AO_WEIGHT : 1;

interface SharpMaskProbe {
  readonly minMatches: number;
  readonly count: number;
  readonly dx0: number;
  readonly dy0: number;
  readonly dz0: number;
  readonly expect0: number;
  readonly dx1: number;
  readonly dy1: number;
  readonly dz1: number;
  readonly expect1: number;
  readonly dx2: number;
  readonly dy2: number;
  readonly dz2: number;
  readonly expect2: number;
}

interface FlatFaceDescriptor {
  readonly axis: 0 | 1 | 2;
  readonly sign: -1 | 1;
  readonly nx: number;
  readonly ny: number;
  readonly nz: number;
  readonly tanAxisA: 0 | 1 | 2;
  readonly tanAxisB: 0 | 1 | 2;
}

function flatFaceMask(axis: 0 | 1 | 2, normalSign: -1 | 1): number {
  if (axis === 0) return normalSign > 0 ? 0x55 : 0xaa;
  if (axis === 1) return normalSign > 0 ? 0x0f : 0xf0;
  return normalSign > 0 ? 0x33 : 0xcc;
}

function axisVec(axis: 0 | 1 | 2, step: number): readonly [number, number, number] {
  if (axis === 0) return [step, 0, 0];
  if (axis === 1) return [0, step, 0];
  return [0, 0, step];
}

/**
 * Lookup table mapping each of the 6 pure axis-aligned flat-face occupancy masks to its
 * plane normal and tangent axes. All other masks map to `null`.
 */
const FLAT_FACE_LUT: readonly (FlatFaceDescriptor | null)[] = (() => {
  const lut = new Array<FlatFaceDescriptor | null>(256).fill(null);
  const axes: readonly (0 | 1 | 2)[] = [0, 1, 2];
  const signs: readonly (-1 | 1)[] = [-1, 1];
  for (const axis of axes) {
    const tanAxisA: 0 | 1 | 2 = axis === 0 ? 1 : 0;
    const tanAxisB: 0 | 1 | 2 = axis === 2 ? 1 : 2;
    for (const sign of signs) {
      const [nx, ny, nz] = axisVec(axis, sign);
      lut[flatFaceMask(axis, sign)] = { axis, sign, nx, ny, nz, tanAxisA, tanAxisB };
    }
  }
  return lut;
})();

/**
 * Precomputed neighborhood probes identifying true 90° structural creases (2-plane wall edges,
 * 3-plane box corners, and floor/wall corner junctions) while leaving 1-voxel terrain staircase
 * slopes (`|Δy| <= 1`) completely smooth. Every probe stays strictly within `[-1, +1]^3` dual
 * cells so results are bit-for-bit identical across `PAD = 2` chunk boundaries.
 */
const SHARP_PROBE_LUT: readonly (SharpMaskProbe | null)[] = (() => {
  const lut = new Array<SharpMaskProbe | null>(256).fill(null);
  const signs: readonly (-1 | 1)[] = [-1, 1];
  const pairs: readonly (readonly [0 | 1 | 2, 0 | 1 | 2])[] = [
    [0, 1],
    [0, 2],
    [1, 2],
  ];

  // 1) 12 convex and 12 concave 2-plane 90° edges (both adjacent sides must be pure flat faces).
  for (const [a, b] of pairs) {
    for (const sa of signs) {
      const flatA = flatFaceMask(a, sa);
      for (const sb of signs) {
        const flatB = flatFaceMask(b, sb);

        // Convex edge: e.g. top edge or vertical outer corner of a masonry wall.
        const [cdx0, cdy0, cdz0] = axisVec(b, -sb);
        const [cdx1, cdy1, cdz1] = axisVec(a, -sa);
        lut[flatA & flatB] = {
          minMatches: 2,
          count: 2,
          dx0: cdx0,
          dy0: cdy0,
          dz0: cdz0,
          expect0: flatA,
          dx1: cdx1,
          dy1: cdy1,
          dz1: cdz1,
          expect1: flatB,
          dx2: 0,
          dy2: 0,
          dz2: 0,
          expect2: 0,
        };

        // Concave edge: e.g. base seam where a vertical wall meets a flat floor.
        const [vdx0, vdy0, vdz0] = axisVec(b, sb);
        const [vdx1, vdy1, vdz1] = axisVec(a, sa);
        lut[flatA | flatB] = {
          minMatches: 2,
          count: 2,
          dx0: vdx0,
          dy0: vdy0,
          dz0: vdz0,
          expect0: flatA,
          dx1: vdx1,
          dy1: vdy1,
          dz1: vdz1,
          expect1: flatB,
          dx2: 0,
          dy2: 0,
          dz2: 0,
          expect2: 0,
        };
      }
    }
  }

  // 2) 8 convex (1-solid) and 8 concave (7-solid) 3-plane corners.
  for (const sx of signs) {
    const flatX = flatFaceMask(0, sx);
    for (const sy of signs) {
      const flatY = flatFaceMask(1, sy);
      for (const sz of signs) {
        const flatZ = flatFaceMask(2, sz);
        lut[flatX & flatY & flatZ] = {
          minMatches: 2,
          count: 3,
          dx0: 0,
          dy0: -sy,
          dz0: -sz,
          expect0: flatX,
          dx1: -sx,
          dy1: 0,
          dz1: -sz,
          expect1: flatY,
          dx2: -sx,
          dy2: -sy,
          dz2: 0,
          expect2: flatZ,
        };
        lut[flatX | flatY | flatZ] = {
          minMatches: 2,
          count: 3,
          dx0: 0,
          dy0: sy,
          dz0: sz,
          expect0: flatX,
          dx1: sx,
          dy1: 0,
          dz1: sz,
          expect1: flatY,
          dx2: sx,
          dy2: sy,
          dz2: 0,
          expect2: flatZ,
        };
      }
    }
  }

  // 3) 24 wall-corner-on-floor (5-solid) and 24 pit-corner-in-floor (3-solid) junctions.
  const axes: readonly (0 | 1 | 2)[] = [0, 1, 2];
  for (const c of axes) {
    const a: 0 | 1 | 2 = c === 0 ? 1 : 0;
    const b: 0 | 1 | 2 = c === 2 ? 1 : 2;
    for (const sc of signs) {
      const flatC = flatFaceMask(c, sc);
      const [cxPos, cyPos, czPos] = axisVec(c, sc);
      const [cxNeg, cyNeg, czNeg] = axisVec(c, -sc);
      for (const sa of signs) {
        const flatA = flatFaceMask(a, sa);
        const flatANeg = flatFaceMask(a, -sa as -1 | 1);
        const [axPos, ayPos, azPos] = axisVec(a, sa);
        const [axNeg, ayNeg, azNeg] = axisVec(a, -sa);
        for (const sb of signs) {
          const flatB = flatFaceMask(b, sb);
          const flatBNeg = flatFaceMask(b, -sb as -1 | 1);
          const [bxPos, byPos, bzPos] = axisVec(b, sb);
          const [bxNeg, byNeg, bzNeg] = axisVec(b, -sb);

          // 5-solid: flat plane C + protruding vertical corner of walls A and B.
          const mask5 = flatC | (flatA & flatB & (255 ^ flatC));
          lut[mask5] = {
            minMatches: 2,
            count: 2,
            dx0: cxPos + bxNeg,
            dy0: cyPos + byNeg,
            dz0: czPos + bzNeg,
            expect0: flatA,
            dx1: cxPos + axNeg,
            dy1: cyPos + ayNeg,
            dz1: czPos + azNeg,
            expect1: flatB,
            dx2: 0,
            dy2: 0,
            dz2: 0,
            expect2: 0,
          };

          // 3-solid: flat plane C minus carved vertical pit corner of walls A and B.
          const carved = flatANeg & flatBNeg & flatC;
          const mask3 = flatC & (255 ^ carved);
          lut[mask3] = {
            minMatches: 2,
            count: 2,
            dx0: cxNeg + bxPos,
            dy0: cyNeg + byPos,
            dz0: czNeg + bzPos,
            expect0: flatA,
            dx1: cxNeg + axPos,
            dy1: cyNeg + ayPos,
            dz1: czNeg + azPos,
            expect1: flatB,
            dx2: 0,
            dy2: 0,
            dz2: 0,
            expect2: 0,
          };
        }
      }
    }
  }

  return lut;
})();

/** Evaluate the 8-bit opaque occupancy mask for dual cell `(ox, oy, oz)` in the padded grid. */
function readDualOpaqueMask(
  occ: Uint8Array,
  occPlane: number,
  px: number,
  ox: number,
  oy: number,
  oz: number,
): number {
  const y0 = oy * occPlane + oz * px + ox;
  const y1 = y0 + occPlane;
  return (
    (occ[y0] === 1 ? 1 : 0) |
    (occ[y0 + 1] === 1 ? 2 : 0) |
    (occ[y0 + px] === 1 ? 4 : 0) |
    (occ[y0 + px + 1] === 1 ? 8 : 0) |
    (occ[y1] === 1 ? 16 : 0) |
    (occ[y1 + 1] === 1 ? 32 : 0) |
    (occ[y1 + px] === 1 ? 64 : 0) |
    (occ[y1 + px + 1] === 1 ? 128 : 0)
  );
}

/**
 * Return `true` when dual cell `(ox, oy, oz)` lies on a true 90° structural crease (e.g. brick
 * wall top/side/base edge or sheer cliff lip) rather than a 1-voxel terrain staircase step.
 */
function detectSharpCrease(
  occ: Uint8Array,
  occPlane: number,
  px: number,
  ox: number,
  oy: number,
  oz: number,
  mask: number,
): boolean {
  const probe = SHARP_PROBE_LUT[mask];
  if (!probe) {
    return false;
  }
  let matches = 0;
  if (
    readDualOpaqueMask(occ, occPlane, px, ox + probe.dx0, oy + probe.dy0, oz + probe.dz0) ===
    probe.expect0
  ) {
    matches += 1;
  }
  if (
    readDualOpaqueMask(occ, occPlane, px, ox + probe.dx1, oy + probe.dy1, oz + probe.dz1) ===
    probe.expect1
  ) {
    matches += 1;
  }
  if (matches >= probe.minMatches) {
    return true;
  }
  if (probe.count === 3) {
    if (
      readDualOpaqueMask(occ, occPlane, px, ox + probe.dx2, oy + probe.dy2, oz + probe.dz2) ===
      probe.expect2
    ) {
      matches += 1;
    }
  }
  return matches >= probe.minMatches;
}

/**
 * Check whether a tangent neighbor `(ox + tdx, oy + tdy, oz + tdz)` of a pure flat face
 * `(flatDesc, mask)` is either the same flat face or a verified 90° sharp crease bounding that
 * plane, staying strictly within `[-1, +1]^3` of `(ox, oy, oz)` for `PAD = 2` seam safety.
 */
function isFlatOrBoundingCreaseNeighbor(
  occ: Uint8Array,
  occPlane: number,
  px: number,
  ox: number,
  oy: number,
  oz: number,
  mask: number,
  flatDesc: FlatFaceDescriptor,
  tanAxis: 0 | 1 | 2,
  tanDir: -1 | 1,
): boolean {
  const [tdx, tdy, tdz] = axisVec(tanAxis, tanDir);
  const nbMask = readDualOpaqueMask(occ, occPlane, px, ox + tdx, oy + tdy, oz + tdz);
  if (nbMask === mask) {
    return true;
  }
  // Convex bounding edge: wall plane faces `+tanDir` along `tanAxis`, meeting `flatDesc` at 90°.
  // Its perpendicular flat-wall neighbor lies at `(-flatDesc.sign along flatDesc.axis) + (tanDir along tanAxis)`.
  const convexWallMask = flatFaceMask(tanAxis, tanDir);
  if (nbMask === (mask & convexWallMask)) {
    const [ndX, ndY, ndZ] = axisVec(flatDesc.axis, -flatDesc.sign);
    return (
      readDualOpaqueMask(occ, occPlane, px, ox + tdx + ndX, oy + tdy + ndY, oz + tdz + ndZ) ===
      convexWallMask
    );
  }
  // Concave bounding edge: wall plane faces `-tanDir` along `tanAxis`, meeting `flatDesc` at 90°.
  // Its perpendicular flat-wall neighbor lies at `(+flatDesc.sign along flatDesc.axis) + (tanDir along tanAxis)`.
  const concaveWallMask = flatFaceMask(tanAxis, -tanDir as -1 | 1);
  if (nbMask === (mask | concaveWallMask)) {
    const [ndX, ndY, ndZ] = axisVec(flatDesc.axis, flatDesc.sign);
    return (
      readDualOpaqueMask(occ, occPlane, px, ox + tdx + ndX, oy + tdy + ndY, oz + tdz + ndZ) ===
      concaveWallMask
    );
  }
  return false;
}

/**
 * Return `true` when a pure flat-face dual vertex on a chunk boundary sits on an unbroken planar
 * wall/floor bounded only by sharp 90° creases, so chunk boundaries never introduce Gaussian
 * normal tilt stripes across flat masonry walls.
 */
function isPlanarFaceOnBoundary(
  occ: Uint8Array,
  occPlane: number,
  px: number,
  ox: number,
  oy: number,
  oz: number,
  mask: number,
): FlatFaceDescriptor | null {
  const flatDesc = FLAT_FACE_LUT[mask];
  if (!flatDesc) {
    return null;
  }
  if (
    isFlatOrBoundingCreaseNeighbor(
      occ,
      occPlane,
      px,
      ox,
      oy,
      oz,
      mask,
      flatDesc,
      flatDesc.tanAxisA,
      -1,
    ) &&
    isFlatOrBoundingCreaseNeighbor(
      occ,
      occPlane,
      px,
      ox,
      oy,
      oz,
      mask,
      flatDesc,
      flatDesc.tanAxisA,
      1,
    ) &&
    isFlatOrBoundingCreaseNeighbor(
      occ,
      occPlane,
      px,
      ox,
      oy,
      oz,
      mask,
      flatDesc,
      flatDesc.tanAxisB,
      -1,
    ) &&
    isFlatOrBoundingCreaseNeighbor(
      occ,
      occPlane,
      px,
      ox,
      oy,
      oz,
      mask,
      flatDesc,
      flatDesc.tanAxisB,
      1,
    )
  ) {
    return flatDesc;
  }
  return null;
}

/**
 * Reusable typed-array workspace for zero-allocation Surface Nets chunk meshing.
 * Lazily sized to the active chunk dimension and reused across every chunk rebuild.
 */
export class SmoothMeshWorkspace {
  occ: Uint8Array = new Uint8Array(0);
  paddedMat: Uint8Array = new Uint8Array(0);
  paddedShade: Uint8Array = new Uint8Array(0);
  sliceClassMask: Uint8Array = new Uint8Array(0);
  cellToVert: Int32Array = new Int32Array(0);
  activeCellIndices: Int32Array = new Int32Array(0);
  activeDx: Uint16Array = new Uint16Array(0);
  activeDy: Uint16Array = new Uint16Array(0);
  activeDz: Uint16Array = new Uint16Array(0);
  activeMasks: Uint8Array = new Uint8Array(0);
  activeSharp: Uint8Array = new Uint8Array(0);
  activeFlagA: Uint8Array = new Uint8Array(0);
  activeFlagB: Uint8Array = new Uint8Array(0);
  activeNeighbors: Int32Array = new Int32Array(0);
  dualUniformMat: Uint8Array = new Uint8Array(0);
  baseSlotClaimed: Uint8Array = new Uint8Array(0);
  baseSlotMat: Uint8Array = new Uint8Array(0);
  splitHead: Int32Array = new Int32Array(0);
  splitNext: Int32Array = new Int32Array(0);
  splitMat: Uint8Array = new Uint8Array(0);
  splitVertIdx: Int32Array = new Int32Array(0);
  splitCount = 0;
  quadMaterials: Uint8Array = new Uint8Array(0);
  quadFaces: Uint8Array = new Uint8Array(0);
  quadCorners: Int32Array = new Int32Array(0);
  quadSplitDiag: Uint8Array = new Uint8Array(0);
  basePos: Float32Array = new Float32Array(0);
  pingPos: Float32Array = new Float32Array(0);
  baseNorm: Float32Array = new Float32Array(0);
  pingNorm: Float32Array = new Float32Array(0);
  baseAo: Float32Array = new Float32Array(0);
  pingAo: Float32Array = new Float32Array(0);
  private gridCapacity = 0;
  private activeCapacity = 0;
  private quadCapacity = 0;
  private splitCapacity = 0;

  ensureGrid(occVolume: number, dualVolume: number, py: number): void {
    if (this.occ.length < occVolume) {
      this.occ = new Uint8Array(occVolume);
      this.paddedMat = new Uint8Array(occVolume);
      this.paddedShade = new Uint8Array(occVolume);
    }
    if (this.sliceClassMask.length < py) {
      this.sliceClassMask = new Uint8Array(py);
    }
    if (this.gridCapacity < dualVolume) {
      this.cellToVert = new Int32Array(dualVolume).fill(-1);
      this.gridCapacity = dualVolume;
    }
  }

  ensureActiveCapacity(count: number): void {
    if (count <= this.activeCapacity) {
      return;
    }
    let nextCap = Math.max(this.activeCapacity, 256);
    while (nextCap < count) {
      nextCap *= 2;
    }
    const nextCells = new Int32Array(nextCap);
    nextCells.set(this.activeCellIndices);
    this.activeCellIndices = nextCells;

    const nextDx = new Uint16Array(nextCap);
    nextDx.set(this.activeDx);
    this.activeDx = nextDx;

    const nextDy = new Uint16Array(nextCap);
    nextDy.set(this.activeDy);
    this.activeDy = nextDy;

    const nextDz = new Uint16Array(nextCap);
    nextDz.set(this.activeDz);
    this.activeDz = nextDz;

    const nextMasks = new Uint8Array(nextCap);
    nextMasks.set(this.activeMasks);
    this.activeMasks = nextMasks;

    const nextSharp = new Uint8Array(nextCap);
    nextSharp.set(this.activeSharp);
    this.activeSharp = nextSharp;

    this.activeFlagA = new Uint8Array(nextCap);
    this.activeFlagB = new Uint8Array(nextCap);
    this.activeNeighbors = new Int32Array(nextCap * 6);
    this.dualUniformMat = new Uint8Array(nextCap);
    this.baseSlotClaimed = new Uint8Array(nextCap);
    this.baseSlotMat = new Uint8Array(nextCap);
    this.splitHead = new Int32Array(nextCap).fill(-1);

    const nextBase = new Float32Array(nextCap * 3);
    nextBase.set(this.basePos);
    this.basePos = nextBase;

    this.pingPos = new Float32Array(nextCap * 3);
    this.baseNorm = new Float32Array(nextCap * 3);
    this.pingNorm = new Float32Array(nextCap * 3);
    this.baseAo = new Float32Array(nextCap);
    this.pingAo = new Float32Array(nextCap);

    this.activeCapacity = nextCap;
  }

  ensureQuadCapacity(count: number): void {
    if (count <= this.quadCapacity) {
      return;
    }
    let nextCap = Math.max(this.quadCapacity, 256);
    while (nextCap < count) {
      nextCap *= 2;
    }
    const nextMats = new Uint8Array(nextCap);
    nextMats.set(this.quadMaterials);
    this.quadMaterials = nextMats;

    const nextFaces = new Uint8Array(nextCap);
    nextFaces.set(this.quadFaces);
    this.quadFaces = nextFaces;

    const nextCorners = new Int32Array(nextCap * 4);
    nextCorners.set(this.quadCorners);
    this.quadCorners = nextCorners;

    const nextDiag = new Uint8Array(nextCap);
    nextDiag.set(this.quadSplitDiag);
    this.quadSplitDiag = nextDiag;

    this.quadCapacity = nextCap;
  }

  ensureSplitCapacity(count: number): void {
    if (count <= this.splitCapacity) {
      return;
    }
    let nextCap = Math.max(this.splitCapacity, 256);
    while (nextCap < count) {
      nextCap *= 2;
    }
    const nextNext = new Int32Array(nextCap);
    nextNext.set(this.splitNext);
    this.splitNext = nextNext;

    const nextMat = new Uint8Array(nextCap);
    nextMat.set(this.splitMat);
    this.splitMat = nextMat;

    const nextVert = new Int32Array(nextCap);
    nextVert.set(this.splitVertIdx);
    this.splitVertIdx = nextVert;

    this.splitCapacity = nextCap;
  }
}

const QUAD_FACE_NORMALS = new Float32Array([
  1,
  0,
  0, // 0: +X
  -1,
  0,
  0, // 1: -X
  0,
  1,
  0, // 2: +Y
  0,
  -1,
  0, // 3: -Y
  0,
  0,
  1, // 4: +Z
  0,
  0,
  -1, // 5: -Z
]);

const DEFAULT_WORKSPACES = new WeakMap<ChunkMeshScratch, SmoothMeshWorkspace>();

function getWorkspace(scratch: ChunkMeshScratch): SmoothMeshWorkspace {
  let ws = DEFAULT_WORKSPACES.get(scratch);
  if (!ws) {
    ws = new SmoothMeshWorkspace();
    DEFAULT_WORKSPACES.set(scratch, ws);
  }
  return ws;
}

/**
 * Fill the `pad = 2` padded occupancy grid `occ` (0 = empty, 1 = opaque, 2 = liquid) around
 * chunk `(cx, cy, cz)` by iterating overlapping chunks directly in O(dense voxels) with
 * O(1) handling for empty and uniform neighbor chunks.
 */
function fillPaddedOccupancy(
  world: VoxelWorld,
  palette: MaterialRenderPalette,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  occ: Uint8Array,
  paddedMat: Uint8Array,
  paddedShade: Uint8Array,
  sliceClassMask: Uint8Array,
  px: number,
  py: number,
  pz: number,
): void {
  const occPlane = px * pz;
  const occVol = occPlane * py;
  occ.fill(0, 0, occVol);
  sliceClassMask.fill(0, 0, py);

  const originX = minX - PAD;
  const originY = minY - PAD;
  const originZ = minZ - PAD;
  const endX = maxX + PAD;
  const endY = maxY + PAD;
  const endZ = maxZ + PAD;

  const { width, height, depth, storage } = world;
  const cs = storage.chunkSize;
  const chunkArea = storage.chunkArea;
  const classLut = palette.classLut;

  // Mark air class bit (bit 0) on any Y-slice that extends outside world bounds.
  const outOfWorldXZ = originX < 0 || endX > width || originZ < 0 || endZ > depth;
  for (let ly = 0; ly < py; ly += 1) {
    const wy = originY + ly;
    if (wy < 0 || wy >= height || outOfWorldXZ) {
      sliceClassMask[ly] = 1;
    }
  }

  const cMinX = Math.max(0, Math.floor(Math.max(0, originX) / cs));
  const cMaxX = Math.min(world.chunksX - 1, Math.floor((Math.min(width, endX) - 1) / cs));
  const cMinY = Math.max(0, Math.floor(Math.max(0, originY) / cs));
  const cMaxY = Math.min(world.chunksY - 1, Math.floor((Math.min(height, endY) - 1) / cs));
  const cMinZ = Math.max(0, Math.floor(Math.max(0, originZ) / cs));
  const cMaxZ = Math.min(world.chunksZ - 1, Math.floor((Math.min(depth, endZ) - 1) / cs));

  const states = storage.states;
  const uniformMaterials = storage.uniformMaterials;
  const cellsArr = storage.cells;
  const shadesArr = storage.shades;

  for (let ncy = cMinY; ncy <= cMaxY; ncy += 1) {
    const cY0 = ncy * cs;
    const yStart = Math.max(originY, cY0);
    const yEnd = Math.min(endY, Math.min(height, cY0 + cs));
    if (yStart >= yEnd) continue;

    for (let ncz = cMinZ; ncz <= cMaxZ; ncz += 1) {
      const cZ0 = ncz * cs;
      const zStart = Math.max(originZ, cZ0);
      const zEnd = Math.min(endZ, Math.min(depth, cZ0 + cs));
      if (zStart >= zEnd) continue;

      for (let ncx = cMinX; ncx <= cMaxX; ncx += 1) {
        const cX0 = ncx * cs;
        const xStart = Math.max(originX, cX0);
        const xEnd = Math.min(endX, Math.min(width, cX0 + cs));
        if (xStart >= xEnd) continue;

        const cIdx = storage.chunkIndexOf(ncx, ncy, ncz);
        const state = states[cIdx] ?? CHUNK_EMPTY;

        if (state === CHUNK_EMPTY) {
          for (let wy = yStart; wy < yEnd; wy += 1) {
            const ly = wy - originY;
            sliceClassMask[ly] = (sliceClassMask[ly] ?? 0) | 1;
          }
          continue;
        }

        if (state === CHUNK_UNIFORM) {
          const mat = uniformMaterials[cIdx] ?? MaterialId.Empty;
          const cls = classLut[mat] ?? 0;
          const bit = 1 << cls;
          if (cls === 0) {
            for (let wy = yStart; wy < yEnd; wy += 1) {
              const ly = wy - originY;
              sliceClassMask[ly] = (sliceClassMask[ly] ?? 0) | 1;
            }
            continue;
          }
          const lxStart = xStart - originX;
          const lxEnd = xEnd - originX;
          for (let wy = yStart; wy < yEnd; wy += 1) {
            const ly = wy - originY;
            sliceClassMask[ly] = (sliceClassMask[ly] ?? 0) | bit;
            const yOff = ly * occPlane;
            for (let wz = zStart; wz < zEnd; wz += 1) {
              const rowOff = yOff + (wz - originZ) * px;
              const start = rowOff + lxStart;
              const end = rowOff + lxEnd;
              occ.fill(cls, start, end);
              if (cls === 1) {
                paddedMat.fill(mat, start, end);
                paddedShade.fill(0, start, end);
              }
            }
          }
          continue;
        }

        const chunkCells = cellsArr[cIdx];
        if (!chunkCells) continue;
        const chunkShades = shadesArr[cIdx];

        for (let wy = yStart; wy < yEnd; wy += 1) {
          const ly = wy - originY;
          const yOff = ly * occPlane;
          const srcYOff = (wy - cY0) * chunkArea;
          let yMask = sliceClassMask[ly] ?? 0;

          for (let wz = zStart; wz < zEnd; wz += 1) {
            const rowOff = yOff + (wz - originZ) * px - originX;
            const srcRowOff = srcYOff + (wz - cZ0) * cs - cX0;
            for (let wx = xStart; wx < xEnd; wx += 1) {
              const srcIdx = srcRowOff + wx;
              const mat = chunkCells[srcIdx] ?? MaterialId.Empty;
              if (mat === MaterialId.Empty) {
                yMask |= 1;
                continue;
              }
              const cls = classLut[mat] ?? 0;
              const dstIdx = rowOff + wx;
              occ[dstIdx] = cls;
              if (cls === 1) {
                paddedMat[dstIdx] = mat;
                paddedShade[dstIdx] = chunkShades ? (chunkShades[srcIdx] ?? 0) & 3 : 0;
              }
              yMask |= 1 << cls;
            }
          }
          sliceClassMask[ly] = yMask;
        }
      }
    }
  }
}

/**
 * Check whether two adjacent dual cells sharing a 4-corner face both contain solid and non-solid
 * corners on that shared face (`sharedMask !== 0 && sharedMask !== 15`), preventing smoothing
 * across 1-voxel-thick walls or 1-voxel gaps.
 */
function sharesSurfaceEdgeX(mask: number, isPositive: boolean): boolean {
  // Positive +X face of dual cell uses dx=1 bits: 1, 3, 5, 7 -> mask & 0b1010_1010 (0xAA)
  // Negative -X face of dual cell uses dx=0 bits: 0, 2, 4, 6 -> mask & 0b0101_0101 (0x55)
  const faceBits = isPositive ? mask & 0xaa : mask & 0x55;
  const fullBits = isPositive ? 0xaa : 0x55;
  return faceBits !== 0 && faceBits !== fullBits;
}

function sharesSurfaceEdgeY(mask: number, isPositive: boolean): boolean {
  // +Y face: dy=1 bits 4,5,6,7 (0xF0); -Y face: dy=0 bits 0,1,2,3 (0x0F)
  const faceBits = isPositive ? mask & 0xf0 : mask & 0x0f;
  const fullBits = isPositive ? 0xf0 : 0x0f;
  return faceBits !== 0 && faceBits !== fullBits;
}

function sharesSurfaceEdgeZ(mask: number, isPositive: boolean): boolean {
  // +Z face: dz=1 bits 2,3,6,7 (0xCC); -Z face: dz=0 bits 0,1,4,5 (0x33)
  const faceBits = isPositive ? mask & 0xcc : mask & 0x33;
  const fullBits = isPositive ? 0xcc : 0x33;
  return faceBits !== 0 && faceBits !== fullBits;
}

/** Emit one opaque Surface Nets quad and record its owning material & corner metadata for crisp splitting. */
function emitSmoothOpaqueQuad(
  out: LayerMeshBuffer,
  ws: SmoothMeshWorkspace,
  quadCount: number,
  mat: number,
  faceDir: number,
  v0: number,
  v1: number,
  v2: number,
  v3: number,
): number {
  if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
    return quadCount;
  }
  out.ensureIndexCapacity(6);
  ws.ensureQuadCapacity(quadCount + 1);
  const pos = out.positions;
  const o0 = v0 * 3;
  const o1 = v1 * 3;
  const o2 = v2 * 3;
  const o3 = v3 * 3;

  const d02x = (pos[o0] ?? 0) - (pos[o2] ?? 0);
  const d02y = (pos[o0 + 1] ?? 0) - (pos[o2 + 1] ?? 0);
  const d02z = (pos[o0 + 2] ?? 0) - (pos[o2 + 2] ?? 0);
  const dist02Sq = d02x * d02x + d02y * d02y + d02z * d02z;

  const d13x = (pos[o1] ?? 0) - (pos[o3] ?? 0);
  const d13y = (pos[o1 + 1] ?? 0) - (pos[o3 + 1] ?? 0);
  const d13z = (pos[o1 + 2] ?? 0) - (pos[o3 + 2] ?? 0);
  const dist13Sq = d13x * d13x + d13y * d13y + d13z * d13z;

  const idxOut = out.indices;
  const iStart = out.indexCount;
  const useDiag02 = dist02Sq <= dist13Sq;
  if (useDiag02) {
    idxOut[iStart] = v0;
    idxOut[iStart + 1] = v1;
    idxOut[iStart + 2] = v2;
    idxOut[iStart + 3] = v0;
    idxOut[iStart + 4] = v2;
    idxOut[iStart + 5] = v3;
  } else {
    idxOut[iStart] = v1;
    idxOut[iStart + 1] = v2;
    idxOut[iStart + 2] = v3;
    idxOut[iStart + 3] = v1;
    idxOut[iStart + 4] = v3;
    idxOut[iStart + 5] = v0;
  }
  out.indexCount = iStart + 6;

  ws.quadMaterials[quadCount] = mat;
  ws.quadFaces[quadCount] = faceDir;
  ws.quadSplitDiag[quadCount] = useDiag02 ? 0 : 1;
  const qOff = quadCount * 4;
  ws.quadCorners[qOff] = v0;
  ws.quadCorners[qOff + 1] = v1;
  ws.quadCorners[qOff + 2] = v2;
  ws.quadCorners[qOff + 3] = v3;
  return quadCount + 1;
}

/** Emit one Surface Nets quad `(v0, v1, v2, v3)` split along its shorter diagonal for smooth curvature. */
function emitSmoothQuad(
  out: LayerMeshBuffer,
  v0: number,
  v1: number,
  v2: number,
  v3: number,
): void {
  if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0) {
    return;
  }
  out.ensureIndexCapacity(6);
  const pos = out.positions;
  const o0 = v0 * 3;
  const o1 = v1 * 3;
  const o2 = v2 * 3;
  const o3 = v3 * 3;

  const d02x = (pos[o0] ?? 0) - (pos[o2] ?? 0);
  const d02y = (pos[o0 + 1] ?? 0) - (pos[o2 + 1] ?? 0);
  const d02z = (pos[o0 + 2] ?? 0) - (pos[o2 + 2] ?? 0);
  const dist02Sq = d02x * d02x + d02y * d02y + d02z * d02z;

  const d13x = (pos[o1] ?? 0) - (pos[o3] ?? 0);
  const d13y = (pos[o1 + 1] ?? 0) - (pos[o3 + 1] ?? 0);
  const d13z = (pos[o1 + 2] ?? 0) - (pos[o3 + 2] ?? 0);
  const dist13Sq = d13x * d13x + d13y * d13y + d13z * d13z;

  const idxOut = out.indices;
  const iStart = out.indexCount;
  if (dist02Sq <= dist13Sq) {
    idxOut[iStart] = v0;
    idxOut[iStart + 1] = v1;
    idxOut[iStart + 2] = v2;
    idxOut[iStart + 3] = v0;
    idxOut[iStart + 4] = v2;
    idxOut[iStart + 5] = v3;
  } else {
    idxOut[iStart] = v1;
    idxOut[iStart + 1] = v2;
    idxOut[iStart + 2] = v3;
    idxOut[iStart + 3] = v1;
    idxOut[iStart + 4] = v3;
    idxOut[iStart + 5] = v0;
  }
  out.indexCount = iStart + 6;
}

/**
 * Compute linear RGB averaged strictly over solid corners of dual cell `(ox, oy, oz)` matching
 * `targetMat` (preserving subtle same-material shade variation with zero cross-material bleed).
 */
function sampleMaterialFilteredColor(
  paddedMat: Uint8Array,
  paddedShade: Uint8Array,
  palette: MaterialRenderPalette,
  occPlane: number,
  px: number,
  ox: number,
  oy: number,
  oz: number,
  mask: number,
  targetMat: number,
  aoFactor: number,
  colOut: Float32Array,
  destOff: number,
): void {
  const rgbLut = palette.linearRgbLut;
  const y0 = oy * occPlane + oz * px + ox;
  const y1 = y0 + occPlane;
  let cr = 0;
  let cg = 0;
  let cb = 0;
  let matchCount = 0;

  for (let c = 0; c < 8; c += 1) {
    if ((mask & (1 << c)) === 0) {
      continue;
    }
    const pIdx = ((c & 4) !== 0 ? y1 : y0) + ((c & 2) !== 0 ? px : 0) + (c & 1);
    if (paddedMat[pIdx] !== targetMat) {
      continue;
    }
    const shade = paddedShade[pIdx] ?? 0;
    const lutOff = palette.colorOffset(targetMat, shade);
    cr += rgbLut[lutOff] ?? 0;
    cg += rgbLut[lutOff + 1] ?? 0;
    cb += rgbLut[lutOff + 2] ?? 0;
    matchCount += 1;
  }

  if (matchCount > 0) {
    const inv = aoFactor / matchCount;
    colOut[destOff] = Math.min(1, cr * inv);
    colOut[destOff + 1] = Math.min(1, cg * inv);
    colOut[destOff + 2] = Math.min(1, cb * inv);
    return;
  }

  const fallbackOff = palette.colorOffset(targetMat, 0);
  colOut[destOff] = Math.min(1, (rgbLut[fallbackOff] ?? 0) * aoFactor);
  colOut[destOff + 1] = Math.min(1, (rgbLut[fallbackOff + 1] ?? 0) * aoFactor);
  colOut[destOff + 2] = Math.min(1, (rgbLut[fallbackOff + 2] ?? 0) * aoFactor);
}

/**
 * Resolve or allocate a deduplicated split vertex for a quad corner on a material boundary or
 * sharp 90° structural crease (top-level to keep `meshSmoothOpaqueLayer` closure-free for V8).
 */
function resolveOpaqueCornerVertex(
  ws: SmoothMeshWorkspace,
  out: LayerMeshBuffer,
  palette: MaterialRenderPalette,
  normSrc: Float32Array,
  aoSrc: Float32Array,
  occPlane: number,
  px: number,
  baseV: number,
  quadMat: number,
  useFaceNormal: boolean,
  qnx: number,
  qny: number,
  qnz: number,
): number {
  const uMat = ws.dualUniformMat[baseV] ?? MIXED_MATERIAL;
  if (!useFaceNormal && uMat === quadMat) {
    return baseV;
  }

  const baseOff = baseV * 3;
  const nx = useFaceNormal ? qnx : (normSrc[baseOff] ?? 0);
  const ny = useFaceNormal ? qny : (normSrc[baseOff + 1] ?? 1);
  const nz = useFaceNormal ? qnz : (normSrc[baseOff + 2] ?? 0);
  const roughnessLut = palette.roughnessLut;

  // Claim the base dual slot on first use so no dead unreferenced vertices remain.
  if ((ws.baseSlotClaimed[baseV] ?? 0) === 0) {
    ws.baseSlotClaimed[baseV] = 1;
    ws.baseSlotMat[baseV] = quadMat;
    const nOut = out.normals;
    nOut[baseOff] = nx;
    nOut[baseOff + 1] = ny;
    nOut[baseOff + 2] = nz;
    if (uMat !== quadMat) {
      sampleMaterialFilteredColor(
        ws.paddedMat,
        ws.paddedShade,
        palette,
        occPlane,
        px,
        (ws.activeDx[baseV] ?? 0) + 1,
        (ws.activeDy[baseV] ?? 0) + 1,
        (ws.activeDz[baseV] ?? 0) + 1,
        ws.activeMasks[baseV] ?? 0,
        quadMat,
        aoSrc[baseV] ?? 1,
        out.colors,
        baseOff,
      );
      if (out.roughness) {
        out.roughness[baseV] = roughnessLut[quadMat] ?? 0.91;
      }
    }
    return baseV;
  }

  // Reuse base slot if material and normal match.
  const curNormals = out.normals;
  if (ws.baseSlotMat[baseV] === quadMat) {
    const dot =
      (curNormals[baseOff] ?? 0) * nx +
      (curNormals[baseOff + 1] ?? 1) * ny +
      (curNormals[baseOff + 2] ?? 0) * nz;
    if (dot >= SPLIT_NORMAL_REUSE_DOT) {
      return baseV;
    }
  }

  // Check existing split vertices attached to `baseV` (typically 1..3 entries).
  const splitHead = ws.splitHead;
  const splitNext = ws.splitNext;
  const splitMat = ws.splitMat;
  const splitVertIdx = ws.splitVertIdx;
  for (let s = splitHead[baseV] ?? -1; s >= 0; s = splitNext[s] ?? -1) {
    if (splitMat[s] === quadMat) {
      const sv = splitVertIdx[s] ?? 0;
      const sOff = sv * 3;
      const dot =
        (curNormals[sOff] ?? 0) * nx +
        (curNormals[sOff + 1] ?? 1) * ny +
        (curNormals[sOff + 2] ?? 0) * nz;
      if (dot >= SPLIT_NORMAL_REUSE_DOT) {
        return sv;
      }
    }
  }

  // Allocate one deduplicated split vertex sharing the exact 3D position of `baseV`.
  out.ensureVertexCapacity(1);
  const newV = out.vertexCount;
  out.vertexCount = newV + 1;

  const pArr = out.positions;
  const nArr = out.normals;
  const cArr = out.colors;
  const rArr = out.roughness;
  const newOff = newV * 3;
  pArr[newOff] = pArr[baseOff] ?? 0;
  pArr[newOff + 1] = pArr[baseOff + 1] ?? 0;
  pArr[newOff + 2] = pArr[baseOff + 2] ?? 0;
  nArr[newOff] = nx;
  nArr[newOff + 1] = ny;
  nArr[newOff + 2] = nz;

  if (uMat === quadMat) {
    cArr[newOff] = cArr[baseOff] ?? 0;
    cArr[newOff + 1] = cArr[baseOff + 1] ?? 0;
    cArr[newOff + 2] = cArr[baseOff + 2] ?? 0;
    if (rArr) {
      rArr[newV] = rArr[baseV] ?? 0.91;
    }
  } else {
    sampleMaterialFilteredColor(
      ws.paddedMat,
      ws.paddedShade,
      palette,
      occPlane,
      px,
      (ws.activeDx[baseV] ?? 0) + 1,
      (ws.activeDy[baseV] ?? 0) + 1,
      (ws.activeDz[baseV] ?? 0) + 1,
      ws.activeMasks[baseV] ?? 0,
      quadMat,
      aoSrc[baseV] ?? 1,
      cArr,
      newOff,
    );
    if (rArr) {
      rArr[newV] = roughnessLut[quadMat] ?? 0.91;
    }
  }

  const splitCount = ws.splitCount;
  ws.ensureSplitCapacity(splitCount + 1);
  ws.splitNext[splitCount] = splitHead[baseV] ?? -1;
  ws.splitMat[splitCount] = quadMat;
  ws.splitVertIdx[splitCount] = newV;
  splitHead[baseV] = splitCount;
  ws.splitCount = splitCount + 1;
  return newV;
}

/**
 * Mesh opaque terrain using topology-preserving Surface Nets with boundary-safe tangential
 * vertex relaxation, sharp 90° structural crease preservation, exact cross-chunk normals,
 * smooth hemisphere AO, and crisp per-material vertex colors & PBR roughness.
 */
function meshSmoothOpaqueLayer(
  world: VoxelWorld,
  palette: MaterialRenderPalette,
  ws: SmoothMeshWorkspace,
  out: LayerMeshBuffer,
  cx: number,
  cy: number,
  cz: number,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  px: number,
  pz: number,
  cullBottomBoundary: boolean,
): void {
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;
  const dSpanX = spanX + 1;
  const dSpanY = spanY + 1;
  const dSpanZ = spanZ + 1;
  const dualPlane = dSpanX * dSpanZ;
  const occPlane = px * pz;
  const cs = world.chunkSize;
  const worldW = world.width;
  const worldH = world.height;
  const worldD = world.depth;

  const occ = ws.occ;
  const sliceClassMask = ws.sliceClassMask;
  const cellToVert = ws.cellToVert;

  // Dual grid coordinate (dx, dy, dz) in [0..spanX] x [0..spanY] x [0..spanZ]
  // corresponds to world dual cell (gx = minX - 1 + dx, gy = minY - 1 + dy, gz = minZ - 1 + dz)
  // and padded occ corner (ox = dx + 1, oy = dy + 1, oz = dz + 1).
  let activeCount = 0;

  for (let dy = 0; dy < dSpanY; dy += 1) {
    const oy = dy + 1;
    const combinedYMask = (sliceClassMask[oy] ?? 0) | (sliceClassMask[oy + 1] ?? 0);
    // Skip Y-slices that contain no opaque voxels (bit 1) or no non-opaque voxels (bits 0 or 2).
    if ((combinedYMask & 0b010) === 0 || (combinedYMask & 0b101) === 0) {
      continue;
    }

    const gy = minY - 1 + dy;
    const occY0 = oy * occPlane;
    const occY1 = occY0 + occPlane;
    const dualYOff = dy * dualPlane;

    for (let dz = 0; dz < dSpanZ; dz += 1) {
      const oz = dz + 1;
      const gz = minZ - 1 + dz;
      const z0Off = oz * px;
      const z1Off = z0Off + px;
      const r00 = occY0 + z0Off;
      const r01 = occY0 + z1Off;
      const r10 = occY1 + z0Off;
      const r11 = occY1 + z1Off;
      const dualRowOff = dualYOff + dz * dSpanX;

      for (let dx = 0; dx < dSpanX; dx += 1) {
        const ox = dx + 1;
        const b0 = occ[r00 + ox] === 1 ? 1 : 0;
        const b1 = occ[r00 + ox + 1] === 1 ? 2 : 0;
        const b2 = occ[r01 + ox] === 1 ? 4 : 0;
        const b3 = occ[r01 + ox + 1] === 1 ? 8 : 0;
        const b4 = occ[r10 + ox] === 1 ? 16 : 0;
        const b5 = occ[r10 + ox + 1] === 1 ? 32 : 0;
        const b6 = occ[r11 + ox] === 1 ? 64 : 0;
        const b7 = occ[r11 + ox + 1] === 1 ? 128 : 0;
        const mask = b0 | b1 | b2 | b3 | b4 | b5 | b6 | b7;

        if (mask === 0 || mask === 255) {
          continue;
        }
        // When the y=0 bottom boundary is culled against the studio floor, interior gy=-1 dual
        // cells whose 4 top corners at y=0 are all solid emit zero faces and can be skipped.
        if (cullBottomBoundary && gy === -1 && (mask & 0xf0) === 0xf0) {
          continue;
        }

        const vIdx = activeCount;
        activeCount += 1;
        ws.ensureActiveCapacity(activeCount);

        const dualIdx = dualRowOff + dx;
        cellToVert[dualIdx] = vIdx;
        ws.activeCellIndices[vIdx] = dualIdx;
        ws.activeDx[vIdx] = dx;
        ws.activeDy[vIdx] = dy;
        ws.activeDz[vIdx] = dz;
        ws.activeMasks[vIdx] = mask;

        const isSharp =
          SHARP_PROBE_LUT[mask] !== null && detectSharpCrease(occ, occPlane, px, ox, oy, oz, mask);
        ws.activeSharp[vIdx] = isSharp ? 1 : 0;

        const gx = minX - 1 + dx;
        let vx: number;
        let vy: number;
        let vz: number;
        if (isSharp) {
          // Pin true 90° structural creases to the exact voxel plane intersection `(gx+1, gy+1, gz+1)`.
          vx = gx + 1;
          vy = gy + 1;
          vz = gz + 1;
        } else {
          const lutOff = mask * 3;
          vx = gx + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff] ?? 0.5);
          vy = gy + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff + 1] ?? 0.5);
          vz = gz + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff + 2] ?? 0.5);
        }

        // Clamp world outer boundary dual vertices flush to [0..width] x [0..height] x [0..depth]
        // so cutaway diorama walls sit cleanly on the studio build plate.
        if (gx === -1) vx = 0;
        else if (gx === worldW - 1) vx = worldW;
        if (gy === -1) vy = 0;
        else if (gy === worldH - 1) vy = worldH;
        if (gz === -1) vz = 0;
        else if (gz === worldD - 1) vz = worldD;

        const pOff = vIdx * 3;
        ws.basePos[pOff] = vx;
        ws.basePos[pOff + 1] = vy;
        ws.basePos[pOff + 2] = vz;
      }
    }
  }

  if (activeCount === 0) {
    return;
  }

  out.ensureVertexCapacity(activeCount);
  const posOut = out.positions;
  const activeCells = ws.activeCellIndices;
  const activeDx = ws.activeDx;
  const activeDy = ws.activeDy;
  const activeDz = ws.activeDz;
  const activeMasks = ws.activeMasks;
  const activeSharp = ws.activeSharp;
  const paddedMat = ws.paddedMat;
  const paddedShade = ws.paddedShade;
  const rgbLut = palette.linearRgbLut;
  const roughnessLut = palette.roughnessLut;

  // Precompute the 6 boundary-safe, surface-connected, normal-compatible neighbor vertex indices
  // once per active vertex so position, normal, and AO relaxation never collapse thin pillars or
  // bleed across sharp creases.
  const neighbors = ws.activeNeighbors;
  let posDirtySrc = ws.activeFlagA;
  let posDirtyDst = ws.activeFlagB;
  const worldWMinus1 = worldW - 1;
  const worldHMinus1 = worldH - 1;
  const worldDMinus1 = worldD - 1;
  for (let i = 0; i < activeCount; i += 1) {
    const dualIdx = activeCells[i] ?? 0;
    const mask = activeMasks[i] ?? 0;
    const dx = activeDx[i] ?? 0;
    const dy = activeDy[i] ?? 0;
    const dz = activeDz[i] ?? 0;

    const gx = minX - 1 + dx;
    const gy = minY - 1 + dy;
    const gz = minZ - 1 + dz;

    const onChunkX = (gx + 1) % cs === 0 || gx === -1 || gx === worldWMinus1;
    const onChunkY = (gy + 1) % cs === 0 || gy === -1 || gy === worldHMinus1;
    const onChunkZ = (gz + 1) % cs === 0 || gz === -1 || gz === worldDMinus1;

    const baseN = i * 6;
    const onWorldYZ = gy === -1 || gy === worldHMinus1 || gz === -1 || gz === worldDMinus1;
    const onWorldXZ = gx === -1 || gx === worldWMinus1 || gz === -1 || gz === worldDMinus1;
    const onWorldXY = gx === -1 || gx === worldWMinus1 || gy === -1 || gy === worldHMinus1;

    const selfN = mask * 3;
    const snx = SURFACE_NET_NORMAL_LUT[selfN] ?? 0;
    const sny = SURFACE_NET_NORMAL_LUT[selfN + 1] ?? 1;
    const snz = SURFACE_NET_NORMAL_LUT[selfN + 2] ?? 0;

    // Exclude neighbors on outer world cutaway walls or across sharp-angled thin pillars/fins.
    let n0 =
      !onChunkX && !onWorldYZ && dx > 0 && gx - 1 > -1 && sharesSurfaceEdgeX(mask, false)
        ? (cellToVert[dualIdx - 1] ?? -1)
        : -1;
    if (n0 >= 0) {
      const mOff = (activeMasks[n0] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n0 = -1;
    }

    let n1 =
      !onChunkX &&
      !onWorldYZ &&
      dx + 1 < dSpanX &&
      gx + 1 < worldWMinus1 &&
      sharesSurfaceEdgeX(mask, true)
        ? (cellToVert[dualIdx + 1] ?? -1)
        : -1;
    if (n1 >= 0) {
      const mOff = (activeMasks[n1] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n1 = -1;
    }

    let n2 =
      !onChunkY && !onWorldXZ && dy > 0 && gy - 1 > -1 && sharesSurfaceEdgeY(mask, false)
        ? (cellToVert[dualIdx - dualPlane] ?? -1)
        : -1;
    if (n2 >= 0) {
      const mOff = (activeMasks[n2] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n2 = -1;
    }

    let n3 =
      !onChunkY &&
      !onWorldXZ &&
      dy + 1 < dSpanY &&
      gy + 1 < worldHMinus1 &&
      sharesSurfaceEdgeY(mask, true)
        ? (cellToVert[dualIdx + dualPlane] ?? -1)
        : -1;
    if (n3 >= 0) {
      const mOff = (activeMasks[n3] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n3 = -1;
    }

    let n4 =
      !onChunkZ && !onWorldXY && dz > 0 && gz - 1 > -1 && sharesSurfaceEdgeZ(mask, false)
        ? (cellToVert[dualIdx - dSpanX] ?? -1)
        : -1;
    if (n4 >= 0) {
      const mOff = (activeMasks[n4] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n4 = -1;
    }

    let n5 =
      !onChunkZ &&
      !onWorldXY &&
      dz + 1 < dSpanZ &&
      gz + 1 < worldDMinus1 &&
      sharesSurfaceEdgeZ(mask, true)
        ? (cellToVert[dualIdx + dSpanX] ?? -1)
        : -1;
    if (n5 >= 0) {
      const mOff = (activeMasks[n5] ?? 0) * 3;
      const dot =
        snx * (SURFACE_NET_NORMAL_LUT[mOff] ?? 0) +
        sny * (SURFACE_NET_NORMAL_LUT[mOff + 1] ?? 1) +
        snz * (SURFACE_NET_NORMAL_LUT[mOff + 2] ?? 0);
      if (dot < COARSE_NORMAL_NEIGHBOR_MIN_DOT) n5 = -1;
    }

    neighbors[baseN] = n0;
    neighbors[baseN + 1] = n1;
    neighbors[baseN + 2] = n2;
    neighbors[baseN + 3] = n3;
    neighbors[baseN + 4] = n4;
    neighbors[baseN + 5] = n5;

    // A pure +Y flat vertex with symmetric horizontal neighbors stays fixed at (gx+1, gy+1, gz+1)
    // as long as all of its horizontal neighbors also stay fixed.
    posDirtySrc[i] =
      mask === 0x0f &&
      (activeSharp[i] ?? 0) === 0 &&
      n0 >= 0 === n1 >= 0 &&
      n4 >= 0 === n5 >= 0 &&
      n2 < 0 &&
      n3 < 0
        ? 0
        : 1;
  }

  // Pass 2A: multi-pass boundary-safe tangential position relaxation so gentle slopes (1:4 .. 1:8)
  // flatten smoothly into continuous ramps while true 90° creases and chunk seams stay locked.
  let posSrc = ws.basePos;
  let posDst = ws.pingPos;
  for (let pass = 0; pass < POSITION_SMOOTH_PASSES; pass += 1) {
    for (let i = 0; i < activeCount; i += 1) {
      const pOff = i * 3;
      const bx = posSrc[pOff] ?? 0;
      const by = posSrc[pOff + 1] ?? 0;
      const bz = posSrc[pOff + 2] ?? 0;

      if ((activeSharp[i] ?? 0) !== 0) {
        posDst[pOff] = bx;
        posDst[pOff + 1] = by;
        posDst[pOff + 2] = bz;
        posDirtyDst[i] = 1;
        continue;
      }

      const baseN = i * 6;
      if (posDirtySrc[i] === 0) {
        const n0 = neighbors[baseN] ?? -1;
        const n1 = neighbors[baseN + 1] ?? -1;
        const n4 = neighbors[baseN + 4] ?? -1;
        const n5 = neighbors[baseN + 5] ?? -1;
        if (
          (n0 < 0 || posDirtySrc[n0] === 0) &&
          (n1 < 0 || posDirtySrc[n1] === 0) &&
          (n4 < 0 || posDirtySrc[n4] === 0) &&
          (n5 < 0 || posDirtySrc[n5] === 0)
        ) {
          posDst[pOff] = bx;
          posDst[pOff + 1] = by;
          posDst[pOff + 2] = bz;
          posDirtyDst[i] = 0;
          continue;
        }
      }
      posDirtyDst[i] = 1;

      let sumX = 0;
      let sumY = 0;
      let sumZ = 0;
      let nCount = 0;

      for (let k = 0; k < 6; k += 1) {
        const nb = neighbors[baseN + k] ?? -1;
        if (nb >= 0) {
          const nOff = nb * 3;
          sumX += posSrc[nOff] ?? 0;
          sumY += posSrc[nOff + 1] ?? 0;
          sumZ += posSrc[nOff + 2] ?? 0;
          nCount += 1;
        }
      }

      if (nCount > 0) {
        const gx = minX - 1 + (activeDx[i] ?? 0);
        const gy = minY - 1 + (activeDy[i] ?? 0);
        const gz = minZ - 1 + (activeDz[i] ?? 0);

        const invN = 1 / nCount;
        // Gently lower weight on sharp 3-neighbor corners (e.g. isolated pebbles) to preserve volume.
        const w = nCount >= 4 ? SHEET_SMOOTH_WEIGHT : CORNER_SMOOTH_WEIGHT;
        const oneMinusW = 1 - w;
        let pxFinal = bx * oneMinusW + sumX * invN * w;
        let pyFinal = by * oneMinusW + sumY * invN * w;
        let pzFinal = bz * oneMinusW + sumZ * invN * w;

        const minCellX = gx + 0.5;
        const minCellY = gy + 0.5;
        const minCellZ = gz + 0.5;
        if (pxFinal < minCellX) pxFinal = minCellX;
        else if (pxFinal > minCellX + 1) pxFinal = minCellX + 1;
        if (pyFinal < minCellY) pyFinal = minCellY;
        else if (pyFinal > minCellY + 1) pyFinal = minCellY + 1;
        if (pzFinal < minCellZ) pzFinal = minCellZ;
        else if (pzFinal > minCellZ + 1) pzFinal = minCellZ + 1;

        if (gx === -1) pxFinal = 0;
        else if (gx === worldWMinus1) pxFinal = worldW;
        if (gy === -1) pyFinal = 0;
        else if (gy === worldHMinus1) pyFinal = worldH;
        if (gz === -1) pzFinal = 0;
        else if (gz === worldDMinus1) pzFinal = worldD;

        posDst[pOff] = pxFinal;
        posDst[pOff + 1] = pyFinal;
        posDst[pOff + 2] = pzFinal;
      } else {
        posDst[pOff] = bx;
        posDst[pOff + 1] = by;
        posDst[pOff + 2] = bz;
      }
    }
    const tmp = posSrc;
    posSrc = posDst;
    posDst = tmp;
    const tmpFlag = posDirtySrc;
    posDirtySrc = posDirtyDst;
    posDirtyDst = tmpFlag;
  }

  // Copy finalized relaxed vertex positions into `posOut` before emitting quads & geometric normals.
  for (let i = 0; i < activeCount; i += 1) {
    const pOff = i * 3;
    posOut[pOff] = posSrc[pOff] ?? 0;
    posOut[pOff + 1] = posSrc[pOff + 1] ?? 0;
    posOut[pOff + 2] = posSrc[pOff + 2] ?? 0;
  }
  out.vertexCount = activeCount;

  // Pass 2B: emit outward-wound CCW quads for every (opaque -> non-opaque) edge owned by
  // solid voxels inside [minX, maxX) x [minY, maxY) x [minZ, maxZ), recording owning materials.
  const storage = world.storage;
  const chunkIdx = storage.chunkIndexOf(cx, cy, cz);
  const chunkCells = storage.cells[chunkIdx];
  const uniformMat = storage.uniformMaterials[chunkIdx] ?? MaterialId.Empty;
  const chunkArea = storage.chunkArea;
  let quadCount = 0;

  for (let ly = 0; ly < spanY; ly += 1) {
    const oy = ly + PAD;
    const yMask =
      (sliceClassMask[oy] ?? 0) | (sliceClassMask[oy - 1] ?? 0) | (sliceClassMask[oy + 1] ?? 0);
    if ((yMask & 0b010) === 0 || (yMask & 0b101) === 0) {
      continue;
    }

    const occY = oy * occPlane;
    const wy = minY + ly;
    const dy0 = ly;
    const dy1 = ly + 1;
    const localYOff = ly * chunkArea;

    for (let lz = 0; lz < spanZ; lz += 1) {
      const oz = lz + PAD;
      const occYZ = occY + oz * px;
      const dz0 = lz;
      const dz1 = lz + 1;
      const localYZOff = localYOff + lz * cs;

      for (let lx = 0; lx < spanX; lx += 1) {
        const ox = lx + PAD;
        const occIdx = occYZ + ox;
        if (occ[occIdx] !== 1) {
          continue;
        }

        const dx0 = lx;
        const dx1 = lx + 1;
        const mat = chunkCells ? (chunkCells[localYZOff + lx] ?? MaterialId.Empty) : uniformMat;

        if (occ[occIdx + 1] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            0,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
          );
        }
        if (occ[occIdx - 1] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx + occPlane] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            2,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
          );
        }
        if (!(cullBottomBoundary && wy === 0) && occ[occIdx - occPlane] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            3,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx + px] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            4,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx - px] !== 1) {
          quadCount = emitSmoothOpaqueQuad(
            out,
            ws,
            quadCount,
            mat,
            5,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
          );
        }
      }
    }
  }

  // Pass 2C: compute area-weighted geometric normals from the smoothed triangles for interior
  // vertices (matching the relaxed smooth ramps directly) and exact 4x4x4 Gaussian normals on
  // chunk seams / world boundaries so adjacent chunks remain bit-for-bit seam-free.
  let normSrc = ws.baseNorm;
  let normDst = ws.pingNorm;
  normSrc.fill(0, 0, activeCount * 3);

  const idxArr = out.indices;
  const triIdxCount = out.indexCount;
  for (let t = 0; t < triIdxCount; t += 3) {
    const i0 = idxArr[t] ?? 0;
    const i1 = idxArr[t + 1] ?? 0;
    const i2 = idxArr[t + 2] ?? 0;
    const o0 = i0 * 3;
    const o1 = i1 * 3;
    const o2 = i2 * 3;
    const ax = (posOut[o1] ?? 0) - (posOut[o0] ?? 0);
    const ay = (posOut[o1 + 1] ?? 0) - (posOut[o0 + 1] ?? 0);
    const az = (posOut[o1 + 2] ?? 0) - (posOut[o0 + 2] ?? 0);
    const bx = (posOut[o2] ?? 0) - (posOut[o0] ?? 0);
    const by = (posOut[o2 + 1] ?? 0) - (posOut[o0 + 1] ?? 0);
    const bz = (posOut[o2 + 2] ?? 0) - (posOut[o0 + 2] ?? 0);
    const fnx = ay * bz - az * by;
    const fny = az * bx - ax * bz;
    const fnz = ax * by - ay * bx;
    normSrc[o0] = (normSrc[o0] ?? 0) + fnx;
    normSrc[o0 + 1] = (normSrc[o0 + 1] ?? 0) + fny;
    normSrc[o0 + 2] = (normSrc[o0 + 2] ?? 0) + fnz;
    normSrc[o1] = (normSrc[o1] ?? 0) + fnx;
    normSrc[o1 + 1] = (normSrc[o1 + 1] ?? 0) + fny;
    normSrc[o1 + 2] = (normSrc[o1 + 2] ?? 0) + fnz;
    normSrc[o2] = (normSrc[o2] ?? 0) + fnx;
    normSrc[o2 + 1] = (normSrc[o2 + 1] ?? 0) + fny;
    normSrc[o2 + 2] = (normSrc[o2 + 2] ?? 0) + fnz;
  }

  const minValidOccY = minY === 0 ? PAD : 0;
  let normFlatSrc = ws.activeFlagA;
  let normFlatDst = ws.activeFlagB;
  for (let i = 0; i < activeCount; i += 1) {
    const mask = activeMasks[i] ?? 0;
    const dx = activeDx[i] ?? 0;
    const dy = activeDy[i] ?? 0;
    const dz = activeDz[i] ?? 0;
    const gx = minX - 1 + dx;
    const gy = minY - 1 + dy;
    const gz = minZ - 1 + dz;

    const onBoundary =
      (gx + 1) % cs === 0 ||
      (gy + 1) % cs === 0 ||
      (gz + 1) % cs === 0 ||
      gx === -1 ||
      gx === worldWMinus1 ||
      gy === -1 ||
      gy === worldHMinus1 ||
      gz === -1 ||
      gz === worldDMinus1;

    const pOff = i * 3;
    let nx = normSrc[pOff] ?? 0;
    let ny = normSrc[pOff + 1] ?? 0;
    let nz = normSrc[pOff + 2] ?? 0;
    let nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);

    if (onBoundary || nLen <= 1e-5) {
      const planar = isPlanarFaceOnBoundary(occ, occPlane, px, dx + 1, dy + 1, dz + 1, mask);
      if (planar) {
        nx = planar.nx;
        ny = planar.ny;
        nz = planar.nz;
        nLen = 1;
      } else {
        nx = 0;
        ny = 0;
        nz = 0;
        const baseOccXZ = dz * px + dx;
        let sIdx = 0;
        for (let sy = 0; sy < 4; sy += 1) {
          const wy = gy - 1 + sy;
          const sampleOccY = cullBottomBoundary && wy < 0 ? minValidOccY : dy + sy;
          if (((sliceClassMask[sampleOccY] ?? 0) & 0b010) === 0) {
            sIdx += 16;
            continue;
          }
          const syOff = sampleOccY * occPlane + baseOccXZ;
          for (let sz = 0; sz < 4; sz += 1) {
            const szOff = syOff + sz * px;
            for (let sx = 0; sx < 4; sx += 1) {
              if (occ[szOff + sx] === 1) {
                nx += STENCIL_WX[sIdx] ?? 0;
                ny += STENCIL_WY[sIdx] ?? 0;
                nz += STENCIL_WZ[sIdx] ?? 0;
              }
              sIdx += 1;
            }
          }
        }
        nLen = Math.sqrt(nx * nx + ny * ny + nz * nz);
      }
    }

    if (nLen > 1e-5) {
      const invLen = 1 / nLen;
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;
    } else {
      const lutOff = mask * 3;
      nx = SURFACE_NET_NORMAL_LUT[lutOff] ?? 0;
      ny = SURFACE_NET_NORMAL_LUT[lutOff + 1] ?? 1;
      nz = SURFACE_NET_NORMAL_LUT[lutOff + 2] ?? 0;
    }

    normSrc[pOff] = nx;
    normSrc[pOff + 1] = ny;
    normSrc[pOff + 2] = nz;
    normFlatSrc[i] = nx === 0 && ny === 1 && nz === 0 && (activeSharp[i] ?? 0) === 0 ? 1 : 0;
  }

  // Pass 2D: edge-preserving bilateral smoothing of normals across surface-connected neighbors.
  // Skips sharp 90° structural creases so flat walls never pick up 45° corner pillow shading.
  for (let pass = 0; pass < NORMAL_SMOOTH_PASSES; pass += 1) {
    for (let i = 0; i < activeCount; i += 1) {
      const pOff = i * 3;
      const nx0 = normSrc[pOff] ?? 0;
      const ny0 = normSrc[pOff + 1] ?? 1;
      const nz0 = normSrc[pOff + 2] ?? 0;

      if ((activeSharp[i] ?? 0) !== 0) {
        normDst[pOff] = nx0;
        normDst[pOff + 1] = ny0;
        normDst[pOff + 2] = nz0;
        normFlatDst[i] = 0;
        continue;
      }

      const baseN = i * 6;
      if (normFlatSrc[i] === 1) {
        let allFlat = true;
        for (let k = 0; k < 6; k += 1) {
          const nb = neighbors[baseN + k] ?? -1;
          if (nb >= 0 && (activeSharp[nb] ?? 0) === 0 && normFlatSrc[nb] === 0) {
            allFlat = false;
            break;
          }
        }
        if (allFlat) {
          normDst[pOff] = 0;
          normDst[pOff + 1] = 1;
          normDst[pOff + 2] = 0;
          normFlatDst[i] = 1;
          continue;
        }
      }
      normFlatDst[i] = 0;

      let sx = nx0;
      let sy = ny0;
      let sz = nz0;
      for (let k = 0; k < 6; k += 1) {
        const nb = neighbors[baseN + k] ?? -1;
        if (nb < 0 || (activeSharp[nb] ?? 0) !== 0) continue;
        const nOff = nb * 3;
        const nbx = normSrc[nOff] ?? 0;
        const nby = normSrc[nOff + 1] ?? 1;
        const nbz = normSrc[nOff + 2] ?? 0;
        const dot = nx0 * nbx + ny0 * nby + nz0 * nbz;
        if (dot <= 0.45) continue;
        const t = Math.min(1, (dot - 0.45) * 2.857142857142857);
        const bw = t * t * (3 - 2 * t) * NORMAL_BILATERAL_WEIGHT;
        sx += nbx * bw;
        sy += nby * bw;
        sz += nbz * bw;
      }

      const len = Math.sqrt(sx * sx + sy * sy + sz * sz);
      if (len > 1e-5) {
        const inv = 1 / len;
        normDst[pOff] = sx * inv;
        normDst[pOff + 1] = sy * inv;
        normDst[pOff + 2] = sz * inv;
      } else {
        normDst[pOff] = nx0;
        normDst[pOff + 1] = ny0;
        normDst[pOff + 2] = nz0;
      }
    }
    const tmpN = normSrc;
    normSrc = normDst;
    normDst = tmpN;
    const tmpNF = normFlatSrc;
    normFlatSrc = normFlatDst;
    normFlatDst = tmpNF;
  }

  // Pass 2E: evaluate smooth hemisphere AO against the finalized normals (preserving natural
  // contact shadows in ruts, crevices, and wall bases without bleeding across sharp 90° edges).
  let aoSrc = ws.baseAo;
  let aoDst = ws.pingAo;
  for (let i = 0; i < activeCount; i += 1) {
    const dx = activeDx[i] ?? 0;
    const dy = activeDy[i] ?? 0;
    const dz = activeDz[i] ?? 0;
    const gy = minY - 1 + dy;

    const pOff = i * 3;
    const nx = normSrc[pOff] ?? 0;
    const ny = normSrc[pOff + 1] ?? 1;
    const nz = normSrc[pOff + 2] ?? 0;

    let occWeighted = 0;
    const baseOccXZ = dz * px + dx;

    // Fast path for flat +Y normals: only the upper two Y slices (sy = 2, 3) have oy > 0.24.
    if (nx === 0 && ny === 1 && nz === 0) {
      const sampleY2 = cullBottomBoundary && gy + 1 < 0 ? minValidOccY : dy + 2;
      const sampleY3 = cullBottomBoundary && gy + 2 < 0 ? minValidOccY : dy + 3;
      const has2 = ((sliceClassMask[sampleY2] ?? 0) & 0b010) !== 0;
      const has3 = ((sliceClassMask[sampleY3] ?? 0) & 0b010) !== 0;
      if (!has2 && !has3) {
        aoSrc[i] = 1.0;
        continue;
      }
      if (has2) {
        const syOff = sampleY2 * occPlane + baseOccXZ;
        let sIdx = 32;
        for (let sz = 0; sz < 4; sz += 1) {
          const szOff = syOff + sz * px;
          for (let sx = 0; sx < 4; sx += 1) {
            if (occ[szOff + sx] === 1) {
              occWeighted += STENCIL_UP_AO[sIdx] ?? 0;
            }
            sIdx += 1;
          }
        }
      }
      if (has3) {
        const syOff = sampleY3 * occPlane + baseOccXZ;
        let sIdx = 48;
        for (let sz = 0; sz < 4; sz += 1) {
          const szOff = syOff + sz * px;
          for (let sx = 0; sx < 4; sx += 1) {
            if (occ[szOff + sx] === 1) {
              occWeighted += STENCIL_UP_AO[sIdx] ?? 0;
            }
            sIdx += 1;
          }
        }
      }
      const occlusion = Math.min(1, occWeighted * INV_HEMISPHERE_AO_WEIGHT * 1.55);
      aoSrc[i] = 1.0 - occlusion * 0.65;
      continue;
    }

    // Exact Cauchy-Schwarz Y-slice pruning: when ny >= 0.90, neither sy=0 nor sy=1 can achieve
    // dot > 0.24; when ny >= 0.66, sy=0 cannot; symmetrically for downward normals.
    const syStart = ny >= 0.9 ? 2 : ny >= 0.66 ? 1 : 0;
    const syEnd = ny <= -0.9 ? 2 : ny <= -0.66 ? 3 : 4;
    let sIdx = syStart * 16;
    for (let sy = syStart; sy < syEnd; sy += 1) {
      const wy = gy - 1 + sy;
      const sampleOccY = cullBottomBoundary && wy < 0 ? minValidOccY : dy + sy;
      if (((sliceClassMask[sampleOccY] ?? 0) & 0b010) === 0) {
        sIdx += 16;
        continue;
      }
      const syOff = sampleOccY * occPlane + baseOccXZ;
      for (let sz = 0; sz < 4; sz += 1) {
        const szOff = syOff + sz * px;
        for (let sx = 0; sx < 4; sx += 1) {
          if (occ[szOff + sx] === 1) {
            const dot =
              (STENCIL_OX[sIdx] ?? 0) * nx +
              (STENCIL_OY[sIdx] ?? 0) * ny +
              (STENCIL_OZ[sIdx] ?? 0) * nz;
            if (dot > 0.24) {
              occWeighted += (dot - 0.1) * (STENCIL_AO_W[sIdx] ?? 0);
            }
          }
          sIdx += 1;
        }
      }
    }
    const occlusion = Math.min(1, occWeighted * INV_HEMISPHERE_AO_WEIGHT * 1.55);
    aoSrc[i] = 1.0 - occlusion * 0.65;
  }

  for (let pass = 0; pass < AO_SMOOTH_PASSES; pass += 1) {
    for (let i = 0; i < activeCount; i += 1) {
      const selfAo = aoSrc[i] ?? 1;
      if ((activeSharp[i] ?? 0) !== 0) {
        aoDst[i] = selfAo;
        continue;
      }
      const baseN = i * 6;
      if (selfAo === 1) {
        let allOne = true;
        for (let k = 0; k < 6; k += 1) {
          const nb = neighbors[baseN + k] ?? -1;
          if (nb >= 0 && (activeSharp[nb] ?? 0) === 0 && (aoSrc[nb] ?? 1) !== 1) {
            allOne = false;
            break;
          }
        }
        if (allOne) {
          aoDst[i] = 1;
          continue;
        }
      }

      const pOff = i * 3;
      const nx0 = normSrc[pOff] ?? 0;
      const ny0 = normSrc[pOff + 1] ?? 1;
      const nz0 = normSrc[pOff + 2] ?? 0;
      let aoSum = selfAo;
      let wSum = 1;

      for (let k = 0; k < 6; k += 1) {
        const nb = neighbors[baseN + k] ?? -1;
        if (nb < 0 || (activeSharp[nb] ?? 0) !== 0) continue;
        const nOff = nb * 3;
        const dot =
          nx0 * (normSrc[nOff] ?? 0) +
          ny0 * (normSrc[nOff + 1] ?? 1) +
          nz0 * (normSrc[nOff + 2] ?? 0);
        if (dot <= 0.65) continue;
        const bw = (dot - 0.65) * 1.4;
        aoSum += (aoSrc[nb] ?? 1) * bw;
        wSum += bw;
      }

      aoDst[i] = aoSum / wSum;
    }
    const tmpA = aoSrc;
    aoSrc = aoDst;
    aoDst = tmpA;
  }

  // Pass 2F: write base dual vertex attributes, then lazily split ONLY vertices on material
  // boundaries or sharp 90° structural creases so textures, mortar lines, and wall edges stay
  // razor-sharp while open terrain shares smooth vertices with zero overhead.
  const dualUniformMat = ws.dualUniformMat;
  const baseSlotClaimed = ws.baseSlotClaimed;
  const baseSlotMat = ws.baseSlotMat;
  const splitHead = ws.splitHead;
  const baseNormOut = out.normals;
  const baseColOut = out.colors;
  const baseRoughOut = out.roughness;

  for (let i = 0; i < activeCount; i += 1) {
    const mask = activeMasks[i] ?? 0;
    const ox = (activeDx[i] ?? 0) + 1;
    const oy = (activeDy[i] ?? 0) + 1;
    const oz = (activeDz[i] ?? 0) + 1;

    const pOff = i * 3;
    baseNormOut[pOff] = normSrc[pOff] ?? 0;
    baseNormOut[pOff + 1] = normSrc[pOff + 1] ?? 1;
    baseNormOut[pOff + 2] = normSrc[pOff + 2] ?? 0;

    const aoFactor = aoSrc[i] ?? 1;
    const y0 = oy * occPlane + oz * px + ox;
    const y1 = y0 + occPlane;

    let cr = 0;
    let cg = 0;
    let cb = 0;
    let roughSum = 0;
    let solidCount = 0;
    let firstMat = MIXED_MATERIAL;
    let uniform = true;
    for (let c = 0; c < 8; c += 1) {
      if ((mask & (1 << c)) === 0) {
        continue;
      }
      const pIdx = ((c & 4) !== 0 ? y1 : y0) + ((c & 2) !== 0 ? px : 0) + (c & 1);
      const mat = paddedMat[pIdx] ?? MaterialId.Empty;
      if (firstMat === MIXED_MATERIAL) {
        firstMat = mat;
      } else if (mat !== firstMat) {
        uniform = false;
      }
      const shade = paddedShade[pIdx] ?? 0;
      const lutOff = palette.colorOffset(mat, shade);
      cr += rgbLut[lutOff] ?? 0;
      cg += rgbLut[lutOff + 1] ?? 0;
      cb += rgbLut[lutOff + 2] ?? 0;
      roughSum += roughnessLut[mat] ?? 0.91;
      solidCount += 1;
    }

    const invSolid = solidCount > 0 ? 1 / solidCount : 1;
    baseColOut[pOff] = Math.min(1, cr * invSolid * aoFactor);
    baseColOut[pOff + 1] = Math.min(1, cg * invSolid * aoFactor);
    baseColOut[pOff + 2] = Math.min(1, cb * invSolid * aoFactor);
    if (baseRoughOut) {
      baseRoughOut[i] = roughSum * invSolid;
    }

    const uMat = uniform ? firstMat : MIXED_MATERIAL;
    dualUniformMat[i] = uMat;
    if (uMat !== MIXED_MATERIAL && (activeSharp[i] ?? 0) === 0) {
      baseSlotClaimed[i] = 1;
      baseSlotMat[i] = uMat;
    } else {
      baseSlotClaimed[i] = 0;
      baseSlotMat[i] = MIXED_MATERIAL;
    }
    splitHead[i] = -1;
  }

  const quadMaterials = ws.quadMaterials;
  const quadFaces = ws.quadFaces;
  const quadCorners = ws.quadCorners;
  const quadSplitDiag = ws.quadSplitDiag;
  ws.splitCount = 0;

  for (let q = 0; q < quadCount; q += 1) {
    const qMat = quadMaterials[q] ?? MaterialId.Empty;
    const qOff = q * 4;
    const v0 = quadCorners[qOff] ?? 0;
    const v1 = quadCorners[qOff + 1] ?? 0;
    const v2 = quadCorners[qOff + 2] ?? 0;
    const v3 = quadCorners[qOff + 3] ?? 0;

    const s0 = (activeSharp[v0] ?? 0) !== 0;
    const s1 = (activeSharp[v1] ?? 0) !== 0;
    const s2 = (activeSharp[v2] ?? 0) !== 0;
    const s3 = (activeSharp[v3] ?? 0) !== 0;

    if (
      !s0 &&
      !s1 &&
      !s2 &&
      !s3 &&
      dualUniformMat[v0] === qMat &&
      dualUniformMat[v1] === qMat &&
      dualUniformMat[v2] === qMat &&
      dualUniformMat[v3] === qMat
    ) {
      continue;
    }

    let qnx = 0;
    let qny = 1;
    let qnz = 0;
    if (s0 || s1 || s2 || s3) {
      const fOff = (quadFaces[q] ?? 2) * 3;
      qnx = QUAD_FACE_NORMALS[fOff] ?? 0;
      qny = QUAD_FACE_NORMALS[fOff + 1] ?? 1;
      qnz = QUAD_FACE_NORMALS[fOff + 2] ?? 0;
    }

    const r0 = resolveOpaqueCornerVertex(
      ws,
      out,
      palette,
      normSrc,
      aoSrc,
      occPlane,
      px,
      v0,
      qMat,
      s0,
      qnx,
      qny,
      qnz,
    );
    const r1 = resolveOpaqueCornerVertex(
      ws,
      out,
      palette,
      normSrc,
      aoSrc,
      occPlane,
      px,
      v1,
      qMat,
      s1,
      qnx,
      qny,
      qnz,
    );
    const r2 = resolveOpaqueCornerVertex(
      ws,
      out,
      palette,
      normSrc,
      aoSrc,
      occPlane,
      px,
      v2,
      qMat,
      s2,
      qnx,
      qny,
      qnz,
    );
    const r3 = resolveOpaqueCornerVertex(
      ws,
      out,
      palette,
      normSrc,
      aoSrc,
      occPlane,
      px,
      v3,
      qMat,
      s3,
      qnx,
      qny,
      qnz,
    );

    const iStart = q * 6;
    if ((quadSplitDiag[q] ?? 0) === 0) {
      idxArr[iStart] = r0;
      idxArr[iStart + 1] = r1;
      idxArr[iStart + 2] = r2;
      idxArr[iStart + 3] = r0;
      idxArr[iStart + 4] = r2;
      idxArr[iStart + 5] = r3;
    } else {
      idxArr[iStart] = r1;
      idxArr[iStart + 1] = r2;
      idxArr[iStart + 2] = r3;
      idxArr[iStart + 3] = r1;
      idxArr[iStart + 4] = r3;
      idxArr[iStart + 5] = r0;
    }
  }

  // O(activeCount) cleanup so cellToVert is ready for the next layer/chunk without full clear.
  for (let i = 0; i < activeCount; i += 1) {
    cellToVert[activeCells[i] ?? 0] = -1;
  }
}

/**
 * Mesh translucent liquid voxels using Surface Nets where dual-cell positioning treats
 * `(opaque || liquid)` as occupied while emitting quads ONLY on `(liquid -> empty)` transitions.
 * This seats smooth water banks flush into curved opaque terrain with zero gaps and zero z-fighting.
 */
function meshSmoothWaterLayer(
  world: VoxelWorld,
  palette: MaterialRenderPalette,
  ws: SmoothMeshWorkspace,
  out: LayerMeshBuffer,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  px: number,
  pz: number,
  cullBottomBoundary: boolean,
): void {
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;
  const dSpanX = spanX + 1;
  const dSpanY = spanY + 1;
  const dSpanZ = spanZ + 1;
  const dualPlane = dSpanX * dSpanZ;
  const occPlane = px * pz;
  const worldW = world.width;
  const worldH = world.height;
  const worldD = world.depth;

  const occ = ws.occ;
  const sliceClassMask = ws.sliceClassMask;
  const cellToVert = ws.cellToVert;

  let activeCount = 0;

  for (let dy = 0; dy < dSpanY; dy += 1) {
    const oy = dy + 1;
    const combinedYMask = (sliceClassMask[oy] ?? 0) | (sliceClassMask[oy + 1] ?? 0);
    // Need both liquid (bit 2) and empty air (bit 0).
    if ((combinedYMask & 0b100) === 0 || (combinedYMask & 0b001) === 0) {
      continue;
    }

    const gy = minY - 1 + dy;
    const occY0 = oy * occPlane;
    const occY1 = occY0 + occPlane;
    const dualYOff = dy * dualPlane;

    for (let dz = 0; dz < dSpanZ; dz += 1) {
      const oz = dz + 1;
      const gz = minZ - 1 + dz;
      const z0Off = oz * px;
      const z1Off = z0Off + px;
      const dualRowOff = dualYOff + dz * dSpanX;

      for (let dx = 0; dx < dSpanX; dx += 1) {
        const ox = dx + 1;
        const c0 = occ[occY0 + z0Off + ox] ?? 0;
        const c1 = occ[occY0 + z0Off + ox + 1] ?? 0;
        const c2 = occ[occY0 + z1Off + ox] ?? 0;
        const c3 = occ[occY0 + z1Off + ox + 1] ?? 0;
        const c4 = occ[occY1 + z0Off + ox] ?? 0;
        const c5 = occ[occY1 + z0Off + ox + 1] ?? 0;
        const c6 = occ[occY1 + z1Off + ox] ?? 0;
        const c7 = occ[occY1 + z1Off + ox + 1] ?? 0;

        // Must contain at least one liquid voxel and at least one empty voxel.
        const hasLiquid =
          c0 === 2 ||
          c1 === 2 ||
          c2 === 2 ||
          c3 === 2 ||
          c4 === 2 ||
          c5 === 2 ||
          c6 === 2 ||
          c7 === 2;
        if (!hasLiquid) continue;

        const mask =
          (c0 !== 0 ? 1 : 0) |
          (c1 !== 0 ? 2 : 0) |
          (c2 !== 0 ? 4 : 0) |
          (c3 !== 0 ? 8 : 0) |
          (c4 !== 0 ? 16 : 0) |
          (c5 !== 0 ? 32 : 0) |
          (c6 !== 0 ? 64 : 0) |
          (c7 !== 0 ? 128 : 0);

        if (mask === 0 || mask === 255) {
          continue;
        }
        // When the y=0 bottom boundary is culled against the studio floor, interior gy=-1 dual
        // cells whose 4 top corners at y=0 are all solid emit zero faces and can be skipped.
        if (cullBottomBoundary && gy === -1 && (mask & 0xf0) === 0xf0) {
          continue;
        }

        const vIdx = activeCount;
        activeCount += 1;
        ws.ensureActiveCapacity(activeCount);

        const dualIdx = dualRowOff + dx;
        cellToVert[dualIdx] = vIdx;
        ws.activeCellIndices[vIdx] = dualIdx;
        ws.activeMasks[vIdx] = mask;

        const gx = minX - 1 + dx;
        const lutOff = mask * 3;
        let vx = gx + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff] ?? 0.5);
        let vy = gy + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff + 1] ?? 0.5);
        let vz = gz + 0.5 + (SURFACE_NET_OFFSET_LUT[lutOff + 2] ?? 0.5);

        if (gx === -1) vx = 0;
        else if (gx === worldW - 1) vx = worldW;
        if (gy === -1) vy = 0;
        else if (gy === worldH - 1) vy = worldH;
        if (gz === -1) vz = 0;
        else if (gz === worldD - 1) vz = worldD;

        const pOff = vIdx * 3;
        ws.basePos[pOff] = vx;
        ws.basePos[pOff + 1] = vy;
        ws.basePos[pOff + 2] = vz;
      }
    }
  }

  if (activeCount === 0) {
    return;
  }

  out.ensureVertexCapacity(activeCount);
  const posOut = out.positions;
  const normOut = out.normals;
  const colOut = out.colors;
  const uvOut = out.uvs;
  const basePos = ws.basePos;
  const activeCells = ws.activeCellIndices;
  const activeMasks = ws.activeMasks;
  const rgbLut = palette.linearRgbLut;
  const liquidMask = palette.liquidMask;

  for (let i = 0; i < activeCount; i += 1) {
    const dualIdx = activeCells[i] ?? 0;
    const mask = activeMasks[i] ?? 0;
    const dy = Math.floor(dualIdx / dualPlane);
    const rem = dualIdx - dy * dualPlane;
    const dz = Math.floor(rem / dSpanX);
    const dx = rem - dz * dSpanX;

    const gx = minX - 1 + dx;
    const gy = minY - 1 + dy;
    const gz = minZ - 1 + dz;

    const pOff = i * 3;
    const vx = basePos[pOff] ?? 0;
    const vy = basePos[pOff + 1] ?? 0;
    const vz = basePos[pOff + 2] ?? 0;

    posOut[pOff] = vx;
    posOut[pOff + 1] = vy;
    posOut[pOff + 2] = vz;

    // 4x4x4 Gaussian normal on (occupied vs empty) so water surface flows smoothly.
    let nx = 0;
    let ny = 0;
    let nz = 0;
    const baseOccIdx = dy * occPlane + dz * px + dx;
    let sIdx = 0;
    for (let sy = 0; sy < 4; sy += 1) {
      const syOff = baseOccIdx + sy * occPlane;
      for (let sz = 0; sz < 4; sz += 1) {
        const szOff = syOff + sz * px;
        for (let sx = 0; sx < 4; sx += 1) {
          if ((occ[szOff + sx] ?? 0) !== 0) {
            nx += STENCIL_WX[sIdx] ?? 0;
            ny += STENCIL_WY[sIdx] ?? 0;
            nz += STENCIL_WZ[sIdx] ?? 0;
          }
          sIdx += 1;
        }
      }
    }

    const nLen = Math.hypot(nx, ny, nz);
    if (nLen > 1e-5) {
      const invLen = 1 / nLen;
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;
    } else {
      const lutOff = mask * 3;
      nx = SURFACE_NET_NORMAL_LUT[lutOff] ?? 0;
      ny = SURFACE_NET_NORMAL_LUT[lutOff + 1] ?? 1;
      nz = SURFACE_NET_NORMAL_LUT[lutOff + 2] ?? 0;
    }

    normOut[pOff] = nx;
    normOut[pOff + 1] = ny;
    normOut[pOff + 2] = nz;

    // Soft shoreline AO from opaque banks only.
    let occWeighted = 0;
    sIdx = 0;
    for (let sy = 0; sy < 4; sy += 1) {
      const syOff = baseOccIdx + sy * occPlane;
      for (let sz = 0; sz < 4; sz += 1) {
        const szOff = syOff + sz * px;
        for (let sx = 0; sx < 4; sx += 1) {
          if (occ[szOff + sx] === 1) {
            const dot =
              (STENCIL_OX[sIdx] ?? 0) * nx +
              (STENCIL_OY[sIdx] ?? 0) * ny +
              (STENCIL_OZ[sIdx] ?? 0) * nz;
            if (dot > 0.12) {
              occWeighted += dot * (STENCIL_AO_W[sIdx] ?? 0);
            }
          }
          sIdx += 1;
        }
      }
    }
    const occlusion = Math.min(1, occWeighted * INV_HEMISPHERE_AO_WEIGHT);
    const aoFactor = 1.0 - occlusion * 0.24;

    // Average water color and estimate optical depth tint from liquid corners of this dual cell.
    let cr = 0;
    let cg = 0;
    let cb = 0;
    let depthSum = 0;
    let liqCount = 0;
    for (let c = 0; c < 8; c += 1) {
      const cxV = gx + (c & 1);
      const cyV = gy + ((c >>> 2) & 1);
      const czV = gz + ((c >>> 1) & 1);
      const mat = world.getCell(cxV, cyV, czV);
      if ((liquidMask[mat] ?? 0) === 0) {
        continue;
      }
      const shade = world.getShade(cxV, cyV, czV) & 3;
      const lutOff = palette.colorOffset(mat, shade);
      cr += rgbLut[lutOff] ?? 0;
      cg += rgbLut[lutOff + 1] ?? 0;
      cb += rgbLut[lutOff + 2] ?? 0;

      let d = 0;
      for (let step = 1; step <= 4; step += 1) {
        const belowY = cyV - step;
        if (belowY < 0 || (liquidMask[world.getCell(cxV, belowY, czV)] ?? 0) === 0) {
          break;
        }
        d += 1;
      }
      depthSum += d;
      liqCount += 1;
    }

    const invLiq = liqCount > 0 ? 1 / liqCount : 1;
    const depthT = depthSum * invLiq * 0.25;
    const surfaceBoost = ny > 0.35 ? 1.07 : 0.96;
    const tintR = surfaceBoost * (1.0 - depthT * 0.28) * aoFactor;
    const tintG = surfaceBoost * (1.0 - depthT * 0.16) * aoFactor;
    const tintB = surfaceBoost * (1.0 - depthT * 0.06) * aoFactor;

    colOut[pOff] = Math.min(1, cr * invLiq * tintR);
    colOut[pOff + 1] = Math.min(1, cg * invLiq * tintG);
    colOut[pOff + 2] = Math.min(1, cb * invLiq * tintB);

    if (uvOut) {
      const uvOff = i * 2;
      // Seamless world-space UVs for animated water ripple normal map.
      uvOut[uvOff] = vx * WATER_UV_SCALE;
      uvOut[uvOff + 1] = (Math.abs(ny) >= 0.5 ? vz : vy) * WATER_UV_SCALE;
    }
  }

  out.vertexCount = activeCount;

  // Emit water quads ONLY on (liquid -> empty) transitions.
  for (let ly = 0; ly < spanY; ly += 1) {
    const oy = ly + PAD;
    const yMask =
      (sliceClassMask[oy] ?? 0) | (sliceClassMask[oy - 1] ?? 0) | (sliceClassMask[oy + 1] ?? 0);
    if ((yMask & 0b100) === 0 || (yMask & 0b001) === 0) {
      continue;
    }

    const occY = oy * occPlane;
    const wy = minY + ly;
    const dy0 = ly;
    const dy1 = ly + 1;

    for (let lz = 0; lz < spanZ; lz += 1) {
      const oz = lz + PAD;
      const occYZ = occY + oz * px;
      const dz0 = lz;
      const dz1 = lz + 1;

      for (let lx = 0; lx < spanX; lx += 1) {
        const ox = lx + PAD;
        const occIdx = occYZ + ox;
        if (occ[occIdx] !== 2) {
          continue;
        }

        const dx0 = lx;
        const dx1 = lx + 1;

        if (occ[occIdx + 1] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
          );
        }
        if (occ[occIdx - 1] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx + occPlane] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
          );
        }
        if (!(cullBottomBoundary && wy === 0) && occ[occIdx - occPlane] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx + px] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
            cellToVert[dy0 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx1] ?? -1,
            cellToVert[dy1 * dualPlane + dz1 * dSpanX + dx0] ?? -1,
          );
        }
        if (occ[occIdx - px] === 0) {
          emitSmoothQuad(
            out,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
            cellToVert[dy0 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx0] ?? -1,
            cellToVert[dy1 * dualPlane + dz0 * dSpanX + dx1] ?? -1,
          );
        }
      }
    }
  }

  for (let i = 0; i < activeCount; i += 1) {
    cellToVert[activeCells[i] ?? 0] = -1;
  }
}

/**
 * Mesh a single chunk `(cx, cy, cz)` of `world` into smooth, watertight Surface Nets terrain
 * and water buffers with zero steady-state allocations.
 *
 * Physical alignment guarantees:
 * - Flat terrain sits at exact `y = surfaceY + 1.0`, matching vehicle tires and physics raycasts.
 * - Topology is exact to binary voxel occupancy so single voxels, thin walls, and ruts never vanish.
 * - Outer world walls clamp flush to `[0..width] x [0..height] x [0..depth]`.
 * - Shared chunk-boundary vertices compute identical positions, normals, AO, and colors in all
 *   adjacent chunks so seams stay crack-free and crease-free.
 */
export function meshSmoothVoxelChunk(
  world: VoxelWorld,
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
  const opaqueMask = palette.opaqueMask;

  // O(1) skip for completely buried interior uniform solid chunks.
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

  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;

  const px = spanX + PAD * 2;
  const py = spanY + PAD * 2;
  const pz = spanZ + PAD * 2;
  const dualVolume = (spanX + 1) * (spanY + 1) * (spanZ + 1);

  const ws = getWorkspace(scratch);
  ws.ensureGrid(px * py * pz, dualVolume, py);

  fillPaddedOccupancy(
    world,
    palette,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
    ws.occ,
    ws.paddedMat,
    ws.paddedShade,
    ws.sliceClassMask,
    px,
    py,
    pz,
  );

  meshSmoothOpaqueLayer(
    world,
    palette,
    ws,
    scratch.opaque,
    cx,
    cy,
    cz,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
    px,
    pz,
    cullBottomBoundary,
  );

  if (world.hasLiquidVoxels) {
    meshSmoothWaterLayer(
      world,
      palette,
      ws,
      scratch.water,
      minX,
      maxX,
      minY,
      maxY,
      minZ,
      maxZ,
      px,
      pz,
      cullBottomBoundary,
    );
  }
}
