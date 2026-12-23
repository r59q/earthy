import { isMobileMaterial, MaterialId } from "./materials.ts";
import { clamp, smoothstep } from "./math.ts";
import { fbm2D } from "./prng.ts";
import type { VehicleParkingLayout } from "./vehicleParking.ts";
import { VOXELS_PER_METER } from "./voxelCourse.ts";
import type { TerrainWriteTarget } from "./voxelTypes.ts";

/**
 * Default dimensions and chunk size for the large Crater Escape map (`1536 × 224 × 1536`).
 *
 * At `VOXELS_PER_METER = 20` (5 cm voxels):
 * - Horizontal span: `76.8 m × 76.8 m` (`~5,898 m²`, larger surface area than the 4480×512
 *   linear proving ground and 3× wider across Z for a sprawling 360° open world).
 * - Vertical span: `11.2 m` (`224` voxels = 7 vertical 32-voxel chunks) supporting a deep
 *   basin floor (`y = 22`), a `3.7 m` (`+74 vx`) steep diggable earthen rim leading up to the
 *   sweeping highland road (`y = 96`), and towering `5.0–6.6 m` (`y = 122..154`) surrounding
 *   crater walls and forested ridges.
 * - Sparse chunk storage keeps sky chunks empty (0 bytes) and deep buried plateau subsoil
 *   uniform diggable `Clay` (0 bytes until excavated).
 */
export const DEFAULT_CRATER_MAP_WIDTH = 1536;
export const DEFAULT_CRATER_MAP_HEIGHT = 224;
export const DEFAULT_CRATER_MAP_DEPTH = 1536;
export const DEFAULT_CRATER_MAP_CHUNK_SIZE = 32;

const CRATER_MANTLE_THICKNESS = 12;
const ROAD_PAVEMENT_THICKNESS = 4;

export interface CraterMapOptions {
  /** Override crater floor surface elevation in voxels. */
  floorSurfaceY?: number;
  /** Override road & collection-point rim elevation in voxels. */
  rimRoadSurfaceY?: number;
}

export interface CraterCollectionZone {
  /** Inclusive minimum world X of the paved roadside collection pad. */
  readonly minX: number;
  /** Exclusive maximum world X of the paved roadside collection pad. */
  readonly maxX: number;
  /** Inclusive minimum world Z of the paved roadside collection pad. */
  readonly minZ: number;
  /** Exclusive maximum world Z of the paved roadside collection pad. */
  readonly maxZ: number;
  /** Center X coordinate of the collection pad. */
  readonly centerX: number;
  /** Center Z coordinate of the collection pad. */
  readonly centerZ: number;
  /** Top supporting ground plane Y (`surfaceY + 1`) of the collection pad. */
  readonly groundY: number;
  /** World X coordinate of the tall high-visibility staging beacon mast. */
  readonly beaconX: number;
  /** World Z coordinate of the tall high-visibility staging beacon mast. */
  readonly beaconZ: number;
}

export interface CraterRoadLayout {
  /** Nominal center X of the sweeping highland road near the collection point. */
  readonly baseCenterX: number;
  /** Paved carriageway width in voxels (Stone surface). */
  readonly width: number;
  /** Gravel/earth shoulder width on each side of the carriageway in voxels. */
  readonly shoulderWidth: number;
  /** Nominal surface Y voxel index along the flat collection-point stretch. */
  readonly baseSurfaceY: number;
  /** Horizontal Z half-span around `craterCenterZ` where the road stays straight and level. */
  readonly flatHalfSpanZ: number;
  /** Horizontal S-curve meander amplitude beyond the flat staging stretch. */
  readonly curveAmplitudeX: number;
  /** Gentle elevation climb/descent amplitude along Z beyond the flat stretch. */
  readonly gradeAmplitudeY: number;
}

export interface CraterMapLayout {
  readonly seed: number;
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  /** Center X of the crater basin in voxels. */
  readonly craterCenterX: number;
  /** Center Z of the crater basin in voxels. */
  readonly craterCenterZ: number;
  /** Nominal inner floor radius of the crater in voxels. */
  readonly floorRadius: number;
  /** Horizontal width of the gentle earthen talus apron around the floor edge. */
  readonly talusWidth: number;
  /** Horizontal run of the steep earthen crater bluff rising from talus to rim crest. */
  readonly wallRun: number;
  /** Nominal outer radius where the crater wall crests into the rim (`floorRadius + talusWidth + wallRun`). */
  readonly rimRadius: number;
  /** Integer Y index of the level crater floor surface. */
  readonly floorSurfaceY: number;
  /** Exclusive top Y bound of unyielding Stone bedrock beneath the crater floor. */
  readonly bedrockTopY: number;
  /** Integer Y index of the paved highland road and roadside collection pad. */
  readonly rimRoadSurfaceY: number;
  /** Extra height (in voxels) by which the towering back/side crater rim exceeds the road rim. */
  readonly highRimExtraRise: number;
  /** Sweeping highland road running along the +X crater rim. */
  readonly road: CraterRoadLayout;
  /** Level paved roadside collection point overlooking the crater. */
  readonly collectionZone: CraterCollectionZone;
  /** Initial parked staging poses for all three machines and the on-foot player inside the crater. */
  readonly parking: VehicleParkingLayout;
  /** Deterministic polar harmonic phases for organic crater rim variation. */
  readonly rimPhaseA: number;
  readonly rimPhaseB: number;
  readonly rimPhaseC: number;
}

function hashSeedUnit(seed: number, salt: number): number {
  let h = (seed ^ salt) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 0xffffffff;
}

/** Sample the sweeping highland road center X coordinate at world Z. */
export function sampleCraterRoadCenterX(z: number, layout: CraterMapLayout): number {
  const { road, craterCenterZ, depth } = layout;
  const dz = z - craterCenterZ;
  const absDz = Math.abs(dz);
  if (absDz <= road.flatHalfSpanZ) {
    return road.baseCenterX;
  }
  const beyond = absDz - road.flatHalfSpanZ;
  const ramp = smoothstep(beyond / Math.max(48, depth * 0.14));
  const wave =
    Math.sin((dz / Math.max(120, depth * 0.42)) * Math.PI * 2) * 0.72 +
    Math.sin((dz / Math.max(80, depth * 0.22)) * Math.PI) * 0.28;
  return road.baseCenterX + ramp * road.curveAmplitudeX * wave;
}

/** Sample the highland road surface voxel Y index at world Z. */
export function sampleCraterRoadSurfaceY(z: number, layout: CraterMapLayout): number {
  const { road, craterCenterZ, depth, height } = layout;
  const dz = z - craterCenterZ;
  const absDz = Math.abs(dz);
  if (absDz <= road.flatHalfSpanZ) {
    return road.baseSurfaceY;
  }
  const beyond = absDz - road.flatHalfSpanZ;
  const ramp = smoothstep(beyond / Math.max(64, depth * 0.18));
  const signedDir = dz >= 0 ? 1 : -1;
  const raw = road.baseSurfaceY + ramp * signedDir * road.gradeAmplitudeY;
  return clamp(Math.round(raw), layout.floorSurfaceY + 18, height - 16);
}

/** True when `(x, z)` lies inside the paved roadside Collection Point turnout pad. */
export function isInsideCollectionZoneFootprint(
  x: number,
  z: number,
  zone: CraterCollectionZone,
  margin = 0,
): boolean {
  return (
    x >= zone.minX - margin &&
    x < zone.maxX + margin &&
    z >= zone.minZ - margin &&
    z < zone.maxZ + margin
  );
}

/**
 * Compute deterministic Crater Escape map layout metadata without mutating any world state.
 * Scales cleanly from compact unit-test worlds (`>= 320 × 96 × 320`) up to the full
 * `1792 × 224 × 1792` (`89.6 m × 89.6 m`) open-world map.
 */
export function computeCraterMapLayout(
  width: number,
  height: number,
  depth: number,
  seed: number,
  options: CraterMapOptions = {},
): CraterMapLayout {
  if (
    !Number.isInteger(width) ||
    !Number.isInteger(height) ||
    !Number.isInteger(depth) ||
    width < 128 ||
    height < 48 ||
    depth < 128
  ) {
    throw new RangeError(
      "Crater map requires integer dimensions with width >= 128, height >= 48, depth >= 128",
    );
  }

  const minSpan = Math.min(width, depth);
  const scale = minSpan / DEFAULT_CRATER_MAP_WIDTH;

  const craterCenterX = Math.round(width * 0.43);
  const craterCenterZ = Math.round(depth * 0.5);

  const floorRadius = clamp(Math.round(212 * scale), 44, 240);
  const talusWidth = clamp(Math.round(48 * scale), 12, 56);
  const wallRun = clamp(Math.round(28 * scale), 12, 34);
  const rimRadius = floorRadius + talusWidth + wallRun;

  const defaultFloorY = clamp(Math.round(height * 0.1), 10, 24);
  const floorSurfaceY = clamp(
    Math.round(options.floorSurfaceY ?? defaultFloorY),
    6,
    Math.max(8, height - 38),
  );
  const bedrockTopY = clamp(floorSurfaceY - 12, 3, 10);

  const defaultRoadRise = clamp(Math.round(height * 0.33), 24, 74);
  const rimRoadSurfaceY = clamp(
    Math.round(options.rimRoadSurfaceY ?? floorSurfaceY + defaultRoadRise),
    floorSurfaceY + 20,
    height - 28,
  );
  const highRimExtraRise = clamp(
    Math.round((height - rimRoadSurfaceY) * 0.44),
    10,
    Math.max(10, Math.min(54, height - rimRoadSurfaceY - 16)),
  );

  // Sweeping highland road running along the +X crater rim.
  const roadWidth = clamp(Math.round(100 * scale), 28, 112);
  const shoulderWidth = clamp(Math.round(16 * scale), 6, 20);
  const rimShoulderGap = clamp(Math.round(68 * scale), 12, 76);
  const padWidthX = clamp(Math.round(200 * scale), 48, 220);
  const padWidthZ = clamp(Math.round(260 * scale), 72, 280);

  const desiredRoadX = craterCenterX + rimRadius + rimShoulderGap + Math.round(roadWidth * 0.5);
  const maxRoadX = Math.max(
    craterCenterX + rimRadius + rimShoulderGap + Math.round(roadWidth * 0.5),
    width - padWidthX - Math.round(roadWidth * 0.5) - 16,
  );
  const baseCenterX = Math.min(desiredRoadX, maxRoadX);

  const road: CraterRoadLayout = {
    baseCenterX,
    width: roadWidth,
    shoulderWidth,
    baseSurfaceY: rimRoadSurfaceY,
    flatHalfSpanZ: clamp(Math.round(padWidthZ * 0.78), 64, 220),
    curveAmplitudeX: clamp(Math.round(74 * scale), 0, 88),
    gradeAmplitudeY: clamp(Math.round(12 * Math.max(0.4, scale)), 4, 16),
  };

  // Paved Collection Point turnout directly on the outer (+X) side of the rim road.
  const roadRightEdge = Math.round(baseCenterX + roadWidth * 0.5);
  const zoneMinX = clamp(roadRightEdge - 6, 0, Math.max(0, width - padWidthX - 8));
  const zoneMaxX = Math.min(width - 8, zoneMinX + padWidthX);
  const zoneMinZ = clamp(Math.round(craterCenterZ - padWidthZ * 0.5), 12, depth - padWidthZ - 12);
  const zoneMaxZ = Math.min(depth - 12, zoneMinZ + padWidthZ);
  const zoneCenterX = (zoneMinX + zoneMaxX) * 0.5;
  const zoneCenterZ = (zoneMinZ + zoneMaxZ) * 0.5;

  const collectionZone: CraterCollectionZone = {
    minX: zoneMinX,
    maxX: zoneMaxX,
    minZ: zoneMinZ,
    maxZ: zoneMaxZ,
    centerX: zoneCenterX,
    centerZ: zoneCenterZ,
    groundY: rimRoadSurfaceY + 1,
    beaconX: zoneMinX + Math.min(26, (zoneMaxX - zoneMinX) * 0.16),
    beaconZ: zoneCenterZ + Math.round((zoneMaxZ - zoneMinZ) * 0.26),
  };

  // Machine staging formation on the level crater floor, all visible ahead of the player facing +X
  // toward the steep diggable crater wall and the roadside Collection Point beacon above the rim.
  const floorGroundY = floorSurfaceY + 1;
  const spreadScale = clamp(floorRadius / 212, 0.35, 1.0);
  const exX = craterCenterX + Math.round(84 * spreadScale);
  const exZ = craterCenterZ - Math.round(54 * spreadScale);
  const skidX = craterCenterX + Math.round(64 * spreadScale);
  const skidZ = craterCenterZ + Math.round(66 * spreadScale);
  const buggyX = craterCenterX + Math.round(12 * spreadScale);
  const buggyZ = craterCenterZ - Math.round(12 * spreadScale);
  const playerX = craterCenterX - Math.round(56 * spreadScale);
  const playerZ = craterCenterZ + Math.round(10 * spreadScale);

  const parking: VehicleParkingLayout = {
    excavator: {
      x: exX,
      y: floorGroundY,
      z: exZ,
      heading: 0.08,
    },
    skidsteer: {
      x: skidX,
      y: floorGroundY,
      z: skidZ,
      heading: -0.1,
    },
    buggy: {
      x: buggyX,
      y: floorGroundY,
      z: buggyZ,
      heading: 0.04,
    },
    player: {
      x: playerX,
      y: floorGroundY,
      z: playerZ,
      heading: 0,
    },
  };

  return {
    seed,
    width,
    height,
    depth,
    craterCenterX,
    craterCenterZ,
    floorRadius,
    talusWidth,
    wallRun,
    rimRadius,
    floorSurfaceY,
    bedrockTopY,
    rimRoadSurfaceY,
    highRimExtraRise,
    road,
    collectionZone,
    parking,
    rimPhaseA: hashSeedUnit(seed, 0x1b873593) * Math.PI * 2,
    rimPhaseB: hashSeedUnit(seed, 0x85ebca6b) * Math.PI * 2,
    rimPhaseC: hashSeedUnit(seed, 0xc2b2ae35) * Math.PI * 2,
  };
}

function sampleCraterPolarWobble(angle: number, layout: CraterMapLayout): number {
  // Damp radial irregularity toward the +X road sector so the digging bluff aligns cleanly with the road.
  const roadFacing = smoothstep((Math.cos(angle) - 0.55) / 0.42);
  const raw =
    Math.sin(angle * 2 + layout.rimPhaseA) * 0.045 +
    Math.cos(angle * 3 - layout.rimPhaseB) * 0.032 +
    Math.sin(angle * 5 + layout.rimPhaseC) * 0.018;
  return raw * (1 - roadFacing * 0.72);
}

interface CraterColumnSample {
  surfaceY: number;
  isRoadPavement: boolean;
  isRoadShoulder: boolean;
  isCollectionPad: boolean;
  isCraterFloor: boolean;
  isCraterWall: boolean;
  isTalusApron: boolean;
  roadSectorWeight: number;
}

const COLUMN_SAMPLE_SCRATCH: CraterColumnSample = {
  surfaceY: 0,
  isRoadPavement: false,
  isRoadShoulder: false,
  isCollectionPad: false,
  isCraterFloor: false,
  isCraterWall: false,
  isTalusApron: false,
  roadSectorWeight: 0,
};

type BulkSeedableTarget = TerrainWriteTarget & {
  beginBulkSeed?: () => void;
  endBulkSeed?: () => void;
};

function evaluateCraterColumn(
  x: number,
  z: number,
  layout: CraterMapLayout,
  out: CraterColumnSample,
  roadCenterXTable?: Float64Array,
  roadSurfaceYTable?: Float64Array,
): CraterColumnSample {
  const {
    craterCenterX,
    craterCenterZ,
    floorRadius,
    talusWidth,
    wallRun,
    rimRadius,
    floorSurfaceY,
    rimRoadSurfaceY,
    highRimExtraRise,
    road,
    collectionZone,
    seed,
    height,
  } = layout;

  const dx = x - craterCenterX;
  const dz = z - craterCenterZ;
  const dist = Math.hypot(dx, dz);
  const angle = Math.atan2(dz, dx);

  // Smooth directional weight peaking at 1.0 along +X (toward the road & collection point).
  const cosRoad = Math.cos(angle);
  const roadSectorWeight = smoothstep((cosRoad - 0.25) / 0.65);

  const wobble = sampleCraterPolarWobble(angle, layout);
  const localFloorR = floorRadius * (1 + wobble);
  const localTalusEndR = localFloorR + talusWidth;
  const localRimR = localTalusEndR + wallRun;

  // Road corridor height & signed distance to the sweeping highland road.
  const roadCX = roadCenterXTable
    ? (roadCenterXTable[z] as number)
    : sampleCraterRoadCenterX(z, layout);
  const roadY = roadSurfaceYTable
    ? (roadSurfaceYTable[z] as number)
    : sampleCraterRoadSurfaceY(z, layout);
  const roadHalfW = road.width * 0.5;
  const roadDist = Math.abs(x - roadCX);
  const isRoadPavement = roadDist <= roadHalfW;
  const isRoadShoulder = !isRoadPavement && roadDist <= roadHalfW + road.shoulderWidth;
  const roadBlendSpan = road.shoulderWidth + 52;
  const roadFlatten =
    roadDist <= roadHalfW + road.shoulderWidth
      ? 1
      : 1 - smoothstep((roadDist - (roadHalfW + road.shoulderWidth)) / roadBlendSpan);

  // Roadside Collection Point pad flatness (blended smoothly into the outer hillside).
  const padDx = Math.max(collectionZone.minX - x, 0, x - (collectionZone.maxX - 1));
  const padDz = Math.max(collectionZone.minZ - z, 0, z - (collectionZone.maxZ - 1));
  const padEdgeDist = Math.hypot(padDx, padDz);
  const isCollectionPad = padEdgeDist === 0;
  const padFlatten = padEdgeDist === 0 ? 1 : 1 - smoothstep(padEdgeDist / 68);

  // Combine road & pad leveling on the outer highland surface (never cutting into the crater interior).
  const civilFlatten = Math.max(roadFlatten, padFlatten);
  const civilTargetY =
    padFlatten > roadFlatten ? rimRoadSurfaceY : roadFlatten > 0 ? roadY : rimRoadSurfaceY;

  // Compute the crater bowl elevation inside `localRimR`, lazily evaluating highland noise
  // only when `dist > localTalusEndR && civilFlatten < 1`.
  let rawY: number;
  let isCraterFloor = false;
  let isTalusApron = false;
  let isCraterWall = false;

  if (dist <= localFloorR) {
    isCraterFloor = true;
    // Keep the central machine staging area flat; add subtle organic micro-relief near the floor rim.
    const flatCoreR = localFloorR * 0.72;
    const edgeFrac = smoothstep((dist - flatCoreR) / Math.max(12, localFloorR - flatCoreR));
    if (edgeFrac > 0) {
      const floorNoise = fbm2D(x * 0.025, z * 0.025, seed ^ 0x27d4eb2f, 2, 2.0, 0.5) * 2.2;
      rawY = floorSurfaceY + edgeFrac * (floorNoise + 1.2);
    } else {
      rawY = floorSurfaceY;
    }
  } else if (dist <= localTalusEndR) {
    isTalusApron = true;
    const t = clamp((dist - localFloorR) / Math.max(1, talusWidth), 0, 1);
    const talusRise = 13 + roadSectorWeight * 4;
    const apronNoise = fbm2D(x * 0.032, z * 0.032, seed ^ 0x6a09e667, 2, 2.0, 0.5) * 1.4;
    rawY = floorSurfaceY + 1.2 + smoothstep(t) * talusRise + apronNoise * t;
  } else {
    let outerSurfaceY: number;
    if (civilFlatten >= 1) {
      outerSurfaceY = civilTargetY;
    } else {
      // Natural rolling highland terrain elevation outside the crater.
      const macroHills =
        fbm2D(x * 0.0022, z * 0.0022, seed ^ 0x3c6ef372, 3, 2.0, 0.5) * (highRimExtraRise * 0.68);
      const midRidges =
        fbm2D(x * 0.0068 + 11.4, z * 0.0068 - 7.9, seed ^ 0xa54ff53a, 2, 2.0, 0.5) * 9.5;
      const fineUndulation = fbm2D(x * 0.018, z * 0.018, seed ^ 0x510e527f, 1, 2.0, 0.5) * 2.5;

      // Raised geological ejecta lip around the crater rim that rises dramatically on the non-road sides
      // and tapers smoothly into the surrounding rolling highlands.
      const rimDist = (dist - (localRimR + 36)) / Math.max(40, rimRadius * 0.42);
      const rimCrownGauss = Math.exp(-(rimDist * rimDist));
      const backRimBoost = (1 - roadSectorWeight) * highRimExtraRise;
      const baseHighlandY =
        rimRoadSurfaceY +
        backRimBoost * (0.48 + 0.52 * rimCrownGauss) +
        (1 - roadSectorWeight * 0.7) * (macroHills + midRidges) +
        fineUndulation;
      outerSurfaceY = baseHighlandY + (civilTargetY - baseHighlandY) * civilFlatten;
    }

    if (dist < localRimR) {
      isCraterWall = true;
      const t = clamp((dist - localTalusEndR) / Math.max(1, wallRun), 0, 1);
      const talusTopY = floorSurfaceY + 14.2 + roadSectorWeight * 4;
      // Steep earthen crater scarp (~67°–75° rise) — impassable without digging, yet smoothly
      // blends at the top crest into the rim / road shoulder so a dug ramp meets the road cleanly.
      const steepCurve =
        t < 0.82 ? (t / 0.82) ** 1.08 * 0.94 : 0.94 + smoothstep((t - 0.82) / 0.18) * 0.06;
      const wallTargetY = Math.max(talusTopY + 24, outerSurfaceY);
      const wallRoughness =
        fbm2D(x * 0.045, z * 0.045, seed ^ 0xbb67ae85, 2, 2.0, 0.5) *
        (2.4 - roadSectorWeight * 1.2) *
        Math.sin(t * Math.PI);
      rawY = talusTopY + (wallTargetY - talusTopY) * steepCurve + wallRoughness;
    } else {
      rawY = outerSurfaceY;
    }
  }

  out.surfaceY = clamp(Math.round(rawY), floorSurfaceY, height - 10);
  out.isRoadPavement = isRoadPavement && dist >= localRimR - 4;
  out.isRoadShoulder = isRoadShoulder && !isCollectionPad && dist >= localRimR - 4;
  out.isCollectionPad = isCollectionPad;
  out.isCraterFloor = isCraterFloor;
  out.isCraterWall = isCraterWall;
  out.isTalusApron = isTalusApron;
  out.roadSectorWeight = roadSectorWeight;
  return out;
}

/** Sample the deterministic exposed surface Y index for any `(x, z)` column on the Crater Escape map. */
export function sampleCraterMapSurfaceY(x: number, z: number, layout: CraterMapLayout): number {
  return evaluateCraterColumn(x, z, layout, COLUMN_SAMPLE_SCRATCH).surfaceY;
}

function isPowderStableInTile(
  tx: number,
  tz: number,
  selfSurfaceY: number,
  paddedTile: Int16Array,
  paddedStride: number,
  x: number,
  z: number,
  width: number,
  depth: number,
): boolean {
  for (let dz = -1; dz <= 1; dz += 1) {
    const nz = z + dz;
    if (nz < 0 || nz >= depth) continue;
    const row = (tz + 1 + dz) * paddedStride;
    for (let dx = -1; dx <= 1; dx += 1) {
      if (dx === 0 && dz === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= width) continue;
      const neighborY = paddedTile[row + tx + 1 + dx] ?? selfSurfaceY;
      if (neighborY < selfSurfaceY - 1) {
        return false;
      }
    }
  }
  return true;
}

function isPowderStableAtColumn(
  x: number,
  z: number,
  selfSurfaceY: number,
  layout: CraterMapLayout,
): boolean {
  const scratch: CraterColumnSample = {
    surfaceY: 0,
    isRoadPavement: false,
    isRoadShoulder: false,
    isCollectionPad: false,
    isCraterFloor: false,
    isCraterWall: false,
    isTalusApron: false,
    roadSectorWeight: 0,
  };
  for (let dz = -1; dz <= 1; dz += 1) {
    const nz = z + dz;
    if (nz < 0 || nz >= layout.depth) continue;
    for (let dx = -1; dx <= 1; dx += 1) {
      if (dx === 0 && dz === 0) continue;
      const nx = x + dx;
      if (nx < 0 || nx >= layout.width) continue;
      const neighborY = evaluateCraterColumn(nx, nz, layout, scratch).surfaceY;
      if (neighborY < selfSurfaceY - 1) {
        return false;
      }
    }
  }
  return true;
}

function resolveSurfaceMaterial(
  x: number,
  z: number,
  sample: CraterColumnSample,
  layout: CraterMapLayout,
  powderStable?: boolean,
): MaterialId {
  // 1. Crisp Stone pavement on the sweeping highland road and roadside Collection Point pad.
  if (sample.isCollectionPad || sample.isRoadPavement) {
    return MaterialId.Stone;
  }

  // 2. Compacted Earth/Clay road verges framing the paved highway.
  if (sample.isRoadShoulder) {
    const vergeNoise = fbm2D(x * 0.05, z * 0.05, layout.seed ^ 0x9e3779b9, 1, 2.0, 0.5);
    return vergeNoise > 0.25 ? MaterialId.Clay : MaterialId.Earth;
  }

  // 3. Steep earthen crater bluff: visually layered Clay lower cut -> Earth mid-wall -> Grass rim.
  //    Strictly diggable (NO unyielding Stone!) so the player can carve a ramp out from ANY wall.
  if (sample.isCraterWall) {
    const fineNoise = fbm2D(x * 0.06, z * 0.06, layout.seed ^ 0x1f83d9ab, 1, 2.0, 0.5);
    const relY =
      (sample.surfaceY - layout.floorSurfaceY) /
      Math.max(1, layout.rimRoadSurfaceY - layout.floorSurfaceY);
    if (relY < 0.46 + fineNoise * 0.08) {
      return MaterialId.Clay;
    }
    if (relY < 0.88 + fineNoise * 0.06) {
      return MaterialId.Earth;
    }
    return MaterialId.Grass;
  }

  const patchNoise = fbm2D(x * 0.024, z * 0.024, layout.seed ^ 0x517cc1b7, 2, 2.0, 0.5);

  // 4. Crater floor: dusty Earth with natural repose-safe Sand pockets and sparse rim-edge Grass tufts.
  if (sample.isCraterFloor) {
    if (patchNoise < -0.18) {
      const stable = powderStable ?? isPowderStableAtColumn(x, z, sample.surfaceY, layout);
      if (stable) {
        return MaterialId.Sand;
      }
    }
    if (patchNoise > 0.34) {
      const fineNoise = fbm2D(x * 0.06, z * 0.06, layout.seed ^ 0x1f83d9ab, 1, 2.0, 0.5);
      if (fineNoise > 0.05) {
        return MaterialId.Grass;
      }
    }
    return MaterialId.Earth;
  }

  // 5. Gentle talus apron at the foot of the crater wall: inviting soft Earth + Sand scree fan.
  if (sample.isTalusApron) {
    if (sample.roadSectorWeight > 0.45 && patchNoise < 0.08) {
      const stable = powderStable ?? isPowderStableAtColumn(x, z, sample.surfaceY, layout);
      if (stable) {
        return MaterialId.Sand;
      }
    }
    return patchNoise > 0.26 ? MaterialId.Clay : MaterialId.Earth;
  }

  // 6. Surrounding highlands: lush Grass meadows, Earth clearings, and rocky Stone crags ONLY on
  //    high distant peaks well away from the +X digging rim.
  if (
    sample.roadSectorWeight < 0.35 &&
    sample.surfaceY > layout.rimRoadSurfaceY + Math.max(24, layout.highRimExtraRise * 0.65) &&
    patchNoise > 0.16
  ) {
    return MaterialId.Stone;
  }
  if (patchNoise < -0.34) {
    return MaterialId.Earth;
  }
  return MaterialId.Grass;
}

/** Sample the deterministic exposed surface material at `(x, z)` on the Crater Escape map. */
export function sampleCraterMapSurfaceMaterial(
  x: number,
  z: number,
  layout: CraterMapLayout,
): MaterialId {
  const sample = evaluateCraterColumn(x, z, layout, {
    surfaceY: 0,
    isRoadPavement: false,
    isRoadShoulder: false,
    isCollectionPad: false,
    isCraterFloor: false,
    isCraterWall: false,
    isTalusApron: false,
    roadSectorWeight: 0,
  });
  return resolveSurfaceMaterial(x, z, sample, layout);
}

function fillColumnRangeClamped(
  world: TerrainWriteTarget,
  x: number,
  z: number,
  uniformBaseY: number,
  yStart: number,
  yEnd: number,
  mat: MaterialId,
): void {
  const lo = Math.max(uniformBaseY, yStart);
  if (lo >= yEnd) {
    return;
  }
  if (world.fillColumnRange) {
    world.fillColumnRange(x, z, lo, yEnd, mat);
  } else {
    for (let y = lo; y < yEnd; y += 1) {
      world.set(x, y, z, mat);
    }
  }
}

function fillColumnLayers(
  world: TerrainWriteTarget,
  x: number,
  z: number,
  uniformBaseY: number,
  colHeight: number,
  surfaceMaterial: MaterialId,
  bedrockTopY: number,
  isPavedSurface: boolean,
  strataNoise: number,
): void {
  if (colHeight <= 0) {
    return;
  }

  const stoneBaseTop = Math.min(colHeight, bedrockTopY);
  fillColumnRangeClamped(world, x, z, uniformBaseY, 0, stoneBaseTop, MaterialId.Stone);

  if (isPavedSurface) {
    // Crisp 4-voxel Stone pavement over deeply diggable Clay/Earth embankment.
    const pavementStart = Math.max(stoneBaseTop, colHeight - ROAD_PAVEMENT_THICKNESS);
    const earthStart = Math.max(stoneBaseTop, pavementStart - 6);
    fillColumnRangeClamped(world, x, z, uniformBaseY, stoneBaseTop, earthStart, MaterialId.Clay);
    fillColumnRangeClamped(world, x, z, uniformBaseY, earthStart, pavementStart, MaterialId.Earth);
    fillColumnRangeClamped(world, x, z, uniformBaseY, pavementStart, colHeight, MaterialId.Stone);
    return;
  }

  if (surfaceMaterial === MaterialId.Stone) {
    // Rocky highland peak cap (shallow Stone cap over Clay/Earth mantle).
    const capStart = Math.max(stoneBaseTop, colHeight - 5);
    const clayTop = Math.max(stoneBaseTop, capStart - 4);
    fillColumnRangeClamped(world, x, z, uniformBaseY, stoneBaseTop, clayTop, MaterialId.Clay);
    fillColumnRangeClamped(world, x, z, uniformBaseY, clayTop, capStart, MaterialId.Earth);
    fillColumnRangeClamped(world, x, z, uniformBaseY, capStart, colHeight, MaterialId.Stone);
    return;
  }

  const surfaceThickness = isMobileMaterial(surfaceMaterial)
    ? 3
    : surfaceMaterial === MaterialId.Grass
      ? clamp(Math.round(2 + strataNoise * 0.8), 1, 3)
      : 2;
  const earthThickness = clamp(Math.round(6 + strataNoise * 2.2), 4, 8);

  const surfaceStart = Math.max(stoneBaseTop, colHeight - surfaceThickness);
  const earthStart = Math.max(stoneBaseTop, surfaceStart - earthThickness);

  fillColumnRangeClamped(world, x, z, uniformBaseY, stoneBaseTop, earthStart, MaterialId.Clay);
  fillColumnRangeClamped(world, x, z, uniformBaseY, earthStart, surfaceStart, MaterialId.Earth);
  fillColumnRangeClamped(world, x, z, uniformBaseY, surfaceStart, colHeight, surfaceMaterial);
}

/**
 * Populate a 3D voxel world with the deterministic Crater Escape map:
 * - A large enclosing earthen impact/quarry crater where all three machines start on the floor.
 * - Steep, 100% diggable stratified Clay/Earth/Grass crater walls rising up to a sweeping paved
 *   Stone highland road and a clearly marked roadside Collection Point turnout pad.
 * - Sparse uniform-chunk optimization keeping deep buried bedrock (`Stone`) and deep buried
 *   plateau subsoil (`Clay`, seamlessly expandable & diggable!) at zero per-voxel memory cost.
 */
export function seedCraterMap(
  world: TerrainWriteTarget,
  options: CraterMapOptions = {},
): CraterMapLayout {
  const layout = computeCraterMapLayout(
    world.width,
    world.height,
    world.depth,
    world.initialSeed,
    options,
  );

  world.clear();
  world.resetRng(world.initialSeed);

  const cs = world.chunkSize ?? 0;
  const canUseUniformChunks =
    typeof world.fillUniformChunk === "function" &&
    cs > 0 &&
    world.chunksX !== undefined &&
    world.chunksZ !== undefined;

  const { bedrockTopY, seed } = layout;
  const roadCenterXTable = new Float64Array(world.depth);
  const roadSurfaceYTable = new Float64Array(world.depth);
  for (let z = 0; z < world.depth; z += 1) {
    roadCenterXTable[z] = sampleCraterRoadCenterX(z, layout);
    roadSurfaceYTable[z] = sampleCraterRoadSurfaceY(z, layout);
  }

  const sampleScratch: CraterColumnSample = {
    surfaceY: 0,
    isRoadPavement: false,
    isRoadShoulder: false,
    isCollectionPad: false,
    isCraterFloor: false,
    isCraterWall: false,
    isTalusApron: false,
    roadSectorWeight: 0,
  };

  const bulkWorld = world as BulkSeedableTarget;
  bulkWorld.beginBulkSeed?.();
  try {
    if (canUseUniformChunks) {
      const chunksX = world.chunksX as number;
      const chunksZ = world.chunksZ as number;
      const paddedStride = cs + 2;
      const paddedSurfaceY = new Int16Array(paddedStride * paddedStride);
      const tileFlags = new Uint8Array(cs * cs);
      const tileRoadWeight = new Float32Array(cs * cs);

      const FLAG_ROAD_PAVEMENT = 1;
      const FLAG_ROAD_SHOULDER = 2;
      const FLAG_COLLECTION_PAD = 4;
      const FLAG_CRATER_FLOOR = 8;
      const FLAG_CRATER_WALL = 16;
      const FLAG_TALUS_APRON = 32;

      for (let cz = 0; cz < chunksZ; cz += 1) {
        const z0 = cz * cs;
        const z1 = Math.min(world.depth, z0 + cs);
        const spanZ = z1 - z0;
        for (let cx = 0; cx < chunksX; cx += 1) {
          const x0 = cx * cs;
          const x1 = Math.min(world.width, x0 + cs);
          const spanX = x1 - x0;

          const chunkCenterX = x0 + spanX * 0.5;
          const chunkCenterZ = z0 + spanZ * 0.5;
          const chunkDistFromCrater = Math.hypot(
            chunkCenterX - layout.craterCenterX,
            chunkCenterZ - layout.craterCenterZ,
          );
          const nearCraterPowderZone = chunkDistFromCrater <= layout.rimRadius + cs * 1.5;
          const farOutsideCrater = chunkDistFromCrater > layout.rimRadius + cs * 2;

          let minSurfaceY = Number.POSITIVE_INFINITY;
          const tStartZ = nearCraterPowderZone ? -1 : 0;
          const tEndZ = nearCraterPowderZone ? spanZ : spanZ - 1;
          const tStartX = nearCraterPowderZone ? -1 : 0;
          const tEndX = nearCraterPowderZone ? spanX : spanX - 1;

          for (let tz = tStartZ; tz <= tEndZ; tz += 1) {
            const z = z0 + tz;
            if (z < 0 || z >= world.depth) continue;
            const rowOff = (tz + 1) * paddedStride;
            for (let tx = tStartX; tx <= tEndX; tx += 1) {
              const x = x0 + tx;
              if (x < 0 || x >= world.width) continue;
              const s = evaluateCraterColumn(
                x,
                z,
                layout,
                sampleScratch,
                roadCenterXTable,
                roadSurfaceYTable,
              );
              paddedSurfaceY[rowOff + tx + 1] = s.surfaceY;
              if (tx >= 0 && tx < spanX && tz >= 0 && tz < spanZ) {
                if (s.surfaceY < minSurfaceY) {
                  minSurfaceY = s.surfaceY;
                }
                const idx = tz * cs + tx;
                let flags = 0;
                if (s.isRoadPavement) flags |= FLAG_ROAD_PAVEMENT;
                if (s.isRoadShoulder) flags |= FLAG_ROAD_SHOULDER;
                if (s.isCollectionPad) flags |= FLAG_COLLECTION_PAD;
                if (s.isCraterFloor) flags |= FLAG_CRATER_FLOOR;
                if (s.isCraterWall) flags |= FLAG_CRATER_WALL;
                if (s.isTalusApron) flags |= FLAG_TALUS_APRON;
                tileFlags[idx] = flags;
                tileRoadWeight[idx] = s.roadSectorWeight;
              }
            }
          }

          // Fill completely buried interior chunks with 0-byte uniform storage.
          const safeUniformTopY = Math.max(0, minSurfaceY + 1 - CRATER_MANTLE_THICKNESS);
          const maxUniformCy = Math.floor(safeUniformTopY / cs);
          let uniformBaseY = 0;
          let extraUniformStartCy = -1;

          if (farOutsideCrater && maxUniformCy >= 1) {
            for (let cy = 0; cy < maxUniformCy; cy += 1) {
              const mat = cy === 0 ? MaterialId.Stone : MaterialId.Clay;
              world.fillUniformChunk?.(cx, cy, cz, mat);
            }
            uniformBaseY = maxUniformCy * cs;
          } else {
            for (let cy = 0; cy < maxUniformCy; cy += 1) {
              const cyMinY = cy * cs;
              const cyMaxY = (cy + 1) * cs;
              if (cyMaxY <= bedrockTopY) {
                world.fillUniformChunk?.(cx, cy, cz, MaterialId.Stone);
                uniformBaseY = cyMaxY;
              } else if (cyMinY >= bedrockTopY) {
                world.fillUniformChunk?.(cx, cy, cz, MaterialId.Clay);
                uniformBaseY = cyMaxY;
              } else {
                // Chunk straddles bedrockTopY: keep it dense so bedrockTopY stays exact.
                break;
              }
            }

            if (uniformBaseY === 0 && maxUniformCy >= 2) {
              const firstClayCy = Math.ceil(bedrockTopY / cs);
              if (firstClayCy < maxUniformCy) {
                extraUniformStartCy = firstClayCy;
                for (let cy = firstClayCy; cy < maxUniformCy; cy += 1) {
                  world.fillUniformChunk?.(cx, cy, cz, MaterialId.Clay);
                }
              }
            }
          }

          const upperStartY = extraUniformStartCy >= 0 ? maxUniformCy * cs : uniformBaseY;

          for (let tz = 0; tz < spanZ; tz += 1) {
            const z = z0 + tz;
            const rowOff = (tz + 1) * paddedStride;
            for (let tx = 0; tx < spanX; tx += 1) {
              const x = x0 + tx;
              const colSurfaceY = paddedSurfaceY[rowOff + tx + 1] ?? layout.floorSurfaceY;
              const idx = tz * cs + tx;
              const flags = tileFlags[idx] ?? 0;

              sampleScratch.surfaceY = colSurfaceY;
              sampleScratch.isRoadPavement = (flags & FLAG_ROAD_PAVEMENT) !== 0;
              sampleScratch.isRoadShoulder = (flags & FLAG_ROAD_SHOULDER) !== 0;
              sampleScratch.isCollectionPad = (flags & FLAG_COLLECTION_PAD) !== 0;
              sampleScratch.isCraterFloor = (flags & FLAG_CRATER_FLOOR) !== 0;
              sampleScratch.isCraterWall = (flags & FLAG_CRATER_WALL) !== 0;
              sampleScratch.isTalusApron = (flags & FLAG_TALUS_APRON) !== 0;
              sampleScratch.roadSectorWeight = tileRoadWeight[idx] ?? 0;

              const needsPowderCheck = sampleScratch.isCraterFloor || sampleScratch.isTalusApron;
              const powderStable = needsPowderCheck
                ? isPowderStableInTile(
                    tx,
                    tz,
                    colSurfaceY,
                    paddedSurfaceY,
                    paddedStride,
                    x,
                    z,
                    world.width,
                    world.depth,
                  )
                : undefined;
              const surfaceMaterial = resolveSurfaceMaterial(
                x,
                z,
                sampleScratch,
                layout,
                powderStable,
              );
              const isPaved = sampleScratch.isRoadPavement || sampleScratch.isCollectionPad;
              const strataNoise =
                isPaved || surfaceMaterial === MaterialId.Stone
                  ? 0
                  : fbm2D(x * 0.015, z * 0.015, seed ^ 0x85ebca6b, 1, 2.0, 0.5);

              if (extraUniformStartCy >= 0) {
                // Fill cy=0..extraUniformStartCy-1 (bedrock + lower clay) and then upper mantle above uniform clay.
                const lowerTopY = extraUniformStartCy * cs;
                const stoneTop = Math.min(lowerTopY, bedrockTopY);
                if (world.fillColumnRange) {
                  world.fillColumnRange(x, z, 0, stoneTop, MaterialId.Stone);
                  world.fillColumnRange(x, z, stoneTop, lowerTopY, MaterialId.Clay);
                } else {
                  for (let y = 0; y < stoneTop; y += 1) world.set(x, y, z, MaterialId.Stone);
                  for (let y = stoneTop; y < lowerTopY; y += 1) world.set(x, y, z, MaterialId.Clay);
                }
              }

              fillColumnLayers(
                world,
                x,
                z,
                upperStartY,
                colSurfaceY + 1,
                surfaceMaterial,
                bedrockTopY,
                isPaved,
                strataNoise,
              );
            }
          }
        }
      }
    } else {
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          const s = evaluateCraterColumn(
            x,
            z,
            layout,
            sampleScratch,
            roadCenterXTable,
            roadSurfaceYTable,
          );
          const surfaceMaterial = resolveSurfaceMaterial(x, z, s, layout);
          const isPaved = s.isRoadPavement || s.isCollectionPad;
          const strataNoise =
            isPaved || surfaceMaterial === MaterialId.Stone
              ? 0
              : fbm2D(x * 0.015, z * 0.015, seed ^ 0x85ebca6b, 1, 2.0, 0.5);
          fillColumnLayers(
            world,
            x,
            z,
            0,
            s.surfaceY + 1,
            surfaceMaterial,
            bedrockTopY,
            isPaved,
            strataNoise,
          );
        }
      }
    }
  } finally {
    bulkWorld.endBulkSeed?.();
  }

  return layout;
}

/** Convenience constant for reporting crater dimensions in meters. */
export const CRATER_METERS_PER_VOXEL = 1 / VOXELS_PER_METER;
