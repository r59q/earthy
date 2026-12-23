import type {
  BoulderProp,
  CoursePropsLayout,
  CoursePropsTerrain,
  ReferenceCubeProp,
  ShrubProp,
  TrailPostProp,
  TreeKind,
  TreeProp,
} from "./courseProps.ts";
import { REFERENCE_CUBE_HALF_SIZE, REFERENCE_CUBE_SIZE_VOXELS } from "./courseProps.ts";
import {
  type CraterMapLayout,
  isInsideCollectionZoneFootprint,
  sampleCraterMapSurfaceY,
  sampleCraterRoadCenterX,
} from "./craterMap.ts";
import { clamp } from "./math.ts";
import { SeededRng } from "./prng.ts";
import { VOXELS_PER_METER } from "./voxelCourse.ts";
import { findSupportSurfaceY } from "./voxelTypes.ts";

const MIN_CRATER_PROPS_SPAN = 400;

interface ClearanceCircle {
  readonly x: number;
  readonly z: number;
  readonly r: number;
}

function sampleGroundTopY(
  x: number,
  z: number,
  layout: CraterMapLayout,
  terrain?: CoursePropsTerrain,
): number {
  const ix = clamp(Math.floor(x), 0, layout.width - 1);
  const iz = clamp(Math.floor(z), 0, layout.depth - 1);
  if (terrain) {
    const sy = findSupportSurfaceY(terrain, ix, iz);
    if (sy >= 0) {
      return sy + 1;
    }
  }
  return sampleCraterMapSurfaceY(ix, iz, layout) + 1;
}

function isClearOnCraterMap(
  x: number,
  z: number,
  radius: number,
  layout: CraterMapLayout,
  occupied: readonly ClearanceCircle[],
  allowInsideCrater = false,
): boolean {
  const margin = 22 + radius;
  if (x < margin || x > layout.width - margin || z < margin || z > layout.depth - margin) {
    return false;
  }

  // Keep the entire crater floor and diggable crater walls unobstructed (unless placing rim boulders/reference).
  const distFromCrater = Math.hypot(x - layout.craterCenterX, z - layout.craterCenterZ);
  if (!allowInsideCrater && distFromCrater < layout.rimRadius + 46 + radius) {
    return false;
  }

  // Keep the sweeping highland road and its shoulders clear of trees/boulders.
  const roadCX = sampleCraterRoadCenterX(z, layout);
  const roadClearHalf = layout.road.width * 0.5 + layout.road.shoulderWidth + 24 + radius;
  if (Math.abs(x - roadCX) < roadClearHalf) {
    return false;
  }

  // Keep the roadside Collection Point pad and approach clear.
  if (isInsideCollectionZoneFootprint(x, z, layout.collectionZone, 32 + radius)) {
    return false;
  }

  // Keep the direct digging/ramp corridor between the crater rim and the road/pad wide open!
  if (
    x >= layout.craterCenterX + layout.floorRadius * 0.5 &&
    x <= layout.collectionZone.maxX + 24 &&
    Math.abs(z - layout.craterCenterZ) <
      (layout.collectionZone.maxZ - layout.collectionZone.minZ) * 0.72 + radius
  ) {
    return false;
  }

  for (let i = 0; i < occupied.length; i += 1) {
    const other = occupied[i];
    if (!other) continue;
    const minDist = radius + other.r;
    const dx = x - other.x;
    const dz = z - other.z;
    if (dx * dx + dz * dz < minDist * minDist) {
      return false;
    }
  }

  return true;
}

/**
 * Deterministically populate the Crater Escape map with true-to-scale environmental landmarks:
 * - A calibrated 1 × 1 × 1 m reference cube on the crater floor beside the staging crew.
 * - Roadside guide posts lining the sweeping highland road (leaving a wide unobstructed entry
 *   gap across from the crater digging face and roadside Collection Point).
 * - Forested groves of pine and deciduous trees, shrubs, and boulders crowning the outer crater
 *   rim and rolling highlands so the huge map feels rich and immediately readable in scale.
 */
export function createCraterMapProps(
  layout: CraterMapLayout,
  terrain?: CoursePropsTerrain,
): CoursePropsLayout | null {
  if (Math.min(layout.width, layout.depth) < MIN_CRATER_PROPS_SPAN) {
    return null;
  }

  const rng = new SeededRng((layout.seed ^ 0x94d049bb) >>> 0);
  const occupied: ClearanceCircle[] = [];

  // Reserve clearance around all starting vehicles and the on-foot player inside the crater.
  occupied.push({ x: layout.parking.buggy.x, z: layout.parking.buggy.z, r: 54 });
  occupied.push({ x: layout.parking.skidsteer.x, z: layout.parking.skidsteer.z, r: 48 });
  occupied.push({ x: layout.parking.excavator.x, z: layout.parking.excavator.z, r: 60 });
  occupied.push({ x: layout.parking.player.x, z: layout.parking.player.z, r: 26 });

  // 1. Calibrated 1 × 1 × 1 m reference cube on the crater floor (off to the left behind the excavator).
  const cubeX = clamp(
    layout.craterCenterX - Math.round(layout.floorRadius * 0.36),
    32,
    layout.width - 32,
  );
  const cubeZ = clamp(
    layout.craterCenterZ - Math.round(layout.floorRadius * 0.42),
    32,
    layout.depth - 32,
  );
  const referenceCube: ReferenceCubeProp = {
    x: cubeX,
    y: sampleGroundTopY(cubeX, cubeZ, layout, terrain),
    z: cubeZ,
    size: REFERENCE_CUBE_SIZE_VOXELS,
  };
  occupied.push({ x: cubeX, z: cubeZ, r: REFERENCE_CUBE_HALF_SIZE + 26 });

  const trees: TreeProp[] = [];
  const shrubs: ShrubProp[] = [];
  const boulders: BoulderProp[] = [];
  const posts: TrailPostProp[] = [];

  // 2. Roadside guide posts along both edges of the sweeping highland road, with a wide open gap
  //    on the crater-facing (-X) edge across from the Collection Point so dug ramps enter freely,
  //    and on the +X edge where the Collection Point turnout opens directly off the highway.
  const postStepZ = 140;
  const roadEdgeOffset = layout.road.width * 0.5 + 8;
  const zoneOpenMinZ = layout.collectionZone.minZ - 90;
  const zoneOpenMaxZ = layout.collectionZone.maxZ + 90;
  for (let pz = 70; pz < layout.depth - 50; pz += postStepZ) {
    const rcx = sampleCraterRoadCenterX(pz, layout);
    const inExitGap = pz >= zoneOpenMinZ && pz <= zoneOpenMaxZ;
    // Crater-side (-X) road edge posts (skip across the wide digging/ramp entry corridor).
    if (!inExitGap) {
      const lx = rcx - roadEdgeOffset;
      if (lx >= 16 && lx < layout.width - 16) {
        posts.push({
          x: lx,
          y: sampleGroundTopY(lx, pz, layout, terrain),
          z: pz,
          height: 1.2 * VOXELS_PER_METER,
          radius: 0.11 * VOXELS_PER_METER,
        });
        occupied.push({ x: lx, z: pz, r: 12 });
      }
    }
    // Outer (+X) road edge posts (skip where the Collection Point turnout merges with the road).
    if (pz < layout.collectionZone.minZ - 16 || pz > layout.collectionZone.maxZ + 16) {
      const rx = rcx + roadEdgeOffset;
      if (rx >= 16 && rx < layout.width - 16) {
        posts.push({
          x: rx,
          y: sampleGroundTopY(rx, pz, layout, terrain),
          z: pz,
          height: 1.2 * VOXELS_PER_METER,
          radius: 0.11 * VOXELS_PER_METER,
        });
        occupied.push({ x: rx, z: pz, r: 12 });
      }
    }
  }

  // 3. Framing rim silhouette trees crowning the crater's upper rim (away from the +X digging wall)
  //    so looking around from down inside the crater gives dramatic horizon scale cues.
  const rimTreeCount = Math.min(34, Math.max(12, Math.round(layout.rimRadius / 10)));
  for (let i = 0; i < rimTreeCount; i += 1) {
    const theta = (i / rimTreeCount) * Math.PI * 2 + (rng.nextFloat() - 0.5) * 0.12;
    // Leave the entire +X digging sector and road approach completely unobstructed.
    if (Math.cos(theta) > 0.52) {
      continue;
    }
    const r = layout.rimRadius + 68 + rng.nextFloat() * 75;
    const x = layout.craterCenterX + Math.cos(theta) * r;
    const z = layout.craterCenterZ + Math.sin(theta) * r;
    const kind: TreeKind = rng.nextFloat() < 0.65 ? "pine" : "deciduous";
    const heightM = kind === "pine" ? 6.4 + rng.nextFloat() * 4.2 : 5.4 + rng.nextFloat() * 2.8;
    const trunkR = (0.19 + rng.nextFloat() * 0.1) * VOXELS_PER_METER;
    const canopyR =
      (kind === "pine" ? 1.65 + rng.nextFloat() * 0.85 : 1.9 + rng.nextFloat() * 0.8) *
      VOXELS_PER_METER;
    if (isClearOnCraterMap(x, z, trunkR + 30, layout, occupied)) {
      trees.push({
        kind,
        x,
        y: sampleGroundTopY(x, z, layout, terrain),
        z,
        height: heightM * VOXELS_PER_METER,
        trunkRadius: trunkR,
        canopyRadius: canopyR,
        yaw: rng.nextFloat() * Math.PI * 2,
        variant: rng.nextInt(4),
      });
      occupied.push({ x, z, r: trunkR + 34 });
    }
  }

  // 4. Scattered boulders along the non-road back edge of the crater floor for visual grounding
  //    (strictly behind the vehicles, far away from the +X digging face).
  const floorBoulderAngles = [2.25, 2.68, -2.55, -2.12, 1.85, -1.82];
  for (const angle of floorBoulderAngles) {
    const r = layout.floorRadius * (0.76 + rng.nextFloat() * 0.16);
    const bx = layout.craterCenterX + Math.cos(angle) * r;
    const bz = layout.craterCenterZ + Math.sin(angle) * r;
    const rockR = (0.55 + rng.nextFloat() * 0.55) * VOXELS_PER_METER;
    if (isClearOnCraterMap(bx, bz, rockR + 18, layout, occupied, true)) {
      boulders.push({
        x: bx,
        y: sampleGroundTopY(bx, bz, layout, terrain),
        z: bz,
        radius: rockR,
        heightScale: 0.62 + rng.nextFloat() * 0.32,
        yaw: rng.nextFloat() * Math.PI * 2,
        snowy: false,
      });
      occupied.push({ x: bx, z: bz, r: rockR + 18 });
    }
  }

  // 5. Broad highland forest, shrubs, and boulders across the vast surrounding landscape.
  const gridStep = 148;
  for (let gz = 64; gz < layout.depth - 64; gz += gridStep) {
    for (let gx = 64; gx < layout.width - 64; gx += gridStep) {
      const x = clamp(gx + (rng.nextFloat() - 0.5) * 96, 36, layout.width - 36);
      const z = clamp(gz + (rng.nextFloat() - 0.5) * 96, 36, layout.depth - 36);
      const roll = rng.nextFloat();

      if (roll < 0.62) {
        const kind: TreeKind = rng.nextFloat() < 0.62 ? "pine" : "deciduous";
        const heightM = kind === "pine" ? 6.0 + rng.nextFloat() * 4.5 : 5.2 + rng.nextFloat() * 2.8;
        const trunkR = (0.18 + rng.nextFloat() * 0.1) * VOXELS_PER_METER;
        const canopyR =
          (kind === "pine" ? 1.55 + rng.nextFloat() * 0.85 : 1.85 + rng.nextFloat() * 0.85) *
          VOXELS_PER_METER;
        if (isClearOnCraterMap(x, z, trunkR + 34, layout, occupied)) {
          trees.push({
            kind,
            x,
            y: sampleGroundTopY(x, z, layout, terrain),
            z,
            height: heightM * VOXELS_PER_METER,
            trunkRadius: trunkR,
            canopyRadius: canopyR,
            yaw: rng.nextFloat() * Math.PI * 2,
            variant: rng.nextInt(4),
          });
          occupied.push({ x, z, r: trunkR + 34 });
        }
      } else if (roll < 0.84) {
        const sr = (0.55 + rng.nextFloat() * 0.45) * VOXELS_PER_METER;
        if (isClearOnCraterMap(x, z, sr + 14, layout, occupied)) {
          shrubs.push({
            x,
            y: sampleGroundTopY(x, z, layout, terrain),
            z,
            radius: sr,
            height: (0.7 + rng.nextFloat() * 0.5) * VOXELS_PER_METER,
            yaw: rng.nextFloat() * Math.PI * 2,
            snowy: false,
          });
          occupied.push({ x, z, r: sr + 14 });
        }
      } else {
        const rockR = (0.5 + rng.nextFloat() * 0.65) * VOXELS_PER_METER;
        if (isClearOnCraterMap(x, z, rockR + 16, layout, occupied)) {
          boulders.push({
            x,
            y: sampleGroundTopY(x, z, layout, terrain),
            z,
            radius: rockR,
            heightScale: 0.58 + rng.nextFloat() * 0.36,
            yaw: rng.nextFloat() * Math.PI * 2,
            snowy: false,
          });
          occupied.push({ x, z, r: rockR + 16 });
        }
      }
    }
  }

  return {
    referenceCube,
    trees,
    shrubs,
    boulders,
    posts,
  };
}
