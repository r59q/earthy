import type { Buggy } from "./buggy.ts";
import { createDefaultCourseBallSpawns } from "./courseBallSpawns.ts";
import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import { SeededRng } from "./prng.ts";
import {
  type DrivingCourseLayout,
  sampleDrivingCourseSurfaceY,
  VOXELS_PER_METER,
} from "./voxelCourse.ts";
import { findSupportSurfaceY, type TerrainReadTarget, type WorldDimensions } from "./voxelTypes.ts";

/** Exact side length of the 1 × 1 × 1 meter calibration cube in voxel units (`20 vx = 1 m`). */
export const REFERENCE_CUBE_SIZE_VOXELS = VOXELS_PER_METER;
export const REFERENCE_CUBE_HALF_SIZE = REFERENCE_CUBE_SIZE_VOXELS * 0.5;

/** Minimum driving course dimensions required to spawn the default scale props and trees. */
const MIN_PROPS_COURSE_WIDTH = 900;
const MIN_PROPS_CORRIDOR_WIDTH = 140;

export type TreeKind = "pine" | "snow_pine" | "deciduous";

export interface ReferenceCubeProp {
  /** World center X in voxels. */
  readonly x: number;
  /** World base Y (resting flush on terrain surface top) in voxels. */
  readonly y: number;
  /** World center Z in voxels. */
  readonly z: number;
  /** Exact edge length in voxels (`20 vx = 1.0 m`). */
  readonly size: number;
}

export interface TreeProp {
  readonly kind: TreeKind;
  /** World trunk center X in voxels. */
  readonly x: number;
  /** World base Y (grounded on terrain surface) in voxels. */
  readonly y: number;
  /** World trunk center Z in voxels. */
  readonly z: number;
  /** Total tree height in voxels (`VOXELS_PER_METER = 20`, so 100..220 vx = 5..11 m). */
  readonly height: number;
  /** Trunk radius at base in voxels (`~0.16..0.32 m`). */
  readonly trunkRadius: number;
  /** Maximum foliage canopy radius in voxels (`~1.4..2.8 m`). */
  readonly canopyRadius: number;
  /** Deterministic yaw rotation in radians. */
  readonly yaw: number;
  /** Subtle deterministic color tint index (`0..3`). */
  readonly variant: number;
}

export interface ShrubProp {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly height: number;
  readonly yaw: number;
  readonly snowy: boolean;
}

export interface BoulderProp {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly heightScale: number;
  readonly yaw: number;
  readonly snowy: boolean;
}

export interface TrailPostProp {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly height: number;
  readonly radius: number;
}

export interface CoursePropsLayout {
  /** Calibrated 1 × 1 × 1 meter (`20 × 20 × 20` vx) reference cube positioned near spawn. */
  readonly referenceCube: ReferenceCubeProp;
  readonly trees: readonly TreeProp[];
  readonly shrubs: readonly ShrubProp[];
  readonly boulders: readonly BoulderProp[];
  readonly posts: readonly TrailPostProp[];
}

export type CoursePropsTerrain = TerrainReadTarget & WorldDimensions;

interface ClearanceCircle {
  readonly x: number;
  readonly z: number;
  readonly r: number;
}

function sampleGroundTopY(
  x: number,
  z: number,
  layout: DrivingCourseLayout,
  worldHeight: number,
  terrain?: CoursePropsTerrain,
): number {
  const ix = clamp(Math.floor(x), 0, layout.corridor.maxX - 1);
  const maxZ = terrain ? terrain.depth - 1 : layout.corridor.maxZ + 20;
  const iz = clamp(Math.floor(z), 0, maxZ);
  if (terrain) {
    const sy = findSupportSurfaceY(terrain, ix, iz);
    if (sy >= 0) {
      return sy + 1;
    }
  }
  return sampleDrivingCourseSurfaceY(ix, iz, layout, worldHeight) + 1;
}

function sectionMaterialAt(x: number, layout: DrivingCourseLayout): MaterialId {
  for (const section of layout.sections) {
    if (x >= section.minX && x < section.maxX) {
      return section.material;
    }
  }
  return layout.sections[layout.sections.length - 1]?.material ?? MaterialId.Stone;
}

function isClearOfDrivableZones(
  x: number,
  z: number,
  radius: number,
  layout: DrivingCourseLayout,
  occupied: readonly ClearanceCircle[],
): boolean {
  const { corridor, jump, wall, hill, start } = layout;
  const cz = corridor.centerZ;

  // Keep the straight-line central driving strip completely clear across the whole course.
  if (Math.abs(z - cz) < 62 + radius) {
    return false;
  }

  // Keep start pad wide open around the buggy.
  if (Math.hypot(x - start.x, z - start.z) < 58 + radius) {
    return false;
  }

  // Keep jump ramp, landing basin, and wide bypass lanes unobstructed.
  if (jump && x >= jump.rampStartX - 36 && x <= jump.landingEndX + 36) {
    if (
      z >= jump.minZ - jump.sideTaper - 16 - radius &&
      z <= jump.maxZ + jump.sideTaper + 16 + radius
    ) {
      return false;
    }
    const leftBypassMid = (corridor.minZ + (jump.minZ - jump.sideTaper)) * 0.5;
    const rightBypassMid = (jump.maxZ + jump.sideTaper + corridor.maxZ) * 0.5;
    if (Math.abs(z - leftBypassMid) < 34 + radius || Math.abs(z - rightBypassMid) < 34 + radius) {
      return false;
    }
  }

  // Keep smashable wall and its approach clear.
  if (
    wall &&
    x >= wall.minX - 50 - radius &&
    x <= wall.maxX + 50 + radius &&
    z >= wall.minZ - 24 - radius &&
    z <= wall.maxZ + 24 + radius
  ) {
    return false;
  }

  // Keep all three hill-climb lines (center, left dirt moguls at cz-120, right off-camber at cz+120) clear.
  if (hill && x >= hill.minX - 48) {
    if (Math.abs(z - (cz - 120)) < 44 + radius || Math.abs(z - (cz + 120)) < 44 + radius) {
      return false;
    }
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
 * Deterministically generate true-to-scale trees, shrubs, boulders, trail marker posts, and a
 * calibrated 1 × 1 × 1 meter (`20 × 20 × 20` vx) reference cube for an expanded Drive course.
 * Returns `null` on compact custom worlds so legacy test courses stay uncluttered.
 */
export function createDefaultCourseProps(
  layout: DrivingCourseLayout,
  worldHeight: number,
  worldDepth: number,
  terrain?: CoursePropsTerrain,
): CoursePropsLayout | null {
  const { corridor, start, boundaries, hill } = layout;
  const courseWidth = corridor.maxX - corridor.minX;
  const corridorWidth = corridor.maxZ - corridor.minZ;
  if (courseWidth < MIN_PROPS_COURSE_WIDTH || corridorWidth < MIN_PROPS_CORRIDOR_WIDTH) {
    return null;
  }

  const rng = new SeededRng((layout.seed ^ 0x2f6e2b1) >>> 0);
  const occupied: ClearanceCircle[] = [];

  // Reserve clearance around every default course ball spawn so trees/boulders never overlap balls.
  for (const ball of createDefaultCourseBallSpawns(layout)) {
    occupied.push({ x: ball.x, z: ball.z, r: ball.radius + 16 });
  }

  // 1. Calibrated 1 × 1 × 1 meter reference cube resting flush on flat Grass right in the opening
  //    camera view (front-right of start, unobstructed beside the front tire and clear of the center lane & balls).
  const cubeX = clamp(start.x + 44, 24, courseWidth - 24);
  const cubeZ = clamp(
    corridor.centerZ + Math.min(48, corridorWidth * 0.22),
    corridor.centerZ + 42,
    corridor.maxZ - 20,
  );
  const cubeY = sampleGroundTopY(cubeX, cubeZ, layout, worldHeight, terrain);
  const referenceCube: ReferenceCubeProp = {
    x: cubeX,
    y: cubeY,
    z: cubeZ,
    size: REFERENCE_CUBE_SIZE_VOXELS,
  };
  occupied.push({ x: cubeX, z: cubeZ, r: REFERENCE_CUBE_HALF_SIZE + 26 });

  const trees: TreeProp[] = [];
  const shrubs: ShrubProp[] = [];
  const boulders: BoulderProp[] = [];
  const posts: TrailPostProp[] = [];

  const addTree = (
    kind: TreeKind,
    x: number,
    z: number,
    heightMeters: number,
    trunkRadiusMeters: number,
    canopyRadiusMeters: number,
    minSpacing: number,
  ): boolean => {
    const trunkRadius = trunkRadiusMeters * VOXELS_PER_METER;
    if (!isClearOfDrivableZones(x, z, trunkRadius + minSpacing, layout, occupied)) {
      return false;
    }
    const y = sampleGroundTopY(x, z, layout, worldHeight, terrain);
    trees.push({
      kind,
      x,
      y,
      z,
      height: heightMeters * VOXELS_PER_METER,
      trunkRadius,
      canopyRadius: canopyRadiusMeters * VOXELS_PER_METER,
      yaw: rng.nextFloat() * Math.PI * 2,
      variant: rng.nextInt(4),
    });
    occupied.push({ x, z, r: trunkRadius + minSpacing });
    return true;
  };

  // 2. Hero framing trees near the starting pad (immediately visible on frame 1 next to the buggy
  //    and 1m reference cube to anchor real-world scale from the very first second!).
  const leftHeroZ = Math.max(24, corridor.minZ + 52);
  const rightHeroZ = Math.min(worldDepth - 24, corridor.maxZ - 36);
  const heroCandidates: ReadonlyArray<{
    kind: TreeKind;
    x: number;
    z: number;
    h: number;
    tr: number;
    cr: number;
  }> = [
    { kind: "deciduous", x: start.x + 88, z: leftHeroZ + 22, h: 6.4, tr: 0.24, cr: 2.3 },
    { kind: "pine", x: start.x + 150, z: leftHeroZ - 8, h: 8.6, tr: 0.24, cr: 2.1 },
    { kind: "pine", x: start.x + 32, z: leftHeroZ - 14, h: 7.4, tr: 0.22, cr: 1.9 },
    { kind: "deciduous", x: start.x + 112, z: rightHeroZ + 8, h: 6.8, tr: 0.26, cr: 2.4 },
    { kind: "pine", x: start.x + 215, z: leftHeroZ + 12, h: 9.2, tr: 0.26, cr: 2.3 },
  ];
  for (const hero of heroCandidates) {
    if (hero.x < courseWidth - 24) {
      addTree(hero.kind, hero.x, hero.z, hero.h, hero.tr, hero.cr, 20);
    }
  }

  // 3. Trailside distance/transition posts (1.2 m tall = 24 vx) at each section boundary, hill foot, and extreme summit gate.
  const postXs: number[] = boundaries.map((b) => b.x);
  if (hill) {
    postXs.push(hill.minX);
    if (hill.extreme) {
      postXs.push(hill.extreme.minX);
    }
  }
  const leftPostZ = corridor.minZ + 16;
  const rightPostZ = corridor.maxZ - 16;
  for (const px of postXs) {
    for (const pz of [leftPostZ, rightPostZ]) {
      const y = sampleGroundTopY(px, pz, layout, worldHeight, terrain);
      posts.push({
        x: px,
        y,
        z: pz,
        height: 1.2 * VOXELS_PER_METER,
        radius: 0.11 * VOXELS_PER_METER,
      });
      occupied.push({ x: px, z: pz, r: 12 });
    }
  }

  // 4. Deterministic biome-aware trees, shrubs, and boulders lining both flanking banks and
  //    outer corridor margins across the entire proving ground and 11 m mountain.
  const strideX = 108;
  for (let baseX = 48; baseX < courseWidth - 36; baseX += strideX) {
    for (const side of [-1, 1] as const) {
      const x = clamp(baseX + (rng.nextFloat() - 0.5) * 64, 24, courseWidth - 24);
      const isHill = hill !== null && x >= hill.minX;
      const mat = isHill ? MaterialId.Grass : sectionMaterialAt(x, layout);

      // Position trees primarily along flanking banks & outer margins (with wider depth bands on banks).
      const bankInset = 10 + rng.nextFloat() * (isHill ? 66 : 74);
      const z = side < 0 ? bankInset : worldDepth - bankInset;

      if (mat === MaterialId.Sand) {
        // Desert/dune stretch: weathered rocks and sparse scrub, plus occasional distant bank pines.
        if (rng.nextFloat() < 0.35) {
          const rockR = (0.55 + rng.nextFloat() * 0.55) * VOXELS_PER_METER;
          if (isClearOfDrivableZones(x, z, rockR + 12, layout, occupied)) {
            boulders.push({
              x,
              y: sampleGroundTopY(x, z, layout, worldHeight, terrain),
              z,
              radius: rockR,
              heightScale: 0.65 + rng.nextFloat() * 0.35,
              yaw: rng.nextFloat() * Math.PI * 2,
              snowy: false,
            });
            occupied.push({ x, z, r: rockR + 12 });
          }
        } else if (rng.nextFloat() < 0.45) {
          const sr = (0.55 + rng.nextFloat() * 0.4) * VOXELS_PER_METER;
          if (isClearOfDrivableZones(x, z, sr + 8, layout, occupied)) {
            shrubs.push({
              x,
              y: sampleGroundTopY(x, z, layout, worldHeight, terrain),
              z,
              radius: sr,
              height: (0.65 + rng.nextFloat() * 0.45) * VOXELS_PER_METER,
              yaw: rng.nextFloat() * Math.PI * 2,
              snowy: false,
            });
            occupied.push({ x, z, r: sr + 8 });
          }
        } else {
          // Distant bank pine framing the dunes.
          const edgeZ =
            side < 0 ? 12 + rng.nextFloat() * 14 : worldDepth - (12 + rng.nextFloat() * 14);
          addTree(
            "pine",
            x,
            edgeZ,
            6.2 + rng.nextFloat() * 3.2,
            0.2 + rng.nextFloat() * 0.08,
            1.7 + rng.nextFloat() * 0.6,
            26,
          );
        }
        continue;
      }

      const isExtremeHilltop =
        isHill && hill !== null && hill.extreme !== null && x >= hill.extreme.minX;
      const kind: TreeKind =
        mat === MaterialId.Snow
          ? "snow_pine"
          : isHill
            ? rng.nextFloat() < (isExtremeHilltop ? 0.5 : 0.35)
              ? "snow_pine"
              : "pine"
            : mat === MaterialId.Stone
              ? "pine"
              : rng.nextFloat() < 0.52
                ? "deciduous"
                : "pine";

      const heightM =
        kind === "deciduous"
          ? 5.2 + rng.nextFloat() * 2.8
          : isHill && hill && x >= hill.summitStartX
            ? 5.0 + rng.nextFloat() * 3.0
            : 5.8 + rng.nextFloat() * 4.6;
      const trunkR = (kind === "deciduous" ? 0.21 : 0.18) + rng.nextFloat() * 0.1;
      const canopyR = (kind === "deciduous" ? 1.85 : 1.55) + rng.nextFloat() * 0.9;

      addTree(kind, x, z, heightM, trunkR, canopyR, 28);

      // Pair occasional eye-level shrubs or boulders near trees for multi-scale depth cues.
      const accentRoll = rng.nextFloat();
      const accentX = clamp(x + (rng.nextFloat() - 0.5) * 44, 20, courseWidth - 20);
      const accentZ =
        side < 0
          ? clamp(z + 20 + rng.nextFloat() * 24, 16, corridor.centerZ - 76)
          : clamp(z - (20 + rng.nextFloat() * 24), corridor.centerZ + 76, worldDepth - 16);
      if (accentRoll < 0.42) {
        const sr = (0.55 + rng.nextFloat() * 0.4) * VOXELS_PER_METER;
        if (isClearOfDrivableZones(accentX, accentZ, sr + 8, layout, occupied)) {
          shrubs.push({
            x: accentX,
            y: sampleGroundTopY(accentX, accentZ, layout, worldHeight, terrain),
            z: accentZ,
            radius: sr,
            height: (0.7 + rng.nextFloat() * 0.5) * VOXELS_PER_METER,
            yaw: rng.nextFloat() * Math.PI * 2,
            snowy: mat === MaterialId.Snow || (isExtremeHilltop && kind === "snow_pine"),
          });
          occupied.push({ x: accentX, z: accentZ, r: sr + 8 });
        }
      } else if (accentRoll < 0.68) {
        const rockR = (0.45 + rng.nextFloat() * 0.55) * VOXELS_PER_METER;
        if (isClearOfDrivableZones(accentX, accentZ, rockR + 12, layout, occupied)) {
          boulders.push({
            x: accentX,
            y: sampleGroundTopY(accentX, accentZ, layout, worldHeight, terrain),
            z: accentZ,
            radius: rockR,
            heightScale: 0.6 + rng.nextFloat() * 0.35,
            yaw: rng.nextFloat() * Math.PI * 2,
            snowy: mat === MaterialId.Snow || (isExtremeHilltop && kind === "snow_pine"),
          });
          occupied.push({ x: accentX, z: accentZ, r: rockR + 12 });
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

/**
 * Deterministic, DOM-free static collision manager for Drive course scale props
 * (the 1 × 1 × 1 m reference cube, solid tree trunks, boulders, and marker posts).
 */
export class CoursePropSystem {
  readonly layout: CoursePropsLayout;

  constructor(layout: CoursePropsLayout) {
    this.layout = layout;
  }

  /**
   * Resolve horizontal rigid collisions between the buggy and static solid props
   * (1m reference cube, tree trunks, boulders, and marker posts) with zero allocations.
   */
  resolveBuggyCollision(buggy: Buggy): void {
    const { chassis, suspension } = buggy;
    const cos = Math.cos(chassis.heading);
    const sin = Math.sin(chassis.heading);
    const rightX = -sin;
    const rightZ = cos;

    // 1. Axis-aligned 1 × 1 × 1 m reference cube collision against chassis & wheels.
    const cube = this.layout.referenceCube;
    const half = cube.size * 0.5;
    if (chassis.y - 18 < cube.y + cube.size && chassis.y + 24 > cube.y) {
      this.resolveBoxObstacle(buggy, cube.x, cube.z, half, half, cos, sin, rightX, rightZ);
    }

    // 2. Cylindrical tree trunk collisions (broadphase-culled).
    const trees = this.layout.trees;
    for (let i = 0; i < trees.length; i += 1) {
      const tree = trees[i];
      if (!tree) continue;
      if (chassis.y - 18 >= tree.y + tree.height || chassis.y + 24 <= tree.y) continue;
      this.resolveCylinderObstacle(
        buggy,
        tree.x,
        tree.z,
        tree.trunkRadius + 1,
        cos,
        sin,
        rightX,
        rightZ,
      );
    }

    // 3. Solid boulder collisions.
    const boulders = this.layout.boulders;
    for (let i = 0; i < boulders.length; i += 1) {
      const rock = boulders[i];
      if (!rock) continue;
      if (chassis.y - 18 >= rock.y + rock.radius * rock.heightScale * 2) continue;
      this.resolveCylinderObstacle(
        buggy,
        rock.x,
        rock.z,
        rock.radius * 0.82,
        cos,
        sin,
        rightX,
        rightZ,
      );
    }

    // 4. Trail marker post collisions.
    const posts = this.layout.posts;
    for (let i = 0; i < posts.length; i += 1) {
      const post = posts[i];
      if (!post) continue;
      if (chassis.y - 18 >= post.y + post.height) continue;
      this.resolveCylinderObstacle(
        buggy,
        post.x,
        post.z,
        post.radius + 0.5,
        cos,
        sin,
        rightX,
        rightZ,
      );
    }

    // Sync vehicle's cached longitudinal speed from updated horizontal velocity.
    const fwdSpeed = suspension.vx * cos + suspension.vz * sin;
    if (Math.abs(fwdSpeed - buggy.speed) > 1e-4) {
      buggy.speed = fwdSpeed;
    }
  }

  private resolveCylinderObstacle(
    buggy: Buggy,
    ox: number,
    oz: number,
    radius: number,
    cos: number,
    sin: number,
    rightX: number,
    rightZ: number,
  ): void {
    const { chassis, suspension } = buggy;
    const halfLength = buggy.spec.wheelbase * 0.5 + buggy.spec.wheelRadius * 0.7;
    const halfWidth = buggy.spec.track * 0.5 + 4;
    const dx = ox - chassis.x;
    const dz = oz - chassis.z;
    const broad = halfLength + radius + 6;
    if (dx * dx + dz * dz > broad * broad) {
      return;
    }

    // Transform obstacle center into vehicle horizontal local frame (u forward, v right).
    const localU = dx * cos + dz * sin;
    const localV = dx * rightX + dz * rightZ;
    const clampedU = clamp(localU, -halfLength, halfLength);
    const clampedV = clamp(localV, -halfWidth, halfWidth);
    const du = localU - clampedU;
    const dv = localV - clampedV;
    const distSq = du * du + dv * dv;
    if (distSq >= radius * radius) {
      return;
    }

    // Push normal points from obstacle center OUT toward the buggy.
    let nu: number;
    let nv: number;
    let overlap: number;
    if (distSq > 1e-8) {
      const dist = Math.sqrt(distSq);
      nu = -du / dist;
      nv = -dv / dist;
      overlap = radius - dist;
    } else {
      const penU = halfLength - Math.abs(localU);
      const penV = halfWidth - Math.abs(localV);
      if (penU <= penV) {
        nu = localU >= 0 ? -1 : 1;
        nv = 0;
        overlap = penU + radius;
      } else {
        nu = 0;
        nv = localV >= 0 ? -1 : 1;
        overlap = penV + radius;
      }
    }

    const nx = nu * cos + nv * rightX;
    const nz = nu * sin + nv * rightZ;
    chassis.x += nx * overlap;
    chassis.z += nz * overlap;
    for (const wheel of buggy.wheels) {
      wheel.x += nx * overlap;
      wheel.z += nz * overlap;
    }

    // Remove velocity component moving into the obstacle while allowing smooth glancing slides.
    const vn = suspension.vx * nx + suspension.vz * nz;
    if (vn < 0) {
      suspension.vx -= nx * vn * 1.08;
      suspension.vz -= nz * vn * 1.08;
      // Mild scraping damping on tangent slide.
      suspension.vx *= 0.92;
      suspension.vz *= 0.92;
    }
  }

  private resolveBoxObstacle(
    buggy: Buggy,
    bx: number,
    bz: number,
    halfX: number,
    halfZ: number,
    cos: number,
    sin: number,
    rightX: number,
    rightZ: number,
  ): void {
    const { chassis } = buggy;
    const halfLength = buggy.spec.wheelbase * 0.5 + buggy.spec.wheelRadius * 0.7;
    const halfWidth = buggy.spec.track * 0.5 + 4;
    const dx = bx - chassis.x;
    const dz = bz - chassis.z;
    const broad = halfLength + Math.hypot(halfX, halfZ) + 6;
    if (dx * dx + dz * dz > broad * broad) {
      return;
    }

    // Exact 2D SAT between the vehicle's oriented footprint and the axis-aligned reference cube.
    const extX = Math.abs(cos) * halfLength + Math.abs(rightX) * halfWidth;
    const extZ = Math.abs(sin) * halfLength + Math.abs(rightZ) * halfWidth;
    const penX = halfX + extX - Math.abs(chassis.x - bx);
    const penZ = halfZ + extZ - Math.abs(chassis.z - bz);
    if (penX <= 0 || penZ <= 0) {
      return;
    }

    const boxProjU = Math.abs(cos) * halfX + Math.abs(sin) * halfZ;
    const boxProjV = Math.abs(rightX) * halfX + Math.abs(rightZ) * halfZ;
    const localU = dx * cos + dz * sin;
    const localV = dx * rightX + dz * rightZ;
    const penU = halfLength + boxProjU - Math.abs(localU);
    const penV = halfWidth + boxProjV - Math.abs(localV);
    if (penU <= 0 || penV <= 0) {
      return;
    }

    // Choose minimum-penetration separating axis across all 4 SAT axes.
    let minPen = penX;
    let nx = chassis.x >= bx ? 1 : -1;
    let nz = 0;
    if (penZ < minPen) {
      minPen = penZ;
      nx = 0;
      nz = chassis.z >= bz ? 1 : -1;
    }
    if (penU < minPen) {
      minPen = penU;
      const sign = localU >= 0 ? -1 : 1;
      nx = cos * sign;
      nz = sin * sign;
    }
    if (penV < minPen) {
      minPen = penV;
      const sign = localV >= 0 ? -1 : 1;
      nx = rightX * sign;
      nz = rightZ * sign;
    }

    chassis.x += nx * minPen;
    chassis.z += nz * minPen;
    for (const wheel of buggy.wheels) {
      wheel.x += nx * minPen;
      wheel.z += nz * minPen;
    }

    const { suspension } = buggy;
    const vn = suspension.vx * nx + suspension.vz * nz;
    if (vn < 0) {
      suspension.vx -= nx * vn * 1.08;
      suspension.vz -= nz * vn * 1.08;
      suspension.vx *= 0.92;
      suspension.vz *= 0.92;
    }
  }
}
