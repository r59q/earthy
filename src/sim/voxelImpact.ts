import {
  Boulder3D,
  type Boulder3DPenetrationHandler,
  type Boulder3DPenetrationResult,
  type Boulder3DSpawn,
  type Boulder3DTuning,
} from "./boulder3d.ts";
import { isCompactableMaterial, MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { clamp } from "./math.ts";
import { hash3D } from "./prng.ts";
import type { VoxelDebrisHost, VoxelDebrisSystem } from "./voxelDebris.ts";
import { normalizeOutwardNormal, scanOccupiedSphereVoxels } from "./voxelSphere.ts";
import { seedStratifiedTerrain, type TerrainSeedOptions } from "./voxelTerrain.ts";
import type { TerrainReadTarget, TerrainWriteTarget } from "./voxelTypes.ts";

const MAX_IMPACT_RADIUS = 16;

interface BlockingScanScratch {
  normX: number;
  normY: number;
  normZ: number;
  count: number;
}

function accumulateUnyieldingVoxel(
  _x: number,
  _y: number,
  _z: number,
  ox: number,
  oy: number,
  oz: number,
  material: MaterialId,
  acc: BlockingScanScratch,
): boolean {
  if (MATERIALS[material].hardness >= UNYIELDING_HARDNESS) {
    acc.normX -= ox;
    acc.normY -= oy;
    acc.normZ -= oz;
    acc.count += 1;
  }
  return false;
}

export interface VoxelImpactRequest {
  readonly cellX: number;
  readonly cellY: number;
  readonly cellZ: number;
  readonly scale: number;
}

export interface VoxelDemoOptions extends TerrainSeedOptions {
  /** Override the demo boulder radius in voxels (default scales cleanly with world size). */
  boulderRadius?: number;
}

/** Minimal host contract implemented by {@link VoxelWorld} for cratering, boulder, and demo orchestration. */
export interface VoxelImpactHost
  extends Omit<VoxelDebrisHost, "getSurfaceY">,
    TerrainWriteTarget,
    TerrainReadTarget {
  readonly isSettling: boolean;
  excavateCellRaw(x: number, y: number, z: number): void;
  compactVoxel(x: number, y: number, z: number): boolean;
}

/**
 * Orchestrates higher-level 3D impact physics on top of a {@link VoxelImpactHost}:
 * - Direct bowl-shaped crater excavation (`applyImpact`)
 * - Active 3D boulder rigid-body lifecycle and terrain penetration (`spawnBoulder`, `stepBoulder`)
 * - Demo diorama scene seeding (`seedDemoScene`)
 * - Rim overhang slumping enqueueing
 *
 * 100% DOM-free, deterministic, and zero-allocation during fixed-timestep stepping.
 */
export class VoxelImpactController {
  private activeBoulder: Boulder3D | null = null;
  private impactSurfaceY = 0;

  // Bound scratch references used during `stepBoulder` so `handleBoulderPenetration` allocates nothing per step.
  private stepHost: VoxelImpactHost | null = null;
  private stepDebris: VoxelDebrisSystem | null = null;
  private pendingRimHasBounds = false;
  private pendingRimMinX = 0;
  private pendingRimMaxX = 0;
  private pendingRimMinY = 0;
  private pendingRimMaxY = 0;
  private pendingRimMinZ = 0;
  private pendingRimMaxZ = 0;
  private colHorizDist = new Float32Array(0);
  private colLobe = new Float32Array(0);
  private readonly blockScan: BlockingScanScratch = {
    normX: 0,
    normY: 0,
    normZ: 0,
    count: 0,
  };

  get boulder(): Boulder3D | null {
    return this.activeBoulder;
  }

  get isBoulderSettling(): boolean {
    const rock = this.activeBoulder;
    return (
      rock !== null &&
      (rock.state === "crashing" || (rock.state === "falling" && rock.impact !== null))
    );
  }

  clear(): void {
    this.activeBoulder = null;
    this.impactSurfaceY = 0;
  }

  /** Spawn or replace the active 3D boulder rigid body in the host world. */
  spawnBoulder(
    host: VoxelImpactHost,
    spawn: Boulder3DSpawn,
    tuning: Partial<Boulder3DTuning> = {},
  ): Boulder3D {
    const rock = new Boulder3D(spawn, tuning);
    this.activeBoulder = rock;
    const colX = clamp(Math.floor(spawn.x), 0, host.width - 1);
    const colZ = clamp(Math.floor(spawn.z), 0, host.depth - 1);
    const surf = host.getSurfaceY(colX, colZ);
    this.impactSurfaceY = surf >= 0 ? surf : Math.floor(host.height * 0.5);
    return rock;
  }

  /**
   * Seed the deterministic 3D stratified diorama terrain and spawn a tumbling 3D boulder
   * above the center surface ready to plow through Grass and Earth into Clay.
   */
  seedDemoScene(host: VoxelImpactHost, options: VoxelDemoOptions = {}): void {
    seedStratifiedTerrain(host, options);

    const cx = host.width * 0.5;
    const cz = host.depth * 0.5;
    const surf = host.getSurfaceY(Math.floor(cx), Math.floor(cz));
    const surfaceY = surf >= 0 ? surf : Math.floor(host.height * 0.5);
    this.impactSurfaceY = surfaceY;

    const minSpan = Math.min(host.width, host.depth);
    const scaledRadius = clamp(Math.round((minSpan / 17) * 2) / 2, 1.5, 5);
    const radius = options.boulderRadius ?? scaledRadius;
    const maxSpawnY = Math.max(surfaceY + radius + 1.5, host.height - radius - 1.5);
    const spawnY = Math.min(
      maxSpawnY,
      surfaceY + radius + Math.max(6, (host.height - surfaceY) * 0.58),
    );

    this.activeBoulder = new Boulder3D(
      {
        x: cx,
        y: spawnY,
        z: cz,
        radius,
        wx: 0.9,
        wy: 0.45,
        wz: -0.65,
      },
      {
        gravity: 96,
        maxSpeed: 150,
        restitution: 0.2,
      },
    );
  }

  /**
   * Directly excavate an irregular 3D bowl-shaped crater at a solid surface voxel.
   * Launches displaced voxels across 360° as multi-voxel clods, single-voxel sprays,
   * and fine dust bursts bounded horizontally to `2 * radius`, then slumps rim mounds in 3D.
   */
  applyImpact(
    host: VoxelImpactHost,
    debris: VoxelDebrisSystem,
    { cellX, cellY, cellZ, scale }: VoxelImpactRequest,
  ): void {
    if (
      host.isSettling ||
      !Number.isInteger(cellX) ||
      !Number.isInteger(cellY) ||
      !Number.isInteger(cellZ) ||
      !host.inBounds(cellX, cellY, cellZ) ||
      !Number.isFinite(scale) ||
      scale <= 0 ||
      MATERIALS[host.get(cellX, cellY, cellZ)].phase !== "solid"
    ) {
      return;
    }

    const radius = Math.min(MAX_IMPACT_RADIUS, Math.ceil(scale));
    const depth = Math.max(1, Math.ceil(radius / 2));
    const maxRange = 2 * radius;
    const minY = Math.max(0, cellY - radius);
    this.impactSurfaceY = cellY;

    debris.configureBoundedImpact(cellX, cellZ, maxRange, minY, 4 * radius + 48);
    debris.beginExcavationBatch(
      cellX + 0.5,
      cellY + 0.5,
      cellZ + 0.5,
      cellY,
      radius,
      36 + radius * 5,
      0,
      maxRange,
      minY,
    );

    const phase1 = (host.initialSeed & 0xff) * 0.02454369;
    const phase2 = ((host.initialSeed >> 8) & 0xff) * 0.02454369;
    let excavated = 0;

    for (let dz = 1 - radius; dz < radius; dz += 1) {
      const z = cellZ + dz;
      if (z < 0 || z >= host.depth) {
        continue;
      }
      for (let dx = 1 - radius; dx < radius; dx += 1) {
        const x = cellX + dx;
        if (x < 0 || x >= host.width) {
          continue;
        }

        const horizDist = Math.hypot(dx, dz);
        let effRadius = radius;
        if (radius >= 3 && horizDist > 0.25) {
          const theta = Math.atan2(dz, dx);
          const lobe = 1 + 0.16 * Math.sin(3 * theta + phase1) + 0.1 * Math.cos(5 * theta + phase2);
          const edgeJitter = (hash3D(x, cellY, z, host.initialSeed ^ 0x517cc1b7) - 0.5) * 0.85;
          effRadius = clamp(radius * lobe + edgeJitter, 1.5, radius + 0.5);
        }
        if (horizDist >= effRadius && !(dx === 0 && dz === 0)) {
          continue;
        }

        const norm = horizDist / Math.max(1, effRadius);
        const colDepth =
          dx === 0 && dz === 0 ? depth : Math.max(1, Math.ceil(depth * (1 - norm * norm)));

        for (let dy = colDepth - 1; dy >= 0; dy -= 1) {
          const y = cellY - dy;
          if (y < 0 || y >= host.height) {
            continue;
          }
          const mat = host.getCell(x, y, z);
          if (MATERIALS[mat].phase !== "solid") {
            continue;
          }
          const shade = host.getShade(x, y, z);
          host.excavateCellRaw(x, y, z);
          debris.addExcavatedVoxel(host, x, y, z, mat, shade);
          excavated += 1;
        }
      }
    }

    debris.flushExcavationBatch(host);

    if (excavated > 0) {
      // Compress any compactable snow layers immediately lining the carved crater bowl.
      const compMinX = Math.max(0, cellX - radius - 1);
      const compMaxX = Math.min(host.width - 1, cellX + radius + 1);
      const compMinY = Math.max(0, cellY - depth - 1);
      const compMaxY = Math.min(host.height - 1, cellY + 1);
      const compMinZ = Math.max(0, cellZ - radius - 1);
      const compMaxZ = Math.min(host.depth - 1, cellZ + radius + 1);
      const compRadiusSq = (radius + 1.35) * (radius + 1.35);
      for (let y = compMinY; y <= compMaxY; y += 1) {
        for (let z = compMinZ; z <= compMaxZ; z += 1) {
          const dz = z - cellZ;
          for (let x = compMinX; x <= compMaxX; x += 1) {
            const dx = x - cellX;
            if (dx * dx + dz * dz > compRadiusSq) {
              continue;
            }
            const mat = host.getCell(x, y, z);
            if (isCompactableMaterial(mat)) {
              host.compactVoxel(x, y, z);
            }
          }
        }
      }

      enqueueRimOverhangs(
        host,
        debris,
        Math.max(0, cellX - radius - 1),
        Math.min(host.width - 1, cellX + radius + 1),
        Math.max(1, cellY - depth),
        Math.min(host.height - 1, cellY + 2),
        Math.max(0, cellZ - radius - 1),
        Math.min(host.depth - 1, cellZ + radius + 1),
      );
    }
  }

  /** Advance the active boulder rigid body and its terrain penetration by one fixed step. */
  stepBoulder(host: VoxelImpactHost, debris: VoxelDebrisSystem, dtSeconds: number): void {
    const rock = this.activeBoulder;
    if (!rock) {
      return;
    }

    this.stepHost = host;
    this.stepDebris = debris;
    this.pendingRimHasBounds = false;
    try {
      const prevState = rock.state;
      const impact = rock.step(host, dtSeconds, this.handleBoulderPenetration);
      if (impact) {
        this.impactSurfaceY = impact.cellY;
      }
      if (this.pendingRimHasBounds) {
        enqueueRimOverhangs(
          host,
          debris,
          this.pendingRimMinX,
          this.pendingRimMaxX,
          this.pendingRimMinY,
          this.pendingRimMaxY,
          this.pendingRimMinZ,
          this.pendingRimMaxZ,
        );
      }
      if (
        (prevState !== "landed" && rock.state === "landed") ||
        (prevState === "landed" && rock.state === "falling")
      ) {
        debris.wakeUnsupportedNearBoulder(host, rock);
      }
    } finally {
      this.stepHost = null;
      this.stepDebris = null;
      this.pendingRimHasBounds = false;
    }
  }

  private readonly handleBoulderPenetration: Boulder3DPenetrationHandler = (
    bx: number,
    by: number,
    bz: number,
    radius: number,
    vx: number,
    vy: number,
    vz: number,
    out: Boulder3DPenetrationResult,
  ): void => {
    const host = this.stepHost;
    const debris = this.stepDebris;
    if (!host || !debris) {
      return;
    }

    // Pass 1: unyielding bedrock (Stone) inside the boulder core blocks further penetration.
    const blockScan = this.blockScan;
    blockScan.normX = 0;
    blockScan.normY = 0;
    blockScan.normZ = 0;
    blockScan.count = 0;

    scanOccupiedSphereVoxels(host, bx, by, bz, radius, accumulateUnyieldingVoxel, blockScan);

    if (blockScan.count > 0) {
      out.blocked = true;
      normalizeOutwardNormal(blockScan.normX, blockScan.normY, blockScan.normZ, out);
      return;
    }

    // Pass 2: excavate yieldable core voxels and carve an irregular, layered 3D bowl shock rim.
    const rSq = radius * radius;
    const speed = Math.sqrt(vx * vx + vy * vy + vz * vz);
    const speedFactor = Math.min(1.25, speed / 68);
    const maxShock = Math.min(5.2, speedFactor * (1.7 + radius * 0.68));
    const outerRadius = radius + maxShock + 1.2;
    const maxCompRadius = radius + 1.45 + speedFactor * 2.15;
    const cullRadius = Math.max(outerRadius, maxCompRadius);
    const cullRadiusSq = cullRadius * cullRadius;

    const minX = Math.max(0, Math.floor(bx - outerRadius));
    const maxX = Math.min(host.width - 1, Math.floor(bx + outerRadius));
    const minY = Math.max(0, Math.floor(by - radius - 2.5));
    const maxY = Math.min(host.height - 1, Math.floor(by + outerRadius));
    const minZ = Math.max(0, Math.floor(bz - outerRadius));
    const maxZ = Math.min(host.depth - 1, Math.floor(bz + outerRadius));

    const funnelDepth = Math.max(4, radius * 3.4);
    const phase1 = (host.initialSeed & 0xff) * 0.02454369;
    const phase2 = ((host.initialSeed >> 8) & 0xff) * 0.02454369;
    const chipSeed = host.initialSeed ^ 0x9e3779b9;

    // Precompute per-(z, x) horizontal distance and polar lobe modulation once for all Y slices.
    const spanX = maxX - minX + 1;
    const spanZ = maxZ - minZ + 1;
    const colCount = spanX * spanZ;
    if (this.colHorizDist.length < colCount) {
      this.colHorizDist = new Float32Array(colCount);
      this.colLobe = new Float32Array(colCount);
    }
    const colHorizDist = this.colHorizDist;
    const colLobe = this.colLobe;
    const minShockHoriz = radius * 0.25;
    for (let z = minZ, rz = 0; z <= maxZ; z += 1, rz += spanX) {
      const oz = z + 0.5 - bz;
      const ozSq = oz * oz;
      for (let x = minX, rx = 0; x <= maxX; x += 1, rx += 1) {
        const ox = x + 0.5 - bx;
        const hSq = ox * ox + ozSq;
        if (hSq > cullRadiusSq) {
          colHorizDist[rz + rx] = -1;
          continue;
        }
        const hDist = Math.sqrt(hSq);
        colHorizDist[rz + rx] = hDist;
        if (hDist > minShockHoriz) {
          const theta = Math.atan2(oz, ox);
          colLobe[rz + rx] =
            1 + 0.28 * Math.sin(3 * theta + phase1) + 0.16 * Math.cos(5 * theta + phase2);
        } else {
          colLobe[rz + rx] = 0;
        }
      }
    }

    debris.beginExcavationBatch(
      bx,
      by,
      bz,
      this.impactSurfaceY,
      radius + maxShock * 0.72,
      speed,
      radius,
      0,
      0,
    );

    let excavatedHardness = 0;
    let excavatedCount = 0;
    let resistSumX = 0;
    let resistSumY = 0;
    let resistSumZ = 0;
    let torqueSumX = 0;
    let torqueSumY = 0;
    let torqueSumZ = 0;
    let resistWeight = 0;

    const invSpeed = speed > 1e-5 ? 1 / speed : 0;
    const dirVx = vx * invSpeed;
    const dirVy = vy * invSpeed;
    const dirVz = vz * invSpeed;
    const shockMinOy = -radius * 0.45;
    const shockMaxOy = radius * 1.5;

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      if (oySq > cullRadiusSq) {
        continue;
      }
      const inShockY = oy >= shockMinOy && oy <= shockMaxOy;
      const depthBelow = Math.max(0, this.impactSurfaceY - y);
      const surfaceFactor = Math.max(0, 1 - depthBelow / funnelDepth);
      const shockScale = maxShock * (0.24 + 0.76 * surfaceFactor);

      for (let z = minZ, rz = 0; z <= maxZ; z += 1, rz += spanX) {
        const oz = z + 0.5 - bz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > cullRadiusSq) {
          continue;
        }

        for (let x = minX, rx = 0; x <= maxX; x += 1, rx += 1) {
          const ox = x + 0.5 - bx;
          const distSq = ox * ox + oyzSq;
          if (distSq > cullRadiusSq) {
            continue;
          }

          const mat = host.getCell(x, y, z);
          if (mat === MaterialId.Empty) {
            continue;
          }

          const spec = MATERIALS[mat];

          if (distSq <= rSq) {
            const shade = host.getShade(x, y, z);
            host.excavateCellRaw(x, y, z);
            const h = spec.hardness;
            excavatedHardness += h;
            excavatedCount += 1;

            // Asymmetric soil resistance pushes away from denser strata and induces physical tumble.
            resistSumX -= ox * h;
            resistSumY -= oy * h;
            resistSumZ -= oz * h;
            // Torque = r x F_resist where F_resist opposes travel direction at offset (ox, oy, oz).
            torqueSumX += (oy * -dirVz - oz * -dirVy) * h;
            torqueSumY += (oz * -dirVx - ox * -dirVz) * h;
            torqueSumZ += (ox * -dirVy - oy * -dirVx) * h;
            resistWeight += h;

            debris.addExcavatedVoxel(host, x, y, z, mat, shade);
          } else {
            let shockExcavated = false;
            if (inShockY && spec.phase === "solid" && spec.hardness < 0.85) {
              const colIdx = rz + rx;
              const horizDist = colHorizDist[colIdx] as number;
              if (horizDist > minShockHoriz) {
                const lobe = colLobe[colIdx] as number;
                const chip = (hash3D(x, y, z, chipSeed) - 0.5) * (1.2 + spec.hardness * 1.05);
                const softness = Math.max(0, 1 - spec.hardness * 1.12);
                const lateralBoost = shockScale * softness * lobe;
                const shockRadius = radius + lateralBoost + chip;

                if (distSq <= shockRadius * shockRadius) {
                  const shade = host.getShade(x, y, z);
                  host.excavateCellRaw(x, y, z);
                  excavatedHardness += spec.hardness * 0.06;
                  excavatedCount += 1;
                  debris.addExcavatedVoxel(host, x, y, z, mat, shade);
                  shockExcavated = true;
                }
              }
            }

            // Compress compactable snow layers in the shock shell beneath and around the boulder.
            if (!shockExcavated && isCompactableMaterial(mat)) {
              const resistance = spec.compactionResistance ?? 0.5;
              const isHighResistance = resistance >= 0.5;
              const maxCompOy = isHighResistance ? radius * 0.25 : radius * 0.65;
              if (oy <= maxCompOy && (!isHighResistance || speed >= 26)) {
                const shellReach = isHighResistance
                  ? 0.85 + speedFactor * 1.15
                  : 1.45 + speedFactor * 2.15;
                const compressRadius = radius + shellReach;
                if (distSq <= compressRadius * compressRadius) {
                  host.compactVoxel(x, y, z);
                }
              }
            }
          }
        }
      }
    }

    debris.flushExcavationBatch(host);

    out.excavatedHardness = excavatedHardness;
    if (resistWeight > 1e-4) {
      const invNorm = 1 / (resistWeight * Math.max(1, radius));
      out.resistX = resistSumX * invNorm;
      out.resistY = resistSumY * invNorm;
      out.resistZ = resistSumZ * invNorm;
      out.torqueX = torqueSumX * invNorm;
      out.torqueY = torqueSumY * invNorm;
      out.torqueZ = torqueSumZ * invNorm;
    }

    // Pass 3: accumulate union bounds for once-per-tick overhang slumping in `stepBoulder`.
    if (excavatedCount > 0) {
      debris.bumpSettlingSteps(110);
      const rMinX = Math.max(0, minX - 1);
      const rMaxX = Math.min(host.width - 1, maxX + 1);
      const rMinY = Math.max(1, minY);
      const rMaxY = Math.min(host.height - 1, maxY + 4);
      const rMinZ = Math.max(0, minZ - 1);
      const rMaxZ = Math.min(host.depth - 1, maxZ + 1);
      if (!this.pendingRimHasBounds) {
        this.pendingRimHasBounds = true;
        this.pendingRimMinX = rMinX;
        this.pendingRimMaxX = rMaxX;
        this.pendingRimMinY = rMinY;
        this.pendingRimMaxY = rMaxY;
        this.pendingRimMinZ = rMinZ;
        this.pendingRimMaxZ = rMaxZ;
      } else {
        if (rMinX < this.pendingRimMinX) this.pendingRimMinX = rMinX;
        if (rMaxX > this.pendingRimMaxX) this.pendingRimMaxX = rMaxX;
        if (rMinY < this.pendingRimMinY) this.pendingRimMinY = rMinY;
        if (rMaxY > this.pendingRimMaxY) this.pendingRimMaxY = rMaxY;
        if (rMinZ < this.pendingRimMinZ) this.pendingRimMinZ = rMinZ;
        if (rMaxZ > this.pendingRimMaxZ) this.pendingRimMaxZ = rMaxZ;
      }
    }
  };
}

export function enqueueRimOverhangs(
  host: VoxelImpactHost,
  debris: VoxelDebrisSystem,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
): void {
  const strideY = host.strideY;
  const strideZ = host.strideZ;
  for (let z = minZ; z <= maxZ; z += 1) {
    const zOffset = z * strideZ;
    for (let x = minX; x <= maxX; x += 1) {
      const surfaceY = host.getSurfaceY(x, z);
      const colMaxY = Math.min(surfaceY, maxY);
      if (colMaxY < minY) {
        continue;
      }
      let columnUndercut = false;
      let belowEmpty = host.getCell(x, minY - 1, z) === MaterialId.Empty;
      for (let y = minY; y <= colMaxY; y += 1) {
        const mat = host.getCell(x, y, z);
        if (mat === MaterialId.Empty) {
          columnUndercut = false;
          belowEmpty = true;
          continue;
        }
        const spec = MATERIALS[mat];
        if (spec.phase !== "solid" || spec.hardness >= UNYIELDING_HARDNESS) {
          columnUndercut = false;
          belowEmpty = false;
          continue;
        }
        if (columnUndercut || belowEmpty) {
          debris.enqueueDebrisCell(y * strideY + zOffset + x, true);
          columnUndercut = true;
        }
        belowEmpty = false;
      }
    }
  }
}
