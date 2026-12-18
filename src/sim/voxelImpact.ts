import {
  Boulder3D,
  type Boulder3DPenetrationHandler,
  type Boulder3DPenetrationResult,
  type Boulder3DSpawn,
  type Boulder3DTuning,
} from "./boulder3d.ts";
import { MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { hash3D } from "./prng.ts";
import type { VoxelDebrisHost, VoxelDebrisSystem } from "./voxelDebris.ts";
import {
  seedStratifiedTerrain,
  type TerrainSeedOptions,
  type TerrainWriteTarget,
} from "./voxelTerrain.ts";

const MAX_IMPACT_RADIUS = 16;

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
export interface VoxelImpactHost extends VoxelDebrisHost, TerrainWriteTarget {
  readonly isSettling: boolean;
  get(x: number, y: number, z: number): MaterialId;
  getSurfaceY(x: number, z: number): number;
  excavateCellRaw(x: number, y: number, z: number, idx: number): void;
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
    const colX = Math.max(0, Math.min(host.width - 1, Math.floor(spawn.x)));
    const colZ = Math.max(0, Math.min(host.depth - 1, Math.floor(spawn.z)));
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
    const scaledRadius = Math.max(1.5, Math.min(5, Math.round((minSpan / 17) * 2) / 2));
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
          effRadius = Math.max(1.5, Math.min(radius + 0.5, radius * lobe + edgeJitter));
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
          const idx = host.indexOf(x, y, z);
          const mat = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (MATERIALS[mat].phase !== "solid") {
            continue;
          }
          const shade = host.shades[idx] ?? 0;
          host.excavateCellRaw(x, y, z, idx);
          debris.addExcavatedVoxel(host, x, y, z, mat, shade);
          excavated += 1;
        }
      }
    }

    debris.flushExcavationBatch(host);

    if (excavated > 0) {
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
    try {
      const prevState = rock.state;
      const impact = rock.step(host, dtSeconds, this.handleBoulderPenetration);
      if (impact) {
        this.impactSurfaceY = impact.cellY;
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

    const rSq = radius * radius;
    const coreMinX = Math.max(0, Math.floor(bx - radius));
    const coreMaxX = Math.min(host.width - 1, Math.floor(bx + radius));
    const coreMinY = Math.max(0, Math.floor(by - radius));
    const coreMaxY = Math.min(host.height - 1, Math.floor(by + radius));
    const coreMinZ = Math.max(0, Math.floor(bz - radius));
    const coreMaxZ = Math.min(host.depth - 1, Math.floor(bz + radius));

    // Pass 1: unyielding bedrock (Stone) inside the boulder core blocks further penetration.
    let blockNormX = 0;
    let blockNormY = 0;
    let blockNormZ = 0;
    let blockCount = 0;

    for (let y = coreMinY; y <= coreMaxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      const yOffset = y * host.strideY;
      for (let z = coreMinZ; z <= coreMaxZ; z += 1) {
        const oz = z + 0.5 - bz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > rSq) {
          continue;
        }
        const rowOffset = yOffset + z * host.strideZ;
        for (let x = coreMinX; x <= coreMaxX; x += 1) {
          const ox = x + 0.5 - bx;
          if (ox * ox + oyzSq > rSq) {
            continue;
          }
          const mat = (host.cells[rowOffset + x] ?? MaterialId.Empty) as MaterialId;
          if (mat !== MaterialId.Empty && MATERIALS[mat].hardness >= UNYIELDING_HARDNESS) {
            blockNormX -= ox;
            blockNormY -= oy;
            blockNormZ -= oz;
            blockCount += 1;
          }
        }
      }
    }

    if (blockCount > 0) {
      out.blocked = true;
      const normLen = Math.hypot(blockNormX, blockNormY, blockNormZ);
      if (normLen > 1e-6) {
        const inv = 1 / normLen;
        out.normalX = blockNormX * inv;
        out.normalY = blockNormY * inv;
        out.normalZ = blockNormZ * inv;
      } else {
        out.normalX = 0;
        out.normalY = 1;
        out.normalZ = 0;
      }
      return;
    }

    // Pass 2: excavate yieldable core voxels and carve an irregular, layered 3D bowl shock rim.
    const speed = Math.hypot(vx, vy, vz);
    const speedFactor = Math.min(1.25, speed / 68);
    const maxShock = Math.min(5.2, speedFactor * (1.7 + radius * 0.68));
    const outerRadius = radius + maxShock + 1.2;

    const minX = Math.max(0, Math.floor(bx - outerRadius));
    const maxX = Math.min(host.width - 1, Math.floor(bx + outerRadius));
    const minY = Math.max(0, Math.floor(by - radius));
    const maxY = Math.min(host.height - 1, Math.floor(by + outerRadius));
    const minZ = Math.max(0, Math.floor(bz - outerRadius));
    const maxZ = Math.min(host.depth - 1, Math.floor(bz + outerRadius));

    const funnelDepth = Math.max(4, radius * 3.4);
    const phase1 = (host.initialSeed & 0xff) * 0.02454369;
    const phase2 = ((host.initialSeed >> 8) & 0xff) * 0.02454369;
    const chipSeed = host.initialSeed ^ 0x9e3779b9;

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

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      const yOffset = y * host.strideY;
      const depthBelow = Math.max(0, this.impactSurfaceY - y);
      const surfaceFactor = Math.max(0, 1 - depthBelow / funnelDepth);

      for (let z = minZ; z <= maxZ; z += 1) {
        const oz = z + 0.5 - bz;
        const oyzSq = oySq + oz * oz;
        const rowOffset = yOffset + z * host.strideZ;

        for (let x = minX; x <= maxX; x += 1) {
          const idx = rowOffset + x;
          const mat = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (mat === MaterialId.Empty) {
            continue;
          }

          const ox = x + 0.5 - bx;
          const distSq = ox * ox + oyzSq;
          const spec = MATERIALS[mat];

          if (distSq <= rSq) {
            const shade = host.shades[idx] ?? 0;
            host.excavateCellRaw(x, y, z, idx);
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
          } else if (
            spec.phase === "solid" &&
            spec.hardness < 0.85 &&
            oy >= -radius * 0.45 &&
            oy <= radius * 1.5
          ) {
            const horizDist = Math.hypot(ox, oz);
            if (horizDist <= radius * 0.25) {
              continue;
            }
            const theta = Math.atan2(oz, ox);
            const lobe =
              1 + 0.28 * Math.sin(3 * theta + phase1) + 0.16 * Math.cos(5 * theta + phase2);
            const chip = (hash3D(x, y, z, chipSeed) - 0.5) * (1.2 + spec.hardness * 1.05);
            const softness = Math.max(0, 1 - spec.hardness * 1.12);
            const lateralBoost = maxShock * (0.24 + 0.76 * surfaceFactor) * softness * lobe;
            const shockRadius = radius + lateralBoost + chip;

            if (distSq <= shockRadius * shockRadius) {
              const shade = host.shades[idx] ?? 0;
              host.excavateCellRaw(x, y, z, idx);
              excavatedHardness += spec.hardness * 0.06;
              excavatedCount += 1;
              debris.addExcavatedVoxel(host, x, y, z, mat, shade);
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

    // Pass 3: fracture and slump unsupported Grass/Earth/Clay overhangs along the newly carved wall.
    if (excavatedCount > 0) {
      debris.bumpSettlingSteps(110);
      enqueueRimOverhangs(
        host,
        debris,
        Math.max(0, minX - 1),
        Math.min(host.width - 1, maxX + 1),
        Math.max(1, minY),
        Math.min(host.height - 1, maxY + 4),
        Math.max(0, minZ - 1),
        Math.min(host.depth - 1, maxZ + 1),
      );
    }
  };
}

function enqueueRimOverhangs(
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
  for (let z = minZ; z <= maxZ; z += 1) {
    const zOffset = z * host.strideZ;
    for (let x = minX; x <= maxX; x += 1) {
      let columnUndercut = false;
      for (let y = minY; y <= maxY; y += 1) {
        const idx = y * strideY + zOffset + x;
        const mat = (host.cells[idx] ?? MaterialId.Empty) as MaterialId;
        if (mat === MaterialId.Empty) {
          columnUndercut = false;
          continue;
        }
        const spec = MATERIALS[mat];
        if (spec.phase !== "solid" || spec.hardness >= UNYIELDING_HARDNESS) {
          columnUndercut = false;
          continue;
        }
        if (columnUndercut || host.cells[idx - strideY] === MaterialId.Empty) {
          debris.enqueueDebrisCell(idx, true);
          columnUndercut = true;
        }
      }
    }
  }
}
