import {
  Boulder3D,
  type Boulder3DPenetrationHandler,
  type Boulder3DPenetrationResult,
  type Boulder3DSpawn,
  type Boulder3DTuning,
} from "./boulder3d.ts";
import { isMobileMaterial, MATERIALS, MaterialId, UNYIELDING_HARDNESS } from "./materials.ts";
import { hash3D, SeededRng } from "./prng.ts";
import { stepVoxelCellular, type VoxelCellularHost, WATER_DISPERSION } from "./voxelCellular.ts";
import { type ChunkBounds, VoxelChunkTracker } from "./voxelChunks.ts";
import {
  type DrivingCourseLayout,
  type DrivingCourseOptions,
  seedDrivingCourse,
} from "./voxelCourse.ts";
import {
  type ReadonlyVoxelClodView,
  type ReadonlyVoxelDustView,
  type ReadonlyVoxelEjectaView,
  type VoxelDebrisHost,
  VoxelDebrisSystem,
} from "./voxelDebris.ts";
import { seedStratifiedTerrain, type TerrainSeedOptions } from "./voxelTerrain.ts";

export type { ChunkBounds };

export const DEFAULT_VOXEL_WORLD_WIDTH = 80;
export const DEFAULT_VOXEL_WORLD_HEIGHT = 64;
export const DEFAULT_VOXEL_WORLD_DEPTH = 80;
export const DEFAULT_CHUNK_SIZE = 8;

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

/**
 * DOM-free, deterministic 3D voxel simulation world backed by flat typed arrays.
 *
 * Coordinate convention (right-handed Y-up):
 * - `x`: `0 .. width - 1` (left to right)
 * - `y`: `0 .. height - 1` (bottom to top; `y = 0` is the bedrock floor, gravity acts in `-Y`)
 * - `z`: `0 .. depth - 1` (back to front)
 *
 * Flat indexing: `indexOf(x, y, z) = y * (width * depth) + z * width + x`,
 * keeping horizontal `y`-slices contiguous in memory for cache-friendly sweeps.
 *
 * Boundary semantics:
 * - `get(x, y, z)` returns `MaterialId.Stone` out-of-bounds (solid containment for cellular rules).
 * - `inBounds(x, y, z)` and direct `cells` reads let collision systems treat out-of-bounds as open air.
 */
export class VoxelWorld implements VoxelDebrisHost, VoxelCellularHost {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly strideZ: number;
  readonly strideY: number;
  readonly size: number;

  readonly chunkSize: number;
  readonly chunksX: number;
  readonly chunksY: number;
  readonly chunksZ: number;
  readonly chunkCount: number;

  readonly cells: Uint8Array;
  readonly shades: Uint8Array;
  readonly updatedAt: Uint32Array;

  private readonly chunks: VoxelChunkTracker;
  private readonly rng: SeededRng;
  private readonly debris: VoxelDebrisSystem;
  private demoBoulder: Boulder3D | null = null;
  private impactSurfaceY = 0;
  private currentTick = 0;
  private particleCount = 0;

  constructor(
    width = DEFAULT_VOXEL_WORLD_WIDTH,
    height = DEFAULT_VOXEL_WORLD_HEIGHT,
    depth = DEFAULT_VOXEL_WORLD_DEPTH,
    seed = 0x517cc1b7,
    chunkSize = DEFAULT_CHUNK_SIZE,
  ) {
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      !Number.isInteger(depth) ||
      width <= 0 ||
      height <= 0 ||
      depth <= 0
    ) {
      throw new RangeError("VoxelWorld dimensions must be positive integers");
    }
    if (!Number.isInteger(chunkSize) || chunkSize <= 0) {
      throw new RangeError("VoxelWorld chunkSize must be a positive integer");
    }

    this.width = width;
    this.height = height;
    this.depth = depth;
    this.strideZ = width;
    this.strideY = width * depth;
    this.size = width * height * depth;

    this.chunks = new VoxelChunkTracker(width, height, depth, chunkSize);
    this.chunkSize = this.chunks.chunkSize;
    this.chunksX = this.chunks.chunksX;
    this.chunksY = this.chunks.chunksY;
    this.chunksZ = this.chunks.chunksZ;
    this.chunkCount = this.chunks.chunkCount;

    this.cells = new Uint8Array(this.size);
    this.shades = new Uint8Array(this.size);
    this.updatedAt = new Uint32Array(this.size);

    this.rng = new SeededRng(seed);
    this.debris = new VoxelDebrisSystem(this.size);
  }

  get initialSeed(): number {
    return this.rng.initialSeed;
  }

  get tick(): number {
    return this.currentTick;
  }

  /** Total conserved voxels currently in the grid plus airborne sprays and multi-voxel clods. */
  get activeParticles(): number {
    return this.particleCount + this.debris.airborneVoxelCount;
  }

  get gridParticles(): number {
    return this.particleCount;
  }

  get airborneVoxelCount(): number {
    return this.debris.airborneVoxelCount;
  }

  get boulder(): Boulder3D | null {
    return this.demoBoulder;
  }

  /** Read-only render buffer view of active single-voxel 3D airborne sprays. */
  get ejecta(): ReadonlyVoxelEjectaView {
    return this.debris.ejectaView;
  }

  /** Read-only render buffer view of active tumbling multi-voxel 3D clods/fragments. */
  get clods(): ReadonlyVoxelClodView {
    return this.debris.clodView;
  }

  /** Read-only render buffer view of active short-lived fine dust/splash bursts. */
  get dust(): ReadonlyVoxelDustView {
    return this.debris.dustView;
  }

  get ejectaCount(): number {
    return this.debris.ejectaCount;
  }

  get clodCount(): number {
    return this.debris.clodCount;
  }

  get dustCount(): number {
    return this.debris.dustCount;
  }

  /** Emit a short-lived visual dust/spray particle into the debris pool without mutating voxels. */
  spawnDust(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    material: MaterialId,
    shade: number,
    size: number,
    maxAge: number,
  ): void {
    this.debris.spawnDust(x, y, z, vx, vy, vz, material, shade, size, maxAge);
  }

  /** True while impact ejecta, clods, dust, rim slumping, or post-contact boulder settling is active. */
  get isSettling(): boolean {
    const rock = this.demoBoulder;
    const rockSettling =
      rock !== null &&
      (rock.state === "crashing" || (rock.state === "falling" && rock.impact !== null));
    return this.debris.isActive || rockSettling;
  }

  get dirtyChunkCount(): number {
    return this.chunks.dirtyChunkCount;
  }

  get activeChunkCount(): number {
    return this.chunks.activeChunkCount;
  }

  /** Number of active chunks scanned during the most recent `step()` call. */
  get lastStepVisitedChunks(): number {
    return this.chunks.lastStepVisitedChunks;
  }

  resetRng(seed = this.rng.initialSeed): void {
    this.rng.reset(seed);
  }

  nextUint32(): number {
    return this.rng.nextUint32();
  }

  nextBit(): number {
    return this.rng.nextBit();
  }

  nextInt(maxExclusive: number): number {
    return this.rng.nextInt(maxExclusive);
  }

  nextFloat(): number {
    return this.rng.nextFloat();
  }

  nextRange(min: number, max: number): number {
    return this.rng.nextRange(min, max);
  }

  inBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth;
  }

  indexOf(x: number, y: number, z: number): number {
    return y * this.strideY + z * this.strideZ + x;
  }

  /**
   * Read the material at `(x, y, z)`.
   * Out-of-bounds coordinates return `MaterialId.Stone` so cellular rules stay contained.
   */
  get(x: number, y: number, z: number): MaterialId {
    if (!this.inBounds(x, y, z)) {
      return MaterialId.Stone;
    }
    return (this.cells[this.indexOf(x, y, z)] ?? MaterialId.Empty) as MaterialId;
  }

  getShade(x: number, y: number, z: number): number {
    if (!this.inBounds(x, y, z)) {
      return 0;
    }
    return this.shades[this.indexOf(x, y, z)] ?? 0;
  }

  /** Return the highest occupied `y` coordinate in column `(x, z)`, or `-1` if empty/out-of-bounds. */
  getSurfaceY(x: number, z: number): number {
    if (x < 0 || x >= this.width || z < 0 || z >= this.depth) {
      return -1;
    }
    const colOffset = z * this.strideZ + x;
    for (let y = this.height - 1; y >= 0; y -= 1) {
      if (this.cells[y * this.strideY + colOffset] !== MaterialId.Empty) {
        return y;
      }
    }
    return -1;
  }

  set(x: number, y: number, z: number, material: MaterialId): void {
    if (!this.inBounds(x, y, z)) {
      return;
    }
    const idx = this.indexOf(x, y, z);
    const previous = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
    if (previous === material) {
      return;
    }

    if (previous === MaterialId.Empty && material !== MaterialId.Empty) {
      this.particleCount += 1;
    } else if (previous !== MaterialId.Empty && material === MaterialId.Empty) {
      this.particleCount -= 1;
    }

    this.cells[idx] = material;
    const paletteSize = MATERIALS[material].palette.length;
    this.shades[idx] = paletteSize > 1 ? this.rng.nextInt(paletteSize) : 0;

    this.chunks.markDirtyForVoxel(x, y, z);
    if (isMobileMaterial(material) || material === MaterialId.Empty || isMobileMaterial(previous)) {
      this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
    }
  }

  /**
   * Paint or erase a 3D sphere centered at `(cx, cy, cz)`.
   * Matches 2D edit semantics: `MaterialId.Empty` erases occupied voxels, while
   * non-empty materials paint only into empty voxels.
   */
  paintSphere(cx: number, cy: number, cz: number, radius: number, material: MaterialId): void {
    const r = Math.max(0, Math.floor(radius));
    const maxDistSq = r * r;
    const minX = Math.max(0, cx - r);
    const maxX = Math.min(this.width - 1, cx + r);
    const minY = Math.max(0, cy - r);
    const maxY = Math.min(this.height - 1, cy + r);
    const minZ = Math.max(0, cz - r);
    const maxZ = Math.min(this.depth - 1, cz + r);

    for (let y = minY; y <= maxY; y += 1) {
      const dy = y - cy;
      const dySq = dy * dy;
      for (let z = minZ; z <= maxZ; z += 1) {
        const dz = z - cz;
        const dyzSq = dySq + dz * dz;
        if (dyzSq > maxDistSq) {
          continue;
        }
        const rowOffset = y * this.strideY + z * this.strideZ;
        for (let x = minX; x <= maxX; x += 1) {
          const dx = x - cx;
          if (dx * dx + dyzSq > maxDistSq) {
            continue;
          }
          if (material === MaterialId.Empty || this.cells[rowOffset + x] === MaterialId.Empty) {
            this.set(x, y, z, material);
          }
        }
      }
    }
  }

  /** Paint a continuous 3D spherical brush stroke from `(x0, y0, z0)` to `(x1, y1, z1)`. */
  paintStroke(
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    radius: number,
    material: MaterialId,
  ): void {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const dz = z1 - z0;
    const distance = Math.hypot(dx, dy, dz);
    const steps = Math.max(1, Math.ceil(distance));
    let lastX = Number.NaN;
    let lastY = Number.NaN;
    let lastZ = Number.NaN;

    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      const px = Math.round(x0 + dx * t);
      const py = Math.round(y0 + dy * t);
      const pz = Math.round(z0 + dz * t);
      if (px === lastX && py === lastY && pz === lastZ) {
        continue;
      }
      lastX = px;
      lastY = py;
      lastZ = pz;
      this.paintSphere(px, py, pz, radius, material);
    }
  }

  clear(): void {
    const hadParticles = this.particleCount > 0;
    this.demoBoulder = null;
    this.resetImpact();
    this.cells.fill(MaterialId.Empty);
    this.shades.fill(0);
    this.updatedAt.fill(0);
    this.chunks.resetActivity();
    this.impactSurfaceY = 0;
    this.currentTick = 0;
    this.particleCount = 0;

    if (hadParticles) {
      this.chunks.markAllChunksDirty();
    }
  }

  /** Cancel airborne sprays, clods, dust, and pending rim slumping without altering the voxel grid. */
  resetImpact(): void {
    this.debris.reset();
  }

  /** Spawn or replace the active 3D boulder rigid body in this world. */
  spawnBoulder(spawn: Boulder3DSpawn, tuning: Partial<Boulder3DTuning> = {}): Boulder3D {
    const rock = new Boulder3D(spawn, tuning);
    this.demoBoulder = rock;
    const colX = Math.max(0, Math.min(this.width - 1, Math.floor(spawn.x)));
    const colZ = Math.max(0, Math.min(this.depth - 1, Math.floor(spawn.z)));
    const surf = this.getSurfaceY(colX, colZ);
    this.impactSurfaceY = surf >= 0 ? surf : Math.floor(this.height * 0.5);
    return rock;
  }

  /** Seed a deterministic, naturally varied 3D stratified terrain block. */
  seedTerrain(options: TerrainSeedOptions = {}): void {
    seedStratifiedTerrain(this, options);
  }

  /**
   * Seed a deterministic 3D driving course with adjacent exposed Grass, Sand, and Stone
   * stretches, clearing any previous boulder, debris, or edits.
   */
  seedDrivingCourse(options: DrivingCourseOptions = {}): DrivingCourseLayout {
    return seedDrivingCourse(this, options);
  }

  /**
   * Seed the deterministic 3D stratified diorama terrain and spawn a tumbling 3D boulder
   * above the center surface ready to plow through Grass and Earth into Clay.
   */
  seedDemoScene(options: VoxelDemoOptions = {}): void {
    seedStratifiedTerrain(this, options);

    const cx = this.width * 0.5;
    const cz = this.depth * 0.5;
    const surf = this.getSurfaceY(Math.floor(cx), Math.floor(cz));
    const surfaceY = surf >= 0 ? surf : Math.floor(this.height * 0.5);
    this.impactSurfaceY = surfaceY;

    const minSpan = Math.min(this.width, this.depth);
    const scaledRadius = Math.max(1.5, Math.min(5, Math.round((minSpan / 17) * 2) / 2));
    const radius = options.boulderRadius ?? scaledRadius;
    const maxSpawnY = Math.max(surfaceY + radius + 1.5, this.height - radius - 1.5);
    const spawnY = Math.min(
      maxSpawnY,
      surfaceY + radius + Math.max(6, (this.height - surfaceY) * 0.58),
    );

    this.demoBoulder = new Boulder3D(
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
  applyImpact({ cellX, cellY, cellZ, scale }: VoxelImpactRequest): void {
    if (
      this.isSettling ||
      !Number.isInteger(cellX) ||
      !Number.isInteger(cellY) ||
      !Number.isInteger(cellZ) ||
      !this.inBounds(cellX, cellY, cellZ) ||
      !Number.isFinite(scale) ||
      scale <= 0 ||
      MATERIALS[this.get(cellX, cellY, cellZ)].phase !== "solid"
    ) {
      return;
    }

    const radius = Math.min(MAX_IMPACT_RADIUS, Math.ceil(scale));
    const depth = Math.max(1, Math.ceil(radius / 2));
    const maxRange = 2 * radius;
    const minY = Math.max(0, cellY - radius);
    this.impactSurfaceY = cellY;

    this.debris.configureBoundedImpact(cellX, cellZ, maxRange, minY, 4 * radius + 48);
    this.debris.beginExcavationBatch(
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

    const phase1 = (this.initialSeed & 0xff) * 0.02454369;
    const phase2 = ((this.initialSeed >> 8) & 0xff) * 0.02454369;
    let excavated = 0;

    for (let dz = 1 - radius; dz < radius; dz += 1) {
      const z = cellZ + dz;
      if (z < 0 || z >= this.depth) {
        continue;
      }
      for (let dx = 1 - radius; dx < radius; dx += 1) {
        const x = cellX + dx;
        if (x < 0 || x >= this.width) {
          continue;
        }

        const horizDist = Math.hypot(dx, dz);
        let effRadius = radius;
        if (radius >= 3 && horizDist > 0.25) {
          const theta = Math.atan2(dz, dx);
          const lobe = 1 + 0.16 * Math.sin(3 * theta + phase1) + 0.1 * Math.cos(5 * theta + phase2);
          const edgeJitter = (hash3D(x, cellY, z, this.initialSeed ^ 0x517cc1b7) - 0.5) * 0.85;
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
          if (y < 0 || y >= this.height) {
            continue;
          }
          const idx = this.indexOf(x, y, z);
          const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (MATERIALS[mat].phase !== "solid") {
            continue;
          }
          const shade = this.shades[idx] ?? 0;
          this.excavateCellRaw(x, y, z, idx);
          this.debris.addExcavatedVoxel(this, x, y, z, mat, shade);
          excavated += 1;
        }
      }
    }

    this.debris.flushExcavationBatch(this);

    if (excavated > 0) {
      this.enqueueRimOverhangs(
        Math.max(0, cellX - radius - 1),
        Math.min(this.width - 1, cellX + radius + 1),
        Math.max(1, cellY - depth),
        Math.min(this.height - 1, cellY + 2),
        Math.max(0, cellZ - radius - 1),
        Math.min(this.depth - 1, cellZ + radius + 1),
      );
    }
  }

  inChunkBounds(cx: number, cy: number, cz: number): boolean {
    return this.chunks.inChunkBounds(cx, cy, cz);
  }

  chunkIndexOf(cx: number, cy: number, cz: number): number {
    return this.chunks.chunkIndexOf(cx, cy, cz);
  }

  getChunkBounds(cx: number, cy: number, cz: number): ChunkBounds {
    return this.chunks.getChunkBounds(cx, cy, cz);
  }

  isChunkDirty(cx: number, cy: number, cz: number): boolean {
    return this.chunks.isChunkDirty(cx, cy, cz);
  }

  isChunkActive(cx: number, cy: number, cz: number): boolean {
    return this.chunks.isChunkActive(cx, cy, cz);
  }

  markChunkDirty(cx: number, cy: number, cz: number): void {
    this.chunks.markChunkDirty(cx, cy, cz);
  }

  markAllChunksDirty(): void {
    this.chunks.markAllChunksDirty();
  }

  clearDirtyChunk(cx: number, cy: number, cz: number): void {
    this.chunks.clearDirtyChunk(cx, cy, cz);
  }

  clearDirtyChunks(): void {
    this.chunks.clearDirtyChunks();
  }

  /** Visit every currently dirty chunk without allocating intermediate arrays. */
  forEachDirtyChunk(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): void {
    this.chunks.forEachDirtyChunk(callback);
  }

  /**
   * Visit and clear every currently dirty chunk in one pass (zero-allocation).
   * Returns the number of dirty chunks consumed.
   */
  consumeDirtyChunks(
    callback: (cx: number, cy: number, cz: number, chunkIndex: number) => void,
  ): number {
    return this.chunks.consumeDirtyChunks(callback);
  }

  /** Advance the 3D cellular, debris, and boulder simulation by one fixed step (zero heap allocations). */
  step(dtSeconds = 1 / 60): void {
    this.currentTick += 1;
    this.chunks.beginStep();

    if (this.debris.isActive) {
      this.debris.step(this, dtSeconds);
    }

    if (this.chunks.activeChunkCount > 0) {
      stepVoxelCellular(this, this.chunks, this.currentTick);
    }

    if (this.demoBoulder) {
      const prevState = this.demoBoulder.state;
      const impact = this.demoBoulder.step(this, dtSeconds, this.handleBoulderPenetration);
      if (impact) {
        this.impactSurfaceY = impact.cellY;
      }
      if (
        (prevState !== "landed" && this.demoBoulder.state === "landed") ||
        (prevState === "landed" && this.demoBoulder.state === "falling")
      ) {
        this.debris.wakeUnsupportedNearBoulder(this, this.demoBoulder);
      }
    }
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  placeDebrisVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): boolean {
    if (!this.inBounds(x, y, z)) {
      return false;
    }
    const idx = this.indexOf(x, y, z);
    if (this.cells[idx] !== MaterialId.Empty) {
      return false;
    }
    this.cells[idx] = material;
    this.shades[idx] = shade;
    this.updatedAt[idx] = this.currentTick;
    this.particleCount += 1;
    this.chunks.markDirtyForVoxel(x, y, z);
    if (isMobileMaterial(material)) {
      this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
    }
    return true;
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  moveDebrisVoxel(
    sx: number,
    sy: number,
    sz: number,
    sourceIdx: number,
    tx: number,
    ty: number,
    tz: number,
    targetIdx: number,
  ): void {
    this.swapVoxels(sx, sy, sz, sourceIdx, tx, ty, tz, targetIdx, this.currentTick);
    this.chunks.wakeCurrentForVoxel(sx, sy, sz, WATER_DISPERSION);
    this.chunks.wakeCurrentForVoxel(tx, ty, tz, WATER_DISPERSION);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  clearDebrisVoxel(x: number, y: number, z: number, idx: number): void {
    this.excavateCellRaw(x, y, z, idx);
  }

  /** @internal Host callback for {@link VoxelDebrisSystem}. */
  wasUpdatedThisTick(idx: number): boolean {
    return this.updatedAt[idx] === this.currentTick;
  }

  /** @internal Host callback for {@link stepVoxelCellular}. */
  swapVoxels(
    ax: number,
    ay: number,
    az: number,
    aIdx: number,
    bx: number,
    by: number,
    bz: number,
    bIdx: number,
    stamp: number,
  ): void {
    const matA = this.cells[aIdx] ?? MaterialId.Empty;
    const matB = this.cells[bIdx] ?? MaterialId.Empty;
    this.cells[aIdx] = matB;
    this.cells[bIdx] = matA;

    const shadeA = this.shades[aIdx] ?? 0;
    const shadeB = this.shades[bIdx] ?? 0;
    this.shades[aIdx] = shadeB;
    this.shades[bIdx] = shadeA;

    this.updatedAt[aIdx] = stamp;
    this.updatedAt[bIdx] = stamp;

    this.chunks.markDirtyForVoxel(ax, ay, az);
    this.chunks.markDirtyForVoxel(bx, by, bz);
    this.chunks.wakeNextForVoxel(ax, ay, az, WATER_DISPERSION);
    this.chunks.wakeNextForVoxel(bx, by, bz, WATER_DISPERSION);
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
    const rSq = radius * radius;
    const coreMinX = Math.max(0, Math.floor(bx - radius));
    const coreMaxX = Math.min(this.width - 1, Math.floor(bx + radius));
    const coreMinY = Math.max(0, Math.floor(by - radius));
    const coreMaxY = Math.min(this.height - 1, Math.floor(by + radius));
    const coreMinZ = Math.max(0, Math.floor(bz - radius));
    const coreMaxZ = Math.min(this.depth - 1, Math.floor(bz + radius));

    // Pass 1: unyielding bedrock (Stone) inside the boulder core blocks further penetration.
    let blockNormX = 0;
    let blockNormY = 0;
    let blockNormZ = 0;
    let blockCount = 0;

    for (let y = coreMinY; y <= coreMaxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      const yOffset = y * this.strideY;
      for (let z = coreMinZ; z <= coreMaxZ; z += 1) {
        const oz = z + 0.5 - bz;
        const oyzSq = oySq + oz * oz;
        if (oyzSq > rSq) {
          continue;
        }
        const rowOffset = yOffset + z * this.strideZ;
        for (let x = coreMinX; x <= coreMaxX; x += 1) {
          const ox = x + 0.5 - bx;
          if (ox * ox + oyzSq > rSq) {
            continue;
          }
          const mat = (this.cells[rowOffset + x] ?? MaterialId.Empty) as MaterialId;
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
    const maxX = Math.min(this.width - 1, Math.floor(bx + outerRadius));
    const minY = Math.max(0, Math.floor(by - radius));
    const maxY = Math.min(this.height - 1, Math.floor(by + outerRadius));
    const minZ = Math.max(0, Math.floor(bz - outerRadius));
    const maxZ = Math.min(this.depth - 1, Math.floor(bz + outerRadius));

    const funnelDepth = Math.max(4, radius * 3.4);
    const phase1 = (this.initialSeed & 0xff) * 0.02454369;
    const phase2 = ((this.initialSeed >> 8) & 0xff) * 0.02454369;
    const chipSeed = this.initialSeed ^ 0x9e3779b9;

    this.debris.beginExcavationBatch(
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
      const yOffset = y * this.strideY;
      const depthBelow = Math.max(0, this.impactSurfaceY - y);
      const surfaceFactor = Math.max(0, 1 - depthBelow / funnelDepth);

      for (let z = minZ; z <= maxZ; z += 1) {
        const oz = z + 0.5 - bz;
        const oyzSq = oySq + oz * oz;
        const rowOffset = yOffset + z * this.strideZ;

        for (let x = minX; x <= maxX; x += 1) {
          const idx = rowOffset + x;
          const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (mat === MaterialId.Empty) {
            continue;
          }

          const ox = x + 0.5 - bx;
          const distSq = ox * ox + oyzSq;
          const spec = MATERIALS[mat];

          if (distSq <= rSq) {
            const shade = this.shades[idx] ?? 0;
            this.excavateCellRaw(x, y, z, idx);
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

            this.debris.addExcavatedVoxel(this, x, y, z, mat, shade);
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
              const shade = this.shades[idx] ?? 0;
              this.excavateCellRaw(x, y, z, idx);
              excavatedHardness += spec.hardness * 0.06;
              excavatedCount += 1;
              this.debris.addExcavatedVoxel(this, x, y, z, mat, shade);
            }
          }
        }
      }
    }

    this.debris.flushExcavationBatch(this);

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
      this.debris.bumpSettlingSteps(110);
      this.enqueueRimOverhangs(
        Math.max(0, minX - 1),
        Math.min(this.width - 1, maxX + 1),
        Math.max(1, minY),
        Math.min(this.height - 1, maxY + 4),
        Math.max(0, minZ - 1),
        Math.min(this.depth - 1, maxZ + 1),
      );
    }
  };

  private enqueueRimOverhangs(
    minX: number,
    maxX: number,
    minY: number,
    maxY: number,
    minZ: number,
    maxZ: number,
  ): void {
    const strideY = this.strideY;
    for (let z = minZ; z <= maxZ; z += 1) {
      const zOffset = z * this.strideZ;
      for (let x = minX; x <= maxX; x += 1) {
        let columnUndercut = false;
        for (let y = minY; y <= maxY; y += 1) {
          const idx = y * strideY + zOffset + x;
          const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (mat === MaterialId.Empty) {
            columnUndercut = false;
            continue;
          }
          const spec = MATERIALS[mat];
          if (spec.phase !== "solid" || spec.hardness >= UNYIELDING_HARDNESS) {
            columnUndercut = false;
            continue;
          }
          if (columnUndercut || this.cells[idx - strideY] === MaterialId.Empty) {
            this.debris.enqueueDebrisCell(idx, true);
            columnUndercut = true;
          }
        }
      }
    }
  }

  private excavateCellRaw(x: number, y: number, z: number, idx: number): void {
    const previous = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
    if (previous === MaterialId.Empty) {
      return;
    }
    this.cells[idx] = MaterialId.Empty;
    this.shades[idx] = 0;
    this.particleCount -= 1;
    this.chunks.markDirtyForVoxel(x, y, z);
    this.chunks.wakeCurrentForVoxel(x, y, z, WATER_DISPERSION);
  }
}
