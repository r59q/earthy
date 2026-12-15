import { Boulder, type BoulderImpact } from "./boulder.ts";
import { MATERIALS, MaterialId } from "./materials.ts";

const WATER_DISPERSION = 4;
const MAX_IMPACT_RADIUS = 24;
const MAX_EJECTA = 2048;
const EJECTA_GRAVITY = 215;
const EJECTA_MAX_AGE = 240;
const UNYIELDING_HARDNESS = 0.95;
const DEPOSIT_OFFSETS = new Int8Array([
  0, 0, 0, -1, -1, 0, 1, 0, -1, -1, 1, -1, 0, -2, -2, -1, 2, -1,
]);

/**
 * Determine which terrain layer occupies row `rowFromTop` (0 = top surface)
 * inside a demo terrain square of height `side`.
 * Bottom-to-top order is Stone, Clay, Earth, Grass with realistic strata thickness.
 */
export function demoLayerMaterial(rowFromTop: number, side: number): MaterialId {
  if (side < 4) {
    const layers = [MaterialId.Grass, MaterialId.Earth, MaterialId.Clay, MaterialId.Stone];
    return layers[Math.floor((rowFromTop * layers.length) / side)] ?? MaterialId.Stone;
  }

  const grassRows = Math.max(1, Math.round(side * 0.13));
  const earthRows = Math.max(1, Math.round(side * 0.27));
  const clayRows = Math.max(1, Math.round(side * 0.3));

  if (rowFromTop < grassRows) {
    return MaterialId.Grass;
  }
  if (rowFromTop < grassRows + earthRows) {
    return MaterialId.Earth;
  }
  if (rowFromTop < grassRows + earthRows + clayRows) {
    return MaterialId.Clay;
  }
  return MaterialId.Stone;
}

/**
 * Compact 2D cellular particle world backed by flat typed arrays.
 * Completely DOM-free and deterministic for unit testing and future Worker/GPU ports.
 */
export class ParticleWorld {
  readonly width: number;
  readonly height: number;
  readonly cells: Uint8Array;
  readonly shades: Uint8Array;

  /** Pre-allocated ballistic ejecta arrays for zero-allocation impact sprays and rendering. */
  readonly ejectaX = new Float32Array(MAX_EJECTA);
  readonly ejectaY = new Float32Array(MAX_EJECTA);
  readonly ejectaMaterial = new Uint8Array(MAX_EJECTA);
  readonly ejectaShade = new Uint8Array(MAX_EJECTA);

  private readonly ejectaVx = new Float32Array(MAX_EJECTA);
  private readonly ejectaVy = new Float32Array(MAX_EJECTA);
  private readonly ejectaAge = new Uint16Array(MAX_EJECTA);
  private readonly ejectaCraterX = new Float32Array(MAX_EJECTA);
  private readonly ejectaCraterHalfW = new Float32Array(MAX_EJECTA);
  private readonly ejectaSurfaceY = new Float32Array(MAX_EJECTA);
  private readonly ejectaMaxRange = new Float32Array(MAX_EJECTA);
  private activeEjecta = 0;

  private readonly updatedAt: Uint32Array;
  private readonly initialSeed: number;
  private rngState: number;
  private currentTick = 0;
  private particleCount = 0;
  private demoBoulder: Boulder | null = null;

  // Bounded queue of recently displaced or rim-slumping solid cells that settle locally.
  private readonly debris = new Uint32Array(MAX_EJECTA);
  private debrisCount = 0;
  private impactX = 0;
  private impactSurfaceY = 0;
  private impactMaxRange = 0;
  private impactBottom = 0;
  private settlingSteps = 0;

  constructor(width: number, height: number, seed = 0x517cc1b7) {
    if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
      throw new RangeError("World dimensions must be positive integers");
    }

    this.width = width;
    this.height = height;
    const size = width * height;
    this.cells = new Uint8Array(size);
    this.shades = new Uint8Array(size);
    this.updatedAt = new Uint32Array(size);
    this.initialSeed = seed >>> 0 || 1;
    this.rngState = this.initialSeed;
  }

  get tick(): number {
    return this.currentTick;
  }

  get activeParticles(): number {
    return this.particleCount + this.activeEjecta;
  }

  get gridParticles(): number {
    return this.particleCount;
  }

  get ejectaCount(): number {
    return this.activeEjecta;
  }

  get boulder(): Boulder | null {
    return this.demoBoulder;
  }

  get isSettling(): boolean {
    return this.activeEjecta > 0 || this.debrisCount > 0 || this.demoBoulder?.state === "crashing";
  }

  inBounds(x: number, y: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height;
  }

  indexOf(x: number, y: number): number {
    return y * this.width + x;
  }

  get(x: number, y: number): MaterialId {
    if (!this.inBounds(x, y)) {
      return MaterialId.Stone;
    }
    return (this.cells[this.indexOf(x, y)] ?? MaterialId.Empty) as MaterialId;
  }

  getShade(x: number, y: number): number {
    if (!this.inBounds(x, y)) {
      return 0;
    }
    return this.shades[this.indexOf(x, y)] ?? 0;
  }

  set(x: number, y: number, material: MaterialId): void {
    if (!this.inBounds(x, y)) {
      return;
    }
    const idx = this.indexOf(x, y);
    const previous = this.cells[idx] ?? MaterialId.Empty;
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
    this.shades[idx] = paletteSize > 1 ? this.nextInt(paletteSize) : 0;
  }

  paintDisc(cx: number, cy: number, radius: number, material: MaterialId): void {
    const r = Math.max(0, Math.floor(radius));
    const maxDistSq = r <= 1 ? r * r : r * r - 1;

    for (let dy = -r; dy <= r; dy += 1) {
      for (let dx = -r; dx <= r; dx += 1) {
        if (dx * dx + dy * dy > maxDistSq) {
          continue;
        }
        const x = cx + dx;
        const y = cy + dy;
        if (!this.inBounds(x, y)) {
          continue;
        }
        if (material === MaterialId.Empty || this.get(x, y) === MaterialId.Empty) {
          this.set(x, y, material);
        }
      }
    }
  }

  clear(): void {
    this.demoBoulder = null;
    this.resetImpact();
    this.cells.fill(MaterialId.Empty);
    this.shades.fill(0);
    this.updatedAt.fill(0);
    this.currentTick = 0;
    this.particleCount = 0;
  }

  /** Cancel any airborne ejecta and pending debris movement without altering the grid. */
  resetImpact(): void {
    this.activeEjecta = 0;
    this.debrisCount = 0;
    this.settlingSteps = 0;
  }

  /**
   * Excavate at a solid surface cell. Scale is the crater radius in cells, capped at 24.
   * Launches displaced cells as ballistic ejecta bounded to `2 * radius` horizontally.
   */
  applyImpact({ cellX, cellY, scale }: Pick<BoulderImpact, "cellX" | "cellY" | "scale">): void {
    if (
      this.isSettling ||
      !Number.isInteger(cellX) ||
      !Number.isInteger(cellY) ||
      !this.inBounds(cellX, cellY) ||
      !Number.isFinite(scale) ||
      scale <= 0 ||
      MATERIALS[this.get(cellX, cellY)].phase !== "solid"
    ) {
      return;
    }

    const radius = Math.min(MAX_IMPACT_RADIUS, Math.ceil(scale));
    const depth = Math.ceil(radius / 2);
    const maxRange = 2 * radius;
    this.impactX = cellX;
    this.impactSurfaceY = cellY;
    this.impactMaxRange = maxRange;
    this.impactBottom = Math.min(this.height - 1, cellY + radius);
    this.settlingSteps = 4 * radius + 24;

    const launchSpeed = Math.min(130, 38 + radius * 7);
    for (let dx = 1 - radius; dx < radius; dx += 1) {
      const x = cellX + dx;
      const columnDepth = Math.ceil(depth * (1 - (dx / radius) ** 2));
      for (let dy = columnDepth - 1; dy >= 0; dy -= 1) {
        const y = cellY + dy;
        if (!this.inBounds(x, y)) {
          continue;
        }
        const idx = this.indexOf(x, y);
        const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
        if (MATERIALS[mat].phase !== "solid") {
          continue;
        }
        const shade = this.shades[idx] ?? 0;
        this.clearCellRaw(idx);

        let side = Math.sign(dx);
        if (side === 0) {
          if (cellX <= 0) side = 1;
          else if (cellX >= this.width - 1) side = -1;
          else side = this.nextBit() === 0 ? -1 : 1;
        }
        const rimOffset = Math.max(1.2, radius * 0.45);
        const targetDist = Math.min(
          maxRange - 0.5,
          Math.max(1.5, rimOffset + Math.abs(dx) * 0.4 + this.nextFloat() * radius * 0.8),
        );
        const flightTime = Math.max(
          0.18,
          Math.min(0.45, 0.16 + radius * 0.025 + this.nextFloat() * 0.1),
        );
        const vx = (side * targetDist) / flightTime;
        const vy = -(
          0.5 * EJECTA_GRAVITY * flightTime +
          12 +
          this.nextFloat() * launchSpeed * 0.35
        );

        this.spawnEjecta(
          x + 0.5,
          y + 0.5,
          vx,
          vy,
          mat,
          shade,
          cellX + 0.5,
          radius + 1,
          cellY,
          maxRange,
        );
      }
    }
  }

  /** Replay the same layered target, drop and debris pattern on every reset. */
  seedDemoScene(): void {
    this.clear();
    this.rngState = this.initialSeed;

    const side = Math.max(1, Math.min(this.width, Math.floor(this.height * 0.6)));
    const left = Math.floor((this.width - side) / 2);
    const top = this.height - side;

    for (let y = 0; y < side; y += 1) {
      const material = demoLayerMaterial(y, side);
      for (let x = 0; x < side; x += 1) {
        this.set(left + x, top + y, material);
      }
    }

    const radius = Math.max(1, Math.min(10, Math.floor(side / 9)));
    this.impactX = left + Math.floor(side / 2);
    this.impactSurfaceY = top;
    this.impactMaxRange = 0;
    this.impactBottom = this.height - 1;

    this.demoBoulder = new Boulder(
      { x: left + side / 2, y: Math.min(top - radius - 1, radius * 1.4), radius },
      { gravity: 120, maxSpeed: 170 },
    );
  }

  /** Advance the cellular simulation by one fixed step. */
  step(dtSeconds = 1 / 60): void {
    this.currentTick += 1;
    if (this.activeEjecta > 0) {
      this.stepEjecta(dtSeconds);
    }
    if (this.debrisCount > 0) {
      this.stepDebris();
    }
    const stamp = this.currentTick;
    const leftToRight = (stamp & 1) === 1;

    for (let y = this.height - 1; y >= 0; y -= 1) {
      const startX = leftToRight ? 0 : this.width - 1;
      const endX = leftToRight ? this.width : -1;
      const stepX = leftToRight ? 1 : -1;

      for (let x = startX; x !== endX; x += stepX) {
        const idx = y * this.width + x;
        if (this.updatedAt[idx] === stamp) {
          continue;
        }

        const material = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
        if (material === MaterialId.Sand) {
          this.stepPowder(x, y, idx, stamp);
        } else if (material === MaterialId.Water) {
          this.stepLiquid(x, y, idx, stamp);
        }
      }
    }

    if (this.demoBoulder) {
      const impact = this.demoBoulder.step(this, dtSeconds, this.handleBoulderPenetration);
      if (impact) {
        this.impactX = impact.cellX;
        this.impactSurfaceY = impact.cellY;
        this.impactMaxRange = 0;
        this.impactBottom = this.height - 1;
      }
    }
  }

  private readonly handleBoulderPenetration = (
    bx: number,
    by: number,
    radius: number,
    speed: number,
  ): number => {
    const rSq = radius * radius;
    const speedFactor = Math.min(1.25, speed / 95);
    const maxShock = Math.min(8.5, speedFactor * 8.0);
    const outerRadius = radius + maxShock + 1;

    const minX = Math.max(0, Math.floor(bx - outerRadius));
    const maxX = Math.min(this.width - 1, Math.floor(bx + outerRadius));
    const minY = Math.max(0, Math.floor(by - outerRadius));
    const maxY = Math.min(this.height - 1, Math.floor(by + radius));

    // Pass 1: hard bedrock (Stone) inside the boulder core blocks further penetration.
    const coreMinX = Math.max(0, Math.floor(bx - radius));
    const coreMaxX = Math.min(this.width - 1, Math.floor(bx + radius));
    const coreMinY = Math.max(0, Math.floor(by - radius));
    const coreMaxY = Math.min(this.height - 1, Math.floor(by + radius));
    for (let y = coreMinY; y <= coreMaxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      for (let x = coreMinX; x <= coreMaxX; x += 1) {
        const ox = x + 0.5 - bx;
        if (ox * ox + oySq > rSq) {
          continue;
        }
        const mat = (this.cells[y * this.width + x] ?? MaterialId.Empty) as MaterialId;
        if (mat !== MaterialId.Empty && MATERIALS[mat].hardness >= UNYIELDING_HARDNESS) {
          return -1;
        }
      }
    }

    // Pass 2: excavate yieldable core cells and softer lateral crater walls in a natural funnel.
    let excavatedHardness = 0;
    let excavatedCount = 0;
    const craterHalfW = radius + maxShock + 1.5;
    const funnelDepth = Math.max(4, radius * 3.6);

    for (let y = minY; y <= maxY; y += 1) {
      const oy = y + 0.5 - by;
      const oySq = oy * oy;
      const surfaceFactor = Math.max(0, 1 - Math.max(0, y - this.impactSurfaceY) / funnelDepth);
      for (let x = minX; x <= maxX; x += 1) {
        const idx = y * this.width + x;
        const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
        if (mat === MaterialId.Empty) {
          continue;
        }
        const ox = x + 0.5 - bx;
        const distSq = ox * ox + oySq;
        const spec = MATERIALS[mat];

        if (distSq <= rSq) {
          const shade = this.shades[idx] ?? 0;
          this.clearCellRaw(idx);
          excavatedHardness += spec.hardness;
          excavatedCount += 1;
          this.launchCrashEjecta(x, y, mat, shade, bx, by, radius, speed, craterHalfW);
        } else if (
          spec.phase === "solid" &&
          spec.hardness < 0.85 &&
          oy <= radius * 0.45 &&
          oy >= -radius * 1.4 &&
          Math.abs(ox) > radius * 0.3
        ) {
          const hash = (((x * 73856093) ^ (y * 19349663)) >>> 0) & 15;
          const jitter = (hash / 15 - 0.5) * 1.3;
          const softness = Math.max(0, 1 - spec.hardness * 1.15);
          const lateralBoost = maxShock * (0.28 + 0.72 * surfaceFactor) * softness;
          const shockRadius = radius + lateralBoost + jitter;
          if (distSq <= shockRadius * shockRadius) {
            const shade = this.shades[idx] ?? 0;
            this.clearCellRaw(idx);
            excavatedHardness += spec.hardness * 0.08;
            excavatedCount += 1;
            this.launchCrashEjecta(x, y, mat, shade, bx, by, radius, speed, craterHalfW);
          }
        }
      }
    }

    // Pass 3: gently drop unsupported Grass/Earth overhangs along the newly carved wall.
    if (excavatedCount > 0) {
      this.settlingSteps = Math.max(this.settlingSteps, 96);
      const slumpMinX = Math.max(0, minX - 1);
      const slumpMaxX = Math.min(this.width - 1, maxX + 1);
      const slumpMinY = Math.max(0, minY - 1);
      const slumpMaxY = Math.min(this.height - 2, maxY);
      for (let y = slumpMinY; y <= slumpMaxY; y += 1) {
        for (let x = slumpMinX; x <= slumpMaxX; x += 1) {
          const idx = y * this.width + x;
          const mat = (this.cells[idx] ?? MaterialId.Empty) as MaterialId;
          if (mat !== MaterialId.Grass && mat !== MaterialId.Earth) {
            continue;
          }
          if (
            this.cells[(y + 1) * this.width + x] === MaterialId.Empty &&
            this.debrisCount < MAX_EJECTA
          ) {
            this.debris[this.debrisCount++] = idx;
          }
        }
      }
    }

    return excavatedHardness;
  };

  private launchCrashEjecta(
    x: number,
    y: number,
    mat: MaterialId,
    shade: number,
    bx: number,
    by: number,
    radius: number,
    speed: number,
    craterHalfW: number,
  ): void {
    const ox = x + 0.5 - bx;
    const side = ox < -0.1 ? -1 : ox > 0.1 ? 1 : this.nextBit() === 0 ? -1 : 1;
    const lat = Math.min(1.5, Math.abs(ox) / Math.max(1, radius));

    // Squeeze deeply buried core cells out around the boulder's shoulder so they visibly erupt.
    const spawnX = lat < 0.6 ? bx + side * (radius * (0.68 + this.nextFloat() * 0.42)) : x + 0.5;
    const spawnY = Math.min(y + 0.5, by + radius * 0.1 - this.nextFloat() * radius * 0.5);

    const hardness = MATERIALS[mat].hardness;
    const mobility = Math.max(0.55, 1 - hardness * 0.35);
    const speedScale = Math.min(1.2, Math.max(0.75, speed / 94));
    const isSoft = mat === MaterialId.Grass || mat === MaterialId.Earth;
    const burst = isSoft && this.nextInt(7) === 0 ? 1.18 : 1.0;

    // Ensure ejecta clears the crater lip and builds mixed-layer mounds on the rims.
    const depthBoost = Math.max(0, (by - this.impactSurfaceY) * 0.85);
    const vx = side * (24 + lat * 20 + this.nextFloat() * 28) * speedScale * mobility * burst;
    const vy =
      -(54 + depthBoost + (1 - Math.min(0.65, lat * 0.4)) * 30 + this.nextFloat() * 38) *
      speedScale *
      mobility *
      burst;

    this.spawnEjecta(spawnX, spawnY, vx, vy, mat, shade, bx, craterHalfW, this.impactSurfaceY, 0);
  }

  private spawnEjecta(
    x: number,
    y: number,
    vx: number,
    vy: number,
    mat: MaterialId,
    shade: number,
    craterX: number,
    craterHalfW: number,
    surfaceY: number,
    maxRange: number,
  ): void {
    if (this.activeEjecta >= MAX_EJECTA) {
      return;
    }
    const i = this.activeEjecta++;
    this.ejectaX[i] = x;
    this.ejectaY[i] = y;
    this.ejectaVx[i] = vx;
    this.ejectaVy[i] = vy;
    this.ejectaMaterial[i] = mat;
    this.ejectaShade[i] = shade;
    this.ejectaAge[i] = 0;
    this.ejectaCraterX[i] = craterX;
    this.ejectaCraterHalfW[i] = craterHalfW;
    this.ejectaSurfaceY[i] = surfaceY;
    this.ejectaMaxRange[i] = maxRange;
  }

  private removeEjectaAt(index: number): void {
    const last = this.activeEjecta - 1;
    if (index !== last) {
      this.ejectaX[index] = this.ejectaX[last] ?? 0;
      this.ejectaY[index] = this.ejectaY[last] ?? 0;
      this.ejectaVx[index] = this.ejectaVx[last] ?? 0;
      this.ejectaVy[index] = this.ejectaVy[last] ?? 0;
      this.ejectaMaterial[index] = this.ejectaMaterial[last] ?? 0;
      this.ejectaShade[index] = this.ejectaShade[last] ?? 0;
      this.ejectaAge[index] = this.ejectaAge[last] ?? 0;
      this.ejectaCraterX[index] = this.ejectaCraterX[last] ?? 0;
      this.ejectaCraterHalfW[index] = this.ejectaCraterHalfW[last] ?? 0;
      this.ejectaSurfaceY[index] = this.ejectaSurfaceY[last] ?? 0;
      this.ejectaMaxRange[index] = this.ejectaMaxRange[last] ?? 0;
    }
    this.activeEjecta = last;
  }

  private stepEjecta(dtSeconds: number): void {
    const dt = dtSeconds > 0 ? dtSeconds : 1 / 60;
    let i = 0;
    while (i < this.activeEjecta) {
      const age = (this.ejectaAge[i] ?? 0) + 1;
      if (age > EJECTA_MAX_AGE) {
        this.removeEjectaAt(i);
        continue;
      }

      const x = this.ejectaX[i] ?? 0;
      const y = this.ejectaY[i] ?? 0;
      let vx = (this.ejectaVx[i] ?? 0) * 0.994;
      const vy = (this.ejectaVy[i] ?? 0) + EJECTA_GRAVITY * dt;
      const mat = (this.ejectaMaterial[i] ?? MaterialId.Empty) as MaterialId;
      const shade = this.ejectaShade[i] ?? 0;
      const craterX = this.ejectaCraterX[i] ?? 0;
      const craterHalfW = this.ejectaCraterHalfW[i] ?? 0;
      const surfaceY = this.ejectaSurfaceY[i] ?? 0;
      const maxRange = this.ejectaMaxRange[i] ?? 0;

      const dx = vx * dt;
      const dy = vy * dt;
      const dist = Math.hypot(dx, dy);
      const substeps = Math.min(16, Math.max(1, Math.ceil(dist / 0.75)));
      const stepX = dx / substeps;
      const stepY = dy / substeps;

      let settled = false;
      let prevX = x;
      let prevY = y;

      for (let s = 1; s <= substeps; s += 1) {
        let nx = x + stepX * s;
        const ny = y + stepY * s;

        if (maxRange > 0 && Math.abs(nx - craterX) > maxRange) {
          nx = craterX + Math.sign(nx - craterX) * maxRange;
          vx = 0;
        }

        if (nx < 0 || nx >= this.width) {
          this.removeEjectaAt(i);
          settled = true;
          break;
        }

        if (ny >= this.height) {
          if (this.impactBottom >= this.height - 1) {
            this.depositEjecta(Math.floor(prevX), this.height - 1, mat, shade);
          }
          this.removeEjectaAt(i);
          settled = true;
          break;
        }

        const cellX = Math.floor(nx);
        const cellY = Math.floor(ny);
        const escapingCrater =
          vy < 0 && ny >= surfaceY - 2 && Math.abs(nx - craterX) <= craterHalfW + 8;

        if (cellY >= 0 && !escapingCrater) {
          if (this.impactMaxRange > 0 && cellY > this.impactBottom) {
            // Bounded direct impact over a thin void: drop out of the local simulation.
            this.removeEjectaAt(i);
            settled = true;
            break;
          }
          if (this.cells[cellY * this.width + cellX] !== MaterialId.Empty) {
            this.depositEjecta(Math.floor(prevX), Math.floor(prevY), mat, shade);
            this.removeEjectaAt(i);
            settled = true;
            break;
          }
        }

        prevX = nx;
        prevY = ny;
      }

      if (!settled) {
        this.ejectaX[i] = prevX;
        this.ejectaY[i] = prevY;
        this.ejectaVx[i] = vx;
        this.ejectaVy[i] = vy;
        this.ejectaAge[i] = age;
        i += 1;
      }
    }
  }

  private depositEjecta(x: number, y: number, mat: MaterialId, shade: number): void {
    const startX = Math.max(0, Math.min(this.width - 1, x));
    const startY = Math.max(0, Math.min(this.height - 1, y));

    // Search a tiny local neighborhood for an empty cell outside the boulder disc.
    for (let k = 0; k < DEPOSIT_OFFSETS.length; k += 2) {
      const tx = startX + (DEPOSIT_OFFSETS[k] ?? 0);
      const ty = startY + (DEPOSIT_OFFSETS[k + 1] ?? 0);
      if (!this.inBounds(tx, ty)) {
        continue;
      }
      if (this.impactMaxRange > 0 && Math.abs(tx - this.impactX) > this.impactMaxRange) {
        continue;
      }
      const idx = ty * this.width + tx;
      if (this.cells[idx] !== MaterialId.Empty) {
        continue;
      }
      if (this.demoBoulder?.containsCell(tx, ty, -0.35)) {
        continue;
      }

      this.cells[idx] = mat;
      this.shades[idx] = shade;
      this.particleCount += 1;

      if (this.debrisCount < this.debris.length) {
        this.debris[this.debrisCount++] = idx;
      }
      this.settlingSteps = Math.max(this.settlingSteps, 140);
      return;
    }
  }

  private clearCellRaw(idx: number): void {
    if (this.cells[idx] !== MaterialId.Empty) {
      this.cells[idx] = MaterialId.Empty;
      this.shades[idx] = 0;
      this.particleCount -= 1;
    }
  }

  private stepDebris(): void {
    let moved = false;
    let count = 0;
    for (let i = 0; i < this.debrisCount; i += 1) {
      const idx = this.debris[i] ?? 0;
      const x = idx % this.width;
      const y = Math.floor(idx / this.width);
      if (MATERIALS[this.get(x, y)].phase !== "solid") {
        continue;
      }
      if (this.updatedAt[idx] === this.currentTick) {
        this.debris[count++] = idx;
        continue;
      }

      const tx = this.debrisTargetX(x, y + 1);
      if (tx === null) {
        this.debris[count++] = idx;
        continue;
      }
      moved = true;
      if (this.impactMaxRange > 0 && y >= this.impactBottom) {
        // Bounded direct impact: debris falling into a deep void leaves the local simulation.
        this.set(x, y, MaterialId.Empty);
        continue;
      }
      const target = this.indexOf(tx, y + 1);
      this.swapCells(idx, target, this.currentTick);
      this.debris[count++] = target;
    }
    this.settlingSteps -= 1;
    this.debrisCount = (moved || this.activeEjecta > 0) && this.settlingSteps > 0 ? count : 0;
  }

  private debrisTargetX(x: number, below: number): number | null {
    if (below >= this.height) {
      return null;
    }
    if (
      this.get(x, below) === MaterialId.Empty &&
      !this.demoBoulder?.containsCell(x, below, -0.35)
    ) {
      return x;
    }
    let dir = this.nextBit() === 0 ? -1 : 1;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const tx = x + dir;
      if (
        this.inBounds(tx, below) &&
        (this.impactMaxRange === 0 || Math.abs(tx - this.impactX) <= this.impactMaxRange) &&
        this.get(tx, below) === MaterialId.Empty &&
        !this.demoBoulder?.containsCell(tx, below, -0.35)
      ) {
        return tx;
      }
      dir = -dir;
    }
    return null;
  }

  private stepPowder(x: number, y: number, idx: number, stamp: number): void {
    if (y + 1 >= this.height) {
      return;
    }

    // Fall straight down into air or displace lighter liquids.
    if (this.tryDisplace(idx, x, y + 1, MaterialId.Sand, stamp)) {
      return;
    }

    // Otherwise slide diagonally down-left or down-right.
    const firstDir = this.nextBit() === 0 ? -1 : 1;
    if (this.tryDisplace(idx, x + firstDir, y + 1, MaterialId.Sand, stamp)) {
      return;
    }
    this.tryDisplace(idx, x - firstDir, y + 1, MaterialId.Sand, stamp);
  }

  private stepLiquid(x: number, y: number, idx: number, stamp: number): void {
    if (y + 1 < this.height) {
      if (this.tryMoveIntoEmpty(idx, x, y + 1, stamp)) {
        return;
      }

      const diagDir = this.nextBit() === 0 ? -1 : 1;
      if (this.tryMoveIntoEmpty(idx, x + diagDir, y + 1, stamp)) {
        return;
      }
      if (this.tryMoveIntoEmpty(idx, x - diagDir, y + 1, stamp)) {
        return;
      }
    }

    // Flow laterally across open horizontal cells.
    const flowDir = this.nextBit() === 0 ? -1 : 1;
    if (this.tryFlowHorizontally(idx, x, y, flowDir, stamp)) {
      return;
    }
    this.tryFlowHorizontally(idx, x, y, -flowDir, stamp);
  }

  private tryFlowHorizontally(
    sourceIdx: number,
    x: number,
    y: number,
    dir: number,
    stamp: number,
  ): boolean {
    let targetX = x;
    for (let dist = 1; dist <= WATER_DISPERSION; dist += 1) {
      const nextX = x + dir * dist;
      if (!this.inBounds(nextX, y)) {
        break;
      }
      if (this.cells[y * this.width + nextX] !== MaterialId.Empty) {
        break;
      }
      targetX = nextX;
    }

    if (targetX === x) {
      return false;
    }
    this.swapCells(sourceIdx, y * this.width + targetX, stamp);
    return true;
  }

  private tryMoveIntoEmpty(sourceIdx: number, tx: number, ty: number, stamp: number): boolean {
    if (!this.inBounds(tx, ty)) {
      return false;
    }
    const targetIdx = ty * this.width + tx;
    if (this.cells[targetIdx] !== MaterialId.Empty) {
      return false;
    }
    this.swapCells(sourceIdx, targetIdx, stamp);
    return true;
  }

  private tryDisplace(
    sourceIdx: number,
    tx: number,
    ty: number,
    sourceMaterial: MaterialId,
    stamp: number,
  ): boolean {
    if (!this.inBounds(tx, ty)) {
      return false;
    }
    const targetIdx = ty * this.width + tx;
    const targetMaterial = (this.cells[targetIdx] ?? MaterialId.Empty) as MaterialId;
    if (targetMaterial === MaterialId.Empty) {
      this.swapCells(sourceIdx, targetIdx, stamp);
      return true;
    }

    const sourceSpec = MATERIALS[sourceMaterial];
    const targetSpec = MATERIALS[targetMaterial];
    if (targetSpec.phase === "liquid" && sourceSpec.density > targetSpec.density) {
      this.swapCells(sourceIdx, targetIdx, stamp);
      return true;
    }

    return false;
  }

  private swapCells(a: number, b: number, stamp: number): void {
    const matA = this.cells[a] ?? MaterialId.Empty;
    const matB = this.cells[b] ?? MaterialId.Empty;
    this.cells[a] = matB;
    this.cells[b] = matA;

    const shadeA = this.shades[a] ?? 0;
    const shadeB = this.shades[b] ?? 0;
    this.shades[a] = shadeB;
    this.shades[b] = shadeA;

    this.updatedAt[a] = stamp;
    this.updatedAt[b] = stamp;
  }

  private nextUint32(): number {
    let x = this.rngState;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x >>> 0;
    return this.rngState;
  }

  private nextBit(): number {
    return this.nextUint32() & 1;
  }

  private nextInt(maxExclusive: number): number {
    return this.nextUint32() % maxExclusive;
  }

  private nextFloat(): number {
    return this.nextUint32() / 0x100000000;
  }
}
