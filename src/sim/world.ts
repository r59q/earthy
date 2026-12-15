import { Boulder, type BoulderImpact } from "./boulder.ts";
import { MATERIALS, MaterialId } from "./materials.ts";

const WATER_DISPERSION = 4;
const MAX_IMPACT_RADIUS = 24;
const MAX_IMPACT_DEPTH = Math.ceil(MAX_IMPACT_RADIUS / 2);

/**
 * Compact 2D cellular particle world backed by flat typed arrays.
 * Completely DOM-free and deterministic for unit testing and future Worker/GPU ports.
 */
export class ParticleWorld {
  readonly width: number;
  readonly height: number;
  readonly cells: Uint8Array;
  readonly shades: Uint8Array;

  private readonly updatedAt: Uint32Array;
  private readonly initialSeed: number;
  private rngState: number;
  private currentTick = 0;
  private particleCount = 0;
  private demoBoulder: Boulder | null = null;

  // Only ejected solids are mobile. Each cell in the excavation can launch at most once.
  private readonly debris = new Uint32Array(2 * MAX_IMPACT_RADIUS * MAX_IMPACT_DEPTH);
  private debrisCount = 0;
  private impactX = 0;
  private impactRadius = 0;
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
    return this.particleCount;
  }

  get boulder(): Boulder | null {
    return this.demoBoulder;
  }

  get isSettling(): boolean {
    return this.debrisCount > 0;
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

  /** Cancel any further movement without changing the current grid. */
  resetImpact(): void {
    this.debrisCount = 0;
  }

  /**
   * Excavate at a solid surface cell. Scale is the crater radius in cells, capped at 24.
   * Accept one strike at a time and let step() settle it for at most 4 * radius + 4 ticks.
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
    // Clear the diagonal slide back into even a one-cell crater.
    const throwDistance = Math.max(2, radius);
    this.impactX = cellX;
    this.impactRadius = radius;
    this.impactBottom = cellY + radius;
    this.settlingSteps = 4 * radius + 4;

    // Cut a shallow parabola. Throw each column over the nearest rim, with
    // deeper cells lower in the spray so they tend to land first.
    for (let dx = 1 - radius; dx < radius; dx += 1) {
      const x = cellX + dx;
      const columnDepth = Math.ceil(depth * (1 - (dx / radius) ** 2));
      let ty = cellY;
      for (let dy = columnDepth - 1; dy >= 0; dy -= 1) {
        const y = cellY + dy;
        if (!this.inBounds(x, y) || MATERIALS[this.get(x, y)].phase !== "solid") {
          continue;
        }

        const side = Math.sign(dx) || (this.nextBit() === 0 ? -1 : 1);
        let tx = x + side * throwDistance;
        if (dx === 0 && (tx < 0 || tx >= this.width)) {
          tx = x - side * throwDistance;
        }
        // Vary the gaps in the spray without putting two grains in the same slot.
        ty -= 1 + this.nextInt(4);
        if (this.tryMoveIntoEmpty(this.indexOf(x, y), tx, ty, this.currentTick)) {
          this.debris[this.debrisCount++] = this.indexOf(tx, ty);
        } else {
          // Material with no room to escape is compacted or lost off-grid.
          this.set(x, y, MaterialId.Empty);
        }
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
    const layers = [MaterialId.Grass, MaterialId.Earth, MaterialId.Clay, MaterialId.Stone];

    for (let y = 0; y < side; y += 1) {
      const material = layers[Math.floor((y * layers.length) / side)] ?? MaterialId.Stone;
      for (let x = 0; x < side; x += 1) {
        this.set(left + x, top + y, material);
      }
    }

    // Leave room for roughly a second of free fall on the default grid.
    const radius = Math.max(1, Math.min(10, Math.floor(side / 9)));
    this.demoBoulder = new Boulder(
      { x: left + side / 2, y: Math.min(top - radius - 1, radius * 1.4), radius },
      { gravity: 70, maxSpeed: 100 },
    );
  }

  /** Advance the cellular simulation by one fixed step. */
  step(dtSeconds = 1 / 60): void {
    this.currentTick += 1;
    if (this.isSettling) {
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

    // Excavate on the contact tick. Debris starts moving on the next tick.
    const impact = this.demoBoulder?.step(this, dtSeconds);
    if (impact) {
      this.applyImpact(impact);
    }
  }

  private stepDebris(): void {
    let moved = false;
    let count = 0;
    for (let i = 0; i < this.debrisCount; i += 1) {
      const idx = this.debris[i] ?? 0;
      const x = idx % this.width;
      const y = Math.floor(idx / this.width);
      if (this.updatedAt[idx] === this.currentTick || MATERIALS[this.get(x, y)].phase !== "solid") {
        continue;
      }

      // Fall or slide down the pile, keeping the whole response within two radii.
      const tx = this.debrisTargetX(x, y + 1);
      if (tx === null) {
        this.debris[count++] = idx;
        continue;
      }
      moved = true;
      if (y === this.impactBottom) {
        // Debris falling into a deep void leaves the local simulation.
        this.set(x, y, MaterialId.Empty);
        continue;
      }
      const target = this.indexOf(tx, y + 1);
      this.swapCells(idx, target, this.currentTick);
      this.debris[count++] = target;
    }
    this.settlingSteps -= 1;
    this.debrisCount = moved && this.settlingSteps > 0 ? count : 0;
  }

  private debrisTargetX(x: number, below: number): number | null {
    if (this.get(x, below) === MaterialId.Empty) {
      return x;
    }
    let dir = this.nextBit() === 0 ? -1 : 1;
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const tx = x + dir;
      if (
        Math.abs(tx - this.impactX) <= 2 * this.impactRadius &&
        this.get(tx, below) === MaterialId.Empty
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
}
