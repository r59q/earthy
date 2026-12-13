import { MATERIALS, MaterialId } from "./materials.ts";

const WATER_DISPERSION = 4;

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
  private rngState: number;
  private currentTick = 0;
  private particleCount = 0;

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
    this.rngState = seed >>> 0 || 1;
  }

  get tick(): number {
    return this.currentTick;
  }

  get activeParticles(): number {
    return this.particleCount;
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
    this.cells.fill(MaterialId.Empty);
    this.shades.fill(0);
    this.updatedAt.fill(0);
    this.currentTick = 0;
    this.particleCount = 0;
  }

  /**
   * Populate a clean starter scene: two angled stone shelves, a small basin,
   * and elevated pockets of sand and water that immediately cascade on launch.
   */
  seedDemoScene(): void {
    this.clear();

    const w = this.width;
    const h = this.height;

    // Ground basin across the bottom.
    const floorY = Math.floor(h * 0.86);
    for (let x = Math.floor(w * 0.14); x < Math.floor(w * 0.86); x += 1) {
      for (let t = 0; t < 4; t += 1) {
        this.set(x, floorY + t, MaterialId.Stone);
      }
    }

    // Small basin walls on both sides of the floor.
    const leftWallX = Math.floor(w * 0.14);
    const rightWallX = Math.floor(w * 0.86) - 1;
    for (let y = floorY - 12; y <= floorY + 3; y += 1) {
      for (let t = 0; t < 3; t += 1) {
        this.set(leftWallX + t, y, MaterialId.Stone);
        this.set(rightWallX - t, y, MaterialId.Stone);
      }
    }

    // Upper left angled stone shelf.
    const shelfStartX = Math.floor(w * 0.22);
    const shelfEndX = Math.floor(w * 0.48);
    const shelfStartY = Math.floor(h * 0.42);
    for (let x = shelfStartX; x <= shelfEndX; x += 1) {
      const progress = (x - shelfStartX) / Math.max(1, shelfEndX - shelfStartX);
      const y = shelfStartY + Math.floor(progress * 12);
      for (let t = 0; t < 3; t += 1) {
        this.set(x, y + t, MaterialId.Stone);
      }
    }

    // Upper right angled stone shelf.
    const rightStartX = Math.floor(w * 0.54);
    const rightEndX = Math.floor(w * 0.78);
    const rightStartY = Math.floor(h * 0.52);
    for (let x = rightStartX; x <= rightEndX; x += 1) {
      const progress = (x - rightStartX) / Math.max(1, rightEndX - rightStartX);
      const y = rightStartY - Math.floor(progress * 10);
      for (let t = 0; t < 3; t += 1) {
        this.set(x, y + t, MaterialId.Stone);
      }
    }

    // Initial sand plume above the left shelf.
    this.paintDisc(
      Math.floor(w * 0.34),
      Math.floor(h * 0.22),
      Math.floor(Math.min(w, h) * 0.08),
      MaterialId.Sand,
    );

    // Initial water droplet cluster above the right shelf.
    this.paintDisc(
      Math.floor(w * 0.67),
      Math.floor(h * 0.24),
      Math.floor(Math.min(w, h) * 0.07),
      MaterialId.Water,
    );
  }

  /** Advance the cellular simulation by one fixed step. */
  step(): void {
    this.currentTick += 1;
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
