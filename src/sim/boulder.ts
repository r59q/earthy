import { MaterialId } from "./materials.ts";
import type { ParticleWorld } from "./world.ts";

/** Initial conditions for a boulder drop, in world grid units (cells) and seconds. */
export interface BoulderSpawn {
  /** Center x in grid units (cell `i` spans `[i, i + 1)`). */
  readonly x: number;
  /** Center y in grid units; y grows downward like the particle grid. */
  readonly y: number;
  /** Radius in cells. */
  readonly radius: number;
  readonly vx?: number;
  readonly vy?: number;
}

export interface BoulderTuning {
  /** Downward acceleration in cells per second squared. */
  readonly gravity: number;
  /** Terminal speed in cells per second; also bounds the work done per step. */
  readonly maxSpeed: number;
}

/** First terrain contact of a drop, in world grid units. */
export interface BoulderImpact {
  /** Centroid of the struck terrain cells overlapped by the boulder. */
  readonly x: number;
  readonly y: number;
  /** A struck, in-bounds, occupied cell nearest to the centroid. */
  readonly cellX: number;
  readonly cellY: number;
  /** Boulder center when it came to rest against the surface. */
  readonly centerX: number;
  readonly centerY: number;
  /** Boulder radius in cells. */
  readonly radius: number;
  /** Speed at contact in cells per second. */
  readonly speed: number;
  /**
   * Suggested affected radius in cells: the boulder radius scaled by impact
   * speed relative to terminal speed, ranging from `radius` up to `2 * radius`.
   */
  readonly scale: number;
  /** Number of fixed steps taken since the drop began, including the impact step. */
  readonly step: number;
}

export type BoulderState = "falling" | "crashing" | "landed" | "exited";

/**
 * Callback invoked per penetration substep when terrain can yield to the boulder.
 * Return `-1` if an unyielding material blocks the core disc, otherwise the summed
 * hardness of core cells excavated on this substep (`>= 0`).
 */
export type BoulderPenetrationHandler = (
  x: number,
  y: number,
  radius: number,
  speed: number,
) => number;

export const DEFAULT_BOULDER_TUNING: BoulderTuning = {
  gravity: 220,
  maxSpeed: 420,
};

/** Maximum sweep length per sub-step; at most one cell keeps thin surfaces from tunnelling. */
const MAX_SUBSTEP_CELLS = 0.5;
/** Hard cap on sub-steps so even a pathological `dt` does bounded work. */
const MAX_SUBSTEPS = 256;
/** Bisection passes used to settle the boulder flush against the surface. */
const CONTACT_REFINEMENTS = 4;
/** Speed below which a crashing boulder comes to rest in excavated ground. */
const MIN_CRASH_SPEED = 14;
/** Momentum loss coefficient per unit excavated hardness normalized by boulder area (r²). */
const PENETRATION_DRAG = 26;
/** Static bearing resistance countering gravity during active terrain penetration. */
const BEARING_RESISTANCE = 225;

/**
 * A single coherent, round boulder that falls under gravity through a
 * {@link ParticleWorld} and reports its first contact with occupied terrain.
 *
 * Motion is a cheap semi-implicit Euler integration with a terminal speed.
 * Collision sweeps the disc in sub-steps no longer than half a cell, so a fast
 * step still registers thin surfaces. Cells outside the grid are treated as
 * open air (unlike `ParticleWorld.get`, which reports Stone), so leaving the
 * world never produces a spurious impact. If its support gives way, the boulder
 * can fall again without retriggering the strike until the next {@link reset}.
 *
 * DOM-free, allocation-free per step and fully deterministic.
 */
export class Boulder {
  readonly tuning: BoulderTuning;

  private spawn: BoulderSpawn;
  private posX = 0;
  private posY = 0;
  private prevPosX = 0;
  private prevPosY = 0;
  private velX = 0;
  private velY = 0;
  private size = 1;
  private currentState: BoulderState = "falling";
  private firstImpact: BoulderImpact | null = null;
  private steps = 0;

  constructor(spawn: BoulderSpawn, tuning: Partial<BoulderTuning> = {}) {
    const gravity = tuning.gravity ?? DEFAULT_BOULDER_TUNING.gravity;
    const maxSpeed = tuning.maxSpeed ?? DEFAULT_BOULDER_TUNING.maxSpeed;
    if (!Number.isFinite(gravity) || !(maxSpeed > 0) || !Number.isFinite(maxSpeed)) {
      throw new RangeError("Boulder gravity must be finite and maxSpeed positive");
    }
    this.tuning = { gravity, maxSpeed };
    this.spawn = spawn;
    this.reset(spawn);
  }

  get x(): number {
    return this.posX;
  }

  get y(): number {
    return this.posY;
  }

  /** Center before the latest step, for render interpolation with the loop's alpha. */
  get previousX(): number {
    return this.prevPosX;
  }

  get previousY(): number {
    return this.prevPosY;
  }

  get vx(): number {
    return this.velX;
  }

  get vy(): number {
    return this.velY;
  }

  get radius(): number {
    return this.size;
  }

  get state(): BoulderState {
    return this.currentState;
  }

  /** The drop's single primary strike, or `null` before contact. */
  get impact(): BoulderImpact | null {
    return this.firstImpact;
  }

  /** Start a fresh drop, optionally from new initial conditions. */
  reset(spawn: BoulderSpawn = this.spawn): void {
    if (!Number.isFinite(spawn.x) || !Number.isFinite(spawn.y) || !(spawn.radius > 0)) {
      throw new RangeError("Boulder spawn needs a finite position and a positive radius");
    }
    this.spawn = spawn;
    this.posX = spawn.x;
    this.posY = spawn.y;
    this.prevPosX = spawn.x;
    this.prevPosY = spawn.y;
    this.velX = spawn.vx ?? 0;
    this.velY = spawn.vy ?? 0;
    this.size = spawn.radius;
    this.currentState = "falling";
    this.firstImpact = null;
    this.steps = 0;
    this.clampSpeed();
  }

  /** True when grid cell `(x, y)` lies inside the boulder disc (expanded by `pad`). */
  containsCell(x: number, y: number, pad = 0): boolean {
    const ox = x + 0.5 - this.posX;
    const oy = y + 0.5 - this.posY;
    const r = this.size + pad;
    return ox * ox + oy * oy <= r * r;
  }

  /**
   * Advance one fixed step. Returns the impact only on the step where first
   * contact happens; every other step returns `null`.
   *
   * When `onPenetrate` is provided, the boulder plows progressively into yieldable
   * terrain on impact, decelerating according to excavated material hardness until
   * it embeds or hits unyielding bedrock.
   */
  step(
    world: ParticleWorld,
    dtSeconds: number,
    onPenetrate?: BoulderPenetrationHandler,
  ): BoulderImpact | null {
    this.prevPosX = this.posX;
    this.prevPosY = this.posY;
    if (this.currentState === "exited" || !(dtSeconds > 0)) {
      return null;
    }
    this.steps += 1;

    if (this.currentState === "crashing") {
      if (onPenetrate) {
        this.stepCrashing(world, dtSeconds, onPenetrate);
      } else {
        this.currentState = "falling";
      }
      return null;
    }

    if (this.currentState === "landed") {
      if (this.overlaps(world, this.posX, this.posY + MAX_SUBSTEP_CELLS)) {
        return null;
      }
      // Carry some momentum into newly excavated ground. Later edits release it from rest.
      if (!onPenetrate && this.firstImpact?.step === this.steps - 1) {
        this.velY = this.firstImpact.speed * 0.6;
      }
      this.currentState = "falling";
    }
    // Spawned overlapping terrain: strike in place.
    if (this.overlaps(world, this.posX, this.posY)) {
      return this.land(world, this.posX, this.posY, this.posX, this.posY);
    }

    this.velY += this.tuning.gravity * dtSeconds;
    this.clampSpeed();

    const dx = this.velX * dtSeconds;
    const dy = this.velY * dtSeconds;
    const distance = Math.hypot(dx, dy);
    const substeps = Math.min(MAX_SUBSTEPS, Math.max(1, Math.ceil(distance / MAX_SUBSTEP_CELLS)));
    const stepX = dx / substeps;
    const stepY = dy / substeps;

    let freeX = this.posX;
    let freeY = this.posY;
    for (let i = 1; i <= substeps; i += 1) {
      const nextX = this.posX + stepX * i;
      const nextY = this.posY + stepY * i;
      if (this.overlaps(world, nextX, nextY)) {
        const impactVx = this.velX;
        const impactVy = this.velY;
        const impact = this.land(world, freeX, freeY, nextX, nextY);
        if (impact && onPenetrate && impact.speed > MIN_CRASH_SPEED) {
          this.velX = impactVx;
          this.velY = impactVy;
          this.currentState = "crashing";
          const remainingDt = dtSeconds * ((substeps - i + 1) / substeps);
          this.stepCrashing(world, remainingDt, onPenetrate, false);
        }
        return impact;
      }
      freeX = nextX;
      freeY = nextY;
    }

    this.posX = freeX;
    this.posY = freeY;
    if (this.hasExited(world)) {
      this.currentState = "exited";
    }
    return null;
  }

  private stepCrashing(
    world: ParticleWorld,
    dtSeconds: number,
    onPenetrate: BoulderPenetrationHandler,
    applyGravity = true,
  ): void {
    if (applyGravity) {
      this.velY += this.tuning.gravity * dtSeconds;
      this.clampSpeed();
    }

    const startSpeed = Math.hypot(this.velX, this.velY);
    const distance = startSpeed * dtSeconds;
    const substeps = Math.min(MAX_SUBSTEPS, Math.max(1, Math.ceil(distance / MAX_SUBSTEP_CELLS)));
    const subDt = dtSeconds / substeps;
    const r = this.size;
    const invArea = 1 / (r * r);

    for (let i = 0; i < substeps; i += 1) {
      const speed = Math.hypot(this.velX, this.velY);
      if (speed <= MIN_CRASH_SPEED) {
        this.finishCrash(world);
        return;
      }

      const nextX = this.posX + this.velX * subDt;
      const nextY = this.posY + this.velY * subDt;
      const excavatedHardness = onPenetrate(nextX, nextY, r, speed);
      if (excavatedHardness < 0) {
        this.land(world, this.posX, this.posY, nextX, nextY);
        return;
      }

      this.posX = nextX;
      this.posY = nextY;

      if (excavatedHardness > 0) {
        const dynamicLoss = excavatedHardness * invArea * PENETRATION_DRAG;
        const bearingLoss = BEARING_RESISTANCE * Math.min(1.5, excavatedHardness / r) * subDt;
        const nextSpeed = Math.max(0, speed - dynamicLoss - bearingLoss);
        if (nextSpeed <= MIN_CRASH_SPEED) {
          this.finishCrash(world);
          return;
        }
        const scale = nextSpeed / speed;
        this.velX *= scale;
        this.velY *= scale;
      }
    }

    if (this.hasExited(world)) {
      this.currentState = "exited";
    }
  }

  private finishCrash(world: ParticleWorld): void {
    this.velX = 0;
    this.velY = 0;
    if (this.overlaps(world, this.posX, this.posY + MAX_SUBSTEP_CELLS)) {
      this.currentState = "landed";
    } else {
      this.currentState = "falling";
    }
  }

  private land(
    world: ParticleWorld,
    freeX: number,
    freeY: number,
    hitX: number,
    hitY: number,
  ): BoulderImpact | null {
    // Bisect between the last free and first overlapping positions to sit flush.
    let fx = freeX;
    let fy = freeY;
    let hx = hitX;
    let hy = hitY;
    if (fx !== hx || fy !== hy) {
      for (let i = 0; i < CONTACT_REFINEMENTS; i += 1) {
        const mx = (fx + hx) / 2;
        const my = (fy + hy) / 2;
        if (this.overlaps(world, mx, my)) {
          hx = mx;
          hy = my;
        } else {
          fx = mx;
          fy = my;
        }
      }
    }

    const speed = Math.hypot(this.velX, this.velY);
    this.posX = fx;
    this.posY = fy;
    this.velX = 0;
    this.velY = 0;
    this.currentState = "landed";
    if (this.firstImpact) {
      return null;
    }

    // Centroid of the struck cells at the first overlapping position.
    const r = this.size;
    const rSq = r * r;
    const minX = Math.max(0, Math.floor(hx - r));
    const maxX = Math.min(world.width - 1, Math.floor(hx + r));
    const minY = Math.max(0, Math.floor(hy - r));
    const maxY = Math.min(world.height - 1, Math.floor(hy + r));
    let sumX = 0;
    let sumY = 0;
    let count = 0;
    for (let cy = minY; cy <= maxY; cy += 1) {
      for (let cx = minX; cx <= maxX; cx += 1) {
        if (this.isStruck(world, cx, cy, hx, hy, rSq)) {
          sumX += cx + 0.5;
          sumY += cy + 0.5;
          count += 1;
        }
      }
    }
    const contactX = count > 0 ? sumX / count : hx;
    const contactY = count > 0 ? sumY / count : hy + r;

    let cellX = Math.floor(contactX);
    let cellY = Math.floor(contactY);
    let bestDistSq = Number.POSITIVE_INFINITY;
    for (let cy = minY; cy <= maxY; cy += 1) {
      for (let cx = minX; cx <= maxX; cx += 1) {
        if (!this.isStruck(world, cx, cy, hx, hy, rSq)) {
          continue;
        }
        const ox = cx + 0.5 - contactX;
        const oy = cy + 0.5 - contactY;
        const distSq = ox * ox + oy * oy;
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          cellX = cx;
          cellY = cy;
        }
      }
    }

    const impact: BoulderImpact = {
      x: contactX,
      y: contactY,
      cellX,
      cellY,
      centerX: fx,
      centerY: fy,
      radius: r,
      speed,
      scale: r * (1 + Math.min(1, speed / this.tuning.maxSpeed)),
      step: this.steps,
    };

    this.firstImpact = impact;
    return impact;
  }

  /** True when any in-bounds occupied cell center lies inside the disc. */
  private overlaps(world: ParticleWorld, cx: number, cy: number): boolean {
    const r = this.size;
    const rSq = r * r;
    const minX = Math.max(0, Math.floor(cx - r));
    const maxX = Math.min(world.width - 1, Math.floor(cx + r));
    const minY = Math.max(0, Math.floor(cy - r));
    const maxY = Math.min(world.height - 1, Math.floor(cy + r));
    for (let y = minY; y <= maxY; y += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        if (this.isStruck(world, x, y, cx, cy, rSq)) {
          return true;
        }
      }
    }
    return false;
  }

  private isStruck(
    world: ParticleWorld,
    x: number,
    y: number,
    cx: number,
    cy: number,
    rSq: number,
  ): boolean {
    const ox = x + 0.5 - cx;
    const oy = y + 0.5 - cy;
    // Callers clamp to the grid, so cells are read directly and never as out-of-bounds Stone.
    return ox * ox + oy * oy <= rSq && world.cells[world.indexOf(x, y)] !== MaterialId.Empty;
  }

  /** Fully below or beside the grid; leaving through the open top is allowed. */
  private hasExited(world: ParticleWorld): boolean {
    const r = this.size;
    return this.posY - r >= world.height || this.posX + r <= 0 || this.posX - r >= world.width;
  }

  private clampSpeed(): void {
    const speed = Math.hypot(this.velX, this.velY);
    const max = this.tuning.maxSpeed;
    if (speed > max) {
      const k = max / speed;
      this.velX *= k;
      this.velY *= k;
    }
  }
}
