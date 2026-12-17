/**
 * Deterministic xorshift32 PRNG and 2D value-noise helpers.
 * DOM-free and zero-allocation so simulation, terrain generation, and downstream
 * 3D impact/debris physics stay reproducible across Node tests and browsers.
 */
export class SeededRng {
  readonly initialSeed: number;
  private state: number;

  constructor(seed = 0x517cc1b7) {
    this.initialSeed = seed >>> 0 || 1;
    this.state = this.initialSeed;
  }

  get currentState(): number {
    return this.state;
  }

  reset(seed = this.initialSeed): void {
    this.state = seed >>> 0 || 1;
  }

  nextUint32(): number {
    let x = this.state;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.state = x >>> 0;
    return this.state;
  }

  nextBit(): number {
    return this.nextUint32() & 1;
  }

  nextInt(maxExclusive: number): number {
    if (maxExclusive <= 1) {
      return 0;
    }
    return this.nextUint32() % maxExclusive;
  }

  /** Returns a deterministic float in `[0, 1)`. */
  nextFloat(): number {
    return this.nextUint32() / 0x100000000;
  }

  /** Returns a deterministic float in `[min, max)`. */
  nextRange(min: number, max: number): number {
    return min + this.nextFloat() * (max - min);
  }
}

/** Deterministic 2D integer lattice hash returning a float in `[0, 1)`. */
export function hash2D(ix: number, iz: number, seed: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iz, 668265263) + Math.imul(seed, 1442695041)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 0x100000000;
}

/** Deterministic 3D integer lattice hash returning a float in `[0, 1)`. */
export function hash3D(ix: number, iy: number, iz: number, seed: number): number {
  let h =
    (Math.imul(ix, 374761393) +
      Math.imul(iy, 1103515245) +
      Math.imul(iz, 668265263) +
      Math.imul(seed, 1442695041)) |
    0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 0x100000000;
}

function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

/** Smooth 2D value noise returning a deterministic float in `[-1, 1]`. */
export function valueNoise2D(x: number, z: number, seed: number): number {
  const x0 = Math.floor(x);
  const z0 = Math.floor(z);
  const tx = smoothstep(x - x0);
  const tz = smoothstep(z - z0);

  const n00 = hash2D(x0, z0, seed);
  const n10 = hash2D(x0 + 1, z0, seed);
  const n01 = hash2D(x0, z0 + 1, seed);
  const n11 = hash2D(x0 + 1, z0 + 1, seed);

  const nx0 = n00 + (n10 - n00) * tx;
  const nx1 = n01 + (n11 - n01) * tx;
  const n = nx0 + (nx1 - nx0) * tz;
  return n * 2 - 1;
}

/**
 * Multi-octave 2D fractal Brownian motion (fBm) value noise in `[-1, 1]`.
 * Pure scalar math with zero heap allocations.
 */
export function fbm2D(
  x: number,
  z: number,
  seed: number,
  octaves = 3,
  lacunarity = 2.0,
  persistence = 0.5,
): number {
  let sum = 0;
  let amplitude = 1;
  let frequency = 1;
  let norm = 0;

  for (let i = 0; i < octaves; i += 1) {
    sum +=
      valueNoise2D(x * frequency, z * frequency, (seed + Math.imul(i, 1013904223)) | 0) * amplitude;
    norm += amplitude;
    amplitude *= persistence;
    frequency *= lacunarity;
  }

  return norm > 0 ? sum / norm : 0;
}
