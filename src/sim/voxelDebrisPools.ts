import type { MaterialId } from "./materials.ts";

/** Pre-allocated pool capacities sized for cubic O(r^3) 3D crater volumes. */
export const MAX_VOXEL_EJECTA = 8192;
export const MAX_VOXEL_CLODS = 2048;
export const CLOD_MAX_VOXELS = 8;
export const MAX_VOXEL_DUST = 2048;

/** Read-only view of active single-voxel 3D ballistic sprays for downstream 3D renderers. */
export interface ReadonlyVoxelEjectaView {
  readonly count: number;
  readonly capacity: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly vx: Readonly<Float32Array>;
  readonly vy: Readonly<Float32Array>;
  readonly vz: Readonly<Float32Array>;
  readonly material: Readonly<Uint8Array>;
  readonly shade: Readonly<Uint8Array>;
}

/** Read-only view of active tumbling multi-voxel 3D clods/fragments for downstream 3D renderers. */
export interface ReadonlyVoxelClodView {
  readonly count: number;
  readonly capacity: number;
  readonly maxVoxelsPerClod: number;
  readonly totalVoxels: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly vx: Readonly<Float32Array>;
  readonly vy: Readonly<Float32Array>;
  readonly vz: Readonly<Float32Array>;
  readonly qx: Readonly<Float32Array>;
  readonly qy: Readonly<Float32Array>;
  readonly qz: Readonly<Float32Array>;
  readonly qw: Readonly<Float32Array>;
  readonly previousQx: Readonly<Float32Array>;
  readonly previousQy: Readonly<Float32Array>;
  readonly previousQz: Readonly<Float32Array>;
  readonly previousQw: Readonly<Float32Array>;
  readonly radius: Readonly<Float32Array>;
  readonly voxelCount: Readonly<Uint8Array>;
  /** Indexed at `clodIndex * maxVoxelsPerClod + k` for `0 <= k < voxelCount[clodIndex]`. */
  readonly voxelOffsetX: Readonly<Float32Array>;
  readonly voxelOffsetY: Readonly<Float32Array>;
  readonly voxelOffsetZ: Readonly<Float32Array>;
  readonly voxelMaterial: Readonly<Uint8Array>;
  readonly voxelShade: Readonly<Uint8Array>;
}

/** Read-only view of short-lived fine dust/splash particles for downstream 3D renderers. */
export interface ReadonlyVoxelDustView {
  readonly count: number;
  readonly capacity: number;
  readonly x: Readonly<Float32Array>;
  readonly y: Readonly<Float32Array>;
  readonly z: Readonly<Float32Array>;
  readonly previousX: Readonly<Float32Array>;
  readonly previousY: Readonly<Float32Array>;
  readonly previousZ: Readonly<Float32Array>;
  readonly size: Readonly<Float32Array>;
  readonly age: Readonly<Uint16Array>;
  readonly maxAge: Readonly<Uint16Array>;
  readonly material: Readonly<Uint8Array>;
  readonly shade: Readonly<Uint8Array>;
}

export type NumericTypedArray =
  Float32Array | Uint8Array | Uint16Array | Int16Array | Int32Array | Uint32Array;

export type NumericTypedArrayCtor<T extends NumericTypedArray = NumericTypedArray> = new (
  length: number,
) => T;

export type SoaSchema = Record<string, NumericTypedArrayCtor>;

export type SoaBuffers<S extends SoaSchema> = {
  readonly [K in keyof S]: InstanceType<S[K]>;
};

const EMPTY_SCHEMA = {} as const satisfies SoaSchema;

/**
 * Schema-driven Structure-of-Arrays (SoA) typed-array pool with zero-allocation
 * `allocate`, `swapRemove`, and `reset`. All column arrays are pre-allocated once
 * at construction and cached in flat lists so swap-remove never misses a field.
 */
export class SoaPool<S extends SoaSchema, StridedS extends SoaSchema = typeof EMPTY_SCHEMA> {
  readonly capacity: number;
  readonly stride: number;
  readonly data: SoaBuffers<S>;
  readonly strided: SoaBuffers<StridedS>;
  private readonly f32Cols: readonly Float32Array[];
  private readonly u16Cols: readonly Uint16Array[];
  private readonly u8Cols: readonly Uint8Array[];
  private readonly i16Cols: readonly Int16Array[];
  private readonly i32Cols: readonly Int32Array[];
  private readonly u32Cols: readonly Uint32Array[];
  private readonly f32Strided: readonly Float32Array[];
  private readonly u16Strided: readonly Uint16Array[];
  private readonly u8Strided: readonly Uint8Array[];
  private readonly i16Strided: readonly Int16Array[];
  private readonly i32Strided: readonly Int32Array[];
  private readonly u32Strided: readonly Uint32Array[];
  count = 0;

  constructor(capacity: number, schema: S, stridedSchema?: StridedS, stride = 0) {
    this.capacity = capacity;
    this.stride = stride;

    const dataRecord: Record<string, NumericTypedArray> = {};
    const f32Cols: Float32Array[] = [];
    const u16Cols: Uint16Array[] = [];
    const u8Cols: Uint8Array[] = [];
    const i16Cols: Int16Array[] = [];
    const i32Cols: Int32Array[] = [];
    const u32Cols: Uint32Array[] = [];
    for (const [key, Ctor] of Object.entries(schema)) {
      const array = new Ctor(capacity);
      dataRecord[key] = array;
      if (array instanceof Float32Array) f32Cols.push(array);
      else if (array instanceof Uint16Array) u16Cols.push(array);
      else if (array instanceof Uint8Array) u8Cols.push(array);
      else if (array instanceof Int16Array) i16Cols.push(array);
      else if (array instanceof Int32Array) i32Cols.push(array);
      else if (array instanceof Uint32Array) u32Cols.push(array);
    }
    this.data = dataRecord as SoaBuffers<S>;
    this.f32Cols = f32Cols;
    this.u16Cols = u16Cols;
    this.u8Cols = u8Cols;
    this.i16Cols = i16Cols;
    this.i32Cols = i32Cols;
    this.u32Cols = u32Cols;

    const stridedRecord: Record<string, NumericTypedArray> = {};
    const f32Strided: Float32Array[] = [];
    const u16Strided: Uint16Array[] = [];
    const u8Strided: Uint8Array[] = [];
    const i16Strided: Int16Array[] = [];
    const i32Strided: Int32Array[] = [];
    const u32Strided: Uint32Array[] = [];
    if (stridedSchema !== undefined && stride > 0) {
      const totalLength = capacity * stride;
      for (const [key, Ctor] of Object.entries(stridedSchema)) {
        const array = new Ctor(totalLength);
        stridedRecord[key] = array;
        if (array instanceof Float32Array) f32Strided.push(array);
        else if (array instanceof Uint16Array) u16Strided.push(array);
        else if (array instanceof Uint8Array) u8Strided.push(array);
        else if (array instanceof Int16Array) i16Strided.push(array);
        else if (array instanceof Int32Array) i32Strided.push(array);
        else if (array instanceof Uint32Array) u32Strided.push(array);
      }
    }
    this.strided = stridedRecord as SoaBuffers<StridedS>;
    this.f32Strided = f32Strided;
    this.u16Strided = u16Strided;
    this.u8Strided = u8Strided;
    this.i16Strided = i16Strided;
    this.i32Strided = i32Strided;
    this.u32Strided = u32Strided;
  }

  /** Claim the next free slot index, or `-1` when the pool is at capacity. */
  allocate(): number {
    if (this.count >= this.capacity) {
      return -1;
    }
    return this.count++;
  }

  /** Remove the item at `index` in O(1) by moving the last active slot into its place. */
  swapRemove(index: number, activeStride?: number): void {
    if (index < 0 || index >= this.count) {
      return;
    }
    const last = this.count - 1;
    if (index !== last) {
      const f32Cols = this.f32Cols;
      for (let c = 0; c < f32Cols.length; c += 1) {
        const col = f32Cols[c] as Float32Array;
        col[index] = col[last] as number;
      }
      const u16Cols = this.u16Cols;
      for (let c = 0; c < u16Cols.length; c += 1) {
        const col = u16Cols[c] as Uint16Array;
        col[index] = col[last] as number;
      }
      const u8Cols = this.u8Cols;
      for (let c = 0; c < u8Cols.length; c += 1) {
        const col = u8Cols[c] as Uint8Array;
        col[index] = col[last] as number;
      }
      const i16Cols = this.i16Cols;
      for (let c = 0; c < i16Cols.length; c += 1) {
        const col = i16Cols[c] as Int16Array;
        col[index] = col[last] as number;
      }
      const i32Cols = this.i32Cols;
      for (let c = 0; c < i32Cols.length; c += 1) {
        const col = i32Cols[c] as Int32Array;
        col[index] = col[last] as number;
      }
      const u32Cols = this.u32Cols;
      for (let c = 0; c < u32Cols.length; c += 1) {
        const col = u32Cols[c] as Uint32Array;
        col[index] = col[last] as number;
      }

      const stride = this.stride;
      if (stride > 0) {
        const copyCount = activeStride !== undefined ? Math.min(activeStride, stride) : stride;
        if (copyCount > 0) {
          const dstBase = index * stride;
          const srcBase = last * stride;
          const f32Strided = this.f32Strided;
          for (let c = 0; c < f32Strided.length; c += 1) {
            const col = f32Strided[c] as Float32Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
          const u16Strided = this.u16Strided;
          for (let c = 0; c < u16Strided.length; c += 1) {
            const col = u16Strided[c] as Uint16Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
          const u8Strided = this.u8Strided;
          for (let c = 0; c < u8Strided.length; c += 1) {
            const col = u8Strided[c] as Uint8Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
          const i16Strided = this.i16Strided;
          for (let c = 0; c < i16Strided.length; c += 1) {
            const col = i16Strided[c] as Int16Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
          const i32Strided = this.i32Strided;
          for (let c = 0; c < i32Strided.length; c += 1) {
            const col = i32Strided[c] as Int32Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
          const u32Strided = this.u32Strided;
          for (let c = 0; c < u32Strided.length; c += 1) {
            const col = u32Strided[c] as Uint32Array;
            for (let k = 0; k < copyCount; k += 1) {
              col[dstBase + k] = col[srcBase + k] as number;
            }
          }
        }
      }
    }
    this.count = last;
  }

  reset(): void {
    this.count = 0;
  }
}

/** Shared ballistic kinematic and crater-bounds columns for single ejecta and tumbling clods. */
export const BALLISTIC_POOL_SCHEMA = {
  x: Float32Array,
  y: Float32Array,
  z: Float32Array,
  previousX: Float32Array,
  previousY: Float32Array,
  previousZ: Float32Array,
  vx: Float32Array,
  vy: Float32Array,
  vz: Float32Array,
  age: Uint16Array,
  bounces: Uint8Array,
  craterX: Float32Array,
  craterZ: Float32Array,
  craterRadius: Float32Array,
  surfaceY: Float32Array,
  maxRange: Float32Array,
  minY: Int16Array,
} as const;

export type BallisticBuffers = SoaBuffers<typeof BALLISTIC_POOL_SCHEMA>;

const EJECTA_SCHEMA = {
  ...BALLISTIC_POOL_SCHEMA,
  material: Uint8Array,
  shade: Uint8Array,
} as const;

const CLOD_SCHEMA = {
  ...BALLISTIC_POOL_SCHEMA,
  qx: Float32Array,
  qy: Float32Array,
  qz: Float32Array,
  qw: Float32Array,
  previousQx: Float32Array,
  previousQy: Float32Array,
  previousQz: Float32Array,
  previousQw: Float32Array,
  wx: Float32Array,
  wy: Float32Array,
  wz: Float32Array,
  radius: Float32Array,
  voxelCount: Uint8Array,
} as const;

const CLOD_VOXEL_SCHEMA = {
  voxelOffsetX: Float32Array,
  voxelOffsetY: Float32Array,
  voxelOffsetZ: Float32Array,
  voxelMaterial: Uint8Array,
  voxelShade: Uint8Array,
} as const;

const DUST_SCHEMA = {
  x: Float32Array,
  y: Float32Array,
  z: Float32Array,
  previousX: Float32Array,
  previousY: Float32Array,
  previousZ: Float32Array,
  vx: Float32Array,
  vy: Float32Array,
  vz: Float32Array,
  size: Float32Array,
  age: Uint16Array,
  maxAge: Uint16Array,
  material: Uint8Array,
  shade: Uint8Array,
} as const;

/** Pre-allocated flat SoA pool for single-voxel airborne ballistic sprays. */
export class EjectaPool {
  private readonly pool: SoaPool<typeof EJECTA_SCHEMA>;
  readonly capacity: number;
  readonly data: SoaBuffers<typeof EJECTA_SCHEMA>;
  readonly view: ReadonlyVoxelEjectaView;

  constructor(capacity = MAX_VOXEL_EJECTA) {
    this.capacity = capacity;
    this.pool = new SoaPool(capacity, EJECTA_SCHEMA);
    this.data = this.pool.data;

    const pool = this.pool;
    this.view = {
      get count() {
        return pool.count;
      },
      capacity,
      x: this.data.x,
      y: this.data.y,
      z: this.data.z,
      previousX: this.data.previousX,
      previousY: this.data.previousY,
      previousZ: this.data.previousZ,
      vx: this.data.vx,
      vy: this.data.vy,
      vz: this.data.vz,
      material: this.data.material,
      shade: this.data.shade,
    };
  }

  get count(): number {
    return this.pool.count;
  }

  spawn(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    material: MaterialId,
    shade: number,
    bounces: number,
    craterX: number,
    craterZ: number,
    craterRadius: number,
    surfaceY: number,
    maxRange: number,
    minY: number,
  ): boolean {
    const i = this.pool.allocate();
    if (i < 0) {
      return false;
    }
    const d = this.data;
    d.x[i] = x;
    d.y[i] = y;
    d.z[i] = z;
    d.previousX[i] = x;
    d.previousY[i] = y;
    d.previousZ[i] = z;
    d.vx[i] = vx;
    d.vy[i] = vy;
    d.vz[i] = vz;
    d.material[i] = material;
    d.shade[i] = shade;
    d.age[i] = 0;
    d.bounces[i] = bounces;
    d.craterX[i] = craterX;
    d.craterZ[i] = craterZ;
    d.craterRadius[i] = craterRadius;
    d.surfaceY[i] = surfaceY;
    d.maxRange[i] = maxRange;
    d.minY[i] = minY;
    return true;
  }

  removeAt(index: number): void {
    this.pool.swapRemove(index);
  }

  reset(): void {
    this.pool.reset();
  }
}

/** Pre-allocated flat SoA pool for tumbling multi-voxel clods and their constituent sub-voxels. */
export class ClodPool {
  private readonly pool: SoaPool<typeof CLOD_SCHEMA, typeof CLOD_VOXEL_SCHEMA>;
  readonly capacity: number;
  readonly maxVoxelsPerClod: number;
  readonly data: SoaBuffers<typeof CLOD_SCHEMA>;
  readonly voxels: SoaBuffers<typeof CLOD_VOXEL_SCHEMA>;
  readonly view: ReadonlyVoxelClodView;
  private activeVoxels = 0;

  constructor(capacity = MAX_VOXEL_CLODS, maxVoxelsPerClod = CLOD_MAX_VOXELS) {
    this.capacity = capacity;
    this.maxVoxelsPerClod = maxVoxelsPerClod;
    this.pool = new SoaPool(capacity, CLOD_SCHEMA, CLOD_VOXEL_SCHEMA, maxVoxelsPerClod);
    this.data = this.pool.data;
    this.voxels = this.pool.strided;

    const self = this;
    this.view = {
      get count() {
        return self.pool.count;
      },
      capacity,
      maxVoxelsPerClod,
      get totalVoxels() {
        return self.activeVoxels;
      },
      x: this.data.x,
      y: this.data.y,
      z: this.data.z,
      previousX: this.data.previousX,
      previousY: this.data.previousY,
      previousZ: this.data.previousZ,
      vx: this.data.vx,
      vy: this.data.vy,
      vz: this.data.vz,
      qx: this.data.qx,
      qy: this.data.qy,
      qz: this.data.qz,
      qw: this.data.qw,
      previousQx: this.data.previousQx,
      previousQy: this.data.previousQy,
      previousQz: this.data.previousQz,
      previousQw: this.data.previousQw,
      radius: this.data.radius,
      voxelCount: this.data.voxelCount,
      voxelOffsetX: this.voxels.voxelOffsetX,
      voxelOffsetY: this.voxels.voxelOffsetY,
      voxelOffsetZ: this.voxels.voxelOffsetZ,
      voxelMaterial: this.voxels.voxelMaterial,
      voxelShade: this.voxels.voxelShade,
    };
  }

  get count(): number {
    return this.pool.count;
  }

  get totalVoxels(): number {
    return this.activeVoxels;
  }

  /** Allocate a new clod slot seeded with its first world-space voxel center; returns `-1` if full. */
  allocateWithFirstVoxel(
    wx: number,
    wy: number,
    wz: number,
    material: MaterialId,
    shade: number,
  ): number {
    const clodIndex = this.pool.allocate();
    if (clodIndex < 0) {
      return -1;
    }
    this.data.voxelCount[clodIndex] = 1;
    const base = clodIndex * this.maxVoxelsPerClod;
    this.voxels.voxelOffsetX[base] = wx;
    this.voxels.voxelOffsetY[base] = wy;
    this.voxels.voxelOffsetZ[base] = wz;
    this.voxels.voxelMaterial[base] = material;
    this.voxels.voxelShade[base] = shade;
    this.activeVoxels += 1;
    return clodIndex;
  }

  /** Append one constituent voxel to an existing clod during batch assembly. */
  appendVoxel(
    clodIndex: number,
    wx: number,
    wy: number,
    wz: number,
    material: MaterialId,
    shade: number,
  ): boolean {
    const count = this.data.voxelCount[clodIndex] ?? 0;
    if (count >= this.maxVoxelsPerClod) {
      return false;
    }
    const base = clodIndex * this.maxVoxelsPerClod + count;
    this.voxels.voxelOffsetX[base] = wx;
    this.voxels.voxelOffsetY[base] = wy;
    this.voxels.voxelOffsetZ[base] = wz;
    this.voxels.voxelMaterial[base] = material;
    this.voxels.voxelShade[base] = shade;
    this.data.voxelCount[clodIndex] = count + 1;
    this.activeVoxels += 1;
    return true;
  }

  removeAt(index: number): void {
    if (index < 0 || index >= this.pool.count) {
      return;
    }
    const last = this.pool.count - 1;
    const lastVoxelCount = this.data.voxelCount[last] ?? 0;
    this.activeVoxels -= this.data.voxelCount[index] ?? 0;
    this.pool.swapRemove(index, lastVoxelCount);
  }

  reset(): void {
    this.pool.reset();
    this.activeVoxels = 0;
  }
}

/** Pre-allocated flat SoA pool for short-lived visual dust/splash bursts. */
export class DustPool {
  private readonly pool: SoaPool<typeof DUST_SCHEMA>;
  readonly capacity: number;
  readonly data: SoaBuffers<typeof DUST_SCHEMA>;
  readonly view: ReadonlyVoxelDustView;

  constructor(capacity = MAX_VOXEL_DUST) {
    this.capacity = capacity;
    this.pool = new SoaPool(capacity, DUST_SCHEMA);
    this.data = this.pool.data;

    const pool = this.pool;
    this.view = {
      get count() {
        return pool.count;
      },
      capacity,
      x: this.data.x,
      y: this.data.y,
      z: this.data.z,
      previousX: this.data.previousX,
      previousY: this.data.previousY,
      previousZ: this.data.previousZ,
      size: this.data.size,
      age: this.data.age,
      maxAge: this.data.maxAge,
      material: this.data.material,
      shade: this.data.shade,
    };
  }

  get count(): number {
    return this.pool.count;
  }

  spawn(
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
  ): boolean {
    const i = this.pool.allocate();
    if (i < 0) {
      return false;
    }
    const d = this.data;
    d.x[i] = x;
    d.y[i] = y;
    d.z[i] = z;
    d.previousX[i] = x;
    d.previousY[i] = y;
    d.previousZ[i] = z;
    d.vx[i] = vx;
    d.vy[i] = vy;
    d.vz[i] = vz;
    d.size[i] = size;
    d.age[i] = 0;
    d.maxAge[i] = maxAge;
    d.material[i] = material;
    d.shade[i] = shade;
    return true;
  }

  removeAt(index: number): void {
    this.pool.swapRemove(index);
  }

  reset(): void {
    this.pool.reset();
  }
}
