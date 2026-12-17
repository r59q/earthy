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
  private readonly columns: readonly NumericTypedArray[];
  private readonly stridedColumns: readonly NumericTypedArray[];
  count = 0;

  constructor(capacity: number, schema: S, stridedSchema?: StridedS, stride = 0) {
    this.capacity = capacity;
    this.stride = stride;

    const dataRecord: Record<string, NumericTypedArray> = {};
    const columns: NumericTypedArray[] = [];
    for (const [key, Ctor] of Object.entries(schema)) {
      const array = new Ctor(capacity);
      dataRecord[key] = array;
      columns.push(array);
    }
    this.data = dataRecord as SoaBuffers<S>;
    this.columns = columns;

    const stridedRecord: Record<string, NumericTypedArray> = {};
    const stridedColumns: NumericTypedArray[] = [];
    if (stridedSchema !== undefined && stride > 0) {
      const totalLength = capacity * stride;
      for (const [key, Ctor] of Object.entries(stridedSchema)) {
        const array = new Ctor(totalLength);
        stridedRecord[key] = array;
        stridedColumns.push(array);
      }
    }
    this.strided = stridedRecord as SoaBuffers<StridedS>;
    this.stridedColumns = stridedColumns;
  }

  /** Claim the next free slot index, or `-1` when the pool is at capacity. */
  allocate(): number {
    if (this.count >= this.capacity) {
      return -1;
    }
    return this.count++;
  }

  /** Remove the item at `index` in O(1) by moving the last active slot into its place. */
  swapRemove(index: number): void {
    if (index < 0 || index >= this.count) {
      return;
    }
    const last = this.count - 1;
    if (index !== last) {
      const cols = this.columns;
      for (let c = 0; c < cols.length; c += 1) {
        const col = cols[c];
        if (col !== undefined) {
          col[index] = col[last] ?? 0;
        }
      }
      const stride = this.stride;
      if (stride > 0) {
        const dstBase = index * stride;
        const srcBase = last * stride;
        const strided = this.stridedColumns;
        for (let c = 0; c < strided.length; c += 1) {
          const col = strided[c];
          if (col !== undefined) {
            for (let k = 0; k < stride; k += 1) {
              col[dstBase + k] = col[srcBase + k] ?? 0;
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
    this.activeVoxels -= this.data.voxelCount[index] ?? 0;
    this.pool.swapRemove(index);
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
