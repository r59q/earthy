import {
  MATERIALS,
  type MaterialId,
  type MaterialPhase,
  type MaterialSpec,
  type RgbColor,
} from "../sim/materials.ts";
import { clamp } from "../sim/math.ts";

const MAX_MATERIALS = 16;
const MAX_SHADES = 4;
const RGB_STRIDE = 3;

const EJECTA_SOLID_BASE_SCALE = 0.72;
const EJECTA_SOLID_SHADE_STEP = 0.045;
const EJECTA_POWDER_BASE_SCALE = 0.64;
const EJECTA_POWDER_SHADE_STEP = 0.03;
const EJECTA_LIQUID_BASE_SCALE = 0.58;
const EJECTA_LIQUID_SHADE_STEP = 0.03;
const DEFAULT_OPAQUE_ROUGHNESS = 0.91;

/**
 * Renderer-side physical surface roughness per material key (0 = mirror glossy, 1 = matte).
 * Kept strictly in `src/render/` so simulation specs remain renderer-agnostic.
 */
const MATERIAL_ROUGHNESS_BY_KEY: Readonly<Record<string, number>> = {
  grass: 0.94,
  earth: 0.92,
  sand: 0.88,
  stone: 0.83,
  clay: 0.8,
  snow: 0.82,
  packed_snow: 0.68,
  ice: 0.18,
  water: 0.08,
};

function roughnessForSpec(spec: MaterialSpec): number {
  const mapped = MATERIAL_ROUGHNESS_BY_KEY[spec.key];
  if (mapped !== undefined) {
    return mapped;
  }
  return spec.phase === "liquid" ? 0.08 : DEFAULT_OPAQUE_ROUGHNESS;
}

function ejectaScaleForPhase(phase: MaterialPhase, shade: number): number {
  if (phase === "liquid") {
    return EJECTA_LIQUID_BASE_SCALE + shade * EJECTA_LIQUID_SHADE_STEP;
  }
  if (phase === "powder") {
    return EJECTA_POWDER_BASE_SCALE + shade * EJECTA_POWDER_SHADE_STEP;
  }
  return EJECTA_SOLID_BASE_SCALE + shade * EJECTA_SOLID_SHADE_STEP;
}

/** Convert an 8-bit sRGB channel (0..255) to linear RGB (0..1) for physically based shading. */
export function srgbChannelToLinear(channel255: number): number {
  const s = clamp(channel255 / 255, 0, 1);
  if (s <= 0.04045) {
    return s / 12.92;
  }
  return ((s + 0.055) / 1.055) ** 2.4;
}

/**
 * Renderer-side material optical classification and linear-RGB palette LUT derived
 * strictly from `MATERIALS` in `src/sim/materials.ts` (keeping simulation specs GPU-free).
 */
export class MaterialRenderPalette {
  /** Packed linear RGB floats indexed by `((materialId << 2) | (shade & 3)) * 3`. */
  readonly linearRgbLut: Float32Array;
  /** Byte mask (`1` for opaque solid/powder voxels, `0` otherwise) for zero-overhead meshing lookups. */
  readonly opaqueMask: Uint8Array;
  /** Byte mask (`1` for translucent liquid voxels, `0` otherwise) for zero-overhead meshing lookups. */
  readonly liquidMask: Uint8Array;
  /** Compact material optical class (`0` = empty, `1` = opaque, `2` = liquid) indexed by `materialId`. */
  readonly classLut: Uint8Array;
  /** Per-material PBR surface roughness in `[0, 1]` indexed by `materialId`. */
  readonly roughnessLut: Float32Array;
  private readonly ejectaScaleLut: Float64Array;

  constructor(materials: Readonly<Record<number, MaterialSpec>> = MATERIALS) {
    this.linearRgbLut = new Float32Array(MAX_MATERIALS * MAX_SHADES * RGB_STRIDE);
    this.opaqueMask = new Uint8Array(MAX_MATERIALS);
    this.liquidMask = new Uint8Array(MAX_MATERIALS);
    this.classLut = new Uint8Array(MAX_MATERIALS);
    this.roughnessLut = new Float32Array(MAX_MATERIALS).fill(DEFAULT_OPAQUE_ROUGHNESS);
    this.ejectaScaleLut = new Float64Array(MAX_MATERIALS * MAX_SHADES);

    for (let id = 0; id < MAX_MATERIALS; id += 1) {
      for (let shade = 0; shade < MAX_SHADES; shade += 1) {
        this.ejectaScaleLut[(id << 2) | shade] = ejectaScaleForPhase("solid", shade);
      }
    }

    for (const spec of Object.values(materials)) {
      const id = spec.id;
      if (id >= MAX_MATERIALS) {
        continue;
      }

      if (spec.phase === "liquid") {
        this.liquidMask[id] = 1;
        this.classLut[id] = 2;
      } else if (spec.phase !== "empty") {
        this.opaqueMask[id] = 1;
        this.classLut[id] = 1;
      }
      this.roughnessLut[id] = roughnessForSpec(spec);

      const palette = spec.palette;
      const paletteLen = Math.max(1, palette.length);
      for (let shade = 0; shade < MAX_SHADES; shade += 1) {
        const rgb: RgbColor = palette[shade % paletteLen] ?? [0, 0, 0];
        const base = ((id << 2) | shade) * RGB_STRIDE;
        this.linearRgbLut[base] = srgbChannelToLinear(rgb[0]);
        this.linearRgbLut[base + 1] = srgbChannelToLinear(rgb[1]);
        this.linearRgbLut[base + 2] = srgbChannelToLinear(rgb[2]);
        this.ejectaScaleLut[(id << 2) | shade] = ejectaScaleForPhase(spec.phase, shade);
      }
    }
  }

  /** True for solid and powder voxels rendered in the opaque terrain pass. */
  isOpaque(material: number): boolean {
    return (this.opaqueMask[material] ?? 0) !== 0;
  }

  /** True for translucent liquid voxels rendered in the liquid pass. */
  isLiquid(material: number): boolean {
    return (this.liquidMask[material] ?? 0) !== 0;
  }

  /** Only opaque terrain blocks cast voxel ambient occlusion onto crevices and corners. */
  isAoOccluder(material: number): boolean {
    return (this.opaqueMask[material] ?? 0) !== 0;
  }

  /** Swap-remove-invariant visual ejecta scale derived from material phase and grain shade. */
  ejectaScale(material: MaterialId | number, shade: number): number {
    const s = shade & 3;
    return this.ejectaScaleLut[(material << 2) | s] ?? ejectaScaleForPhase("solid", s);
  }

  /** Return the base offset into `linearRgbLut` for `(material, shade)`. */
  colorOffset(material: MaterialId | number, shade: number): number {
    return ((material << 2) | (shade & 3)) * RGB_STRIDE;
  }

  /** Return the PBR surface roughness in `[0, 1]` for `material`. */
  roughnessOf(material: MaterialId | number): number {
    return this.roughnessLut[material] ?? DEFAULT_OPAQUE_ROUGHNESS;
  }
}

export const DEFAULT_MATERIAL_PALETTE = new MaterialRenderPalette();
