import { MATERIALS, type MaterialId, type RgbColor } from "../sim/materials.ts";

const MAX_MATERIALS = 16;
const MAX_SHADES = 4;
const RGB_STRIDE = 3;

/** Convert an 8-bit sRGB channel (0..255) to linear RGB (0..1) for physically based shading. */
export function srgbChannelToLinear(channel255: number): number {
  const s = Math.max(0, Math.min(1, channel255 / 255));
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
  private readonly opaqueMask: Uint8Array;
  private readonly liquidMask: Uint8Array;

  constructor() {
    this.linearRgbLut = new Float32Array(MAX_MATERIALS * MAX_SHADES * RGB_STRIDE);
    this.opaqueMask = new Uint8Array(MAX_MATERIALS);
    this.liquidMask = new Uint8Array(MAX_MATERIALS);

    for (const spec of Object.values(MATERIALS)) {
      const id = spec.id;
      if (id >= MAX_MATERIALS) {
        continue;
      }

      if (spec.phase === "liquid") {
        this.liquidMask[id] = 1;
      } else if (spec.phase !== "empty") {
        this.opaqueMask[id] = 1;
      }

      const palette = spec.palette;
      const paletteLen = Math.max(1, palette.length);
      for (let shade = 0; shade < MAX_SHADES; shade += 1) {
        const rgb: RgbColor = palette[shade % paletteLen] ?? [0, 0, 0];
        const base = ((id << 2) | shade) * RGB_STRIDE;
        this.linearRgbLut[base] = srgbChannelToLinear(rgb[0]);
        this.linearRgbLut[base + 1] = srgbChannelToLinear(rgb[1]);
        this.linearRgbLut[base + 2] = srgbChannelToLinear(rgb[2]);
      }
    }
  }

  /** True for solid and powder voxels rendered in the opaque terrain pass. */
  isOpaque(material: number): boolean {
    return (this.opaqueMask[material] ?? 0) !== 0;
  }

  /** True for translucent liquid voxels (`Water`) rendered in the water pass. */
  isLiquid(material: number): boolean {
    return (this.liquidMask[material] ?? 0) !== 0;
  }

  /** Only opaque terrain blocks cast voxel ambient occlusion onto crevices and corners. */
  isAoOccluder(material: number): boolean {
    return (this.opaqueMask[material] ?? 0) !== 0;
  }

  /** Return the base offset into `linearRgbLut` for `(material, shade)`. */
  colorOffset(material: MaterialId | number, shade: number): number {
    return ((material << 2) | (shade & 3)) * RGB_STRIDE;
  }
}

export const DEFAULT_MATERIAL_PALETTE = new MaterialRenderPalette();
