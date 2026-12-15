import { MATERIALS, type MaterialId, type RgbColor } from "../sim/materials.ts";
import type { ParticleWorld } from "../sim/world.ts";
import { BoulderSprite } from "./boulderSprite.ts";

export interface WorldRenderer {
  render(world: ParticleWorld): void;
}

const MAX_SHADES = 4;
const MAX_MATERIALS = 16;

function isLittleEndian(): boolean {
  const probe = new Uint32Array([0x0a0b0c0d]);
  const bytes = new Uint8Array(probe.buffer);
  return bytes[0] === 0x0d;
}

function packRgba(color: RgbColor, littleEndian: boolean): number {
  const [r, g, b] = color;
  if (littleEndian) {
    return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
  }
  return ((r << 24) | (g << 16) | (b << 8) | 255) >>> 0;
}

/**
 * Fast pixel-buffer Canvas2D renderer backed by a precomputed packed color LUT.
 * Kept behind the WorldRenderer interface so WebGL2/WebGPU renderers can drop in later.
 */
export class CanvasWorldRenderer implements WorldRenderer {
  private readonly ctx: CanvasRenderingContext2D;
  private readonly imageData: ImageData;
  private readonly pixels32: Uint32Array;
  private readonly colorLut: Uint32Array;
  private readonly boulder: BoulderSprite;

  constructor(canvas: HTMLCanvasElement, width: number, height: number) {
    canvas.width = width;
    canvas.height = height;

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) {
      throw new Error("Could not acquire 2D canvas rendering context");
    }

    ctx.imageSmoothingEnabled = false;
    this.ctx = ctx;
    this.imageData = ctx.createImageData(width, height);
    this.pixels32 = new Uint32Array(this.imageData.data.buffer);
    const littleEndian = isLittleEndian();
    this.colorLut = this.buildColorLut(littleEndian);
    this.boulder = new BoulderSprite((color) => packRgba(color, littleEndian));
  }

  render(world: ParticleWorld): void {
    const { cells, shades } = world;
    const { pixels32, colorLut } = this;
    const count = cells.length;

    for (let i = 0; i < count; i += 1) {
      const material = cells[i] ?? 0;
      const shade = shades[i] ?? 0;
      pixels32[i] = colorLut[(material << 2) | (shade & 3)] ?? 0;
    }

    const rock = world.boulder;
    if (rock && rock.state !== "exited") {
      this.boulder.draw(pixels32, world.width, world.height, rock);
    }

    const { ejectaCount, ejectaX, ejectaY, ejectaMaterial, ejectaShade } = world;
    const width = world.width;
    const height = world.height;
    for (let i = 0; i < ejectaCount; i += 1) {
      const ex = Math.floor(ejectaX[i] ?? -1);
      const ey = Math.floor(ejectaY[i] ?? -1);
      if (ex >= 0 && ex < width && ey >= 0 && ey < height) {
        const material = ejectaMaterial[i] ?? 0;
        const shade = ejectaShade[i] ?? 0;
        pixels32[ey * width + ex] = colorLut[(material << 2) | (shade & 3)] ?? 0;
      }
    }

    this.ctx.putImageData(this.imageData, 0, 0);
  }

  private buildColorLut(littleEndian: boolean): Uint32Array {
    const lut = new Uint32Array(MAX_MATERIALS * MAX_SHADES);

    for (const spec of Object.values(MATERIALS)) {
      const id: MaterialId = spec.id;
      for (let shade = 0; shade < MAX_SHADES; shade += 1) {
        const color = spec.palette[shade % spec.palette.length] ?? ([0, 0, 0] as const);
        lut[(id << 2) | shade] = packRgba(color, littleEndian);
      }
    }

    return lut;
  }
}
