import type { Boulder } from "../sim/boulder.ts";
import type { RgbColor } from "../sim/materials.ts";

const ROCK_COLORS: readonly RgbColor[] = [
  [46, 51, 63],
  [65, 73, 89],
  [88, 98, 116],
  [112, 124, 140],
  [144, 156, 169],
  [185, 193, 199],
  [228, 226, 213],
];

// One pixel per cell at the default radius. Dots leave the terrain visible.
const ROCK = [
  ".......66665........",
  ".....6777765555.....",
  "...66766555555543...",
  "..6766655554455443..",
  "..6655545544345443..",
  ".565554455432444443.",
  ".565544455543444443.",
  ".5655434555443334432",
  "45554334555444333332",
  "45544344555444433332",
  "45443444455444333332",
  "34434444444443333222",
  "34434444444433332221",
  ".344444333343322221.",
  ".334433333333222221.",
  "..2333333333222221..",
  "..223333332222221...",
  "...12222222222111...",
  ".....1122222111.....",
  ".......111111.......",
];

export class BoulderSprite {
  private readonly pixels: Uint32Array;

  constructor(pack: (color: RgbColor) => number) {
    const palette = [0, ...ROCK_COLORS.map(pack)];
    this.pixels = Uint32Array.from(ROCK.join(""), (shade) => palette[Number(shade)] ?? 0);
  }

  draw(target: Uint32Array, width: number, height: number, rock: Boulder): void {
    const size = rock.radius * 2;
    const left = Math.round(rock.x - rock.radius);
    const top = Math.round(rock.y - rock.radius);
    const scale = ROCK.length / size;
    for (let y = Math.max(0, top); y < Math.min(height, top + size); y += 1) {
      const row = Math.floor((y - top + 0.5) * scale) * ROCK.length;
      for (let x = Math.max(0, left); x < Math.min(width, left + size); x += 1) {
        const color = this.pixels[row + Math.floor((x - left + 0.5) * scale)];
        if (color) target[y * width + x] = color;
      }
    }
  }
}
