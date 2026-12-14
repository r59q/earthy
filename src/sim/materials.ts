export const MaterialId = {
  Empty: 0,
  Sand: 1,
  Water: 2,
  Stone: 3,
} as const;

export type MaterialId = (typeof MaterialId)[keyof typeof MaterialId];

export type MaterialPhase = "empty" | "powder" | "liquid" | "solid";

export type RgbColor = readonly [r: number, g: number, b: number];

export interface MaterialSpec {
  readonly id: MaterialId;
  readonly key: string;
  readonly label: string;
  readonly shortcut: string;
  readonly phase: MaterialPhase;
  /** Relative density used for buoyancy/displacement between mobile phases. */
  readonly density: number;
  /** Representative hex color for UI swatches. */
  readonly swatch: string;
  /** Subtle per-grain shade variants rendered on the simulation grid. */
  readonly palette: readonly RgbColor[];
}

export const MATERIALS: Readonly<Record<MaterialId, MaterialSpec>> = {
  [MaterialId.Empty]: {
    id: MaterialId.Empty,
    key: "erase",
    label: "Erase",
    shortcut: "4",
    phase: "empty",
    density: 0,
    swatch: "#15191e",
    palette: [[17, 20, 24]],
  },
  [MaterialId.Sand]: {
    id: MaterialId.Sand,
    key: "sand",
    label: "Sand",
    shortcut: "1",
    phase: "powder",
    density: 1.6,
    swatch: "#dfb469",
    palette: [
      [226, 184, 113],
      [216, 170, 98],
      [232, 196, 129],
      [207, 160, 87],
    ],
  },
  [MaterialId.Water]: {
    id: MaterialId.Water,
    key: "water",
    label: "Water",
    shortcut: "2",
    phase: "liquid",
    density: 1.0,
    swatch: "#3ea9c9",
    palette: [
      [62, 169, 201],
      [53, 156, 188],
      [75, 180, 211],
    ],
  },
  [MaterialId.Stone]: {
    id: MaterialId.Stone,
    key: "stone",
    label: "Stone",
    shortcut: "3",
    phase: "solid",
    density: 2.7,
    swatch: "#707a85",
    palette: [
      [109, 118, 128],
      [97, 106, 115],
      [120, 130, 140],
      [87, 96, 105],
    ],
  },
};

export const BRUSH_MATERIALS: readonly MaterialSpec[] = [
  MATERIALS[MaterialId.Sand],
  MATERIALS[MaterialId.Water],
  MATERIALS[MaterialId.Stone],
  MATERIALS[MaterialId.Empty],
];
