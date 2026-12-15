export const MaterialId = {
  Empty: 0,
  Sand: 1,
  Water: 2,
  Stone: 3,
  Clay: 4,
  Earth: 5,
  Grass: 6,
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
  /** Resistance to boulder penetration and impact excavation (0 = open, 1 = unyielding). */
  readonly hardness: number;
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
    hardness: 0,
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
    hardness: 0.15,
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
    hardness: 0.02,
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
    hardness: 0.98,
    swatch: "#707a85",
    palette: [
      [109, 118, 128],
      [97, 106, 115],
      [120, 130, 140],
      [87, 96, 105],
    ],
  },
  [MaterialId.Clay]: {
    id: MaterialId.Clay,
    key: "clay",
    label: "Clay",
    shortcut: "",
    phase: "solid",
    density: 2.0,
    hardness: 0.78,
    swatch: "#a65f4c",
    palette: [
      [166, 95, 76],
      [155, 86, 69],
      [177, 105, 84],
      [161, 91, 73],
    ],
  },
  [MaterialId.Earth]: {
    id: MaterialId.Earth,
    key: "earth",
    label: "Earth",
    shortcut: "",
    phase: "solid",
    density: 1.8,
    hardness: 0.42,
    swatch: "#765333",
    palette: [
      [118, 83, 51],
      [108, 75, 46],
      [128, 92, 57],
      [113, 79, 48],
    ],
  },
  [MaterialId.Grass]: {
    id: MaterialId.Grass,
    key: "grass",
    label: "Grass",
    shortcut: "",
    phase: "solid",
    density: 1.5,
    hardness: 0.22,
    swatch: "#648d46",
    palette: [
      [100, 141, 70],
      [90, 130, 62],
      [111, 152, 78],
      [96, 136, 66],
    ],
  },
};

export const BRUSH_MATERIALS: readonly MaterialSpec[] = [
  MATERIALS[MaterialId.Sand],
  MATERIALS[MaterialId.Water],
  MATERIALS[MaterialId.Stone],
  MATERIALS[MaterialId.Empty],
];
