export const MaterialId = {
  Empty: 0,
  Sand: 1,
  Water: 2,
  Stone: 3,
  Clay: 4,
  Earth: 5,
  Grass: 6,
  Snow: 7,
  PackedSnow: 8,
  Ice: 9,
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
  /** Probability [0..1] that excavated voxels group into tumbling multi-voxel clods. */
  readonly clodCohesion: number;
  /** Probability [0..1] that settled solid debris slumps down a supported 3D slope. */
  readonly slumpChance: number;
  /** Relative tire traction/grip factor used for vehicle drive and braking (0 = none, 1 = full). */
  readonly tireGrip: number;
  /** Next denser material produced when this material is compacted, if compactable. */
  readonly compactsTo?: MaterialId;
  /**
   * Relative compaction resistance [0..1] (0 = effortless, 1 = uncompactable).
   * Controls how much tire pressure or impact shock is needed to advance a stage.
   */
  readonly compactionResistance?: number;
  /**
   * Minimum overlying solid/powder column height (in voxels) required for gravity-driven
   * self-compaction during cellular settling (omit when a material does not self-compact).
   */
  readonly overburdenDepth?: number;
  /** Representative hex color for UI swatches. */
  readonly swatch: string;
  /** Subtle per-grain shade variants rendered on the simulation grid. */
  readonly palette: readonly RgbColor[];
}

/** Hardness threshold at or above which solid bedrock resists excavation and overhang collapse. */
export const UNYIELDING_HARDNESS = 0.95;

export const MATERIALS: Readonly<Record<MaterialId, MaterialSpec>> = {
  [MaterialId.Empty]: {
    id: MaterialId.Empty,
    key: "erase",
    label: "Erase",
    shortcut: "5",
    phase: "empty",
    density: 0,
    hardness: 0,
    clodCohesion: 0,
    slumpChance: 0,
    tireGrip: 0,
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
    hardness: 0.06,
    clodCohesion: 0.04,
    slumpChance: 0,
    tireGrip: 0.46,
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
    clodCohesion: 0,
    slumpChance: 0,
    tireGrip: 0,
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
    clodCohesion: 0.78,
    slumpChance: 0.62,
    tireGrip: 1,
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
    clodCohesion: 0.84,
    slumpChance: 0.48,
    tireGrip: 0.85,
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
    clodCohesion: 0.74,
    slumpChance: 0.68,
    tireGrip: 0.7,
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
    clodCohesion: 0.66,
    slumpChance: 0.74,
    tireGrip: 0.75,
    swatch: "#648d46",
    palette: [
      [100, 141, 70],
      [90, 130, 62],
      [111, 152, 78],
      [96, 136, 66],
    ],
  },
  [MaterialId.Snow]: {
    id: MaterialId.Snow,
    key: "snow",
    label: "Snow",
    shortcut: "4",
    phase: "powder",
    density: 0.65,
    hardness: 0.08,
    clodCohesion: 0.24,
    slumpChance: 0,
    tireGrip: 0.42,
    compactsTo: MaterialId.PackedSnow,
    compactionResistance: 0.22,
    overburdenDepth: 5,
    swatch: "#eef4fa",
    palette: [
      [244, 248, 253],
      [235, 242, 249],
      [248, 251, 255],
      [229, 237, 246],
    ],
  },
  [MaterialId.PackedSnow]: {
    id: MaterialId.PackedSnow,
    key: "packed_snow",
    label: "Dense Snow",
    shortcut: "",
    phase: "solid",
    density: 1.3,
    hardness: 0.4,
    clodCohesion: 0.76,
    slumpChance: 0.66,
    tireGrip: 0.64,
    compactsTo: MaterialId.Ice,
    compactionResistance: 0.72,
    overburdenDepth: 11,
    swatch: "#c7d9ea",
    palette: [
      [202, 219, 235],
      [191, 210, 228],
      [212, 226, 240],
      [184, 204, 223],
    ],
  },
  [MaterialId.Ice]: {
    id: MaterialId.Ice,
    key: "ice",
    label: "Ice",
    shortcut: "",
    phase: "solid",
    density: 1.45,
    hardness: 0.86,
    clodCohesion: 0.82,
    slumpChance: 0.35,
    tireGrip: 0.22,
    swatch: "#8fc4e0",
    palette: [
      [144, 198, 226],
      [131, 187, 217],
      [158, 209, 234],
      [122, 179, 211],
    ],
  },
};

const BUILTIN_MATERIAL_COUNT = Math.max(...Object.values(MaterialId)) + 1;
const NO_COMPACTION = 255;

const LUT_MOBILE = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const LUT_LIQUID = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const LUT_SOLID = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const LUT_LOOSE_POWDER = new Uint8Array(BUILTIN_MATERIAL_COUNT);
const LUT_COMPACTS_TO = new Uint8Array(BUILTIN_MATERIAL_COUNT).fill(NO_COMPACTION);

for (const id of Object.values(MaterialId)) {
  const spec = MATERIALS[id];
  if (spec.phase === "powder" || spec.phase === "liquid") {
    LUT_MOBILE[id] = 1;
  }
  if (spec.phase === "liquid") {
    LUT_LIQUID[id] = 1;
  }
  if (spec.phase === "solid") {
    LUT_SOLID[id] = 1;
  }
  if (spec.phase === "powder" && spec.compactsTo === undefined) {
    LUT_LOOSE_POWDER[id] = 1;
  }
  if (spec.compactsTo !== undefined) {
    LUT_COMPACTS_TO[id] = spec.compactsTo;
  }
}

/** True for materials driven by cellular powder or liquid motion. */
export function isMobileMaterial(material: MaterialId): boolean {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    return LUT_MOBILE[material] !== 0;
  }
  const spec = MATERIALS[material];
  return spec !== undefined && (spec.phase === "powder" || spec.phase === "liquid");
}

/** True for liquid-phase materials (e.g. Water). */
export function isLiquidMaterial(material: MaterialId): boolean {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    return LUT_LIQUID[material] !== 0;
  }
  return MATERIALS[material]?.phase === "liquid";
}

/** True for immobile solid-phase materials (e.g. Stone, Clay, Earth, Grass, PackedSnow, Ice). */
export function isSolidMaterial(material: MaterialId): boolean {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    return LUT_SOLID[material] !== 0;
  }
  return MATERIALS[material]?.phase === "solid";
}

/** True for non-compactable granular powder (e.g. dry Sand) that yields and flows under wheel weight. */
export function isLoosePowder(material: MaterialId): boolean {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    return LUT_LOOSE_POWDER[material] !== 0;
  }
  const spec = MATERIALS[material];
  return spec !== undefined && spec.phase === "powder" && spec.compactsTo === undefined;
}

/** True for materials that can transition into a denser compacted stage. */
export function isCompactableMaterial(material: MaterialId): boolean {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    return LUT_COMPACTS_TO[material] !== NO_COMPACTION;
  }
  return MATERIALS[material]?.compactsTo !== undefined;
}

/** Return the next denser material stage when compactable, or `null` otherwise. */
export function getCompactedMaterial(material: MaterialId): MaterialId | null {
  if (material >>> 0 < BUILTIN_MATERIAL_COUNT) {
    const next = LUT_COMPACTS_TO[material] ?? NO_COMPACTION;
    return next === NO_COMPACTION ? null : (next as MaterialId);
  }
  return MATERIALS[material]?.compactsTo ?? null;
}

export const BRUSH_MATERIALS: readonly MaterialSpec[] = [
  MATERIALS[MaterialId.Sand],
  MATERIALS[MaterialId.Water],
  MATERIALS[MaterialId.Stone],
  MATERIALS[MaterialId.Snow],
  MATERIALS[MaterialId.Empty],
];
