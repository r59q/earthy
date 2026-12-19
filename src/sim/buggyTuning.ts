import { clamp } from "./math.ts";

/** Shared limits for simulation inputs and the live tuning controls. */
export const BUGGY_RANGES = {
  horsepower: { min: 60, max: 240, step: 5, initial: 120 },
  friction: { min: 0.4, max: 1.6, step: 0.05, initial: 1 },
  differential: { min: 0, max: 1, step: 0.05, initial: 0.65 },
} as const;

export type BuggySetting = keyof typeof BUGGY_RANGES;

export class BuggyTuning {
  horsepower: number = BUGGY_RANGES.horsepower.initial;
  friction: number = BUGGY_RANGES.friction.initial;
  differential: number = BUGGY_RANGES.differential.initial;

  set(key: BuggySetting, value: number): void {
    const { min, max, initial } = BUGGY_RANGES[key];
    this[key] = Number.isFinite(value) ? clamp(value, min, max) : initial;
  }
}
