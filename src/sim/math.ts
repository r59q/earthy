/**
 * Shared DOM-free scalar math helpers reused across simulation, rendering, and game modules.
 */

/** Clamp `value` into the inclusive range `[min, max]`. */
export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
