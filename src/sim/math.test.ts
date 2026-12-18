import { describe, expect, it } from "vitest";
import { clamp } from "./math.ts";

describe("clamp", () => {
  it("returns values already inside [min, max] unchanged", () => {
    expect(clamp(0.5, 0, 1)).toBe(0.5);
    expect(clamp(0, 0, 1)).toBe(0);
    expect(clamp(1, 0, 1)).toBe(1);
    expect(clamp(-3, -10, -1)).toBe(-3);
  });

  it("clamps values below min to min and above max to max", () => {
    expect(clamp(-5, 0, 10)).toBe(0);
    expect(clamp(42, 0, 10)).toBe(10);
    expect(clamp(Number.NEGATIVE_INFINITY, -1, 1)).toBe(-1);
    expect(clamp(Number.POSITIVE_INFINITY, -1, 1)).toBe(1);
  });

  it("handles degenerate equal bounds cleanly", () => {
    expect(clamp(-2, 4, 4)).toBe(4);
    expect(clamp(9, 4, 4)).toBe(4);
  });

  it("propagates NaN like Math.max(min, Math.min(max, value))", () => {
    expect(Number.isNaN(clamp(Number.NaN, 0, 1))).toBe(true);
  });
});
