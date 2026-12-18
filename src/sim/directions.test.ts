import { describe, expect, it } from "vitest";
import {
  buildOffsetPermutations,
  CARDINAL_PERMS,
  DIAGONAL_PERMS,
  PERM_INDICES,
} from "./directions.ts";

describe("directions permutation tables", () => {
  it("contains all 24 distinct permutations of indices 0..3", () => {
    expect(PERM_INDICES).toHaveLength(24);

    const seen = new Set<string>();
    for (const perm of PERM_INDICES) {
      expect(perm).toHaveLength(4);
      expect([...perm].sort((a, b) => a - b)).toEqual([0, 1, 2, 3]);
      seen.add(perm.join(","));
    }

    expect(seen.size).toBe(24);
  });

  it("packs all 24 unique permutations for cardinal offsets", () => {
    expect(CARDINAL_PERMS).toBeInstanceOf(Int8Array);
    expect(CARDINAL_PERMS.length).toBe(PERM_INDICES.length * 8);

    const expectedOffsets = new Set(["1,0", "-1,0", "0,1", "0,-1"]);
    const seenPerms = new Set<string>();

    for (let i = 0; i < PERM_INDICES.length; i += 1) {
      const base = i * 8;
      const pairs: string[] = [];
      for (let k = 0; k < 8; k += 2) {
        pairs.push(`${CARDINAL_PERMS[base + k]},${CARDINAL_PERMS[base + k + 1]}`);
      }
      expect(new Set(pairs)).toEqual(expectedOffsets);
      seenPerms.add(pairs.join("|"));
    }

    expect(seenPerms.size).toBe(24);
  });

  it("packs all 24 unique permutations for diagonal offsets", () => {
    expect(DIAGONAL_PERMS).toBeInstanceOf(Int8Array);
    expect(DIAGONAL_PERMS.length).toBe(PERM_INDICES.length * 8);

    const expectedOffsets = new Set(["1,1", "-1,1", "1,-1", "-1,-1"]);
    const seenPerms = new Set<string>();

    for (let i = 0; i < PERM_INDICES.length; i += 1) {
      const base = i * 8;
      const pairs: string[] = [];
      for (let k = 0; k < 8; k += 2) {
        pairs.push(`${DIAGONAL_PERMS[base + k]},${DIAGONAL_PERMS[base + k + 1]}`);
      }
      expect(new Set(pairs)).toEqual(expectedOffsets);
      seenPerms.add(pairs.join("|"));
    }

    expect(seenPerms.size).toBe(24);
  });

  it("builds custom packed offset tables matching PERM_INDICES order", () => {
    const customOffsets = [
      [2, 0],
      [-2, 0],
      [0, 3],
      [0, -3],
    ] as const;
    const table = buildOffsetPermutations(customOffsets);

    expect(table.length).toBe(PERM_INDICES.length * 8);
    // First permutation is [0, 1, 2, 3]
    expect(Array.from(table.subarray(0, 8))).toEqual([2, 0, -2, 0, 0, 3, 0, -3]);
    // Last permutation is [3, 2, 1, 0]
    expect(Array.from(table.subarray(23 * 8, 24 * 8))).toEqual([0, -3, 0, 3, -2, 0, 2, 0]);
  });
});
