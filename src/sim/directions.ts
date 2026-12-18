/**
 * Precomputed 4-direction horizontal (XZ) offset permutation tables for unbiased,
 * zero-allocation neighbor iteration across 3D voxel simulation modules.
 */

/** All 4! = 24 index permutations of four horizontal directions. */
export const PERM_INDICES: readonly (readonly [number, number, number, number])[] = [
  [0, 1, 2, 3],
  [0, 1, 3, 2],
  [0, 2, 1, 3],
  [0, 2, 3, 1],
  [0, 3, 1, 2],
  [0, 3, 2, 1],
  [1, 0, 2, 3],
  [1, 0, 3, 2],
  [1, 2, 0, 3],
  [1, 2, 3, 0],
  [1, 3, 0, 2],
  [1, 3, 2, 0],
  [2, 0, 1, 3],
  [2, 0, 3, 1],
  [2, 1, 0, 3],
  [2, 1, 3, 0],
  [2, 3, 0, 1],
  [2, 3, 1, 0],
  [3, 0, 1, 2],
  [3, 0, 2, 1],
  [3, 1, 0, 2],
  [3, 1, 2, 0],
  [3, 2, 0, 1],
  [3, 2, 1, 0],
];

/**
 * Pack all 24 permutations of four `(dx, dz)` offsets into a flat `Int8Array`
 * of length `PERM_INDICES.length * 8` (8 bytes per permutation: 4 `(dx, dz)` pairs).
 */
export function buildOffsetPermutations(
  offsets: readonly (readonly [dx: number, dz: number])[],
): Int8Array {
  const table = new Int8Array(PERM_INDICES.length * 8);
  let cursor = 0;
  for (const perm of PERM_INDICES) {
    for (const dirIndex of perm) {
      const offset = offsets[dirIndex];
      table[cursor++] = offset?.[0] ?? 0;
      table[cursor++] = offset?.[1] ?? 0;
    }
  }
  return table;
}

/** Packed `(dx, dz)` permutations for the four cardinal horizontal offsets (`±X`, `±Z`). */
export const CARDINAL_PERMS = buildOffsetPermutations([
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
]);

/** Packed `(dx, dz)` permutations for the four diagonal horizontal offsets (`±X, ±Z`). */
export const DIAGONAL_PERMS = buildOffsetPermutations([
  [1, 1],
  [-1, 1],
  [1, -1],
  [-1, -1],
]);
