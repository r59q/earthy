import * as THREE from "three";

/**
 * Create a `THREE.BufferAttribute` backed by `array` and configured for frequent
 * GPU re-uploads (`THREE.DynamicDrawUsage`).
 */
export function createDynamicAttribute(
  array: THREE.TypedArray,
  itemSize: number,
  normalized = false,
): THREE.BufferAttribute {
  const attr = new THREE.BufferAttribute(array, itemSize, normalized);
  attr.setUsage(THREE.DynamicDrawUsage);
  return attr;
}

/**
 * Create a `THREE.InstancedBufferAttribute` backed by `array` and configured for
 * frequent GPU re-uploads (`THREE.DynamicDrawUsage`).
 */
export function createDynamicInstancedAttribute(
  array: THREE.TypedArray,
  itemSize: number,
  normalized = false,
  meshPerAttribute = 1,
): THREE.InstancedBufferAttribute {
  const attr = new THREE.InstancedBufferAttribute(array, itemSize, normalized, meshPerAttribute);
  attr.setUsage(THREE.DynamicDrawUsage);
  return attr;
}

/**
 * Mark the `[start, start + count)` scalar element range of `attr` for partial GPU
 * upload, replacing any previously queued ranges. No-ops when `count <= 0` so an
 * empty update range never triggers a full-buffer upload.
 */
export function markAttributeUploadRange(
  attr: THREE.BufferAttribute,
  count: number,
  start = 0,
): void {
  if (count <= 0) {
    return;
  }
  attr.clearUpdateRanges();
  attr.addUpdateRange(start, count);
  attr.needsUpdate = true;
}

/**
 * Copy `count` scalar elements from `source[0..count)` into `attr.array` starting at
 * `start` and mark `[start, start + count)` for partial GPU upload. No-ops when
 * `count <= 0`.
 */
export function uploadAttributeRange(
  attr: THREE.BufferAttribute,
  source: THREE.TypedArray,
  count: number,
  start = 0,
): void {
  if (count <= 0) {
    return;
  }
  attr.array.set(source.subarray(0, count), start);
  markAttributeUploadRange(attr, count, start);
}

/**
 * A local terrain edit often leaves most of an attribute intact. Trim both ends
 * after the previous upload has landed. A culled mesh can still have outstanding
 * writes. Keep the pending tail even if the latest edit shrinks the draw range.
 *
 * When `prevCount` is supplied and differs from `count` (e.g. a Surface Nets chunk
 * whose vertex/index count changed so subsequent indices shifted), skip the linear
 * diff scan and upload `[0..count)` directly.
 */
export function updateChangedRange(
  attr: THREE.BufferAttribute,
  source: THREE.TypedArray,
  count: number,
  prevCount?: number,
): void {
  if (count <= 0) return;
  const current = attr.array;
  if (attr.version === 0 || attr.updateRanges.length > 0) {
    current.set(source.subarray(0, count));
    let end = count;
    for (const range of attr.updateRanges) end = Math.max(end, range.start + range.count);
    markAttributeUploadRange(attr, end);
    return;
  }
  if (prevCount !== undefined && prevCount !== count) {
    uploadAttributeRange(attr, source, count, 0);
    return;
  }
  let start = 0;
  while (start < count && current[start] === source[start]) start++;
  if (start === count) return;
  let end = count;
  while (end > start && current[end - 1] === source[end - 1]) end--;
  current.set(source.subarray(start, end), start);
  markAttributeUploadRange(attr, end - start, start);
}
