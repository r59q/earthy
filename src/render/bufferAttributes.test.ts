import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  createDynamicAttribute,
  createDynamicInstancedAttribute,
  markAttributeUploadRange,
  updateChangedRange,
  uploadAttributeRange,
} from "./bufferAttributes.ts";

describe("bufferAttributes helpers", () => {
  it("creates DynamicDrawUsage BufferAttribute and InstancedBufferAttribute instances", () => {
    const floatBuf = new Float32Array(12);
    const posAttr = createDynamicAttribute(floatBuf, 3);
    expect(posAttr).toBeInstanceOf(THREE.BufferAttribute);
    expect(posAttr.array).toBe(floatBuf);
    expect(posAttr.itemSize).toBe(3);
    expect(posAttr.count).toBe(4);
    expect(posAttr.normalized).toBe(false);
    expect(posAttr.usage).toBe(THREE.DynamicDrawUsage);

    const normAttr = createDynamicAttribute(new Uint8Array(8), 4, true);
    expect(normAttr.normalized).toBe(true);
    expect(normAttr.usage).toBe(THREE.DynamicDrawUsage);

    const instBuf = new Float32Array(9);
    const colorAttr = createDynamicInstancedAttribute(instBuf, 3, false, 2);
    expect(colorAttr).toBeInstanceOf(THREE.InstancedBufferAttribute);
    expect(colorAttr.array).toBe(instBuf);
    expect(colorAttr.itemSize).toBe(3);
    expect(colorAttr.count).toBe(3);
    expect(colorAttr.meshPerAttribute).toBe(2);
    expect(colorAttr.usage).toBe(THREE.DynamicDrawUsage);
  });

  it("marks partial upload ranges, replaces stale ranges, and ignores non-positive counts", () => {
    const attr = createDynamicAttribute(new Float32Array(16), 4);
    attr.addUpdateRange(2, 4);
    const v0 = attr.version;

    markAttributeUploadRange(attr, 8);
    expect(attr.version).toBe(v0 + 1);
    expect(attr.updateRanges).toEqual([{ start: 0, count: 8 }]);

    markAttributeUploadRange(attr, 4, 6);
    expect(attr.version).toBe(v0 + 2);
    expect(attr.updateRanges).toEqual([{ start: 6, count: 4 }]);

    // Zero or negative counts do not bump version or clear/queue an empty upload.
    markAttributeUploadRange(attr, 0);
    markAttributeUploadRange(attr, -3);
    expect(attr.version).toBe(v0 + 2);
    expect(attr.updateRanges).toEqual([{ start: 6, count: 4 }]);
  });

  it("copies a slice into Float32 and Uint32 attributes and marks only the written range", () => {
    const floatAttr = createDynamicAttribute(new Float32Array(9).fill(-1), 3);
    const floatSrc = new Float32Array([1, 2, 3, 4, 5, 6, 99, 99, 99]);
    const fv0 = floatAttr.version;

    uploadAttributeRange(floatAttr, floatSrc, 6);
    expect(Array.from(floatAttr.array)).toEqual([1, 2, 3, 4, 5, 6, -1, -1, -1]);
    expect(floatAttr.updateRanges).toEqual([{ start: 0, count: 6 }]);
    expect(floatAttr.version).toBe(fv0 + 1);

    // Supports non-zero start offsets.
    uploadAttributeRange(floatAttr, new Float32Array([7, 8, 9]), 3, 6);
    expect(Array.from(floatAttr.array)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(floatAttr.updateRanges).toEqual([{ start: 6, count: 3 }]);
    expect(floatAttr.version).toBe(fv0 + 2);

    // Works identically for Uint32 index attributes.
    const indexAttr = createDynamicAttribute(new Uint32Array(6), 1);
    const indexSrc = new Uint32Array([0, 1, 2, 2, 3, 0]);
    uploadAttributeRange(indexAttr, indexSrc, 3);
    expect(Array.from(indexAttr.array)).toEqual([0, 1, 2, 0, 0, 0]);
    expect(indexAttr.updateRanges).toEqual([{ start: 0, count: 3 }]);

    // Zero count is a safe no-op.
    const iv = indexAttr.version;
    uploadAttributeRange(indexAttr, new Uint32Array([9, 9, 9]), 0);
    expect(Array.from(indexAttr.array)).toEqual([0, 1, 2, 0, 0, 0]);
    expect(indexAttr.version).toBe(iv);
  });
});

it("uploads only changed scalars and preserves pending changes on culled meshes", () => {
  const attr = createDynamicAttribute(new Float32Array(6), 3);
  const values = new Float32Array([1, 2, 3, 4, 5, 6]);
  updateChangedRange(attr, values, 6);
  attr.clearUpdateRanges();
  const version = attr.version;
  updateChangedRange(attr, values, 6);
  expect(attr.version).toBe(version);
  values[2] = 9;
  updateChangedRange(attr, values, 6);
  expect(attr.updateRanges).toEqual([{ start: 2, count: 1 }]);
  values[4] = 8;
  updateChangedRange(attr, values, 6);
  expect(attr.updateRanges).toEqual([{ start: 0, count: 6 }]);
  expect(attr.array).toEqual(values);
  updateChangedRange(attr, values, 3);
  expect(attr.updateRanges).toEqual([{ start: 0, count: 6 }]);
});
