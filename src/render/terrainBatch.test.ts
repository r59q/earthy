import { Scene } from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { MaterialId } from "../sim/materials.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import {
  type MeshLayer,
  type TerrainBatch,
  TerrainBatchMesher,
  type TerrainResult,
  TerrainSnapshot,
} from "./terrainBatch.ts";
import { VoxelChunkGpuStore } from "./voxelChunkGpuStore.ts";
import { ChunkMeshScratch, meshVoxelChunk } from "./voxelMesher.ts";

function expectMatch(actual: MeshLayer | null | undefined, expected: MeshLayer) {
  if (expected.indexCount === 0) {
    expect(actual).toBeNull();
    return;
  }
  expect(actual?.vertexCount).toBe(expected.vertexCount);
  expect(actual?.indices).toEqual(expected.indices.subarray(0, expected.indexCount));
  for (const [key, size] of [
    ["positions", 3],
    ["normals", 3],
    ["colors", 3],
    ["terrainMeta", 4],
    ["roughness", 1],
    ["uvs", 2],
  ] as const) {
    expect(actual?.[key]).toEqual(expected[key]?.subarray(0, expected.vertexCount * size) ?? null);
  }
}

describe("terrain batch snapshots", () => {
  it.each(["smooth", "blocky"] as const)(
    "matches %s meshes for dense, uniform and empty neighbors, seams and water",
    (style) => {
      const world = new VoxelWorld(72, 40, 68, 124, 32);
      world.fillUniformChunk(0, 0, 0, MaterialId.Stone);
      for (let x = 28; x < 37; x++) {
        for (let z = 29; z < 35; z++) {
          world.set(x, 32, z, (x + z) % 2 === 0 ? MaterialId.Sand : MaterialId.Earth);
          world.set(x, 33, z, MaterialId.Water);
        }
      }
      const chunks = [
        world.chunkIndexOf(0, 1, 0),
        world.chunkIndexOf(1, 1, 0),
        world.chunkIndexOf(1, 1, 1),
        world.chunkIndexOf(2, 1, 2),
      ];
      const snapshot = new TerrainSnapshot(world);
      const batch = snapshot.capture(world, chunks, style, []);
      const mesher = new TerrainBatchMesher(batch);
      const result = mesher.mesh(batch);
      const scratch = new ChunkMeshScratch(32);
      const mesh = style === "smooth" ? meshSmoothVoxelChunk : meshVoxelChunk;
      for (const [j, i] of chunks.entries()) {
        mesh(world, i % 3, 1, Math.floor(i / 3) % 3, scratch, DEFAULT_MATERIAL_PALETTE, {
          cullBottomBoundary: true,
          greedy: true,
        });
        expectMatch(result.layers[2 * j], scratch.opaque);
        expectMatch(result.layers[2 * j + 1], scratch.water);
      }
      snapshot.recycle(result.data);
      world.clear();
      const empty = snapshot.capture(world, chunks, style, []);
      expect(empty.data.buffer).toBe(result.data.buffer);
      expect(mesher.mesh(empty).layers).toEqual(new Array(8).fill(null));
    },
  );
});

class TestWorker {
  static current: TestWorker;
  onmessage?: (event: { data: TerrainResult }) => void;
  onerror?: () => void;
  terminate = vi.fn();
  tasks: TerrainBatch[] = [];
  constructor() {
    TestWorker.current = this;
  }
  postMessage(batch: TerrainBatch, transfer: ArrayBuffer[]) {
    this.tasks.push(structuredClone(batch, { transfer }));
  }
  finish() {
    const task = this.tasks.shift();
    if (!task) throw Error("No pending terrain task");
    this.onmessage?.({ data: new TerrainBatchMesher(task).mesh(task) });
  }
}

describe("vehicle terrain updates", () => {
  afterEach(() => vi.unstubAllGlobals());

  function setup() {
    vi.stubGlobal("Worker", TestWorker);
    const world = new VoxelWorld(128, 32, 32, 123, 32);
    const store = new VoxelChunkGpuStore(new Scene(), DEFAULT_MATERIAL_PALETTE);
    store.sync(world, 0);
    const worker = TestWorker.current;
    world.set(31, 4, 4, MaterialId.Earth);
    store.sync(world, 1);
    return { world, store, worker };
  }

  it("keeps adjacent chunks together and coalesces new edits while a batch is running", () => {
    const { world, store, worker } = setup();
    expect(worker.tasks[0]?.chunks).toEqual([0, 1]);
    expect(store.lastRebuiltChunks).toBe(0);
    expect(store.activeOpaqueChunks).toBe(0);
    world.set(31, 4, 4, MaterialId.Empty);
    world.set(32, 4, 4, MaterialId.Sand);
    store.sync(world, 2);
    world.set(32, 4, 4, MaterialId.Empty);
    store.sync(world, 3);
    expect(worker.tasks.length).toBe(1);
    worker.finish();
    store.sync(world, 4);
    expect(store.lastRebuiltChunks).toBe(2);
    expect(store.activeOpaqueChunks).toBe(1);
    expect(worker.tasks.length).toBe(1);
    worker.finish();
    store.sync(world, 5);
    expect(store.activeOpaqueChunks).toBe(0);
    expect(worker.tasks.length).toBe(0);
    store.dispose();
    expect(worker.terminate).toHaveBeenCalledOnce();
  });

  it("retries lost work and merges new edits on worker failure", () => {
    const { world, store, worker } = setup();
    world.set(100, 4, 4, MaterialId.Stone);
    worker.onerror?.();
    store.sync(world, 2);
    expect(worker.terminate).toHaveBeenCalledOnce();
    expect(store.activeOpaqueChunks).toBe(2);
    expect(store.lastRebuiltChunks).toBe(3);
    store.dispose();
  });

  it("discards stale results when the world resets or the style changes", () => {
    const { world, store, worker } = setup();
    world.clear();
    store.sync(world, 2);
    expect(worker.terminate).toHaveBeenCalledOnce();
    worker.finish();
    store.sync(world, 3);
    expect(store.activeOpaqueChunks).toBe(0);
    const second = TestWorker.current;
    store.setTerrainStyle("blocky");
    expect(second.terminate).toHaveBeenCalledOnce();
    store.dispose();
  });
});

it("drains deferred work even when the focus chunk keeps changing at zero distance", () => {
  const store = new VoxelChunkGpuStore(new Scene(), DEFAULT_MATERIAL_PALETTE);
  const world = new VoxelWorld(32, 8, 8, 123, 8);
  store.sync(world, 0);
  world.set(28, 4, 4, MaterialId.Stone);
  for (let frame = 1; frame <= 7; frame++) {
    world.set(4, 4, 4, frame % 2 ? MaterialId.Stone : MaterialId.Sand);
    store.sync(world, frame, { maxRebuilds: 1, focusX: 4, focusY: 4, focusZ: 4 });
    expect(store.lastRebuiltChunks).toBe(1);
  }
  expect(store.activeOpaqueChunks).toBe(2);
  store.dispose();
});
