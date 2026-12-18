import { describe, expect, it } from "vitest";
import { VoxelChunkTracker } from "./voxelChunks.ts";

describe("VoxelChunkTracker", () => {
  it("marks boundary voxel neighbor chunks dirty and consumes them in a single pass", () => {
    const tracker = new VoxelChunkTracker(16, 16, 16, 8);
    expect(tracker.chunkCount).toBe(8);
    expect(tracker.dirtyChunkCount).toBe(0);

    // Voxel at (8, 8, 8) lies on the min boundary of chunk (1, 1, 1), touching 3 face neighbors.
    tracker.markDirtyForVoxel(8, 8, 8);
    expect(tracker.isChunkDirty(1, 1, 1)).toBe(true);
    expect(tracker.isChunkDirty(0, 1, 1)).toBe(true);
    expect(tracker.isChunkDirty(1, 0, 1)).toBe(true);
    expect(tracker.isChunkDirty(1, 1, 0)).toBe(true);
    expect(tracker.dirtyChunkCount).toBe(4);

    const visited: number[] = [];
    const consumed = tracker.consumeDirtyChunks((_cx, _cy, _cz, idx) => {
      visited.push(idx);
    });
    expect(consumed).toBe(4);
    expect(visited.length).toBe(4);
    expect(tracker.dirtyChunkCount).toBe(0);
  });

  it("double-buffers active chunk wakes across cellular steps and resets cleanly", () => {
    const tracker = new VoxelChunkTracker(16, 16, 16, 8);
    tracker.wakeCurrentForVoxel(2, 2, 2, 4);
    expect(tracker.isChunkActive(0, 0, 0)).toBe(true);
    expect(tracker.activeChunkCount).toBeGreaterThan(0);

    const initialActive = tracker.activeChunkCount;
    tracker.beginStep();
    tracker.wakeNextForVoxel(12, 12, 12, 1);
    tracker.finishCellularStep();

    expect(tracker.lastStepVisitedChunks).toBe(initialActive);
    expect(tracker.isChunkActive(0, 0, 0)).toBe(false);
    expect(tracker.isChunkActive(1, 1, 1)).toBe(true);

    tracker.resetActivity();
    expect(tracker.activeChunkCount).toBe(0);
    expect(tracker.lastStepVisitedChunks).toBe(0);
  });
});
