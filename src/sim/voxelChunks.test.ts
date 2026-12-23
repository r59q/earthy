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

  it("swaps and reuses pre-allocated activity buffers without reallocating across steps", () => {
    const tracker = new VoxelChunkTracker(24, 24, 24, 8);
    const firstChunks = tracker.currentActiveChunks;
    const firstLayers = tracker.currentActiveLayerCounts;

    tracker.wakeCurrentForVoxel(10, 10, 10, 1);
    tracker.wakeNextForVoxel(18, 18, 18, 1);
    tracker.finishCellularStep();

    const secondChunks = tracker.currentActiveChunks;
    const secondLayers = tracker.currentActiveLayerCounts;
    expect(secondChunks).not.toBe(firstChunks);
    expect(secondLayers).not.toBe(firstLayers);
    expect(tracker.activeChunkCount).toBe(1);
    expect(tracker.isChunkActive(2, 2, 2)).toBe(true);
    expect(tracker.isChunkActive(1, 1, 1)).toBe(false);
    expect(Array.from(secondLayers)).toEqual([0, 0, 1]);

    // The previous buffer must be zeroed immediately on swap so it is clean for the next step.
    expect(firstChunks.every((v) => v === 0)).toBe(true);
    expect(firstLayers.every((v) => v === 0)).toBe(true);

    // Second swap rotates back to the original typed arrays without allocating new ones.
    tracker.wakeNextForVoxel(2, 2, 2, 1);
    tracker.finishCellularStep();
    expect(tracker.currentActiveChunks).toBe(firstChunks);
    expect(tracker.currentActiveLayerCounts).toBe(firstLayers);
    expect(tracker.activeChunkCount).toBe(1);
    expect(tracker.isChunkActive(0, 0, 0)).toBe(true);
    expect(Array.from(firstLayers)).toEqual([1, 0, 0]);
    expect(secondChunks.every((v) => v === 0)).toBe(true);
    expect(secondLayers.every((v) => v === 0)).toBe(true);
  });

  it("wakes identical chunk neighborhoods and layer counts for current and next buffers", () => {
    const tracker = new VoxelChunkTracker(24, 24, 24, 8);

    // Voxel at (8, 8, 8) with horizontalMargin 2 touches -X, -Y, -Z neighbors: 2x2x2 = 8 chunks.
    tracker.wakeCurrentForVoxel(8, 8, 8, 2);
    // Repeated wake on the same voxel must not double-count chunks or layer counts.
    tracker.wakeCurrentForVoxel(8, 8, 8, 2);
    expect(tracker.activeChunkCount).toBe(8);
    expect(Array.from(tracker.currentActiveLayerCounts)).toEqual([4, 4, 0]);

    const currentSnapshot = tracker.currentActiveChunks.slice();
    const currentLayersSnapshot = tracker.currentActiveLayerCounts.slice();

    // Waking the exact same voxel in the next buffer yields the exact same bitmap and layer counts.
    tracker.wakeNextForVoxel(8, 8, 8, 2);
    tracker.finishCellularStep();
    expect(tracker.lastStepVisitedChunks).toBe(8);
    expect(tracker.activeChunkCount).toBe(8);
    expect(tracker.currentActiveChunks).toEqual(currentSnapshot);
    expect(tracker.currentActiveLayerCounts).toEqual(currentLayersSnapshot);

    // Queued next-tick wakes are also cleared by resetActivity().
    tracker.wakeNextForVoxel(20, 20, 20, 1);
    tracker.resetActivity();
    tracker.finishCellularStep();
    expect(tracker.activeChunkCount).toBe(0);
    expect(Array.from(tracker.currentActiveLayerCounts)).toEqual([0, 0, 0]);
  });

  it("matches per-voxel dirty and wake neighborhoods for column spans and tracks mobile cell counts", () => {
    const spanTracker = new VoxelChunkTracker(24, 24, 24, 8);
    const voxelTracker = new VoxelChunkTracker(24, 24, 24, 8);

    // Column at chunk X/Z corner spanning across two vertical chunk boundaries (y = 7..16).
    spanTracker.markDirtyForColumnSpan(8, 7, 16, 15);
    spanTracker.wakeCurrentForColumnSpan(8, 7, 16, 15, 4);
    for (let y = 7; y <= 16; y += 1) {
      voxelTracker.markDirtyForVoxel(8, y, 15);
      voxelTracker.wakeCurrentForVoxel(8, y, 15, 4);
    }

    expect(spanTracker.dirtyChunkCount).toBe(voxelTracker.dirtyChunkCount);
    expect(spanTracker.activeChunkCount).toBe(voxelTracker.activeChunkCount);
    expect(spanTracker.currentActiveChunks).toEqual(voxelTracker.currentActiveChunks);
    expect(spanTracker.currentActiveLayerCounts).toEqual(voxelTracker.currentActiveLayerCounts);
    for (let cy = 0; cy < spanTracker.chunksY; cy += 1) {
      for (let cz = 0; cz < spanTracker.chunksZ; cz += 1) {
        for (let cx = 0; cx < spanTracker.chunksX; cx += 1) {
          expect(spanTracker.isChunkDirty(cx, cy, cz)).toBe(voxelTracker.isChunkDirty(cx, cy, cz));
        }
      }
    }

    expect(spanTracker.mobileCellCount).toBe(0);
    spanTracker.adjustMobileCellCountForVoxel(2, 2, 2, 3);
    spanTracker.adjustMobileCellCountForVoxel(10, 10, 10, 2);
    expect(spanTracker.mobileCellCount).toBe(5);
    expect(spanTracker.chunkMobileCellCounts[spanTracker.chunkIndexOf(0, 0, 0)]).toBe(3);
    expect(spanTracker.chunkMobileCellCounts[spanTracker.chunkIndexOf(1, 1, 1)]).toBe(2);

    spanTracker.adjustMobileCellCountByIndex(spanTracker.chunkIndexOf(0, 0, 0), -1);
    expect(spanTracker.mobileCellCount).toBe(4);
    expect(spanTracker.chunkMobileCellCounts[spanTracker.chunkIndexOf(0, 0, 0)]).toBe(2);

    spanTracker.resetMobileCells();
    expect(spanTracker.mobileCellCount).toBe(0);
    expect(spanTracker.chunkMobileCellCounts.every((v) => v === 0)).toBe(true);
  });

  it("invalidates neighbor chunks within the 2-voxel smooth-mesher halo without over-dirtying deep interiors", () => {
    const tracker = new VoxelChunkTracker(32, 32, 32, 16);

    // Voxel at lx = 1 (x = 17) lies within PAD = 2 of the x = 16 seam and must mark chunk (0,0,0) dirty.
    tracker.markDirtyForVoxel(17, 8, 8);
    expect(tracker.isChunkDirty(1, 0, 0)).toBe(true);
    expect(tracker.isChunkDirty(0, 0, 0)).toBe(true);
    expect(tracker.dirtyChunkCount).toBe(2);

    tracker.clearDirtyChunks();

    // Voxel at lx = 2 (x = 18) is outside the 2-voxel halo and must only mark its own chunk.
    tracker.markDirtyForVoxel(18, 8, 8);
    expect(tracker.isChunkDirty(1, 0, 0)).toBe(true);
    expect(tracker.isChunkDirty(0, 0, 0)).toBe(false);
    expect(tracker.dirtyChunkCount).toBe(1);
  });
});
