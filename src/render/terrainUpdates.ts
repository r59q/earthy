import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { type TerrainResult, TerrainSnapshot } from "./terrainBatch.ts";
import type { TerrainStyle } from "./voxelChunkGpuStore.ts";

const MAX_RECYCLED_BUFFERS = 32;

/**
 * One outstanding snapshot per world. While the worker is busy, the world's dirty
 * flags naturally merge repeated wheel and settling edits into the next snapshot.
 */
export class TerrainUpdates {
  private readonly worker: Worker;
  private readonly snapshot: TerrainSnapshot;
  private readonly recycled: ArrayBuffer[] = [];
  readonly chunks: number[] = [];
  result: TerrainResult | null = null;
  failed = false;

  constructor(world: VoxelWorld) {
    this.snapshot = new TerrainSnapshot(world);
    this.worker = new Worker(new URL("./terrainWorker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = ({ data }: MessageEvent<TerrainResult>) => {
      this.result = data;
    };
    this.worker.onerror = this.worker.onmessageerror = () => {
      this.failed = true;
    };
  }

  readonly collect = (_cx: number, _cy: number, _cz: number, index: number): void => {
    this.chunks.push(index);
  };

  submit(world: VoxelWorld, style: TerrainStyle): void {
    const batch = this.snapshot.capture(world, this.chunks, style, this.recycled);
    try {
      this.worker.postMessage(batch, [batch.data.buffer, ...this.recycled]);
      this.recycled.length = 0;
    } catch {
      this.failed = true;
    }
  }

  release(result: TerrainResult): void {
    this.snapshot.recycle(result.data);
    for (const layer of result.layers) {
      if (layer && this.recycled.length < MAX_RECYCLED_BUFFERS) {
        const buf = layer.indices.buffer as ArrayBuffer;
        if (buf.byteLength > 0) {
          this.recycled.push(buf);
        }
      }
    }
    this.result = null;
    this.chunks.length = 0;
  }

  dispose(): void {
    this.worker.terminate();
  }
}
