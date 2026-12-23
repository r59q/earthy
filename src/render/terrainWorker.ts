import { type TerrainBatch, TerrainBatchMesher } from "./terrainBatch.ts";

let mesher: TerrainBatchMesher | undefined;

self.onmessage = ({ data }: MessageEvent<TerrainBatch>) => {
  if (!mesher?.matchesBatch(data)) {
    mesher = new TerrainBatchMesher(data);
  }
  const result = mesher.mesh(data);
  const transfer: Transferable[] = [result.data.buffer];
  for (const layer of result.layers) {
    if (layer) transfer.push(layer.indices.buffer as ArrayBuffer);
  }
  self.postMessage(result, { transfer });
};
