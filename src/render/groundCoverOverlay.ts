import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { MaterialId } from "../sim/materials.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { createDynamicInstancedAttribute, markAttributeUploadRange } from "./bufferAttributes.ts";
import { createFoliageMaterial, type FoliageShaderUniforms } from "./foliageShader.ts";
import type { LightingPresetId } from "./studioEnvironment.ts";
import type { Vec3Like, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const MAX_GRASS_INSTANCES = 3600;
const MAX_PEBBLE_INSTANCES = 960;
const LARGE_WORLD_SPAN = 180;
const LARGE_WORLD_RADIUS = 195;
const LARGE_WORLD_STRIDE = 7;
const SMALL_WORLD_STRIDE = 4;
const CAMERA_RESCAN_DIST = 26;
const MIN_MUTATION_RESCAN_SEC = 0.14;
const GROUND_COVER_TILE_SIZE = 64;
const MAX_CACHED_TILES = 96;
/** Per-grass-instance packed floats: wx, wy, wz, cosY, sinY, baseScale, heightScale, r, g, b */
const GRASS_RECORD_STRIDE = 10;
/** Per-pebble-instance packed floats: wx, wy, wz, cosY, sinY, pScale, r, g, b */
const PEBBLE_RECORD_STRIDE = 9;

const GRASS_TINTS = [0x6f994d, 0x7ca656, 0x648d46, 0x87b05c, 0x759f50, 0x8fb562] as const;
const WILDFLOWER_TINTS = [0xf2dc74, 0xf2eef0, 0x86c4e8, 0xe8986c] as const;
const PEBBLE_TINTS = [0x6f7882, 0x7e7a72, 0x626b74, 0x8a7964] as const;

function buildLinearColorTable(hexes: readonly number[]): Float32Array {
  const lut = new Float32Array(hexes.length * 3);
  const c = new THREE.Color();
  for (let i = 0; i < hexes.length; i += 1) {
    c.setHex(hexes[i] ?? 0xffffff);
    const off = i * 3;
    lut[off] = c.r;
    lut[off + 1] = c.g;
    lut[off + 2] = c.b;
  }
  return lut;
}

const GRASS_TINT_RGB = buildLinearColorTable(GRASS_TINTS);
const WILDFLOWER_TINT_RGB = buildLinearColorTable(WILDFLOWER_TINTS);
const PEBBLE_TINT_RGB = buildLinearColorTable(PEBBLE_TINTS);

interface CachedGroundTile {
  readonly grass: Float32Array;
  readonly grassCount: number;
  readonly pebbles: Float32Array;
  readonly pebbleCount: number;
}

function hash2i(x: number, z: number, seed: number): number {
  let h = (Math.imul(x, 374761393) ^ Math.imul(z, 668265263) ^ Math.imul(seed, 1442695041)) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 0xffffffff;
}

/**
 * Create a lightweight 3-blade organic grass tuft geometry with root-to-tip vertex color gradient
 * and `aWindWeight` (`0` anchored at the ground root, `1` flexing freely at the blade tips).
 */
export function createGrassTuftGeometry(): THREE.BufferGeometry {
  const blades: THREE.BufferGeometry[] = [];
  const bladeSpecs = [
    { yaw: 0.0, lean: 0.28, height: 0.92, width: 0.29, ox: 0, oz: 0 },
    { yaw: 2.08, lean: 0.32, height: 0.82, width: 0.27, ox: 0.14, oz: 0.08 },
    { yaw: 4.18, lean: 0.3, height: 0.86, width: 0.27, ox: -0.13, oz: 0.1 },
    { yaw: 1.05, lean: 0.36, height: 0.64, width: 0.24, ox: 0.08, oz: -0.14 },
  ];

  const rootCol = new THREE.Color(0xb8c6a6);
  const tipCol = new THREE.Color(0xffffff);

  for (const spec of bladeSpecs) {
    // 2-segment tapered curved blade (3 triangles = 9 vertices, super lean on GPU).
    const h = spec.height;
    const hw = spec.width * 0.5;
    const midY = h * 0.54;
    const midLean = spec.lean * 0.38 * h;
    const tipLean = spec.lean * h;

    const positions = new Float32Array([
      // Lower quad (2 tris)
      -hw,
      0,
      0,
      hw,
      0,
      0,
      hw * 0.62,
      midY,
      midLean,

      -hw,
      0,
      0,
      hw * 0.62,
      midY,
      midLean,
      -hw * 0.62,
      midY,
      midLean,

      // Upper tapered tip triangle
      -hw * 0.62,
      midY,
      midLean,
      hw * 0.62,
      midY,
      midLean,
      0,
      h,
      tipLean,
    ]);

    const wind = new Float32Array([0, 0, 0.42, 0, 0.42, 0.42, 0.42, 0.42, 1.0]);
    const colors = new Float32Array(9 * 3);
    const heights = [0, 0, 0.55, 0, 0.55, 0.55, 0.55, 0.55, 1.0];
    const tmp = new THREE.Color();
    for (let i = 0; i < 9; i += 1) {
      tmp.lerpColors(rootCol, tipCol, heights[i] ?? 0);
      colors[i * 3] = tmp.r;
      colors[i * 3 + 1] = tmp.g;
      colors[i * 3 + 2] = tmp.b;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    geo.setAttribute("aWindWeight", new THREE.BufferAttribute(wind, 1));
    geo.rotateY(spec.yaw);
    geo.translate(spec.ox, -0.08, spec.oz);
    geo.computeVertexNormals();
    // Tilt normals slightly upward so double-sided grass catches sunlit sky smoothly.
    const norm = geo.getAttribute("normal") as THREE.BufferAttribute;
    for (let i = 0; i < norm.count; i += 1) {
      const nx = norm.getX(i) * 0.35;
      const ny = Math.abs(norm.getY(i)) * 0.45 + 0.82;
      const nz = norm.getZ(i) * 0.35;
      const len = Math.hypot(nx, ny, nz) || 1;
      norm.setXYZ(i, nx / len, ny / len, nz / len);
    }
    blades.push(geo);
  }

  const merged = mergeGeometries(blades, false);
  for (const b of blades) b.dispose();
  if (!merged) {
    throw new Error("Failed to merge grass tuft geometry");
  }
  merged.computeBoundingSphere();
  return merged;
}

/** Create a small flattened angular surface pebble geometry for dirt/sand/stone micro-detail. */
export function createPebbleGeometry(): THREE.BufferGeometry {
  const base = new THREE.DodecahedronGeometry(0.55, 0);
  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");
  geo.scale(1.18, 0.52, 0.92);
  geo.translate(0, 0.14, 0);
  geo.computeVertexNormals();
  return geo;
}

/**
 * Dynamic, terrain-reactive ground cover overlay scattering thousands of wind-swaying grass
 * tufts, subtle meadow wildflowers, and ground pebbles around the active camera view.
 * Whenever tires, tracks, or excavator buckets disturb the terrain underneath, tufts vanish cleanly.
 */
export class GroundCoverOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();
  readonly grassMesh: THREE.InstancedMesh;
  readonly pebbleMesh: THREE.InstancedMesh;

  private readonly grassGeometry: THREE.BufferGeometry;
  private readonly grassMaterial: THREE.MeshStandardMaterial;
  private readonly grassUniforms: FoliageShaderUniforms;
  private readonly grassMatrices = new Float32Array(MAX_GRASS_INSTANCES * 16);
  private readonly grassColors = new Float32Array(MAX_GRASS_INSTANCES * 3);

  private readonly pebbleGeometry: THREE.BufferGeometry;
  private readonly pebbleMaterial: THREE.MeshStandardMaterial;
  private readonly pebbleMatrices = new Float32Array(MAX_PEBBLE_INSTANCES * 16);
  private readonly pebbleColors = new Float32Array(MAX_PEBBLE_INSTANCES * 3);

  private camera: THREE.PerspectiveCamera | null = null;
  private lastWorld: VoxelWorld | null = null;
  private lastScanX = Number.NaN;
  private lastScanZ = Number.NaN;
  private lastScanTick = -1;
  private lastScanTime = -1;
  private lastTerrainRevision = -1;
  private activeGrassCount = 0;
  private activePebbleCount = 0;
  private readonly tileCache = new Map<number, CachedGroundTile>();
  private readonly tmpVec = new THREE.Vector3();
  private disposed = false;

  constructor() {
    this.group.name = "ground-cover";

    this.grassGeometry = createGrassTuftGeometry();
    const foliage = createFoliageMaterial({
      roughness: 0.78,
      metalness: 0.0,
      windStrength: 0.42,
      translucency: 0.75,
      doubleSided: true,
    });
    this.grassMaterial = foliage.material;
    this.grassUniforms = foliage.uniforms;

    this.grassMesh = new THREE.InstancedMesh(
      this.grassGeometry,
      this.grassMaterial,
      MAX_GRASS_INSTANCES,
    );
    this.grassMesh.name = "ground-cover-grass";
    this.grassMesh.instanceMatrix = createDynamicInstancedAttribute(this.grassMatrices, 16);
    this.grassMesh.instanceColor = createDynamicInstancedAttribute(this.grassColors, 3);
    this.grassMesh.count = 0;
    this.grassMesh.visible = false;
    this.grassMesh.castShadow = false;
    this.grassMesh.receiveShadow = true;
    this.grassMesh.frustumCulled = false;

    this.pebbleGeometry = createPebbleGeometry();
    this.pebbleMaterial = new THREE.MeshStandardMaterial({
      roughness: 0.86,
      metalness: 0.04,
      flatShading: true,
    });
    this.pebbleMesh = new THREE.InstancedMesh(
      this.pebbleGeometry,
      this.pebbleMaterial,
      MAX_PEBBLE_INSTANCES,
    );
    this.pebbleMesh.name = "ground-cover-pebbles";
    this.pebbleMesh.instanceMatrix = createDynamicInstancedAttribute(this.pebbleMatrices, 16);
    this.pebbleMesh.instanceColor = createDynamicInstancedAttribute(this.pebbleColors, 3);
    this.pebbleMesh.count = 0;
    this.pebbleMesh.visible = false;
    this.pebbleMesh.castShadow = false;
    this.pebbleMesh.receiveShadow = false;
    this.pebbleMesh.frustumCulled = false;

    this.group.add(this.grassMesh, this.pebbleMesh);
  }

  get grassCount(): number {
    return this.activeGrassCount;
  }

  get pebbleCount(): number {
    return this.activePebbleCount;
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    this.camera = context.camera;
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  setLightingPreset(_preset: LightingPresetId, sunDir: Vec3Like): void {
    this.grassUniforms.uFoliageSunDir.value.set(sunDir.x, sunDir.y, sunDir.z).normalize();
  }

  update(world: VoxelWorld, _alpha: number, elapsedSeconds: number): void {
    if (this.disposed) {
      return;
    }
    this.grassUniforms.uFoliageTime.value = elapsedSeconds;

    // Focus ground cover around the active camera look region (or world center when headless).
    let focusX = world.width * 0.5;
    let focusZ = world.depth * 0.5;
    if (this.camera) {
      this.camera.getWorldDirection(this.tmpVec);
      focusX = this.camera.position.x + this.tmpVec.x * 75;
      focusZ = this.camera.position.z + this.tmpVec.z * 75;
    }

    const worldChanged = world !== this.lastWorld;
    const movedFar =
      !Number.isFinite(this.lastScanX) ||
      Math.hypot(focusX - this.lastScanX, focusZ - this.lastScanZ) >= CAMERA_RESCAN_DIST;
    const terrainRev = world.terrainRevision;
    const hasTerrainRev = true;
    const terrainMutated =
      elapsedSeconds - this.lastScanTime >= MIN_MUTATION_RESCAN_SEC &&
      (hasTerrainRev
        ? terrainRev !== this.lastTerrainRevision
        : world.dirtyChunkCount > 0 && world.tick !== this.lastScanTick);

    if (!worldChanged && !movedFar && !terrainMutated) {
      return;
    }

    if (worldChanged || terrainMutated) {
      this.tileCache.clear();
    }

    this.lastWorld = world;
    this.lastScanX = focusX;
    this.lastScanZ = focusZ;
    this.lastScanTick = world.tick;
    this.lastScanTime = elapsedSeconds;
    this.lastTerrainRevision = hasTerrainRev ? terrainRev : -1;
    this.rescanAround(world, focusX, focusZ);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.tileCache.clear();
    this.group.removeFromParent();
    this.group.clear();
    this.grassMesh.dispose();
    this.pebbleMesh.dispose();
    this.grassGeometry.dispose();
    this.grassMaterial.dispose();
    this.pebbleGeometry.dispose();
    this.pebbleMaterial.dispose();
    this.camera = null;
    this.lastWorld = null;
  }

  private buildTile(
    world: VoxelWorld,
    tx: number,
    tz: number,
    isLarge: boolean,
    stride: number,
  ): CachedGroundTile {
    const seed = world.initialSeed;
    const tileMinX = Math.max(2, tx * GROUND_COVER_TILE_SIZE);
    const tileMaxX = Math.min(world.width - 3, (tx + 1) * GROUND_COVER_TILE_SIZE - 1);
    const tileMinZ = Math.max(2, tz * GROUND_COVER_TILE_SIZE);
    const tileMaxZ = Math.min(world.depth - 3, (tz + 1) * GROUND_COVER_TILE_SIZE - 1);

    const startX = Math.ceil(tileMinX / stride) * stride;
    const startZ = Math.ceil(tileMinZ / stride) * stride;

    const grassBuf: number[] = [];
    const pebbleBuf: number[] = [];

    for (let gz = startZ; gz <= tileMaxZ; gz += stride) {
      for (let gx = startX; gx <= tileMaxX; gx += stride) {
        const jx = (hash2i(gx, gz, seed ^ 0x11) - 0.5) * stride * 0.78;
        const jz = (hash2i(gx, gz, seed ^ 0x37) - 0.5) * stride * 0.78;
        const wx = gx + jx;
        const wz = gz + jz;
        const ix = Math.floor(wx);
        const iz = Math.floor(wz);
        if (ix < 1 || ix >= world.width - 1 || iz < 1 || iz >= world.depth - 1) {
          continue;
        }

        const sy = world.getSurfaceY(ix, iz);
        if (sy < 0 || sy >= world.height - 2) {
          continue;
        }
        const mat = world.get(ix, sy, iz);
        if (world.get(ix, sy + 1, iz) !== MaterialId.Empty) {
          continue;
        }

        // Skip sheer vertical cliff edges so tufts & pebbles always sit cleanly on walkable ground.
        const sxp = world.getSurfaceY(ix + 1, iz);
        const sxn = world.getSurfaceY(ix - 1, iz);
        const szp = world.getSurfaceY(ix, iz + 1);
        const szn = world.getSurfaceY(ix, iz - 1);
        const slope = Math.max(
          Math.abs(sxp - sy),
          Math.abs(sxn - sy),
          Math.abs(szp - sy),
          Math.abs(szn - sy),
        );
        if (slope > 2) {
          continue;
        }

        const roll = hash2i(gx, gz, seed ^ 0x73);
        const yaw = hash2i(gx, gz, seed ^ 0x9b) * Math.PI * 2;
        const cosY = Math.cos(yaw);
        const sinY = Math.sin(yaw);

        if (mat === MaterialId.Grass && roll < 0.74) {
          const baseScale = isLarge
            ? 2.2 + hash2i(gx, gz, seed ^ 0xc1) * 1.9
            : 1.0 + hash2i(gx, gz, seed ^ 0xc1) * 0.85;
          const heightScale = baseScale * (0.68 + hash2i(gx, gz, seed ^ 0xd5) * 0.44);
          const flowerRoll = hash2i(gx, gz, seed ^ 0xe7);
          const isFlower = flowerRoll > 0.93;
          const lut = isFlower ? WILDFLOWER_TINT_RGB : GRASS_TINT_RGB;
          const colorCount = isFlower ? WILDFLOWER_TINTS.length : GRASS_TINTS.length;
          const cIdx = (Math.floor(flowerRoll * 100) % colorCount) * 3;
          grassBuf.push(
            wx,
            sy + 0.92,
            wz,
            cosY,
            sinY,
            baseScale,
            heightScale,
            lut[cIdx] ?? 0.4,
            lut[cIdx + 1] ?? 0.6,
            lut[cIdx + 2] ?? 0.3,
          );
        } else if (
          (mat === MaterialId.Earth || mat === MaterialId.Clay || mat === MaterialId.Sand) &&
          roll < 0.24
        ) {
          const pScale = isLarge
            ? 1.15 + hash2i(gx, gz, seed ^ 0xf3) * 1.45
            : 0.65 + hash2i(gx, gz, seed ^ 0xf3) * 0.6;
          const cIdx = (Math.floor(hash2i(gx, gz, seed ^ 0x109) * 100) % PEBBLE_TINTS.length) * 3;
          pebbleBuf.push(
            wx,
            sy + 0.96,
            wz,
            cosY,
            sinY,
            pScale,
            PEBBLE_TINT_RGB[cIdx] ?? 0.4,
            PEBBLE_TINT_RGB[cIdx + 1] ?? 0.45,
            PEBBLE_TINT_RGB[cIdx + 2] ?? 0.5,
          );
        }
      }
    }

    return {
      grass: new Float32Array(grassBuf),
      grassCount: grassBuf.length / GRASS_RECORD_STRIDE,
      pebbles: new Float32Array(pebbleBuf),
      pebbleCount: pebbleBuf.length / PEBBLE_RECORD_STRIDE,
    };
  }

  private rescanAround(world: VoxelWorld, focusX: number, focusZ: number): void {
    const span = Math.max(world.width, world.depth);
    const isLarge = span > LARGE_WORLD_SPAN;
    const stride = isLarge ? LARGE_WORLD_STRIDE : SMALL_WORLD_STRIDE;
    const radius = isLarge ? LARGE_WORLD_RADIUS : span;

    const minX = isLarge ? Math.max(2, Math.floor(focusX - radius)) : 2;
    const maxX = isLarge ? Math.min(world.width - 3, Math.ceil(focusX + radius)) : world.width - 3;
    const minZ = isLarge ? Math.max(2, Math.floor(focusZ - radius)) : 2;
    const maxZ = isLarge ? Math.min(world.depth - 3, Math.ceil(focusZ + radius)) : world.depth - 3;
    const radiusSq = radius * radius;

    const minTx = Math.floor(minX / GROUND_COVER_TILE_SIZE);
    const maxTx = Math.floor(maxX / GROUND_COVER_TILE_SIZE);
    const minTz = Math.floor(minZ / GROUND_COVER_TILE_SIZE);
    const maxTz = Math.floor(maxZ / GROUND_COVER_TILE_SIZE);
    const tilesX = Math.ceil(world.width / GROUND_COVER_TILE_SIZE) + 1;

    if (this.tileCache.size > MAX_CACHED_TILES) {
      this.tileCache.clear();
    }

    let grassWritten = 0;
    let pebbleWritten = 0;

    for (let tz = minTz; tz <= maxTz; tz += 1) {
      for (let tx = minTx; tx <= maxTx; tx += 1) {
        const key = tz * tilesX + tx;
        let tile = this.tileCache.get(key);
        if (!tile) {
          tile = this.buildTile(world, tx, tz, isLarge, stride);
          this.tileCache.set(key, tile);
        }

        const gArr = tile.grass;
        const gCount = tile.grassCount;
        for (let i = 0; i < gCount && grassWritten < MAX_GRASS_INSTANCES; i += 1) {
          const off = i * GRASS_RECORD_STRIDE;
          const wx = gArr[off] ?? 0;
          const wz = gArr[off + 2] ?? 0;
          if (isLarge) {
            const dx = wx - focusX;
            const dz = wz - focusZ;
            if (dx * dx + dz * dz > radiusSq) {
              continue;
            }
          }
          const wy = gArr[off + 1] ?? 0;
          const cosY = gArr[off + 3] ?? 1;
          const sinY = gArr[off + 4] ?? 0;
          const baseScale = gArr[off + 5] ?? 1;
          const heightScale = gArr[off + 6] ?? 1;

          const mOff = grassWritten * 16;
          this.grassMatrices[mOff] = cosY * baseScale;
          this.grassMatrices[mOff + 1] = 0;
          this.grassMatrices[mOff + 2] = -sinY * baseScale;
          this.grassMatrices[mOff + 3] = 0;
          this.grassMatrices[mOff + 4] = 0;
          this.grassMatrices[mOff + 5] = heightScale;
          this.grassMatrices[mOff + 6] = 0;
          this.grassMatrices[mOff + 7] = 0;
          this.grassMatrices[mOff + 8] = sinY * baseScale;
          this.grassMatrices[mOff + 9] = 0;
          this.grassMatrices[mOff + 10] = cosY * baseScale;
          this.grassMatrices[mOff + 11] = 0;
          this.grassMatrices[mOff + 12] = wx;
          this.grassMatrices[mOff + 13] = wy;
          this.grassMatrices[mOff + 14] = wz;
          this.grassMatrices[mOff + 15] = 1;

          const cOff = grassWritten * 3;
          this.grassColors[cOff] = gArr[off + 7] ?? 0;
          this.grassColors[cOff + 1] = gArr[off + 8] ?? 0;
          this.grassColors[cOff + 2] = gArr[off + 9] ?? 0;
          grassWritten += 1;
        }

        const pArr = tile.pebbles;
        const pCount = tile.pebbleCount;
        for (let i = 0; i < pCount && pebbleWritten < MAX_PEBBLE_INSTANCES; i += 1) {
          const off = i * PEBBLE_RECORD_STRIDE;
          const wx = pArr[off] ?? 0;
          const wz = pArr[off + 2] ?? 0;
          if (isLarge) {
            const dx = wx - focusX;
            const dz = wz - focusZ;
            if (dx * dx + dz * dz > radiusSq) {
              continue;
            }
          }
          const wy = pArr[off + 1] ?? 0;
          const cosY = pArr[off + 3] ?? 1;
          const sinY = pArr[off + 4] ?? 0;
          const pScale = pArr[off + 5] ?? 1;

          const mOff = pebbleWritten * 16;
          this.pebbleMatrices[mOff] = cosY * pScale;
          this.pebbleMatrices[mOff + 1] = 0;
          this.pebbleMatrices[mOff + 2] = -sinY * pScale;
          this.pebbleMatrices[mOff + 3] = 0;
          this.pebbleMatrices[mOff + 4] = 0;
          this.pebbleMatrices[mOff + 5] = pScale;
          this.pebbleMatrices[mOff + 6] = 0;
          this.pebbleMatrices[mOff + 7] = 0;
          this.pebbleMatrices[mOff + 8] = sinY * pScale;
          this.pebbleMatrices[mOff + 9] = 0;
          this.pebbleMatrices[mOff + 10] = cosY * pScale;
          this.pebbleMatrices[mOff + 11] = 0;
          this.pebbleMatrices[mOff + 12] = wx;
          this.pebbleMatrices[mOff + 13] = wy;
          this.pebbleMatrices[mOff + 14] = wz;
          this.pebbleMatrices[mOff + 15] = 1;

          const cOff = pebbleWritten * 3;
          this.pebbleColors[cOff] = pArr[off + 6] ?? 0;
          this.pebbleColors[cOff + 1] = pArr[off + 7] ?? 0;
          this.pebbleColors[cOff + 2] = pArr[off + 8] ?? 0;
          pebbleWritten += 1;
        }
      }
    }

    this.activeGrassCount = grassWritten;
    this.grassMesh.count = grassWritten;
    this.grassMesh.visible = grassWritten > 0;
    if (grassWritten > 0) {
      markAttributeUploadRange(this.grassMesh.instanceMatrix, grassWritten * 16);
      if (this.grassMesh.instanceColor) {
        markAttributeUploadRange(this.grassMesh.instanceColor, grassWritten * 3);
      }
    }

    this.activePebbleCount = pebbleWritten;
    this.pebbleMesh.count = pebbleWritten;
    this.pebbleMesh.visible = pebbleWritten > 0;
    if (pebbleWritten > 0) {
      markAttributeUploadRange(this.pebbleMesh.instanceMatrix, pebbleWritten * 16);
      if (this.pebbleMesh.instanceColor) {
        markAttributeUploadRange(this.pebbleMesh.instanceColor, pebbleWritten * 3);
      }
    }
  }
}
