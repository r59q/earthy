import * as THREE from "three";
import { MaterialId } from "../sim/materials.ts";
import {
  SKID_STEER_BOOM_LENGTH,
  SKID_STEER_BOOM_PIVOT_X,
  SKID_STEER_BOOM_PIVOT_Y,
  SKID_STEER_BUCKET_CAPACITY,
  SKID_STEER_CARGO_GRID_X,
  SKID_STEER_CARGO_GRID_Z,
  SKID_STEER_CARGO_ORIGIN_X,
  SKID_STEER_CARGO_ORIGIN_Y,
  SKID_STEER_CARGO_ORIGIN_Z,
  SKID_STEER_RIDE_HEIGHT,
  SKID_STEER_TRACK_GAUGE,
  SKID_STEER_TRACK_LENGTH,
  type SkidSteer,
} from "../sim/skidSteer.ts";
import { CHUNK_DENSE, VoxelChunkStorage } from "../sim/voxelStorage.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  createDynamicAttribute,
  createDynamicInstancedAttribute,
  markAttributeUploadRange,
  uploadAttributeRange,
} from "./bufferAttributes.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import {
  skidSteerBoomGeometry,
  skidSteerBucketGeometry,
  skidSteerChassisGeometry,
  skidSteerCleatGeometry,
  skidSteerCylinderBarrelGeometry,
  skidSteerCylinderRodGeometry,
} from "./skidSteerParts.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import { createTerrainMaterial } from "./terrainShader.ts";
import {
  createContactShadowMesh,
  createVehicleMaterial,
  dirtTintForMaterial,
  type VehicleShaderUniforms,
} from "./vehicleMaterial.ts";
import { ChunkMeshScratch } from "./voxelMeshBuffers.ts";
import type { MeshWorld } from "./voxelMesher.ts";
import type { TerrainStyle, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const UNIT_Z = new THREE.Vector3(0, 0, 1);
const CLEATS_PER_TRACK = 16;
const TRACK_ROLLER_RADIUS = 5.65;
const TRACK_STRAIGHT_LEN = SKID_STEER_TRACK_LENGTH;
const TRACK_PERIMETER = 2 * TRACK_STRAIGHT_LEN + 2 * Math.PI * TRACK_ROLLER_RADIUS;
const TRACK_CENTER_Y = -SKID_STEER_RIDE_HEIGHT + 5.5;
const TRACK_HALF_LEN = TRACK_STRAIGHT_LEN * 0.5;
const TRACK_HALF_GAUGE = SKID_STEER_TRACK_GAUGE * 0.5;
/** Slight 1% overlap prevents sub-pixel hairline seams between adjacent 1×1×1 cargo voxels. */
const CARGO_VOXEL_SCALE = 1.01;
const CARGO_SMOOTH_GRID_Y = 16;
const CARGO_SMOOTH_CHUNK_SIZE = Math.max(
  SKID_STEER_CARGO_GRID_X,
  CARGO_SMOOTH_GRID_Y,
  SKID_STEER_CARGO_GRID_Z,
);
const INITIAL_SMOOTH_CARGO_VERTS = 1024;
const INITIAL_SMOOTH_CARGO_INDICES = 6144;

type Part = THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;

let sharedBeaconGlowTexture: THREE.DataTexture | null = null;

function getSharedBeaconGlowTexture(): THREE.DataTexture {
  if (sharedBeaconGlowTexture) {
    return sharedBeaconGlowTexture;
  }
  const size = 64;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    const ny = (y / (size - 1)) * 2 - 1;
    for (let x = 0; x < size; x += 1) {
      const nx = (x / (size - 1)) * 2 - 1;
      const r = Math.hypot(nx, ny);
      const glow = Math.max(0, 1 - r);
      const alpha = Math.round(glow * glow * glow * 255);
      const off = (y * size + x) * 4;
      data[off] = 255;
      data[off + 1] = 255;
      data[off + 2] = 255;
      data[off + 3] = alpha;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  sharedBeaconGlowTexture = tex;
  return tex;
}

class CargoMeshWorld implements MeshWorld {
  readonly width: number;
  readonly height: number;
  readonly depth: number;
  readonly chunkSize: number;
  readonly chunksX = 1;
  readonly chunksY = 1;
  readonly chunksZ = 1;
  readonly storage: VoxelChunkStorage;
  hasLiquidVoxels = false;
  private readonly cellsBuf: Uint8Array;
  private readonly shadesBuf: Uint8Array;

  constructor(width: number, height: number, depth: number, chunkSize: number) {
    this.width = width;
    this.height = height;
    this.depth = depth;
    this.chunkSize = chunkSize;
    this.storage = new VoxelChunkStorage(width, height, depth, chunkSize);
    this.storage.ensureDenseChunk(0, 0, 0, 0);
    this.cellsBuf = this.storage.cells[0] as Uint8Array;
    this.shadesBuf = this.storage.shades[0] as Uint8Array;
  }

  clear(): void {
    this.cellsBuf.fill(0);
    this.shadesBuf.fill(0);
    this.storage.solidCounts[0] = 0;
    this.storage.states[0] = CHUNK_DENSE;
    this.hasLiquidVoxels = false;
  }

  inBounds(x: number, y: number, z: number): boolean {
    return x >= 0 && x < this.width && y >= 0 && y < this.height && z >= 0 && z < this.depth;
  }

  setVoxel(x: number, y: number, z: number, material: MaterialId, shade: number): void {
    const idx = this.storage.localIndexForVoxel(x, y, z);
    const prev = this.cellsBuf[idx] ?? 0;
    if (prev === 0 && material !== MaterialId.Empty) {
      this.storage.solidCounts[0] = (this.storage.solidCounts[0] ?? 0) + 1;
    } else if (prev !== 0 && material === MaterialId.Empty) {
      this.storage.solidCounts[0] = Math.max(0, (this.storage.solidCounts[0] ?? 0) - 1);
    }
    this.cellsBuf[idx] = material;
    this.shadesBuf[idx] = shade;
    if (material === MaterialId.Water) {
      this.hasLiquidVoxels = true;
    }
  }

  getCell(x: number, y: number, z: number): MaterialId {
    if (!this.inBounds(x, y, z)) return MaterialId.Empty;
    return (this.cellsBuf[this.storage.localIndexForVoxel(x, y, z)] ??
      MaterialId.Empty) as MaterialId;
  }

  getShade(x: number, y: number, z: number): number {
    if (!this.inBounds(x, y, z)) return 0;
    return this.shadesBuf[this.storage.localIndexForVoxel(x, y, z)] ?? 0;
  }

  inChunkBounds(cx: number, cy: number, cz: number): boolean {
    return cx === 0 && cy === 0 && cz === 0;
  }

  isChunkEmpty(cx: number, cy: number, cz: number): boolean {
    if (cx !== 0 || cy !== 0 || cz !== 0) return true;
    return (this.storage.solidCounts[0] ?? 0) === 0;
  }

  isChunkUniformOpaque(_cx: number, _cy: number, _cz: number): boolean {
    return false;
  }
}

/**
 * 3D Three.js overlay for the tracked skid-steer loader:
 * - Articulated yellow chassis & ROPS safety cab
 * - Independently scrolling left & right rubber track belt cleats (`InstancedMesh`)
 * - Articulated twin loader boom arms with live telescoping hydraulic lift cylinders
 * - Articulated front steel scoop (bucket) with live tilt actuators
 * - Dynamic dirt-pile cargo mesh inside the scoop tinted to match actual scooped voxel materials
 */
export class SkidSteerMeshOverlay implements VoxelSceneOverlay {
  private readonly loader: SkidSteer;
  private readonly material: THREE.MeshStandardMaterial;
  private readonly vehicleUniforms: VehicleShaderUniforms;
  private readonly beaconGlowMaterial: THREE.SpriteMaterial;
  private readonly beaconGlowSprite: THREE.Sprite;
  private readonly contactShadow: {
    mesh: THREE.Mesh;
    geometry: THREE.PlaneGeometry;
    material: THREE.MeshBasicMaterial;
  };
  private dirtAmount = 0.1;
  private readonly cargoMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.94,
    metalness: 0,
  });
  private readonly smoothCargoMaterial: THREE.MeshStandardMaterial;
  private readonly resources = new Set<THREE.BufferGeometry>();

  readonly chassis: Part;
  readonly boom: Part;
  readonly bucket: Part;
  /** Discrete 1×1×1 instanced voxel cubes piled inside the steel scoop (used in blocky mode). */
  readonly cargoVoxels: THREE.InstancedMesh;
  /** Smooth Surface Nets organic dirt/snow/sand mound inside the scoop (used in smooth mode). */
  readonly smoothCargoMesh: THREE.Mesh;
  readonly trackCleats: THREE.InstancedMesh;
  readonly liftBarrels: readonly [Part, Part];
  readonly liftRods: readonly [Part, Part];
  readonly tiltRods: readonly [Part, Part];

  private readonly cargoMatrices = new Float32Array(SKID_STEER_BUCKET_CAPACITY * 16);
  private readonly cargoColors = new Float32Array(SKID_STEER_BUCKET_CAPACITY * 3);
  private readonly cargoWorld = new CargoMeshWorld(
    SKID_STEER_CARGO_GRID_X,
    CARGO_SMOOTH_GRID_Y,
    SKID_STEER_CARGO_GRID_Z,
    CARGO_SMOOTH_CHUNK_SIZE,
  );
  private readonly cargoScratch = new ChunkMeshScratch(16);
  private smoothCargoPosAttr: THREE.BufferAttribute;
  private smoothCargoNormAttr: THREE.BufferAttribute;
  private smoothCargoColAttr: THREE.BufferAttribute;
  private smoothCargoRoughAttr: THREE.BufferAttribute;
  private smoothCargoMetaAttr: THREE.BufferAttribute;
  private smoothCargoIdxAttr: THREE.BufferAttribute;
  private smoothCargoVertCap = INITIAL_SMOOTH_CARGO_VERTS;
  private smoothCargoIdxCap = INITIAL_SMOOTH_CARGO_INDICES;
  private terrainStyle: TerrainStyle = "smooth";
  private lastCargoRevision = -1;
  private lastSmoothCargoRevision = -1;
  private lastLeftScroll = Number.NaN;
  private lastRightScroll = Number.NaN;
  private lastChassisX = Number.NaN;
  private lastChassisY = Number.NaN;
  private lastChassisZ = Number.NaN;
  private lastChassisQx = Number.NaN;
  private lastChassisQy = Number.NaN;
  private lastChassisQz = Number.NaN;
  private lastChassisQw = Number.NaN;
  private lastBoomAngle = Number.NaN;
  private lastBucketAngle = Number.NaN;
  private lastHingeX = Number.NaN;
  private lastHingeY = Number.NaN;

  private readonly tmpFrom = new THREE.Vector3();
  private readonly tmpTo = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly cleatMatrix = new THREE.Matrix4();
  private readonly cleatPos = new THREE.Vector3();
  private readonly cleatQuat = new THREE.Quaternion();
  private readonly cleatScale = new THREE.Vector3(1, 1, 1);
  private readonly cleatAxisZ = new THREE.Vector3(0, 0, 1);
  private disposed = false;

  constructor(loader: SkidSteer) {
    this.loader = loader;
    const matBundle = createVehicleMaterial();
    this.material = matBundle.material;
    this.vehicleUniforms = matBundle.uniforms;

    this.chassis = this.part(skidSteerChassisGeometry());
    this.contactShadow = createContactShadowMesh(
      SKID_STEER_TRACK_LENGTH * 1.56,
      SKID_STEER_TRACK_GAUGE * 1.55,
      0.54,
    );
    this.contactShadow.mesh.position.set(0, -SKID_STEER_RIDE_HEIGHT + 0.35, 0);
    this.chassis.add(this.contactShadow.mesh);

    this.beaconGlowMaterial = new THREE.SpriteMaterial({
      map: getSharedBeaconGlowTexture(),
      color: 0xff9b28,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.beaconGlowSprite = new THREE.Sprite(this.beaconGlowMaterial);
    this.beaconGlowSprite.name = "skidsteer-beacon-glow";
    this.beaconGlowSprite.position.set(-6.5, 35.2, 0);
    this.beaconGlowSprite.scale.set(10, 10, 1);
    this.beaconGlowSprite.renderOrder = 3;
    this.chassis.add(this.beaconGlowSprite);

    this.boom = this.part(skidSteerBoomGeometry());
    this.boom.position.set(SKID_STEER_BOOM_PIVOT_X, SKID_STEER_BOOM_PIVOT_Y, 0);
    this.chassis.add(this.boom);

    this.bucket = this.part(skidSteerBucketGeometry());
    this.chassis.add(this.bucket);

    const cargoVoxelGeom = new THREE.BoxGeometry(1, 1, 1);
    this.resources.add(cargoVoxelGeom);
    this.cargoVoxels = new THREE.InstancedMesh(
      cargoVoxelGeom,
      this.cargoMaterial,
      SKID_STEER_BUCKET_CAPACITY,
    );
    this.cargoVoxels.instanceMatrix = createDynamicInstancedAttribute(this.cargoMatrices, 16);
    this.cargoVoxels.instanceColor = createDynamicInstancedAttribute(this.cargoColors, 3);
    this.cargoVoxels.count = 0;
    this.cargoVoxels.castShadow = true;
    this.cargoVoxels.receiveShadow = true;
    this.cargoVoxels.frustumCulled = false;
    this.cargoVoxels.visible = false;
    this.bucket.add(this.cargoVoxels);

    const smoothBundle = createTerrainMaterial(1.0);
    this.smoothCargoMaterial = smoothBundle.material;
    const smoothGeo = new THREE.BufferGeometry();
    this.smoothCargoPosAttr = createDynamicAttribute(
      new Float32Array(this.smoothCargoVertCap * 3),
      3,
    );
    this.smoothCargoNormAttr = createDynamicAttribute(
      new Float32Array(this.smoothCargoVertCap * 3),
      3,
    );
    this.smoothCargoColAttr = createDynamicAttribute(
      new Float32Array(this.smoothCargoVertCap * 3),
      3,
    );
    this.smoothCargoRoughAttr = createDynamicAttribute(
      new Float32Array(this.smoothCargoVertCap).fill(0.91),
      1,
    );
    const initialMeta = new Float32Array(this.smoothCargoVertCap * 4);
    for (let i = 0; i < this.smoothCargoVertCap; i += 1) {
      initialMeta[i * 4] = MaterialId.Earth;
      initialMeta[i * 4 + 1] = 1;
    }
    this.smoothCargoMetaAttr = createDynamicAttribute(initialMeta, 4);
    this.smoothCargoIdxAttr = createDynamicAttribute(new Uint32Array(this.smoothCargoIdxCap), 1);
    smoothGeo.setAttribute("position", this.smoothCargoPosAttr);
    smoothGeo.setAttribute("normal", this.smoothCargoNormAttr);
    smoothGeo.setAttribute("color", this.smoothCargoColAttr);
    smoothGeo.setAttribute("aRoughness", this.smoothCargoRoughAttr);
    smoothGeo.setAttribute("aTerrainMeta", this.smoothCargoMetaAttr);
    smoothGeo.setIndex(this.smoothCargoIdxAttr);
    smoothGeo.setDrawRange(0, 0);
    this.smoothCargoMesh = new THREE.Mesh(smoothGeo, this.smoothCargoMaterial);
    this.smoothCargoMesh.name = "skidsteer-smooth-cargo";
    // Align Surface Nets [0..grid] voxel coordinates with cube centers at SKID_STEER_CARGO_ORIGIN.
    this.smoothCargoMesh.position.set(
      SKID_STEER_CARGO_ORIGIN_X - 0.5,
      SKID_STEER_CARGO_ORIGIN_Y - 0.5,
      SKID_STEER_CARGO_ORIGIN_Z - 0.5,
    );
    this.smoothCargoMesh.castShadow = true;
    this.smoothCargoMesh.receiveShadow = true;
    this.smoothCargoMesh.frustumCulled = false;
    this.smoothCargoMesh.visible = false;
    this.bucket.add(this.smoothCargoMesh);

    const cleatGeom = skidSteerCleatGeometry();
    this.resources.add(cleatGeom);
    this.trackCleats = new THREE.InstancedMesh(cleatGeom, this.material, CLEATS_PER_TRACK * 2);
    this.trackCleats.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.trackCleats.castShadow = true;
    this.trackCleats.receiveShadow = true;
    this.chassis.add(this.trackCleats);

    const barrelGeom = skidSteerCylinderBarrelGeometry();
    const rodGeom = skidSteerCylinderRodGeometry();
    this.liftBarrels = [this.part(barrelGeom), this.part(barrelGeom)];
    this.liftRods = [this.part(rodGeom, false), this.part(rodGeom, false)];
    this.tiltRods = [this.part(rodGeom, false), this.part(rodGeom, false)];
    this.chassis.add(...this.liftBarrels, ...this.liftRods, ...this.tiltRods);

    this.update();
  }

  private part(geometry: THREE.BufferGeometry, castShadow = true): Part {
    this.resources.add(geometry);
    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    return mesh;
  }

  attach({ overlayRoot }: VoxelSceneContext): void {
    if (!this.disposed) {
      overlayRoot.add(this.chassis);
    }
  }

  setTerrainStyle(style: TerrainStyle): void {
    if (this.disposed || this.terrainStyle === style) {
      return;
    }
    this.terrainStyle = style;
    this.syncCargoVisibility();
  }

  update(_world?: VoxelWorld, _alpha = 1, elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    const { chassis: body, bucket: b } = this.loader;

    // Pulse amber roof beacon and update dynamic mud/sand/snow dirt accumulation.
    const beaconPulse = 0.5 + 0.5 * Math.sin(elapsedSeconds * 6.4 + 1.1);
    this.vehicleUniforms.uBeaconPulse.value = beaconPulse;
    this.beaconGlowMaterial.opacity = 0.2 + beaconPulse * 0.48;
    const glowScale = 8.5 + beaconPulse * 4.5;
    this.beaconGlowSprite.scale.set(glowScale, glowScale, 1);

    if (Math.abs(this.loader.speed) > 0.5 || b.cargoCount > 0) {
      let dirtTint: readonly [number, number, number] | null = null;
      for (let i = 0; i < this.loader.tracks.length; i += 1) {
        const tr = this.loader.tracks[i];
        if (!tr) continue;
        const tint = dirtTintForMaterial(tr.material);
        if (tint) {
          dirtTint = tint;
          break;
        }
      }
      if (dirtTint) {
        this.dirtAmount = Math.min(0.88, this.dirtAmount + 0.005);
        this.vehicleUniforms.uDirtColor.value.lerp(
          this.tmpDir.set(dirtTint[0], dirtTint[1], dirtTint[2]),
          0.06,
        );
      }
    }
    this.vehicleUniforms.uDirtAmount.value = this.dirtAmount;

    if (
      body.x !== this.lastChassisX ||
      body.y !== this.lastChassisY ||
      body.z !== this.lastChassisZ ||
      body.qx !== this.lastChassisQx ||
      body.qy !== this.lastChassisQy ||
      body.qz !== this.lastChassisQz ||
      body.qw !== this.lastChassisQw
    ) {
      this.lastChassisX = body.x;
      this.lastChassisY = body.y;
      this.lastChassisZ = body.z;
      this.lastChassisQx = body.qx;
      this.lastChassisQy = body.qy;
      this.lastChassisQz = body.qz;
      this.lastChassisQw = body.qw;
      this.chassis.position.set(body.x, body.y, body.z);
      this.chassis.quaternion.set(body.qx, body.qy, body.qz, body.qw).normalize();
    }

    if (
      b.boomAngle !== this.lastBoomAngle ||
      b.bucketAngle !== this.lastBucketAngle ||
      b.hingeLocalX !== this.lastHingeX ||
      b.hingeLocalY !== this.lastHingeY
    ) {
      this.lastBoomAngle = b.boomAngle;
      this.lastBucketAngle = b.bucketAngle;
      this.lastHingeX = b.hingeLocalX;
      this.lastHingeY = b.hingeLocalY;

      // Articulate boom around rear pivot & bucket at the live boom tip hinge.
      this.boom.rotation.set(0, 0, b.boomAngle);
      this.bucket.position.set(b.hingeLocalX, b.hingeLocalY, 0);
      this.bucket.rotation.set(0, 0, b.bucketAngle);

      // Pose telescoping hydraulic lift cylinders & bucket curl rods.
      const cosBoom = Math.cos(b.boomAngle);
      const sinBoom = Math.sin(b.boomAngle);
      const cosBuck = Math.cos(b.bucketAngle);
      const sinBuck = Math.sin(b.bucketAngle);
      const pinArmDist = SKID_STEER_BOOM_LENGTH * 0.52;
      const armPinX = SKID_STEER_BOOM_PIVOT_X + cosBoom * pinArmDist + sinBoom * 0.8;
      const armPinY = SKID_STEER_BOOM_PIVOT_Y + sinBoom * pinArmDist - cosBoom * 0.8;

      const tiltBaseDist = SKID_STEER_BOOM_LENGTH * 0.78;
      const tiltBaseX = SKID_STEER_BOOM_PIVOT_X + cosBoom * tiltBaseDist - sinBoom * 1.4;
      const tiltBaseY = SKID_STEER_BOOM_PIVOT_Y + sinBoom * tiltBaseDist + cosBoom * 1.4;
      const tiltTipX = b.hingeLocalX - sinBuck * 6.2;
      const tiltTipY = b.hingeLocalY + cosBuck * 6.2;

      for (let s = 0; s < 2; s += 1) {
        const side = s === 0 ? -1 : 1;
        const zLift = side * 12.8;
        this.tmpFrom.set(SKID_STEER_BOOM_PIVOT_X + 2, 1.5, zLift);
        this.tmpTo.set(armPinX, armPinY, zLift);
        this.tmpDir.subVectors(this.tmpTo, this.tmpFrom);
        const span = this.tmpDir.length();
        const barrelLen = Math.min(span * 0.68, 16);
        if (span > 1e-4) {
          this.tmpMid.copy(this.tmpFrom).addScaledVector(this.tmpDir, barrelLen / span);
          const barrel = this.liftBarrels[s];
          const rod = this.liftRods[s];
          if (barrel && rod) {
            this.alignLink(barrel, this.tmpFrom, this.tmpMid);
            this.alignLink(rod, this.tmpMid, this.tmpTo);
          }
        }

        const zTilt = side * 7.2;
        this.tmpFrom.set(tiltBaseX, tiltBaseY, zTilt);
        this.tmpTo.set(tiltTipX, tiltTipY, zTilt);
        const tiltRod = this.tiltRods[s];
        if (tiltRod) {
          this.alignLink(tiltRod, this.tmpFrom, this.tmpTo);
        }
      }
    }

    // Update animated rubber track grouser cleats only when track scroll changed.
    const leftScroll = this.loader.leftTrackScroll;
    const rightScroll = this.loader.rightTrackScroll;
    const leftChanged = leftScroll !== this.lastLeftScroll;
    const rightChanged = rightScroll !== this.lastRightScroll;
    if (leftChanged || rightChanged) {
      if (leftChanged) {
        this.lastLeftScroll = leftScroll;
        this.updateTrackBelt(0, -TRACK_HALF_GAUGE, leftScroll);
      }
      if (rightChanged) {
        this.lastRightScroll = rightScroll;
        this.updateTrackBelt(CLEATS_PER_TRACK, TRACK_HALF_GAUGE, rightScroll);
      }
      this.trackCleats.instanceMatrix.needsUpdate = true;
    }

    // Sync scooped cargo inside the bucket only for the active terrain style when cargo changes.
    const cargoCount = Math.min(b.cargoCount, SKID_STEER_BUCKET_CAPACITY);
    if (this.terrainStyle === "blocky") {
      if (this.lastCargoRevision !== this.loader.cargoRevision) {
        this.syncCargoVoxels();
      }
    } else {
      this.cargoVoxels.count = cargoCount;
      this.cargoVoxels.visible = false;
      if (this.lastSmoothCargoRevision !== this.loader.cargoRevision) {
        this.syncSmoothCargoMesh();
      }
    }
  }

  private syncCargoVisibility(): void {
    const hasCargo = Math.min(this.loader.bucket.cargoCount, SKID_STEER_BUCKET_CAPACITY) > 0;
    const isSmooth = this.terrainStyle === "smooth";
    if (!isSmooth && this.lastCargoRevision !== this.loader.cargoRevision) {
      this.syncCargoVoxels();
    }
    this.cargoVoxels.visible = hasCargo && !isSmooth;
    if (isSmooth && hasCargo && this.lastSmoothCargoRevision !== this.loader.cargoRevision) {
      this.syncSmoothCargoMesh();
    }
    this.smoothCargoMesh.visible =
      hasCargo && isSmooth && this.smoothCargoMesh.geometry.drawRange.count > 0;
  }

  private syncCargoVoxels(): void {
    const loader = this.loader;
    const count = Math.min(loader.bucket.cargoCount, SKID_STEER_BUCKET_CAPACITY);
    this.lastCargoRevision = loader.cargoRevision;
    this.cargoVoxels.count = count;
    this.cargoVoxels.visible = count > 0 && this.terrainStyle === "blocky";
    if (count <= 0) {
      this.lastSmoothCargoRevision = loader.cargoRevision;
      this.smoothCargoMesh.visible = false;
      this.smoothCargoMesh.geometry.setDrawRange(0, 0);
      return;
    }

    const matrices = this.cargoMatrices;
    const colors = this.cargoColors;
    const cellX = loader.cargoCellX;
    const cellY = loader.cargoCellY;
    const cellZ = loader.cargoCellZ;
    const materials = loader.cargoMaterials;
    const shades = loader.cargoShades;
    const lut = DEFAULT_MATERIAL_PALETTE.linearRgbLut;

    for (let i = 0; i < count; i += 1) {
      const mOff = i * 16;
      matrices[mOff] = CARGO_VOXEL_SCALE;
      matrices[mOff + 1] = 0;
      matrices[mOff + 2] = 0;
      matrices[mOff + 3] = 0;

      matrices[mOff + 4] = 0;
      matrices[mOff + 5] = CARGO_VOXEL_SCALE;
      matrices[mOff + 6] = 0;
      matrices[mOff + 7] = 0;

      matrices[mOff + 8] = 0;
      matrices[mOff + 9] = 0;
      matrices[mOff + 10] = CARGO_VOXEL_SCALE;
      matrices[mOff + 11] = 0;

      matrices[mOff + 12] = SKID_STEER_CARGO_ORIGIN_X + (cellX[i] ?? 0);
      matrices[mOff + 13] = SKID_STEER_CARGO_ORIGIN_Y + (cellY[i] ?? 0);
      matrices[mOff + 14] = SKID_STEER_CARGO_ORIGIN_Z + (cellZ[i] ?? 0);
      matrices[mOff + 15] = 1;

      const mat = (materials[i] ?? MaterialId.Earth) as MaterialId;
      const shade = shades[i] ?? 0;
      const lutOff = DEFAULT_MATERIAL_PALETTE.colorOffset(mat, shade);
      const cOff = i * 3;
      colors[cOff] = lut[lutOff] ?? 0;
      colors[cOff + 1] = lut[lutOff + 1] ?? 0;
      colors[cOff + 2] = lut[lutOff + 2] ?? 0;
    }

    markAttributeUploadRange(this.cargoVoxels.instanceMatrix, count * 16);
    if (this.cargoVoxels.instanceColor) {
      markAttributeUploadRange(this.cargoVoxels.instanceColor, count * 3);
    }
  }

  private syncSmoothCargoMesh(): void {
    const loader = this.loader;
    const count = Math.min(loader.bucket.cargoCount, SKID_STEER_BUCKET_CAPACITY);
    this.lastSmoothCargoRevision = loader.cargoRevision;
    if (count <= 0) {
      this.smoothCargoMesh.visible = false;
      this.smoothCargoMesh.geometry.setDrawRange(0, 0);
      return;
    }

    const cw = this.cargoWorld;
    cw.clear();
    const cellX = loader.cargoCellX;
    const cellY = loader.cargoCellY;
    const cellZ = loader.cargoCellZ;
    const materials = loader.cargoMaterials;
    const shades = loader.cargoShades;

    for (let i = 0; i < count; i += 1) {
      const gx = cellX[i] ?? 0;
      const gy = cellY[i] ?? 0;
      const gz = cellZ[i] ?? 0;
      if (!cw.inBounds(gx, gy, gz)) continue;
      const mat = (materials[i] ?? MaterialId.Earth) as MaterialId;
      cw.setVoxel(gx, gy, gz, mat, shades[i] ?? 0);
    }

    meshSmoothVoxelChunk(cw, 0, 0, 0, this.cargoScratch, DEFAULT_MATERIAL_PALETTE);
    const layer = this.cargoScratch.opaque;
    const vertCount = layer.vertexCount;
    const idxCount = layer.indexCount;
    if (vertCount === 0 || idxCount === 0) {
      this.smoothCargoMesh.visible = false;
      this.smoothCargoMesh.geometry.setDrawRange(0, 0);
      return;
    }

    if (vertCount > this.smoothCargoVertCap || idxCount > this.smoothCargoIdxCap) {
      while (this.smoothCargoVertCap < vertCount) {
        this.smoothCargoVertCap *= 2;
      }
      while (this.smoothCargoIdxCap < idxCount) {
        this.smoothCargoIdxCap *= 2;
      }
      const oldGeo = this.smoothCargoMesh.geometry;
      const nextGeo = new THREE.BufferGeometry();
      this.smoothCargoPosAttr = createDynamicAttribute(
        new Float32Array(this.smoothCargoVertCap * 3),
        3,
      );
      this.smoothCargoNormAttr = createDynamicAttribute(
        new Float32Array(this.smoothCargoVertCap * 3),
        3,
      );
      this.smoothCargoColAttr = createDynamicAttribute(
        new Float32Array(this.smoothCargoVertCap * 3),
        3,
      );
      this.smoothCargoRoughAttr = createDynamicAttribute(
        new Float32Array(this.smoothCargoVertCap).fill(0.91),
        1,
      );
      const nextMeta = new Float32Array(this.smoothCargoVertCap * 4);
      for (let i = 0; i < this.smoothCargoVertCap; i += 1) {
        nextMeta[i * 4] = MaterialId.Earth;
        nextMeta[i * 4 + 1] = 1;
      }
      this.smoothCargoMetaAttr = createDynamicAttribute(nextMeta, 4);
      this.smoothCargoIdxAttr = createDynamicAttribute(new Uint32Array(this.smoothCargoIdxCap), 1);
      nextGeo.setAttribute("position", this.smoothCargoPosAttr);
      nextGeo.setAttribute("normal", this.smoothCargoNormAttr);
      nextGeo.setAttribute("color", this.smoothCargoColAttr);
      nextGeo.setAttribute("aRoughness", this.smoothCargoRoughAttr);
      nextGeo.setAttribute("aTerrainMeta", this.smoothCargoMetaAttr);
      nextGeo.setIndex(this.smoothCargoIdxAttr);
      this.smoothCargoMesh.geometry = nextGeo;
      oldGeo.dispose();
    }

    uploadAttributeRange(this.smoothCargoPosAttr, layer.positions, vertCount * 3);
    uploadAttributeRange(this.smoothCargoNormAttr, layer.normals, vertCount * 3);
    uploadAttributeRange(this.smoothCargoColAttr, layer.colors, vertCount * 3);
    if (layer.roughness) {
      uploadAttributeRange(this.smoothCargoRoughAttr, layer.roughness, vertCount);
    }
    if (layer.terrainMeta) {
      uploadAttributeRange(this.smoothCargoMetaAttr, layer.terrainMeta, vertCount * 4);
    }
    uploadAttributeRange(this.smoothCargoIdxAttr, layer.indices, idxCount);
    this.smoothCargoMesh.geometry.setDrawRange(0, idxCount);
    this.smoothCargoMesh.visible = this.terrainStyle === "smooth";
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.chassis.removeFromParent();
    this.chassis.clear();
    this.cargoVoxels.dispose();
    this.smoothCargoMesh.geometry.dispose();
    this.smoothCargoMaterial.dispose();
    this.trackCleats.dispose();
    for (const geometry of this.resources) {
      geometry.dispose();
    }
    this.resources.clear();
    this.beaconGlowMaterial.dispose();
    this.contactShadow.geometry.dispose();
    this.contactShadow.material.dispose();
    this.material.dispose();
    this.cargoMaterial.dispose();
  }

  private alignLink(mesh: Part, from: THREE.Vector3, to: THREE.Vector3): void {
    mesh.position.addVectors(from, to).multiplyScalar(0.5);
    this.tmpDir.subVectors(to, from);
    const span = this.tmpDir.length();
    mesh.scale.z = span;
    if (span > 1e-6) {
      mesh.quaternion.setFromUnitVectors(UNIT_Z, this.tmpDir.divideScalar(span));
    }
  }

  /** Place `CLEATS_PER_TRACK` grouser bars evenly around the stadium belt loop at `zTrack`. */
  private updateTrackBelt(offsetIndex: number, zTrack: number, scroll: number): void {
    const halfArc = Math.PI * TRACK_ROLLER_RADIUS;
    const spacing = TRACK_PERIMETER / CLEATS_PER_TRACK;
    const base = ((scroll % TRACK_PERIMETER) + TRACK_PERIMETER) % TRACK_PERIMETER;

    for (let i = 0; i < CLEATS_PER_TRACK; i += 1) {
      const s = (base + i * spacing) % TRACK_PERIMETER;
      let lx = 0;
      let ly = 0;
      let rotZ = 0;

      if (s < TRACK_STRAIGHT_LEN) {
        // Top run moving forward (+X) as scroll increases.
        lx = -TRACK_HALF_LEN + s;
        ly = TRACK_CENTER_Y + TRACK_ROLLER_RADIUS;
        rotZ = 0;
      } else if (s < TRACK_STRAIGHT_LEN + halfArc) {
        // Front idler semicircular wrap (+X end, top -> bottom).
        const a = (s - TRACK_STRAIGHT_LEN) / TRACK_ROLLER_RADIUS;
        lx = TRACK_HALF_LEN + Math.sin(a) * TRACK_ROLLER_RADIUS;
        ly = TRACK_CENTER_Y + Math.cos(a) * TRACK_ROLLER_RADIUS;
        rotZ = -a;
      } else if (s < 2 * TRACK_STRAIGHT_LEN + halfArc) {
        // Bottom ground-contact run moving rearward (-X) relative to chassis as vehicle moves forward.
        const d = s - (TRACK_STRAIGHT_LEN + halfArc);
        lx = TRACK_HALF_LEN - d;
        ly = TRACK_CENTER_Y - TRACK_ROLLER_RADIUS;
        rotZ = Math.PI;
      } else {
        // Rear drive sprocket wrap (-X end, bottom -> top).
        const a = (s - (2 * TRACK_STRAIGHT_LEN + halfArc)) / TRACK_ROLLER_RADIUS;
        lx = -TRACK_HALF_LEN - Math.sin(a) * TRACK_ROLLER_RADIUS;
        ly = TRACK_CENTER_Y - Math.cos(a) * TRACK_ROLLER_RADIUS;
        rotZ = Math.PI - a;
      }

      this.cleatPos.set(lx, ly, zTrack);
      this.cleatQuat.setFromAxisAngle(this.cleatAxisZ, rotZ);
      this.cleatMatrix.compose(this.cleatPos, this.cleatQuat, this.cleatScale);
      this.trackCleats.setMatrixAt(offsetIndex + i, this.cleatMatrix);
    }
  }
}
