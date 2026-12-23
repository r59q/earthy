import * as THREE from "three";
import {
  EXCAVATOR_BOOM_LENGTH,
  EXCAVATOR_BOOM_PIVOT_X,
  EXCAVATOR_BOOM_PIVOT_Y,
  EXCAVATOR_BUCKET_CAPACITY,
  EXCAVATOR_CARGO_GRID_X,
  EXCAVATOR_CARGO_GRID_Z,
  EXCAVATOR_CARGO_ORIGIN_X,
  EXCAVATOR_CARGO_ORIGIN_Y,
  EXCAVATOR_CARGO_ORIGIN_Z,
  EXCAVATOR_RIDE_HEIGHT,
  EXCAVATOR_STICK_LENGTH,
  EXCAVATOR_TRACK_GAUGE,
  EXCAVATOR_TRACK_LENGTH,
  type Excavator,
} from "../sim/excavator.ts";
import { MaterialId } from "../sim/materials.ts";
import { CHUNK_DENSE, VoxelChunkStorage } from "../sim/voxelStorage.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import {
  createDynamicAttribute,
  createDynamicInstancedAttribute,
  markAttributeUploadRange,
  uploadAttributeRange,
} from "./bufferAttributes.ts";
import {
  excavatorBoomGeometry,
  excavatorBucketGeometry,
  excavatorCabGlassGeometry,
  excavatorCleatGeometry,
  excavatorCylinderBarrelGeometry,
  excavatorCylinderRodGeometry,
  excavatorHouseGeometry,
  excavatorLinkBarGeometry,
  excavatorStickGeometry,
  excavatorUndercarriageGeometry,
} from "./excavatorParts.ts";
import { DEFAULT_MATERIAL_PALETTE } from "./materialPalette.ts";
import { meshSmoothVoxelChunk } from "./smoothVoxelMesher.ts";
import { createTerrainMaterial } from "./terrainShader.ts";
import {
  createCabGlassMaterial,
  createContactShadowMesh,
  createVehicleMaterial,
  dirtTintForMaterial,
  type VehicleShaderUniforms,
} from "./vehicleMaterial.ts";
import { ChunkMeshScratch } from "./voxelMeshBuffers.ts";
import type { MeshWorld } from "./voxelMesher.ts";
import type { TerrainStyle, VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const UNIT_Z = new THREE.Vector3(0, 0, 1);
const CLEATS_PER_TRACK = 22;
const TRACK_ROLLER_RADIUS = 6.55;
const TRACK_STRAIGHT_LEN = EXCAVATOR_TRACK_LENGTH;
const TRACK_PERIMETER = 2 * TRACK_STRAIGHT_LEN + 2 * Math.PI * TRACK_ROLLER_RADIUS;
const TRACK_CENTER_Y = -EXCAVATOR_RIDE_HEIGHT + 6.5;
const TRACK_HALF_LEN = TRACK_STRAIGHT_LEN * 0.5;
const TRACK_HALF_GAUGE = EXCAVATOR_TRACK_GAUGE * 0.5;
const CARGO_VOXEL_SCALE = 1.01;
const CARGO_SMOOTH_GRID_Y = 14;
const CARGO_SMOOTH_CHUNK_SIZE = Math.max(
  EXCAVATOR_CARGO_GRID_X,
  CARGO_SMOOTH_GRID_Y,
  EXCAVATOR_CARGO_GRID_Z,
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
 * 3D Three.js overlay for the tracked hydraulic crawler excavator:
 * - Crawler undercarriage with independently scrolling steel grouser cleats (`InstancedMesh`)
 * - 360° rotating upper house (turret, offset ROPS cab, counterweight, exhaust)
 * - Articulated goose-neck boom, dipper stick, and backhoe digging bucket
 * - Live telescoping hydraulic cylinders (twin boom lift, stick crowd, bucket curl + H-link)
 * - Dynamic dug-earth cargo mesh inside the bucket supporting both Smooth and Blocky styles
 */
export class ExcavatorMeshOverlay implements VoxelSceneOverlay {
  private readonly excavator: Excavator;
  private readonly material: THREE.MeshStandardMaterial;
  private readonly vehicleUniforms: VehicleShaderUniforms;
  private readonly cabGlassMaterial: THREE.MeshPhysicalMaterial;
  private readonly cabGlassMesh: THREE.Mesh;
  private readonly beaconGlowMaterial: THREE.SpriteMaterial;
  private readonly beaconGlowSprite: THREE.Sprite;
  private readonly contactShadow: {
    mesh: THREE.Mesh;
    geometry: THREE.PlaneGeometry;
    material: THREE.MeshBasicMaterial;
  };
  private dirtAmount = 0.12;
  private readonly cargoMaterial = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    roughness: 0.94,
    metalness: 0,
  });
  private readonly smoothCargoMaterial: THREE.MeshStandardMaterial;
  private readonly resources = new Set<THREE.BufferGeometry>();

  readonly chassis: Part;
  readonly house: Part;
  readonly boom: Part;
  readonly stick: Part;
  readonly bucket: Part;
  readonly trackCleats: THREE.InstancedMesh;
  readonly boomBarrels: readonly [Part, Part];
  readonly boomRods: readonly [Part, Part];
  readonly stickBarrel: Part;
  readonly stickRod: Part;
  readonly bucketBarrel: Part;
  readonly bucketRod: Part;
  readonly bucketLink: Part;
  readonly bucketGuide: Part;
  /** Discrete 1×1×1 instanced voxel cubes piled inside the backhoe bucket (blocky mode). */
  readonly cargoVoxels: THREE.InstancedMesh;
  /** Smooth Surface Nets organic dirt mound inside the bucket (smooth mode). */
  readonly smoothCargoMesh: THREE.Mesh;

  private readonly cargoMatrices = new Float32Array(EXCAVATOR_BUCKET_CAPACITY * 16);
  private readonly cargoColors = new Float32Array(EXCAVATOR_BUCKET_CAPACITY * 3);
  private readonly cargoWorld = new CargoMeshWorld(
    EXCAVATOR_CARGO_GRID_X,
    CARGO_SMOOTH_GRID_Y,
    EXCAVATOR_CARGO_GRID_Z,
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
  private lastSlewAngle = Number.NaN;
  private lastBoomAngle = Number.NaN;
  private lastStickAngle = Number.NaN;
  private lastStickPivotX = Number.NaN;
  private lastStickPivotY = Number.NaN;
  private lastPinX = Number.NaN;
  private lastPinY = Number.NaN;
  private lastBucketPlaneAngle = Number.NaN;

  private readonly tmpFrom = new THREE.Vector3();
  private readonly tmpTo = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();
  private readonly tmpJoint = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly cleatMatrix = new THREE.Matrix4();
  private readonly cleatPos = new THREE.Vector3();
  private readonly cleatQuat = new THREE.Quaternion();
  private readonly cleatScale = new THREE.Vector3(1, 1, 1);
  private readonly cleatAxisZ = new THREE.Vector3(0, 0, 1);
  private disposed = false;

  constructor(excavator: Excavator) {
    this.excavator = excavator;
    const matBundle = createVehicleMaterial();
    this.material = matBundle.material;
    this.vehicleUniforms = matBundle.uniforms;

    this.chassis = this.part(excavatorUndercarriageGeometry());
    this.contactShadow = createContactShadowMesh(
      EXCAVATOR_TRACK_LENGTH * 1.48,
      EXCAVATOR_TRACK_GAUGE * 1.65,
      0.56,
    );
    this.contactShadow.mesh.position.set(0, -EXCAVATOR_RIDE_HEIGHT + 0.35, 0);
    this.chassis.add(this.contactShadow.mesh);

    this.house = this.part(excavatorHouseGeometry());
    this.chassis.add(this.house);

    // Reflective tinted cab glass panes inside the ROPS frame.
    const glassGeo = excavatorCabGlassGeometry();
    this.resources.add(glassGeo);
    this.cabGlassMaterial = createCabGlassMaterial();
    this.cabGlassMesh = new THREE.Mesh(glassGeo, this.cabGlassMaterial);
    this.cabGlassMesh.name = "excavator-cab-glass";
    this.cabGlassMesh.renderOrder = 2;
    this.house.add(this.cabGlassMesh);

    // Lightweight additive radial glow sprite paired with HDR VEHICLE_PBR.BEACON dome.
    this.beaconGlowMaterial = new THREE.SpriteMaterial({
      map: getSharedBeaconGlowTexture(),
      color: 0xff9b28,
      transparent: true,
      opacity: 0.45,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.beaconGlowSprite = new THREE.Sprite(this.beaconGlowMaterial);
    this.beaconGlowSprite.name = "excavator-beacon-glow";
    this.beaconGlowSprite.position.set(-1.2, 37.5, -9.8);
    this.beaconGlowSprite.scale.set(11, 11, 1);
    this.beaconGlowSprite.renderOrder = 3;
    this.house.add(this.beaconGlowSprite);

    this.boom = this.part(excavatorBoomGeometry());
    this.boom.position.set(EXCAVATOR_BOOM_PIVOT_X, EXCAVATOR_BOOM_PIVOT_Y, 0);
    this.house.add(this.boom);

    this.stick = this.part(excavatorStickGeometry());
    this.house.add(this.stick);

    this.bucket = this.part(excavatorBucketGeometry());
    this.house.add(this.bucket);

    // Blocky instanced cargo voxels inside the bucket.
    const cargoVoxelGeom = new THREE.BoxGeometry(1, 1, 1);
    this.resources.add(cargoVoxelGeom);
    this.cargoVoxels = new THREE.InstancedMesh(
      cargoVoxelGeom,
      this.cargoMaterial,
      EXCAVATOR_BUCKET_CAPACITY,
    );
    this.cargoVoxels.instanceMatrix = createDynamicInstancedAttribute(this.cargoMatrices, 16);
    this.cargoVoxels.instanceColor = createDynamicInstancedAttribute(this.cargoColors, 3);
    this.cargoVoxels.count = 0;
    this.cargoVoxels.castShadow = true;
    this.cargoVoxels.receiveShadow = true;
    this.cargoVoxels.frustumCulled = false;
    this.cargoVoxels.visible = false;
    this.bucket.add(this.cargoVoxels);

    // Smooth Surface Nets organic dirt pile inside the bucket.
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
    this.smoothCargoMesh.name = "excavator-smooth-cargo";
    this.smoothCargoMesh.position.set(
      EXCAVATOR_CARGO_ORIGIN_X - 0.5,
      EXCAVATOR_CARGO_ORIGIN_Y - 0.5,
      EXCAVATOR_CARGO_ORIGIN_Z - 0.5,
    );
    this.smoothCargoMesh.castShadow = true;
    this.smoothCargoMesh.receiveShadow = true;
    this.smoothCargoMesh.frustumCulled = false;
    this.smoothCargoMesh.visible = false;
    this.bucket.add(this.smoothCargoMesh);

    // Scrolling crawler track shoes.
    const cleatGeom = excavatorCleatGeometry();
    this.resources.add(cleatGeom);
    this.trackCleats = new THREE.InstancedMesh(cleatGeom, this.material, CLEATS_PER_TRACK * 2);
    this.trackCleats.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.trackCleats.castShadow = true;
    this.trackCleats.receiveShadow = true;
    this.chassis.add(this.trackCleats);

    // Hydraulic cylinders & bucket curl linkage (all in house-local space).
    const barrelGeom = excavatorCylinderBarrelGeometry();
    const rodGeom = excavatorCylinderRodGeometry();
    const linkGeom = excavatorLinkBarGeometry();
    this.boomBarrels = [this.part(barrelGeom), this.part(barrelGeom)];
    this.boomRods = [this.part(rodGeom, false), this.part(rodGeom, false)];
    this.stickBarrel = this.part(barrelGeom);
    this.stickRod = this.part(rodGeom, false);
    this.bucketBarrel = this.part(barrelGeom);
    this.bucketRod = this.part(rodGeom, false);
    this.bucketLink = this.part(linkGeom, false);
    this.bucketGuide = this.part(linkGeom, false);
    this.house.add(
      ...this.boomBarrels,
      ...this.boomRods,
      this.stickBarrel,
      this.stickRod,
      this.bucketBarrel,
      this.bucketRod,
      this.bucketLink,
      this.bucketGuide,
    );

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
    const { chassis: body, arm: a } = this.excavator;

    // Pulse amber roof beacon and update dynamic mud/soil weathering from tracks & bucket cargo.
    const beaconPulse = 0.5 + 0.5 * Math.sin(elapsedSeconds * 5.8);
    this.vehicleUniforms.uBeaconPulse.value = beaconPulse;
    this.beaconGlowMaterial.opacity = 0.22 + beaconPulse * 0.52;
    const glowScale = 9 + beaconPulse * 5;
    this.beaconGlowSprite.scale.set(glowScale, glowScale, 1);

    if (Math.abs(this.excavator.speed) > 0.5 || a.cargoCount > 0) {
      let dirtTint: readonly [number, number, number] | null = null;
      for (let i = 0; i < this.excavator.tracks.length; i += 1) {
        const tr = this.excavator.tracks[i];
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

    if (a.slewAngle !== this.lastSlewAngle) {
      this.lastSlewAngle = a.slewAngle;
      // Rotate upper house around chassis +Y (`-slewAngle` matches Earthy's `Ry(-heading)` convention).
      this.house.rotation.set(0, -a.slewAngle, 0);
    }

    if (
      a.boomAngle !== this.lastBoomAngle ||
      a.stickAngle !== this.lastStickAngle ||
      a.stickPivotHouseX !== this.lastStickPivotX ||
      a.stickPivotHouseY !== this.lastStickPivotY ||
      a.pinHouseX !== this.lastPinX ||
      a.pinHouseY !== this.lastPinY ||
      a.bucketPlaneAngle !== this.lastBucketPlaneAngle
    ) {
      this.lastBoomAngle = a.boomAngle;
      this.lastStickAngle = a.stickAngle;
      this.lastStickPivotX = a.stickPivotHouseX;
      this.lastStickPivotY = a.stickPivotHouseY;
      this.lastPinX = a.pinHouseX;
      this.lastPinY = a.pinHouseY;
      this.lastBucketPlaneAngle = a.bucketPlaneAngle;

      // Articulate boom, dipper stick, and backhoe bucket in house XY plane.
      const armAngle = a.boomAngle + a.stickAngle;
      this.boom.rotation.set(0, 0, a.boomAngle);
      this.stick.position.set(a.stickPivotHouseX, a.stickPivotHouseY, 0);
      this.stick.rotation.set(0, 0, armAngle);
      this.bucket.position.set(a.pinHouseX, a.pinHouseY, 0);
      this.bucket.rotation.set(0, 0, a.bucketPlaneAngle);

      // 1. Twin telescoping boom-lift hydraulic cylinders (lower house lugs -> boom knee).
      const cosB = Math.cos(a.boomAngle);
      const sinB = Math.sin(a.boomAngle);
      const kneeLocalX = EXCAVATOR_BOOM_LENGTH * 0.5 - 2.0;
      const kneeLocalY = 6.2;
      const kneeHouseX = EXCAVATOR_BOOM_PIVOT_X + kneeLocalX * cosB - kneeLocalY * sinB;
      const kneeHouseY = EXCAVATOR_BOOM_PIVOT_Y + kneeLocalX * sinB + kneeLocalY * cosB;

      for (let s = 0; s < 2; s += 1) {
        const zSide = (s === 0 ? -1 : 1) * 5.2;
        this.tmpFrom.set(13.0, 5.2, zSide);
        this.tmpTo.set(kneeHouseX, kneeHouseY, zSide);
        const barrel = this.boomBarrels[s];
        const rod = this.boomRods[s];
        if (barrel && rod) {
          this.alignCylinder(barrel, rod, this.tmpFrom, this.tmpTo, 19);
        }
      }

      // 2. Heavy stick crowd hydraulic cylinder (boom top bracket -> stick rear lever horn).
      const stickCylBaseLX = EXCAVATOR_BOOM_LENGTH * 0.5 - 3.0;
      const stickCylBaseLY = 12.8;
      const stickCylBaseHX = EXCAVATOR_BOOM_PIVOT_X + stickCylBaseLX * cosB - stickCylBaseLY * sinB;
      const stickCylBaseHY = EXCAVATOR_BOOM_PIVOT_Y + stickCylBaseLX * sinB + stickCylBaseLY * cosB;

      const cosA = Math.cos(armAngle);
      const sinA = Math.sin(armAngle);
      const hornHX = a.stickPivotHouseX + -9.2 * cosA - 3.8 * sinA;
      const hornHY = a.stickPivotHouseY + -9.2 * sinA + 3.8 * cosA;
      this.tmpFrom.set(stickCylBaseHX, stickCylBaseHY, 0);
      this.tmpTo.set(hornHX, hornHY, 0);
      this.alignCylinder(this.stickBarrel, this.stickRod, this.tmpFrom, this.tmpTo, 20);

      // 3. Bucket curl hydraulic cylinder + 4-bar H-link on the stick front.
      const buckCylBaseHX = a.stickPivotHouseX + 6.5 * cosA - 4.6 * sinA;
      const buckCylBaseHY = a.stickPivotHouseY + 6.5 * sinA + 4.6 * cosA;

      const guideBaseHX = a.stickPivotHouseX + (EXCAVATOR_STICK_LENGTH - 7.5) * cosA - 2.0 * sinA;
      const guideBaseHY = a.stickPivotHouseY + (EXCAVATOR_STICK_LENGTH - 7.5) * sinA + 2.0 * cosA;

      const cosP = Math.cos(a.bucketPlaneAngle);
      const sinP = Math.sin(a.bucketPlaneAngle);
      const earHX = a.pinHouseX + -5.4 * cosP - -0.8 * sinP;
      const earHY = a.pinHouseY + -5.4 * sinP + -0.8 * cosP;

      // Place the floating H-link knuckle cleanly along the offset above the stick-tip guide lug.
      const knuckleOffset = 5.4;
      const knuckleHX = (guideBaseHX + earHX) * 0.5 - sinA * knuckleOffset;
      const knuckleHY = (guideBaseHY + earHY) * 0.5 + cosA * knuckleOffset;

      this.tmpFrom.set(buckCylBaseHX, buckCylBaseHY, 0);
      this.tmpJoint.set(knuckleHX, knuckleHY, 0);
      this.alignCylinder(this.bucketBarrel, this.bucketRod, this.tmpFrom, this.tmpJoint, 16);

      this.tmpFrom.set(guideBaseHX, guideBaseHY, 0);
      this.alignLink(this.bucketGuide, this.tmpFrom, this.tmpJoint);
      this.tmpTo.set(earHX, earHY, 0);
      this.alignLink(this.bucketLink, this.tmpJoint, this.tmpTo);
    }

    // 4. Update scrolling crawler steel grouser cleats only when tracks actually moved.
    const leftScroll = this.excavator.leftTrackScroll;
    const rightScroll = this.excavator.rightTrackScroll;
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

    // 5. Sync dug cargo pile inside the bucket only for the active terrain style when cargo changes.
    const cargoCount = Math.min(a.cargoCount, EXCAVATOR_BUCKET_CAPACITY);
    if (this.terrainStyle === "blocky") {
      if (this.lastCargoRevision !== this.excavator.cargoRevision) {
        this.syncCargoVoxels();
      }
    } else {
      this.cargoVoxels.count = cargoCount;
      this.cargoVoxels.visible = false;
      if (this.lastSmoothCargoRevision !== this.excavator.cargoRevision) {
        this.syncSmoothCargoMesh();
      }
    }
  }

  private syncCargoVisibility(): void {
    const hasCargo = Math.min(this.excavator.arm.cargoCount, EXCAVATOR_BUCKET_CAPACITY) > 0;
    const isSmooth = this.terrainStyle === "smooth";
    if (!isSmooth && this.lastCargoRevision !== this.excavator.cargoRevision) {
      this.syncCargoVoxels();
    }
    this.cargoVoxels.visible = hasCargo && !isSmooth;
    if (isSmooth && hasCargo && this.lastSmoothCargoRevision !== this.excavator.cargoRevision) {
      this.syncSmoothCargoMesh();
    }
    this.smoothCargoMesh.visible =
      hasCargo && isSmooth && this.smoothCargoMesh.geometry.drawRange.count > 0;
  }

  private syncCargoVoxels(): void {
    const ex = this.excavator;
    const count = Math.min(ex.arm.cargoCount, EXCAVATOR_BUCKET_CAPACITY);
    this.lastCargoRevision = ex.cargoRevision;
    this.cargoVoxels.count = count;
    this.cargoVoxels.visible = count > 0 && this.terrainStyle === "blocky";
    if (count <= 0) {
      this.lastSmoothCargoRevision = ex.cargoRevision;
      this.smoothCargoMesh.visible = false;
      this.smoothCargoMesh.geometry.setDrawRange(0, 0);
      return;
    }

    const matrices = this.cargoMatrices;
    const colors = this.cargoColors;
    const cellX = ex.cargoCellX;
    const cellY = ex.cargoCellY;
    const cellZ = ex.cargoCellZ;
    const materials = ex.cargoMaterials;
    const shades = ex.cargoShades;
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

      matrices[mOff + 12] = EXCAVATOR_CARGO_ORIGIN_X + (cellX[i] ?? 0);
      matrices[mOff + 13] = EXCAVATOR_CARGO_ORIGIN_Y + (cellY[i] ?? 0);
      matrices[mOff + 14] = EXCAVATOR_CARGO_ORIGIN_Z + (cellZ[i] ?? 0);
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
    const ex = this.excavator;
    const count = Math.min(ex.arm.cargoCount, EXCAVATOR_BUCKET_CAPACITY);
    this.lastSmoothCargoRevision = ex.cargoRevision;
    if (count <= 0) {
      this.smoothCargoMesh.visible = false;
      this.smoothCargoMesh.geometry.setDrawRange(0, 0);
      return;
    }

    const cw = this.cargoWorld;
    cw.clear();
    const cellX = ex.cargoCellX;
    const cellY = ex.cargoCellY;
    const cellZ = ex.cargoCellZ;
    const materials = ex.cargoMaterials;
    const shades = ex.cargoShades;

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
    this.house.clear();
    this.bucket.clear();
    this.cargoVoxels.dispose();
    this.smoothCargoMesh.geometry.dispose();
    this.smoothCargoMaterial.dispose();
    this.trackCleats.dispose();
    for (const geometry of this.resources) {
      geometry.dispose();
    }
    this.resources.clear();
    this.cabGlassMaterial.dispose();
    this.beaconGlowMaterial.dispose();
    this.contactShadow.geometry.dispose();
    this.contactShadow.material.dispose();
    this.material.dispose();
    this.cargoMaterial.dispose();
  }

  private alignCylinder(
    barrel: Part,
    rod: Part,
    from: THREE.Vector3,
    to: THREE.Vector3,
    maxBarrelLen: number,
  ): void {
    this.tmpDir.subVectors(to, from);
    const span = this.tmpDir.length();
    if (span <= 1e-4) {
      return;
    }
    const barrelLen = Math.min(span * 0.64, maxBarrelLen);
    this.tmpMid.copy(from).addScaledVector(this.tmpDir, barrelLen / span);
    this.alignLink(barrel, from, this.tmpMid);
    this.alignLink(rod, this.tmpMid, to);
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

  /** Place `CLEATS_PER_TRACK` steel grouser shoes evenly around the oval track loop at `zTrack`. */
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
        lx = -TRACK_HALF_LEN + s;
        ly = TRACK_CENTER_Y + TRACK_ROLLER_RADIUS;
        rotZ = 0;
      } else if (s < TRACK_STRAIGHT_LEN + halfArc) {
        const a = (s - TRACK_STRAIGHT_LEN) / TRACK_ROLLER_RADIUS;
        lx = TRACK_HALF_LEN + Math.sin(a) * TRACK_ROLLER_RADIUS;
        ly = TRACK_CENTER_Y + Math.cos(a) * TRACK_ROLLER_RADIUS;
        rotZ = -a;
      } else if (s < 2 * TRACK_STRAIGHT_LEN + halfArc) {
        const d = s - (TRACK_STRAIGHT_LEN + halfArc);
        lx = TRACK_HALF_LEN - d;
        ly = TRACK_CENTER_Y - TRACK_ROLLER_RADIUS;
        rotZ = Math.PI;
      } else {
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
