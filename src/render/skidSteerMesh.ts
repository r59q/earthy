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
import { VoxelWorld } from "../sim/voxelWorld.ts";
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
import { ChunkMeshScratch } from "./voxelMeshBuffers.ts";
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
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.78,
  });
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
  private readonly cargoWorld = new VoxelWorld(
    SKID_STEER_CARGO_GRID_X,
    CARGO_SMOOTH_GRID_Y,
    SKID_STEER_CARGO_GRID_Z,
    1,
    CARGO_SMOOTH_CHUNK_SIZE,
  );
  private readonly cargoScratch = new ChunkMeshScratch(16);
  private smoothCargoPosAttr: THREE.BufferAttribute;
  private smoothCargoNormAttr: THREE.BufferAttribute;
  private smoothCargoColAttr: THREE.BufferAttribute;
  private smoothCargoRoughAttr: THREE.BufferAttribute;
  private smoothCargoIdxAttr: THREE.BufferAttribute;
  private smoothCargoVertCap = INITIAL_SMOOTH_CARGO_VERTS;
  private smoothCargoIdxCap = INITIAL_SMOOTH_CARGO_INDICES;
  private terrainStyle: TerrainStyle = "smooth";
  private lastCargoRevision = -1;
  private lastSmoothCargoRevision = -1;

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

    this.chassis = this.part(skidSteerChassisGeometry());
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
    this.smoothCargoIdxAttr = createDynamicAttribute(new Uint32Array(this.smoothCargoIdxCap), 1);
    smoothGeo.setAttribute("position", this.smoothCargoPosAttr);
    smoothGeo.setAttribute("normal", this.smoothCargoNormAttr);
    smoothGeo.setAttribute("color", this.smoothCargoColAttr);
    smoothGeo.setAttribute("aRoughness", this.smoothCargoRoughAttr);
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
    this.trackCleats.castShadow = true;
    this.trackCleats.receiveShadow = true;
    this.chassis.add(this.trackCleats);

    const barrelGeom = skidSteerCylinderBarrelGeometry();
    const rodGeom = skidSteerCylinderRodGeometry();
    this.liftBarrels = [this.part(barrelGeom), this.part(barrelGeom)];
    this.liftRods = [this.part(rodGeom), this.part(rodGeom)];
    this.tiltRods = [this.part(rodGeom), this.part(rodGeom)];
    this.chassis.add(...this.liftBarrels, ...this.liftRods, ...this.tiltRods);

    this.update();
  }

  private part(geometry: THREE.BufferGeometry): Part {
    this.resources.add(geometry);
    const mesh = new THREE.Mesh(geometry, this.material);
    mesh.castShadow = true;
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

  update(): void {
    if (this.disposed) {
      return;
    }
    const { chassis: body, bucket: b } = this.loader;
    this.chassis.position.set(body.x, body.y, body.z);
    this.chassis.quaternion.set(body.qx, body.qy, body.qz, body.qw).normalize();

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

    // Update animated rubber track grouser cleats along both belt oval loops.
    this.updateTrackBelt(0, -TRACK_HALF_GAUGE, this.loader.leftTrackScroll);
    this.updateTrackBelt(CLEATS_PER_TRACK, TRACK_HALF_GAUGE, this.loader.rightTrackScroll);
    this.trackCleats.instanceMatrix.needsUpdate = true;

    // Sync scooped cargo inside the bucket only when cargo actually changes.
    if (this.lastCargoRevision !== this.loader.cargoRevision) {
      this.syncCargoVoxels();
    }
    if (
      this.terrainStyle === "smooth" &&
      this.lastSmoothCargoRevision !== this.loader.cargoRevision
    ) {
      this.syncSmoothCargoMesh();
    }
  }

  private syncCargoVisibility(): void {
    const hasCargo = Math.min(this.loader.bucket.cargoCount, SKID_STEER_BUCKET_CAPACITY) > 0;
    const isSmooth = this.terrainStyle === "smooth";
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
      cw.set(gx, gy, gz, mat);
      cw.setShade(gx, gy, gz, shades[i] ?? 0);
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
      this.smoothCargoIdxAttr = createDynamicAttribute(new Uint32Array(this.smoothCargoIdxCap), 1);
      nextGeo.setAttribute("position", this.smoothCargoPosAttr);
      nextGeo.setAttribute("normal", this.smoothCargoNormAttr);
      nextGeo.setAttribute("color", this.smoothCargoColAttr);
      nextGeo.setAttribute("aRoughness", this.smoothCargoRoughAttr);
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
