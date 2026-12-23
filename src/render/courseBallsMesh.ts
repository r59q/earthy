import * as THREE from "three";
import type {
  CourseBall,
  CourseBallColorId,
  CourseBallRenderTransform,
  CourseBallSystem,
} from "../sim/courseBalls.ts";
import { clampAlpha } from "../sim/quat.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import { createDynamicInstancedAttribute, markAttributeUploadRange } from "./bufferAttributes.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

interface BallColorScheme {
  readonly primary: number;
  readonly secondary: number;
  readonly stripe: number;
}

const BALL_PALETTE: Record<CourseBallColorId, BallColorScheme> = {
  coral: { primary: 0xf05a42, secondary: 0xb83528, stripe: 0xfff3d8 },
  amber: { primary: 0xf4a829, secondary: 0xc27616, stripe: 0xfff5dc },
  sky: { primary: 0x3b9be8, secondary: 0x1e66a8, stripe: 0xf0f7ff },
  mint: { primary: 0x2ec49c, secondary: 0x1b856b, stripe: 0xecfff8 },
  violet: { primary: 0x9b6ae8, secondary: 0x673eab, stripe: 0xf6f0ff },
};

/**
 * Create a unit-radius spherical ball geometry with bold meridian panels and a contrasting
 * equatorial stripe + polar caps so 3D rolling and spin read crisply under studio lighting.
 */
export function createCourseBallGeometry(colorId: CourseBallColorId): THREE.BufferGeometry {
  const scheme = BALL_PALETTE[colorId];
  const base = new THREE.IcosahedronGeometry(1, 2);
  const nonIndexed = base.index ? base.toNonIndexed() : base;
  if (nonIndexed !== base) {
    base.dispose();
  }

  const posAttr = nonIndexed.getAttribute("position") as THREE.BufferAttribute;
  const pos = posAttr.array as Float32Array;
  const vertexCount = posAttr.count;

  const primary = new THREE.Color(scheme.primary);
  const secondary = new THREE.Color(scheme.secondary);
  const stripe = new THREE.Color(scheme.stripe);
  const paletteColors = [primary, secondary, stripe] as const;

  const outPositions: number[] = [];
  const outNormals: number[] = [];
  const outColors: number[] = [];
  const outIndices: number[] = [];
  const vertexMap = new Map<string, number>();

  for (let i = 0; i < vertexCount; i += 3) {
    const o0 = i * 3;
    const o1 = (i + 1) * 3;
    const o2 = (i + 2) * 3;
    const cx = ((pos[o0] ?? 0) + (pos[o1] ?? 0) + (pos[o2] ?? 0)) / 3;
    const cy = ((pos[o0 + 1] ?? 0) + (pos[o1 + 1] ?? 0) + (pos[o2 + 1] ?? 0)) / 3;
    const cz = ((pos[o0 + 2] ?? 0) + (pos[o1 + 2] ?? 0) + (pos[o2 + 2] ?? 0)) / 3;
    const len = Math.max(1e-6, Math.hypot(cx, cy, cz));
    const nx = cx / len;
    const ny = cy / len;
    const nz = cz / len;

    let colorSlot: 0 | 1 | 2;
    if (Math.abs(ny) < 0.14 || Math.abs(ny) > 0.88) {
      colorSlot = 2;
    } else {
      // 6 alternating beach-ball / test-ball meridian panels.
      const angle = Math.atan2(nz, nx) + Math.PI;
      const sector = Math.floor((angle / (Math.PI * 2)) * 6) % 2;
      const flip = ny < 0 ? 1 : 0;
      colorSlot = (sector ^ flip) === 0 ? 0 : 1;
    }
    const color = paletteColors[colorSlot];

    for (let v = 0; v < 3; v += 1) {
      const pOff = (i + v) * 3;
      const px = pos[pOff] ?? 0;
      const py = pos[pOff + 1] ?? 0;
      const pz = pos[pOff + 2] ?? 0;
      const key = `${Math.round(px * 1000)},${Math.round(py * 1000)},${Math.round(pz * 1000)},${colorSlot}`;
      let idx = vertexMap.get(key);
      if (idx === undefined) {
        idx = outPositions.length / 3;
        vertexMap.set(key, idx);
        outPositions.push(px, py, pz);
        const vLen = Math.max(1e-6, Math.hypot(px, py, pz));
        outNormals.push(px / vLen, py / vLen, pz / vLen);
        outColors.push(color.r, color.g, color.b);
      }
      outIndices.push(idx);
    }
  }

  nonIndexed.dispose();

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(outPositions), 3));
  geometry.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(outNormals), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(outColors), 3));
  geometry.setIndex(outIndices);
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 1.02);
  return geometry;
}

interface ColorInstancedBatch {
  readonly mesh: THREE.InstancedMesh;
  readonly matrices: Float32Array;
  readonly ballIndices: number[];
}

/**
 * Dynamic 3D scene overlay rendering all interactive Drive course balls with smooth
 * `alpha` pose interpolation, shadow casting/receiving, per-color instanced batching,
 * and deterministic resource cleanup.
 */
export class CourseBallsOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();
  readonly meshes: THREE.Mesh[];
  readonly instancedMeshes: THREE.InstancedMesh[] = [];

  private readonly balls: readonly CourseBall[];
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.06,
  });
  private readonly geometries = new Map<CourseBallColorId, THREE.BufferGeometry>();
  private readonly batches: ColorInstancedBatch[] = [];
  private readonly lastPoses: Float64Array;
  private posesInitialized = false;
  private readonly poseScratch: CourseBallRenderTransform = {
    x: 0,
    y: 0,
    z: 0,
    qx: 0,
    qy: 0,
    qz: 0,
    qw: 1,
    radius: 1,
    visible: false,
  };
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpMat = new THREE.Matrix4();
  private disposed = false;

  constructor(system: Pick<CourseBallSystem, "balls">) {
    this.group.name = "course-balls";
    this.balls = system.balls;
    this.lastPoses = new Float64Array(this.balls.length * 9);

    const byColor = new Map<CourseBallColorId, number[]>();
    this.meshes = this.balls.map((ball, index) => {
      let geometry = this.geometries.get(ball.color);
      if (!geometry) {
        geometry = createCourseBallGeometry(ball.color);
        this.geometries.set(ball.color, geometry);
      }
      let list = byColor.get(ball.color);
      if (!list) {
        list = [];
        byColor.set(ball.color, list);
      }
      list.push(index);

      // Lightweight unmounted proxy mesh preserving per-ball transform inspection for callers/tests.
      const proxy = new THREE.Mesh(geometry, this.material);
      proxy.name = `course-ball-${index}`;
      return proxy;
    });

    for (const [colorId, ballIndices] of byColor) {
      const geometry = this.geometries.get(colorId);
      if (!geometry || ballIndices.length === 0) continue;
      const matrices = new Float32Array(ballIndices.length * 16);
      const inst = new THREE.InstancedMesh(geometry, this.material, ballIndices.length);
      inst.name = `course-balls-${colorId}`;
      inst.instanceMatrix = createDynamicInstancedAttribute(matrices, 16);
      inst.castShadow = true;
      inst.receiveShadow = true;
      inst.frustumCulled = false;
      inst.count = 0;
      inst.visible = false;
      this.group.add(inst);
      this.instancedMeshes.push(inst);
      this.batches.push({ mesh: inst, matrices, ballIndices });
    }

    this.syncPoses(1);
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  update(_world: VoxelWorld, alpha = 1, _elapsedSeconds = 0): void {
    if (this.disposed) {
      return;
    }
    this.syncPoses(clampAlpha(alpha));
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.group.removeFromParent();
    this.group.clear();
    for (const batch of this.batches) {
      batch.mesh.dispose();
    }
    this.batches.length = 0;
    this.instancedMeshes.length = 0;
    for (const geometry of this.geometries.values()) {
      geometry.dispose();
    }
    this.geometries.clear();
    this.material.dispose();
  }

  private syncPoses(alpha: number): void {
    const lp = this.lastPoses;
    const init = this.posesInitialized;
    this.posesInitialized = true;

    for (let b = 0; b < this.batches.length; b += 1) {
      const batch = this.batches[b];
      if (!batch) continue;
      let batchDirty = !init;
      const indices = batch.ballIndices;

      for (let k = 0; k < indices.length; k += 1) {
        const i = indices[k] ?? 0;
        const ball = this.balls[i];
        const proxy = this.meshes[i];
        if (!ball || !proxy) continue;
        const pose = ball.interpolate(alpha, this.poseScratch);
        const visNum = pose.visible ? 1 : 0;
        const pOff = i * 9;
        if (
          !init ||
          lp[pOff] !== visNum ||
          (pose.visible &&
            (lp[pOff + 1] !== pose.x ||
              lp[pOff + 2] !== pose.y ||
              lp[pOff + 3] !== pose.z ||
              lp[pOff + 4] !== pose.qx ||
              lp[pOff + 5] !== pose.qy ||
              lp[pOff + 6] !== pose.qz ||
              lp[pOff + 7] !== pose.qw ||
              lp[pOff + 8] !== pose.radius))
        ) {
          lp[pOff] = visNum;
          lp[pOff + 1] = pose.x;
          lp[pOff + 2] = pose.y;
          lp[pOff + 3] = pose.z;
          lp[pOff + 4] = pose.qx;
          lp[pOff + 5] = pose.qy;
          lp[pOff + 6] = pose.qz;
          lp[pOff + 7] = pose.qw;
          lp[pOff + 8] = pose.radius;
          batchDirty = true;

          proxy.visible = pose.visible;
          if (pose.visible) {
            proxy.position.set(pose.x, pose.y, pose.z);
            proxy.quaternion.set(pose.qx, pose.qy, pose.qz, pose.qw);
            proxy.scale.setScalar(pose.radius);
          }
        }
      }

      if (!batchDirty) {
        continue;
      }

      let visibleCount = 0;
      for (let k = 0; k < indices.length; k += 1) {
        const i = indices[k] ?? 0;
        const pOff = i * 9;
        if (lp[pOff] === 0) continue;
        this.tmpPos.set(lp[pOff + 1] ?? 0, lp[pOff + 2] ?? 0, lp[pOff + 3] ?? 0);
        this.tmpQuat.set(
          lp[pOff + 4] ?? 0,
          lp[pOff + 5] ?? 0,
          lp[pOff + 6] ?? 0,
          lp[pOff + 7] ?? 1,
        );
        this.tmpScale.setScalar(lp[pOff + 8] ?? 1);
        this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
        this.tmpMat.toArray(batch.matrices, visibleCount * 16);
        visibleCount += 1;
      }

      batch.mesh.count = visibleCount;
      batch.mesh.visible = visibleCount > 0;
      if (visibleCount > 0) {
        markAttributeUploadRange(batch.mesh.instanceMatrix, visibleCount * 16);
      }
    }
  }
}
