import * as THREE from "three";
import type {
  CourseBall,
  CourseBallColorId,
  CourseBallRenderTransform,
  CourseBallSystem,
} from "../sim/courseBalls.ts";
import { clampAlpha } from "../sim/quat.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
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
  const base = new THREE.IcosahedronGeometry(1, 3);
  const geometry = base.index ? base.toNonIndexed() : base;
  if (geometry !== base) {
    base.dispose();
  }
  geometry.deleteAttribute("uv");

  const posAttr = geometry.getAttribute("position") as THREE.BufferAttribute;
  const pos = posAttr.array as Float32Array;
  const vertexCount = posAttr.count;
  const colors = new Float32Array(vertexCount * 3);

  const primary = new THREE.Color(scheme.primary);
  const secondary = new THREE.Color(scheme.secondary);
  const stripe = new THREE.Color(scheme.stripe);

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

    let color: THREE.Color;
    if (Math.abs(ny) < 0.14 || Math.abs(ny) > 0.88) {
      color = stripe;
    } else {
      // 6 alternating beach-ball / test-ball meridian panels.
      const angle = Math.atan2(nz, nx) + Math.PI;
      const sector = Math.floor((angle / (Math.PI * 2)) * 6) % 2;
      const flip = ny < 0 ? 1 : 0;
      color = (sector ^ flip) === 0 ? primary : secondary;
    }

    for (let v = 0; v < 3; v += 1) {
      const cOff = (i + v) * 3;
      colors[cOff] = color.r;
      colors[cOff + 1] = color.g;
      colors[cOff + 2] = color.b;
    }
  }

  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geometry.computeVertexNormals();
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, 0), 1.02);
  return geometry;
}

/**
 * Dynamic 3D scene overlay rendering all interactive Drive course balls with smooth
 * `alpha` pose interpolation, shadow casting/receiving, and deterministic resource cleanup.
 */
export class CourseBallsOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();
  readonly meshes: THREE.Mesh[];

  private readonly balls: readonly CourseBall[];
  private readonly material = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.06,
  });
  private readonly geometries = new Map<CourseBallColorId, THREE.BufferGeometry>();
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
  private disposed = false;

  constructor(system: Pick<CourseBallSystem, "balls">) {
    this.group.name = "course-balls";
    this.balls = system.balls;
    this.meshes = this.balls.map((ball, index) => {
      let geometry = this.geometries.get(ball.color);
      if (!geometry) {
        geometry = createCourseBallGeometry(ball.color);
        this.geometries.set(ball.color, geometry);
      }
      const mesh = new THREE.Mesh(geometry, this.material);
      mesh.name = `course-ball-${index}`;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.group.add(mesh);
      return mesh;
    });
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
    for (const geometry of this.geometries.values()) {
      geometry.dispose();
    }
    this.geometries.clear();
    this.material.dispose();
  }

  private syncPoses(alpha: number): void {
    for (let i = 0; i < this.balls.length; i += 1) {
      const ball = this.balls[i];
      const mesh = this.meshes[i];
      if (!ball || !mesh) continue;
      const pose = ball.interpolate(alpha, this.poseScratch);
      mesh.visible = pose.visible;
      if (pose.visible) {
        mesh.position.set(pose.x, pose.y, pose.z);
        mesh.quaternion.set(pose.qx, pose.qy, pose.qz, pose.qw);
        mesh.scale.setScalar(pose.radius);
      }
    }
  }
}
