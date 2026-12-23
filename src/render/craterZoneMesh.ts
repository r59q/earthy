import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import {
  type CraterMapLayout,
  sampleCraterRoadCenterX,
  sampleCraterRoadSurfaceY,
} from "../sim/craterMap.ts";
import type { CraterObjectiveTracker } from "../sim/craterObjective.ts";
import { DRIVE_VEHICLE_IDS, type DriveVehicleId } from "../sim/vehicleParking.ts";
import type { VoxelWorld } from "../sim/voxelWorld.ts";
import type { VoxelSceneContext, VoxelSceneOverlay } from "./voxelRenderer.ts";

const STEEL_DARK_HEX = 0x2a3340;
const STEEL_GALV_HEX = 0x9aa6b4;
const SAFETY_ORANGE_HEX = 0xf57c24;
const SAFETY_WHITE_HEX = 0xe9eef4;
const AMBER_ACCENT_HEX = 0xf0b84c;
const EMERALD_ACCENT_HEX = 0x3ed686;
const ROAD_DASH_HEX = 0xe6c36a;
const BAY_STRIPE_HEX = 0xf2c96b;
const CRATE_WOOD_HEX = 0x9e7448;
const BARREL_BLUE_HEX = 0x33658a;

function toVertexColored(base: THREE.BufferGeometry, hex: number): THREE.BufferGeometry {
  const geo = base.index ? base.toNonIndexed() : base;
  if (geo !== base) {
    base.dispose();
  }
  geo.deleteAttribute("uv");
  const pos = geo.getAttribute("position");
  const color = new THREE.Color(hex);
  const colors = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i += 1) {
    const off = i * 3;
    colors[off] = color.r;
    colors[off + 1] = color.g;
    colors[off + 2] = color.b;
  }
  geo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  return geo;
}

function mergeParts(parts: THREE.BufferGeometry[]): THREE.BufferGeometry {
  if (parts.length === 0) {
    const empty = new THREE.BufferGeometry();
    empty.setAttribute("position", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(0), 3));
    empty.setAttribute("color", new THREE.BufferAttribute(new Float32Array(0), 3));
    return empty;
  }
  const merged = mergeGeometries(parts, false);
  for (let i = 0; i < parts.length; i += 1) {
    parts[i]?.dispose();
  }
  if (!merged) {
    throw new Error("Failed to merge crater zone geometries");
  }
  merged.computeBoundingSphere();
  return merged;
}

function appendTrafficCone(parts: THREE.BufferGeometry[], x: number, y: number, z: number): void {
  const base = toVertexColored(new THREE.BoxGeometry(6.8, 1.1, 6.8), STEEL_DARK_HEX);
  base.translate(x, y + 0.55, z);
  parts.push(base);

  const cone = toVertexColored(new THREE.ConeGeometry(2.6, 11.5, 8), SAFETY_ORANGE_HEX);
  cone.translate(x, y + 6.8, z);
  parts.push(cone);

  const collar = toVertexColored(new THREE.CylinderGeometry(1.32, 1.82, 2.4, 8), SAFETY_WHITE_HEX);
  collar.translate(x, y + 8.6, z);
  parts.push(collar);
}

const GUARDRAIL_Z_TILES = 4;

interface CraterStaticGeometries {
  readonly zoneStructure: THREE.BufferGeometry;
  readonly flatMarkings: THREE.BufferGeometry;
  readonly guardrailTiles: THREE.BufferGeometry[];
}

function buildStaticStructureGeometries(layout: CraterMapLayout): CraterStaticGeometries {
  const zoneParts: THREE.BufferGeometry[] = [];
  const markingParts: THREE.BufferGeometry[] = [];
  const guardrailBuckets: THREE.BufferGeometry[][] = Array.from(
    { length: GUARDRAIL_Z_TILES },
    () => [],
  );
  const { collectionZone: zone, depth } = layout;
  const padW = zone.maxX - zone.minX;
  const padD = zone.maxZ - zone.minZ;
  const groundY = zone.groundY;

  // 1. Four industrial corner bollards with safety-orange reflector bands.
  const inset = 6;
  const corners: ReadonlyArray<readonly [number, number]> = [
    [zone.minX + inset, zone.minZ + inset],
    [zone.maxX - inset, zone.minZ + inset],
    [zone.minX + inset, zone.maxZ - inset],
    [zone.maxX - inset, zone.maxZ - inset],
  ];
  const bollardH = 26;
  for (const [cx, cz] of corners) {
    const base = toVertexColored(new THREE.CylinderGeometry(4.2, 5.0, 4, 8), STEEL_DARK_HEX);
    base.translate(cx, groundY + 2, cz);
    zoneParts.push(base);

    const shaft = toVertexColored(
      new THREE.CylinderGeometry(2.6, 2.9, bollardH, 8),
      STEEL_DARK_HEX,
    );
    shaft.translate(cx, groundY + bollardH * 0.5, cz);
    zoneParts.push(shaft);

    const band = toVertexColored(new THREE.CylinderGeometry(2.85, 2.85, 5.5, 8), SAFETY_ORANGE_HEX);
    band.translate(cx, groundY + bollardH - 7, cz);
    zoneParts.push(band);
  }

  // 2. Crisp painted perimeter border strips and 3 parking bay dividers flush on the Stone pad (no shadows).
  const stripeY = groundY + 0.12;
  const borderThick = 3.2;
  const borderH = 0.2;
  const horizLen = Math.max(8, padW - inset * 2);
  const vertLen = Math.max(8, padD - inset * 2);

  const northBorder = toVertexColored(
    new THREE.BoxGeometry(horizLen, borderH, borderThick),
    BAY_STRIPE_HEX,
  );
  northBorder.translate(zone.centerX, stripeY, zone.minZ + inset);
  markingParts.push(northBorder);

  const southBorder = toVertexColored(
    new THREE.BoxGeometry(horizLen, borderH, borderThick),
    BAY_STRIPE_HEX,
  );
  southBorder.translate(zone.centerX, stripeY, zone.maxZ - inset);
  markingParts.push(southBorder);

  const eastBorder = toVertexColored(
    new THREE.BoxGeometry(borderThick, borderH, vertLen),
    BAY_STRIPE_HEX,
  );
  eastBorder.translate(zone.maxX - inset, stripeY, zone.centerZ);
  markingParts.push(eastBorder);

  const dashCount = 5;
  const dashSpan = vertLen / dashCount;
  for (let i = 0; i < dashCount; i += 1) {
    const dz = zone.minZ + inset + (i + 0.5) * dashSpan;
    const dash = toVertexColored(
      new THREE.BoxGeometry(borderThick, borderH, dashSpan * 0.55),
      BAY_STRIPE_HEX,
    );
    dash.translate(zone.minX + inset, stripeY, dz);
    markingParts.push(dash);
  }

  for (const frac of [1 / 3, 2 / 3]) {
    const divZ = zone.minZ + padD * frac;
    const divider = toVertexColored(
      new THREE.BoxGeometry(Math.max(8, padW - 36), borderH, 2.0),
      SAFETY_WHITE_HEX,
    );
    divider.translate(zone.centerX + 4, stripeY, divZ);
    markingParts.push(divider);
  }

  // 3. Tall high-visibility Collection Point staging mast (135 vx) with crossbar & crown.
  const mastH = 135;
  const bx = zone.beaconX;
  const bz = zone.beaconZ;

  const pedestal = toVertexColored(new THREE.BoxGeometry(16, 8, 16), STEEL_DARK_HEX);
  pedestal.translate(bx, groundY + 4, bz);
  zoneParts.push(pedestal);

  const segmentCount = 6;
  const segH = mastH / segmentCount;
  for (let s = 0; s < segmentCount; s += 1) {
    const rBot = 3.6 - (s / segmentCount) * 1.4;
    const rTop = 3.6 - ((s + 1) / segmentCount) * 1.4;
    const hex = s % 2 === 0 ? SAFETY_ORANGE_HEX : SAFETY_WHITE_HEX;
    const seg = toVertexColored(new THREE.CylinderGeometry(rTop, rBot, segH, 8), hex);
    seg.translate(bx, groundY + s * segH + segH * 0.5, bz);
    zoneParts.push(seg);
  }

  const barY = groundY + mastH * 0.72;
  const crossbar = toVertexColored(new THREE.BoxGeometry(4.5, 4.5, 44), STEEL_DARK_HEX);
  crossbar.translate(bx - 4, barY, bz);
  zoneParts.push(crossbar);

  const crown = toVertexColored(new THREE.CylinderGeometry(5.5, 4.0, 6, 8), STEEL_DARK_HEX);
  crown.translate(bx, groundY + mastH + 3, bz);
  zoneParts.push(crown);

  // 4. Worksite storytelling props flanking the outer edge of the staging yard:
  //    safety traffic cones at the entrance corners, supply crates, and oil drums behind the mast.
  appendTrafficCone(zoneParts, zone.minX + 4, groundY, zone.minZ + 18);
  appendTrafficCone(zoneParts, zone.minX + 4, groundY, zone.maxZ - 18);

  const propX = Math.min(layout.width - 14, zone.maxX - 14);
  const propZ = zone.minZ + 22;
  const crateA = toVertexColored(new THREE.BoxGeometry(14, 12, 14), CRATE_WOOD_HEX);
  crateA.rotateY(0.18);
  crateA.translate(propX, groundY + 6, propZ);
  zoneParts.push(crateA);

  const crateB = toVertexColored(new THREE.BoxGeometry(10, 9, 10), CRATE_WOOD_HEX);
  crateB.rotateY(-0.28);
  crateB.translate(propX - 1.5, groundY + 16.5, propZ + 1);
  zoneParts.push(crateB);

  const drumA = toVertexColored(new THREE.CylinderGeometry(5.2, 5.2, 15, 10), BARREL_BLUE_HEX);
  drumA.translate(propX, groundY + 7.5, propZ + 18);
  zoneParts.push(drumA);

  const drumB = toVertexColored(new THREE.CylinderGeometry(5.2, 5.2, 15, 10), SAFETY_ORANGE_HEX);
  drumB.translate(propX - 9, groundY + 7.5, propZ + 24);
  zoneParts.push(drumB);

  // 5. Galvanized steel highway guardrails partitioned into spatial Z-tiles so frustum &
  //    follow-shadow culling reject distant highway rails.
  const railOffset = layout.road.width * 0.5 + 4;
  const zoneOpenMinZ = zone.minZ - 95;
  const zoneOpenMaxZ = zone.maxZ + 95;
  const railStep = 48;
  const safeDepth = Math.max(1, depth);
  for (let z = 48; z < depth - 64; z += railStep) {
    const zNext = z + railStep;
    if (zNext >= zoneOpenMinZ && z <= zoneOpenMaxZ) {
      continue;
    }
    const x0 = sampleCraterRoadCenterX(z, layout) - railOffset;
    const x1 = sampleCraterRoadCenterX(zNext, layout) - railOffset;
    if (x0 < 16 || x1 < 16 || x0 > layout.width - 16 || x1 > layout.width - 16) {
      continue;
    }
    const y0 = sampleCraterRoadSurfaceY(z, layout) + 1;
    const y1 = sampleCraterRoadSurfaceY(zNext, layout) + 1;

    const tileIdx = Math.min(
      GUARDRAIL_Z_TILES - 1,
      Math.max(0, Math.floor((((z + zNext) * 0.5) / safeDepth) * GUARDRAIL_Z_TILES)),
    );
    const bucket = guardrailBuckets[tileIdx];
    if (!bucket) continue;

    const post = toVertexColored(new THREE.BoxGeometry(2.2, 14, 2.2), STEEL_DARK_HEX);
    post.translate(x0, y0 + 7, z);
    bucket.push(post);

    const segLen = Math.hypot(x1 - x0, zNext - z);
    const yaw = Math.atan2(x1 - x0, zNext - z);
    const pitch = Math.atan2(y1 - y0, segLen);
    const beam = toVertexColored(new THREE.BoxGeometry(1.4, 3.8, segLen + 1), STEEL_GALV_HEX);
    beam.rotateX(-pitch);
    beam.rotateY(yaw);
    beam.translate((x0 + x1) * 0.5, (y0 + y1) * 0.5 + 11.2, (z + zNext) * 0.5);
    bucket.push(beam);
  }

  // 6. Flush terrain-conforming painted dashed yellow centerline (non-shadow-casting).
  const roadDashLen = 28;
  const roadDashStep = 64;
  for (let z = 36; z < depth - 36; z += roadDashStep) {
    const rcx0 = sampleCraterRoadCenterX(z - roadDashLen * 0.5, layout);
    const rcx1 = sampleCraterRoadCenterX(z + roadDashLen * 0.5, layout);
    const rcx = (rcx0 + rcx1) * 0.5;
    const ry0 = sampleCraterRoadSurfaceY(z - roadDashLen * 0.5, layout);
    const ry1 = sampleCraterRoadSurfaceY(z + roadDashLen * 0.5, layout);
    const ry = (ry0 + ry1) * 0.5 + 1.07;
    const yaw = Math.atan2(rcx1 - rcx0, roadDashLen);
    const pitch = Math.atan2(ry1 - ry0, roadDashLen);

    const dash = toVertexColored(new THREE.BoxGeometry(2.6, 0.16, roadDashLen), ROAD_DASH_HEX);
    dash.rotateX(-pitch);
    dash.rotateY(yaw);
    dash.translate(rcx, ry, z);
    markingParts.push(dash);
  }

  const guardrailTiles: THREE.BufferGeometry[] = [];
  for (let t = 0; t < guardrailBuckets.length; t += 1) {
    const parts = guardrailBuckets[t];
    if (parts && parts.length > 0) {
      guardrailTiles.push(mergeParts(parts));
    }
  }

  return {
    zoneStructure: mergeParts(zoneParts),
    flatMarkings: mergeParts(markingParts),
    guardrailTiles,
  };
}

function createPadShaderMaterial(): {
  material: THREE.ShaderMaterial;
  uniforms: {
    readonly uTime: { value: number };
    readonly uColor: { value: THREE.Color };
    readonly uCompleted: { value: number };
  };
} {
  const uniforms = {
    uTime: { value: 0 },
    uColor: { value: new THREE.Color(AMBER_ACCENT_HEX) },
    uCompleted: { value: 0 },
  };
  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    uniforms: uniforms as unknown as Record<string, THREE.IUniform>,
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uCompleted;
      varying vec2 vUv;

      void main() {
        vec2 edge = min(vUv, 1.0 - vUv);
        float borderDist = min(edge.x, edge.y);

        // Diagonal animated hazard chevron band along perimeter edge.
        float borderMask = 1.0 - smoothstep(0.035, 0.065, borderDist);
        float chevron = step(0.5, fract((vUv.x + vUv.y) * 14.0 - uTime * 0.45));
        float borderAlpha = borderMask * (0.18 + 0.34 * chevron);

        // Soft pulsing radial beacon ripple from center of staging pad.
        float distC = length((vUv - 0.5) * 2.0);
        float wave = 0.5 + 0.5 * sin(distC * 8.0 - uTime * (2.6 + uCompleted * 1.2));
        float innerGlow = (1.0 - smoothstep(0.0, 1.05, distC)) * (0.08 + 0.08 * wave);

        float alpha = clamp(borderAlpha + innerGlow, 0.0, 0.55);
        vec3 col = uColor * (1.15 + 0.4 * borderMask);
        gl_FragColor = vec4(col, alpha);
      }
    `,
  });
  return { material, uniforms };
}

function createBeaconGlowTexture(): THREE.DataTexture {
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
  return tex;
}

function createPennantShaderMaterial(): {
  material: THREE.ShaderMaterial;
  timeUniform: { value: number };
} {
  const timeUniform = { value: 0 };
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: { uTime: timeUniform },
    vertexShader: `
      uniform float uTime;
      varying vec2 vUv;
      void main() {
        vUv = uv;
        vec3 p = position;
        // Anchor at u=0 on the mast; flutter freely toward the trailing tip u=1.
        float flutter = sin(uTime * 5.2 - uv.x * 7.5) * 2.2 + cos(uTime * 8.4 - uv.x * 12.0) * 0.7;
        p.z += flutter * uv.x * uv.x;
        p.y += sin(uTime * 3.8 - uv.x * 5.0) * 0.65 * uv.x;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      void main() {
        float stripe = step(0.5, fract(vUv.x * 2.5));
        vec3 col = mix(vec3(0.95, 0.44, 0.1), vec3(0.96, 0.96, 0.94), stripe);
        float shade = 0.85 + 0.15 * sin(vUv.x * 12.0);
        gl_FragColor = vec4(col * shade, 1.0);
      }
    `,
  });
  return { material, timeUniform };
}

/**
 * Three.js scene overlay rendering the roadside Collection Point staging pad markings,
 * animated hazard-chevron pad shader, highway guardrails, worksite props, fluttering
 * wind-pennant mast, additive HDR beacon glow, and live per-machine arrival lamps.
 */
export class CraterZoneOverlay implements VoxelSceneOverlay {
  readonly group = new THREE.Group();

  private readonly tracker: CraterObjectiveTracker;
  private readonly staticMaterial: THREE.MeshStandardMaterial;
  private readonly staticGeometries: THREE.BufferGeometry[] = [];
  private readonly staticMesh: THREE.Mesh;

  private readonly padFillGeometry: THREE.PlaneGeometry;
  private readonly padFillMaterial: THREE.ShaderMaterial;
  private readonly padUniforms: {
    readonly uTime: { value: number };
    readonly uColor: { value: THREE.Color };
    readonly uCompleted: { value: number };
  };
  private readonly padFillMesh: THREE.Mesh;

  private readonly beaconOrbGeometry: THREE.SphereGeometry;
  private readonly beaconOrbMaterial: THREE.MeshBasicMaterial;
  private readonly beaconOrbMesh: THREE.Mesh;

  private readonly beaconGlowTexture: THREE.DataTexture;
  private readonly beaconGlowMaterial: THREE.SpriteMaterial;
  private readonly beaconGlowSprite: THREE.Sprite;

  private readonly beaconHaloGeometry: THREE.RingGeometry;
  private readonly beaconHaloMaterial: THREE.MeshBasicMaterial;
  private readonly beaconHaloMesh: THREE.Mesh;

  private readonly pennantGeometry: THREE.PlaneGeometry;
  private readonly pennantMaterial: THREE.ShaderMaterial;
  private readonly pennantTimeUniform: { value: number };
  private readonly pennantMesh: THREE.Mesh;

  private readonly cornerCapGeometry: THREE.SphereGeometry;
  private readonly cornerCapMaterial: THREE.MeshBasicMaterial;
  private readonly cornerCapMeshes: THREE.Mesh[] = [];

  private readonly lampGeometry: THREE.SphereGeometry;
  private readonly lampMaterials: Record<DriveVehicleId, THREE.MeshBasicMaterial>;
  private readonly lampMeshes: THREE.Mesh[] = [];
  private readonly lastLampArrived: Record<DriveVehicleId, boolean | undefined> = {
    excavator: undefined,
    skidsteer: undefined,
    buggy: undefined,
  };

  private lastCompleted = false;
  private disposed = false;

  constructor(layout: CraterMapLayout, tracker: CraterObjectiveTracker) {
    this.tracker = tracker;
    this.group.name = "crater-collection-zone";

    const { collectionZone: zone } = layout;
    const padW = zone.maxX - zone.minX;
    const padD = zone.maxZ - zone.minZ;
    const groundY = zone.groundY;
    const mastH = 135;

    this.staticMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.68,
      metalness: 0.22,
    });
    const built = buildStaticStructureGeometries(layout);
    this.staticGeometries.push(built.zoneStructure, built.flatMarkings, ...built.guardrailTiles);

    this.staticMesh = new THREE.Mesh(built.zoneStructure, this.staticMaterial);
    this.staticMesh.name = "crater-zone-structure";
    this.staticMesh.castShadow = true;
    this.staticMesh.receiveShadow = true;
    this.staticMesh.matrixAutoUpdate = false;
    this.staticMesh.updateMatrix();
    this.group.add(this.staticMesh);

    const markingsMesh = new THREE.Mesh(built.flatMarkings, this.staticMaterial);
    markingsMesh.name = "crater-road-markings";
    markingsMesh.castShadow = false;
    markingsMesh.receiveShadow = true;
    markingsMesh.matrixAutoUpdate = false;
    markingsMesh.updateMatrix();
    this.group.add(markingsMesh);

    for (let t = 0; t < built.guardrailTiles.length; t += 1) {
      const railGeo = built.guardrailTiles[t];
      if (!railGeo) continue;
      const railMesh = new THREE.Mesh(railGeo, this.staticMaterial);
      railMesh.name = `crater-guardrails-${t}`;
      railMesh.castShadow = true;
      railMesh.receiveShadow = true;
      railMesh.matrixAutoUpdate = false;
      railMesh.updateMatrix();
      this.group.add(railMesh);
    }

    // Animated procedural hazard-chevron & radial glow ground shader.
    this.padFillGeometry = new THREE.PlaneGeometry(Math.max(8, padW - 14), Math.max(8, padD - 14));
    this.padFillGeometry.rotateX(-Math.PI * 0.5);
    const padShader = createPadShaderMaterial();
    this.padFillMaterial = padShader.material;
    this.padUniforms = padShader.uniforms;
    this.padFillMesh = new THREE.Mesh(this.padFillGeometry, this.padFillMaterial);
    this.padFillMesh.position.set(zone.centerX, groundY + 0.14, zone.centerZ);
    this.padFillMesh.renderOrder = 2;
    this.group.add(this.padFillMesh);

    // HDR emissive corner bollard caps (trigger subtle bloom).
    this.cornerCapGeometry = new THREE.SphereGeometry(3.2, 10, 8);
    this.cornerCapMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(AMBER_ACCENT_HEX).multiplyScalar(1.85),
      toneMapped: false,
    });
    const inset = 6;
    const corners: ReadonlyArray<readonly [number, number]> = [
      [zone.minX + inset, zone.minZ + inset],
      [zone.maxX - inset, zone.minZ + inset],
      [zone.minX + inset, zone.maxZ - inset],
      [zone.maxX - inset, zone.maxZ - inset],
    ];
    for (const [cx, cz] of corners) {
      const cap = new THREE.Mesh(this.cornerCapGeometry, this.cornerCapMaterial);
      cap.position.set(cx, groundY + 28, cz);
      this.group.add(cap);
      this.cornerCapMeshes.push(cap);
    }

    // Mast top HDR beacon orb + additive volumetric glow sprite + pulsing ring halo.
    this.beaconOrbGeometry = new THREE.SphereGeometry(7.2, 14, 12);
    this.beaconOrbMaterial = new THREE.MeshBasicMaterial({
      color: new THREE.Color(AMBER_ACCENT_HEX).multiplyScalar(2.15),
      toneMapped: false,
    });
    this.beaconOrbMesh = new THREE.Mesh(this.beaconOrbGeometry, this.beaconOrbMaterial);
    this.beaconOrbMesh.position.set(zone.beaconX, groundY + mastH + 11, zone.beaconZ);
    this.group.add(this.beaconOrbMesh);

    this.beaconGlowTexture = createBeaconGlowTexture();
    this.beaconGlowMaterial = new THREE.SpriteMaterial({
      map: this.beaconGlowTexture,
      color: AMBER_ACCENT_HEX,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    this.beaconGlowSprite = new THREE.Sprite(this.beaconGlowMaterial);
    this.beaconGlowSprite.position.set(zone.beaconX, groundY + mastH + 11, zone.beaconZ);
    this.beaconGlowSprite.scale.set(42, 42, 1);
    this.beaconGlowSprite.renderOrder = 4;
    this.group.add(this.beaconGlowSprite);

    this.beaconHaloGeometry = new THREE.RingGeometry(10, 15, 24);
    this.beaconHaloGeometry.rotateX(-Math.PI * 0.5);
    this.beaconHaloMaterial = new THREE.MeshBasicMaterial({
      color: AMBER_ACCENT_HEX,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    this.beaconHaloMesh = new THREE.Mesh(this.beaconHaloGeometry, this.beaconHaloMaterial);
    this.beaconHaloMesh.position.set(zone.beaconX, groundY + mastH + 11, zone.beaconZ);
    this.beaconHaloMesh.renderOrder = 3;
    this.group.add(this.beaconHaloMesh);

    // Gently fluttering high-vis wind pennant mounted near the top of the staging mast.
    this.pennantGeometry = new THREE.PlaneGeometry(24, 9, 8, 2);
    this.pennantGeometry.translate(12, 0, 0);
    const pennantShader = createPennantShaderMaterial();
    this.pennantMaterial = pennantShader.material;
    this.pennantTimeUniform = pennantShader.timeUniform;
    this.pennantMesh = new THREE.Mesh(this.pennantGeometry, this.pennantMaterial);
    this.pennantMesh.position.set(zone.beaconX + 2.5, groundY + mastH - 14, zone.beaconZ);
    this.group.add(this.pennantMesh);

    // Three per-machine status lamps mounted on the crossbar facing the crater (-X).
    this.lampGeometry = new THREE.SphereGeometry(4.2, 10, 8);
    this.lampMaterials = {
      excavator: new THREE.MeshBasicMaterial({ color: 0x5c4728 }),
      skidsteer: new THREE.MeshBasicMaterial({ color: 0x5c4728 }),
      buggy: new THREE.MeshBasicMaterial({ color: 0x5c4728 }),
    };
    const lampOrder: readonly DriveVehicleId[] = ["excavator", "skidsteer", "buggy"];
    const barY = groundY + mastH * 0.72;
    for (let i = 0; i < lampOrder.length; i += 1) {
      const id = lampOrder[i] as DriveVehicleId;
      const lamp = new THREE.Mesh(this.lampGeometry, this.lampMaterials[id]);
      lamp.position.set(zone.beaconX - 8.5, barY, zone.beaconZ + (i - 1) * 15);
      this.group.add(lamp);
      this.lampMeshes.push(lamp);
    }
  }

  attach(context: VoxelSceneContext): void {
    if (this.disposed) {
      return;
    }
    if (this.group.parent !== context.overlayRoot) {
      context.overlayRoot.add(this.group);
    }
  }

  update(_world: VoxelWorld, _alpha: number, elapsedSeconds: number): void {
    if (this.disposed) {
      return;
    }

    this.padUniforms.uTime.value = elapsedSeconds;
    this.pennantTimeUniform.value = elapsedSeconds;

    const completed = this.tracker.completed;
    if (completed !== this.lastCompleted) {
      this.lastCompleted = completed;
      const accentHex = completed ? EMERALD_ACCENT_HEX : AMBER_ACCENT_HEX;
      this.padUniforms.uColor.value.setHex(accentHex);
      this.padUniforms.uCompleted.value = completed ? 1 : 0;
      this.cornerCapMaterial.color.setHex(accentHex).multiplyScalar(1.85);
      this.beaconOrbMaterial.color.setHex(accentHex).multiplyScalar(2.15);
      this.beaconGlowMaterial.color.setHex(accentHex);
      this.beaconHaloMaterial.color.setHex(accentHex);
    }

    const pulse = 0.5 + 0.5 * Math.sin(elapsedSeconds * (completed ? 2.2 : 3.4));
    const haloScale = 0.92 + pulse * 0.34;
    this.beaconHaloMesh.scale.set(haloScale, 1, haloScale);
    this.beaconHaloMaterial.opacity = 0.32 + (1 - pulse) * 0.42;
    const glowScale = 36 + pulse * 14;
    this.beaconGlowSprite.scale.set(glowScale, glowScale, 1);
    this.beaconGlowMaterial.opacity = 0.55 + pulse * 0.3;

    for (let i = 0; i < DRIVE_VEHICLE_IDS.length; i += 1) {
      const id = DRIVE_VEHICLE_IDS[i] as DriveVehicleId;
      const arrived = this.tracker.isVehicleCollected(id);
      if (this.lastLampArrived[id] === arrived) {
        continue;
      }
      this.lastLampArrived[id] = arrived;
      const lampMat = this.lampMaterials[id];
      if (arrived) {
        lampMat.color.setHex(EMERALD_ACCENT_HEX).multiplyScalar(1.95);
        lampMat.toneMapped = false;
      } else {
        lampMat.color.setHex(0x6b4f26);
        lampMat.toneMapped = true;
      }
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.group.removeFromParent();
    this.group.clear();

    for (const geo of this.staticGeometries) {
      geo.dispose();
    }
    this.staticGeometries.length = 0;
    this.staticMaterial.dispose();
    this.padFillGeometry.dispose();
    this.padFillMaterial.dispose();
    this.beaconOrbGeometry.dispose();
    this.beaconOrbMaterial.dispose();
    this.beaconGlowTexture.dispose();
    this.beaconGlowMaterial.dispose();
    this.beaconHaloGeometry.dispose();
    this.beaconHaloMaterial.dispose();
    this.pennantGeometry.dispose();
    this.pennantMaterial.dispose();
    this.cornerCapGeometry.dispose();
    this.cornerCapMaterial.dispose();
    this.cornerCapMeshes.length = 0;
    this.lampGeometry.dispose();
    for (const id of DRIVE_VEHICLE_IDS) {
      this.lampMaterials[id].dispose();
    }
    this.lampMeshes.length = 0;
  }
}
