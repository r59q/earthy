import { describe, expect, it } from "vitest";
import { MaterialId } from "./materials.ts";
import { VoxelWorld } from "./voxelWorld.ts";

function advance(world: VoxelWorld, ticks: number): void {
  for (let i = 0; i < ticks; i += 1) {
    world.step(1 / 60);
  }
}

/**
 * Verify zero floating disconnected voxels across the entire 3D world:
 * 1. Every occupied voxel is 6-connected to the `y = 0` ground floor (zero disconnected islands).
 * 2. Every occupied voxel above `y = 0` rests either on a solid voxel directly below `(x, y - 1, z)`
 *    or directly against the resting boulder's solid sphere flank.
 */
function assertZeroFloatingVoxels(world: VoxelWorld): void {
  const rock = world.boulder;
  const visited = new Uint8Array(world.size);
  const queue = new Uint32Array(world.size);
  let head = 0;
  let tail = 0;

  // Seed flood fill from all occupied voxels resting on the bedrock floor (y = 0).
  for (let z = 0; z < world.depth; z += 1) {
    for (let x = 0; x < world.width; x += 1) {
      if (world.getCell(x, 0, z) !== MaterialId.Empty) {
        const idx = world.indexOf(x, 0, z);
        visited[idx] = 1;
        queue[tail++] = idx;
      }
    }
  }

  while (head < tail) {
    const idx = queue[head++] ?? 0;
    const y = Math.floor(idx / world.strideY);
    const rem = idx - y * world.strideY;
    const z = Math.floor(rem / world.strideZ);
    const x = rem - z * world.strideZ;

    const neighbors = [
      [x + 1, y, z],
      [x - 1, y, z],
      [x, y + 1, z],
      [x, y - 1, z],
      [x, y, z + 1],
      [x, y, z - 1],
    ] as const;

    for (const [nx, ny, nz] of neighbors) {
      if (!world.inBounds(nx, ny, nz)) continue;
      const nIdx = world.indexOf(nx, ny, nz);
      if (visited[nIdx] === 0 && world.getCell(nx, ny, nz) !== MaterialId.Empty) {
        visited[nIdx] = 1;
        queue[tail++] = nIdx;
      }
    }
  }

  for (let y = 1; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        if (world.getCell(x, y, z) === MaterialId.Empty) continue;
        const idx = world.indexOf(x, y, z);

        // Every occupied voxel must be 6-connected to ground (zero disconnected islands).
        expect(visited[idx]).toBe(1);

        // And outside direct contact with the resting boulder flank, every voxel has solid support below.
        const belowEmpty = world.getCell(x, y - 1, z) === MaterialId.Empty;
        if (belowEmpty) {
          const supportedByBoulder =
            rock !== null && rock.state === "landed" && rock.containsCell(x, y - 1, z, 0.25);
          expect(supportedByBoulder).toBe(true);
        }
      }
    }
  }
}

describe("VoxelWorld 3D boulder demo & irregular layered cratering", () => {
  it("plows through Grass and Earth into Clay, carves an irregular 3D bowl, throws 360° clods/sprays/dust, and settles cleanly", () => {
    const world = new VoxelWorld(64, 56, 64, 0x517cc1b7);
    world.seedDemoScene();

    const rock = world.boulder;
    if (!rock) throw new Error("Expected seeded demo boulder");
    const initialY = rock.y;
    const initialQw = rock.qw;
    const initialSnapshot = world.snapshot();

    // Measure original strata at the impact center column before the drop.
    const cx = Math.floor(rock.x);
    const cz = Math.floor(rock.z);
    const initialSurfaceY = world.getSurfaceY(cx, cz);
    expect(world.get(cx, initialSurfaceY, cz)).toBe(MaterialId.Grass);

    let stoneTop = 0;
    let clayTop = 0;
    let earthTop = 0;
    for (let y = 0; y <= initialSurfaceY; y += 1) {
      const mat = world.get(cx, y, cz);
      if (mat === MaterialId.Stone) stoneTop = y + 1;
      if (mat === MaterialId.Clay) clayTop = y + 1;
      if (mat === MaterialId.Earth) earthTop = y + 1;
    }
    expect(stoneTop).toBeGreaterThan(2);
    expect(clayTop).toBeGreaterThan(stoneTop);
    expect(earthTop).toBeGreaterThan(clayTop);

    // Freefall phase: accelerates in -Y, tumbles smoothly, terrain untouched.
    advance(world, 15);
    expect(rock.y).toBeLessThan(initialY);
    expect(rock.qw).not.toBe(initialQw);
    expect(world.matchesSnapshot(initialSnapshot, false)).toBe(true);
    expect(world.isSettling).toBe(false);

    // Advance until first contact with Grass.
    while (!rock.impact && world.tick < 120) {
      world.step(1 / 60);
    }
    const impact = rock.impact;
    if (!impact) throw new Error("Boulder missed the terrain");
    expect(impact.step).toBe(world.tick);
    expect(rock.state).toBe("crashing");
    expect(world.isSettling).toBe(true);

    // Collect airborne clod, spray, and dust telemetry during the crash.
    const seenSprayMaterials = new Set<MaterialId>();
    const seenClodMaterials = new Set<MaterialId>();
    let peakClods = 0;
    let peakSprays = 0;
    let peakDust = 0;
    let maxClodSize = 0;

    for (let t = 0; t < 80; t += 1) {
      if (world.clodCount > peakClods) peakClods = world.clodCount;
      if (world.ejectaCount > peakSprays) peakSprays = world.ejectaCount;
      if (world.dustCount > peakDust) peakDust = world.dustCount;

      for (let i = 0; i < world.ejectaCount; i += 1) {
        seenSprayMaterials.add((world.ejecta.material[i] ?? MaterialId.Empty) as MaterialId);
      }
      for (let c = 0; c < world.clodCount; c += 1) {
        const vc = world.clods.voxelCount[c] ?? 0;
        if (vc > maxClodSize) maxClodSize = vc;
        const base = c * world.clods.maxVoxelsPerClod;
        for (let k = 0; k < vc; k += 1) {
          seenClodMaterials.add(
            (world.clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId,
          );
        }
      }
      world.step(1 / 60);
    }

    expect(peakClods).toBeGreaterThan(20);
    expect(peakSprays).toBeGreaterThan(20);
    expect(peakDust).toBeGreaterThan(10);
    expect(maxClodSize).toBeGreaterThanOrEqual(4);
    expect(seenClodMaterials.has(MaterialId.Grass)).toBe(true);
    expect(seenClodMaterials.has(MaterialId.Earth)).toBe(true);
    expect(seenClodMaterials.has(MaterialId.Clay)).toBe(true);
    expect(seenClodMaterials.has(MaterialId.Stone)).toBe(false);
    expect(seenSprayMaterials.has(MaterialId.Stone)).toBe(false);

    // Wait for full deterministic settling.
    for (let t = 0; t < 320 && world.isSettling; t += 1) {
      world.step(1 / 60);
    }
    expect(world.isSettling).toBe(false);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    expect(rock.state).toBe("landed");

    // Boulder plowed through Grass and Earth into Clay, stopping cleanly above intact Stone bedrock.
    const restFloorY = Math.floor(rock.y - rock.radius);
    expect(restFloorY).toBeLessThan(clayTop);
    expect(restFloorY).toBeGreaterThanOrEqual(stoneTop - 1);
    expect(world.get(cx, stoneTop - 1, cz)).toBe(MaterialId.Stone);
    expect(world.get(cx, 0, cz)).toBe(MaterialId.Stone);

    // Crater above the boulder stays visibly open.
    expect(world.get(cx, initialSurfaceY, cz)).toBe(MaterialId.Empty);
    expect(world.get(cx, earthTop - 1, cz)).toBe(MaterialId.Empty);

    // Verify irregular 3D bowl profile: measure carved radius at 16 azimuths near the rim (not a uniform circle!).
    const sampleY = initialSurfaceY - 1;
    const rimRadii: number[] = [];
    for (let a = 0; a < 16; a += 1) {
      const theta = (a / 16) * Math.PI * 2;
      let rFound = 0;
      for (let dist = 1; dist < 24; dist += 1) {
        const sx = Math.round(rock.x + Math.cos(theta) * dist);
        const sz = Math.round(rock.z + Math.sin(theta) * dist);
        if (world.get(sx, sampleY, sz) !== MaterialId.Empty) {
          rFound = dist;
          break;
        }
      }
      rimRadii.push(rFound);
    }
    const minRim = Math.min(...rimRadii);
    const maxRim = Math.max(...rimRadii);
    // Rim flares wider than boulder core and is organically irregular across azimuths.
    expect(maxRim).toBeGreaterThan(rock.radius + 1);
    expect(maxRim - minRim).toBeGreaterThanOrEqual(2);

    // Zero floating disconnected voxels anywhere in the settled 3D world.
    assertZeroFloatingVoxels(world);

    // Settled world remains calm with zero drift, while staying live for player edits.
    const settledSnapshot = world.snapshot();
    const restY = rock.y;
    advance(world, 60);
    expect(rock.y).toBe(restY);
    expect(world.matchesSnapshot(settledSnapshot, false)).toBe(true);
    expect(world.activeParticles).toBe(world.gridParticles);

    // Player excavates the crater floor beneath the resting boulder: boulder wakes up and drops in!
    world.paintSphere(
      Math.round(rock.x),
      Math.round(rock.y - 2),
      Math.round(rock.z),
      Math.ceil(rock.radius) + 1,
      MaterialId.Empty,
    );
    advance(world, 80);
    expect(rock.y).toBeLessThan(restY - 2);
    expect(rock.state).toBe("landed");

    // Painting mobile Sand and Water above the settled crater stays live and settles inside.
    world.paintSphere(cx, initialSurfaceY + 4, cz, 2, MaterialId.Sand);
    world.paintSphere(cx + 3, initialSurfaceY + 4, cz, 1, MaterialId.Water);
    expect(world.activeChunkCount).toBeGreaterThan(0);
    advance(world, 50);
    expect(world.get(cx, initialSurfaceY + 4, cz)).toBe(MaterialId.Empty);
  });

  it("fractures and slumps unsupported Grass and Earth overhangs along carved crater walls", () => {
    const world = new VoxelWorld(36, 32, 36, 17);
    // Solid bedrock floor + vertical earth/grass terrace with a cantilevered overhang above a cavity.
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        for (let y = 0; y <= 6; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
        for (let y = 7; y <= 14; y += 1) {
          world.set(x, y, z, MaterialId.Earth);
        }
        world.set(x, 15, z, MaterialId.Grass);
      }
    }
    // Undercut a thin ring around the impact rim so Grass/Earth overhangs sit ready to fracture.
    for (let z = 14; z <= 22; z += 1) {
      for (let x = 14; x <= 22; x += 1) {
        const d = Math.hypot(x - 18, z - 18);
        if (d >= 3 && d <= 5) {
          world.set(x, 13, z, MaterialId.Empty);
        }
      }
    }

    world.applyImpact({ cellX: 18, cellY: 15, cellZ: 18, scale: 4 });
    for (let i = 0; i < 240 && world.isSettling; i += 1) {
      world.step(1 / 60);
    }
    expect(world.isSettling).toBe(false);
    // The cantilevered Grass/Earth overhang lips fractured and slumped to grounded support.
    assertZeroFloatingVoxels(world);
  });

  it("runs the full default 80x64x80 3D demo scene to a calm settled state with intact Stone bedrock", () => {
    const world = new VoxelWorld();
    world.seedDemoScene();
    const rock = world.boulder;
    if (!rock) throw new Error("Missing default demo boulder");

    for (let i = 0; i < 400 && (world.tick < 60 || world.isSettling); i += 1) {
      world.step(1 / 60);
    }
    expect(rock.impact).not.toBeNull();
    expect(rock.state).toBe("landed");
    expect(world.isSettling).toBe(false);
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.get(Math.floor(rock.x), 0, Math.floor(rock.z))).toBe(MaterialId.Stone);
    assertZeroFloatingVoxels(world);
  });

  it("stops the 3D boulder cleanly with damped rebound above an unyielding Stone cap", () => {
    const world = new VoxelWorld(48, 44, 48, 77);
    world.seedDemoScene();
    const rock = world.boulder;
    if (!rock) throw new Error("Missing boulder");

    const cx = Math.floor(rock.x);
    const cz = Math.floor(rock.z);
    const capY = world.getSurfaceY(cx, cz) + 2;

    // Paint an unyielding Stone slab across the impact zone.
    for (let z = cz - 10; z <= cz + 10; z += 1) {
      for (let x = cx - 10; x <= cx + 10; x += 1) {
        world.set(x, capY, z, MaterialId.Stone);
        world.set(x, capY - 1, z, MaterialId.Stone);
      }
    }

    let sawReboundUp = false;
    for (let i = 0; i < 160; i += 1) {
      world.step(1 / 60);
      if (rock.impact && rock.vy > 1) {
        sawReboundUp = true;
      }
    }

    expect(rock.impact).not.toBeNull();
    expect(sawReboundUp).toBe(true);
    expect(rock.state).toBe("landed");
    expect(rock.y - rock.radius).toBeGreaterThan(capY);
    // Stone barrier remains 100% intact.
    expect(world.get(cx, capY, cz)).toBe(MaterialId.Stone);
    expect(world.get(cx + 1, capY, cz - 1)).toBe(MaterialId.Stone);
  });

  it("replays bit-for-bit identical 3D boulder, crater, and shade state across resets", () => {
    const world = new VoxelWorld(40, 36, 40, 31415);
    world.seedDemoScene();
    const startSnapshot = world.snapshot();
    const spawnY = world.boulder?.y;

    advance(world, 180);
    const finalSnapshot = world.snapshot();
    const hit = world.boulder?.impact;
    const finalPos = {
      x: world.boulder?.x,
      y: world.boulder?.y,
      z: world.boulder?.z,
      qw: world.boulder?.qw,
    };
    if (!hit) throw new Error("Boulder missed target");

    for (const cutTick of [10, hit.step, hit.step + 12, 180]) {
      world.seedDemoScene();
      advance(world, cutTick);
      world.seedDemoScene();

      expect(world.tick).toBe(0);
      expect(world.isSettling).toBe(false);
      expect(world.ejectaCount).toBe(0);
      expect(world.clodCount).toBe(0);
      expect(world.dustCount).toBe(0);
      expect(world.boulder?.y).toBe(spawnY);
      expect(world.boulder?.impact).toBeNull();
      expect(world.matchesSnapshot(startSnapshot, true)).toBe(true);

      advance(world, 180);
      expect(world.boulder?.impact).toEqual(hit);
      expect(world.boulder?.x).toBe(finalPos.x);
      expect(world.boulder?.y).toBe(finalPos.y);
      expect(world.boulder?.z).toBe(finalPos.z);
      expect(world.boulder?.qw).toBe(finalPos.qw);
      expect(world.matchesSnapshot(finalSnapshot, true)).toBe(true);
    }
  });

  it("cancels boulder drop and all airborne clods/sprays/dust on clear()", () => {
    const world = new VoxelWorld(40, 36, 40, 123);
    for (const ticks of [12, 42]) {
      world.seedDemoScene();
      advance(world, ticks);
      world.clear();

      expect(world.boulder).toBeNull();
      expect(world.activeParticles).toBe(0);
      expect(world.ejectaCount).toBe(0);
      expect(world.clodCount).toBe(0);
      expect(world.dustCount).toBe(0);
      expect(world.isSettling).toBe(false);

      world.paintSphere(20, 18, 20, 3, MaterialId.Stone);
      const painted = world.snapshot();
      advance(world, 40);
      expect(world.matchesSnapshot(painted, false)).toBe(true);
    }
  });
});
