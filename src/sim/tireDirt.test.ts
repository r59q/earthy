import { describe, expect, it, vi } from "vitest";
import { Buggy, emitBuggyTireSpray } from "./buggy.ts";
import { MATERIALS, MaterialId } from "./materials.ts";
import { SeededRng } from "./prng.ts";
import {
  createTireDirtWheelState,
  type DisplacedSoilVoxel,
  isSoilMaterial,
  launchTireDirt,
  MAX_TIRE_DIRT_DUST_PER_CALL,
  MAX_TIRE_DIRT_VOXELS_PER_CALL,
  type TireDirtTarget,
  type TireDirtWheelState,
} from "./tireDirt.ts";
import {
  CLOD_MAX_VOXELS,
  MAX_VOXEL_CLODS,
  MAX_VOXEL_EJECTA,
  VoxelDebrisSystem,
} from "./voxelDebris.ts";
import { VoxelWorld } from "./voxelWorld.ts";
import { WheelTracks } from "./wheelTracks.ts";

const DT = 1 / 60;

/** Build a flat layered Grass-over-Earth-over-Stone test slab. */
function dirtSlabWorld(
  width = 80,
  height = 32,
  depth = 64,
  surfaceY = 12,
  seed = 2026,
): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, seed);
  for (let y = 0; y <= surfaceY; y += 1) {
    let mat: MaterialId = MaterialId.Stone;
    if (y === surfaceY) {
      mat = MaterialId.Grass;
    } else if (y >= surfaceY - 3) {
      mat = MaterialId.Earth;
    } else if (y >= surfaceY - 5) {
      mat = MaterialId.Clay;
    }
    for (let z = 0; z < depth; z += 1) {
      for (let x = 0; x < width; x += 1) {
        world.set(x, y, z, mat);
      }
    }
  }
  return world;
}

/**
 * Simulate the caller (track-digging) excavating a patch of voxels from `world`
 * and returning their exact coordinates, materials, and shades.
 */
function excavatePatch(
  world: VoxelWorld,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
): DisplacedSoilVoxel[] {
  const displaced: DisplacedSoilVoxel[] = [];
  for (let y = maxY; y >= minY; y -= 1) {
    for (let z = minZ; z <= maxZ; z += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        if (!world.inBounds(x, y, z)) {
          continue;
        }
        const mat = world.get(x, y, z);
        if (mat === MaterialId.Empty) {
          continue;
        }
        const shade = world.getShade(x, y, z);
        world.set(x, y, z, MaterialId.Empty);
        displaced.push({ x, y, z, material: mat, shade });
      }
    }
  }
  return displaced;
}

/** Exact (material, shade) inventory across grid + ejecta + clods + optional caller-held voxels. */
function fullInventory(
  world: VoxelWorld,
  callerHeld: readonly DisplacedSoilVoxel[] = [],
): Map<number, number> {
  const counts = new Map<number, number>();
  const bump = (mat: MaterialId, shade: number) => {
    const key = mat * 256 + shade;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  };

  let gridOccupied = 0;
  for (let y = 0; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const mat = world.getCell(x, y, z);
        if (mat !== MaterialId.Empty) {
          gridOccupied += 1;
          bump(mat, world.getShade(x, y, z));
        }
      }
    }
  }

  for (let i = 0; i < world.ejectaCount; i += 1) {
    bump((world.ejecta.material[i] ?? MaterialId.Empty) as MaterialId, world.ejecta.shade[i] ?? 0);
  }

  let clodVoxels = 0;
  for (let c = 0; c < world.clodCount; c += 1) {
    const vc = world.clods.voxelCount[c] ?? 0;
    const base = c * world.clods.maxVoxelsPerClod;
    for (let k = 0; k < vc; k += 1) {
      bump(
        (world.clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId,
        world.clods.voxelShade[base + k] ?? 0,
      );
      clodVoxels += 1;
    }
  }

  for (const v of callerHeld) {
    bump(v.material, v.shade);
  }

  expect(world.gridParticles).toBe(gridOccupied);
  expect(world.airborneVoxelCount).toBe(world.ejectaCount + clodVoxels);
  expect(world.activeParticles).toBe(gridOccupied + world.airborneVoxelCount);
  return counts;
}

function settleWorld(world: VoxelWorld, maxTicks = 400): void {
  for (let i = 0; i < maxTicks && world.isSettling; i += 1) {
    world.step(DT);
  }
  expect(world.isSettling).toBe(false);
  expect(world.airborneVoxelCount).toBe(0);
}

function assertZeroFloatingVoxels(world: VoxelWorld): void {
  for (let y = 1; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        if (world.get(x, y, z) !== MaterialId.Empty) {
          expect(world.get(x, y - 1, z)).not.toBe(MaterialId.Empty);
        }
      }
    }
  }
}

function snapshotFlatCells(world: VoxelWorld): Uint8Array {
  const flat = new Uint8Array(world.size);
  for (let y = 0; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        flat[world.indexOf(x, y, z)] = world.getCell(x, y, z);
      }
    }
  }
  return flat;
}

/** Collect all newly deposited voxels above `surfaceY` (plus any filled cells changed from `afterExcavation`). */
function collectLandedCells(
  world: VoxelWorld,
  afterExcavation: Uint8Array,
): Array<{ x: number; y: number; z: number; material: MaterialId }> {
  const landed: Array<{ x: number; y: number; z: number; material: MaterialId }> = [];
  for (let y = 0; y < world.height; y += 1) {
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        const idx = world.indexOf(x, y, z);
        const now = world.getCell(x, y, z);
        if (now !== MaterialId.Empty && afterExcavation[idx] === MaterialId.Empty) {
          landed.push({ x, y, z, material: now });
        }
      }
    }
  }
  return landed;
}

describe("Tire dirt launch — acceleration response, directionality, and gating", () => {
  it("classifies Grass and Earth (plus Clay and Sand) as launchable soil, and excludes Stone, Water, and Empty", () => {
    expect(isSoilMaterial(MaterialId.Grass)).toBe(true);
    expect(isSoilMaterial(MaterialId.Earth)).toBe(true);
    expect(isSoilMaterial(MaterialId.Clay)).toBe(true);
    expect(isSoilMaterial(MaterialId.Sand)).toBe(true);
    expect(isSoilMaterial(MaterialId.Stone)).toBe(false);
    expect(isSoilMaterial(MaterialId.Water)).toBe(false);
    expect(isSoilMaterial(MaterialId.Empty)).toBe(false);
  });

  it("throws measurably more, higher, and farther Grass/Earth soil when accelerating than coasting at comparable speed", () => {
    function runCase(throttle: number) {
      const world = dirtSlabWorld(120, 36, 64, 12, 777);
      const displaced = excavatePatch(world, 68, 73, 11, 12, 30, 33);
      expect(displaced.length).toBe(48);
      const afterExcavation = snapshotFlatCells(world);
      const afterExcavationSnapshot = world.snapshot();

      const wheel: TireDirtWheelState = {
        contactX: 70.5,
        contactY: 13,
        contactZ: 32,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10, // Target 20-voxel-diameter tire scale.
        wheelHeading: 0,
        speed: 14,
      };

      const result = launchTireDirt(world, { wheel, throttle, displaced });
      // Never re-excavates or mutates grid cells during launch.
      expect(world.matchesSnapshot(afterExcavationSnapshot, false)).toBe(true);

      let maxApexY = wheel.contactY;
      let maxHorizSpeed = 0;
      const airborneMaterials = new Set<MaterialId>();

      for (let tick = 0; tick < 240 && world.isSettling; tick += 1) {
        for (let i = 0; i < world.ejectaCount; i += 1) {
          const y = world.ejecta.y[i] ?? 0;
          if (y > maxApexY) maxApexY = y;
          const hs = Math.hypot(world.ejecta.vx[i] ?? 0, world.ejecta.vz[i] ?? 0);
          if (hs > maxHorizSpeed) maxHorizSpeed = hs;
          airborneMaterials.add((world.ejecta.material[i] ?? MaterialId.Empty) as MaterialId);
        }
        for (let c = 0; c < world.clodCount; c += 1) {
          const y = world.clods.y[c] ?? 0;
          if (y > maxApexY) maxApexY = y;
          const hs = Math.hypot(world.clods.vx[c] ?? 0, world.clods.vz[c] ?? 0);
          if (hs > maxHorizSpeed) maxHorizSpeed = hs;
          const vc = world.clods.voxelCount[c] ?? 0;
          const base = c * world.clods.maxVoxelsPerClod;
          for (let k = 0; k < vc; k += 1) {
            airborneMaterials.add(
              (world.clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId,
            );
          }
        }
        world.step(DT);
      }
      expect(world.isSettling).toBe(false);

      const landed = collectLandedCells(world, afterExcavation);
      const meanRearwardDist =
        landed.length > 0
          ? landed.reduce((sum, cell) => sum + (wheel.contactX - (cell.x + 0.5)), 0) / landed.length
          : 0;

      return {
        world,
        result,
        maxApexY,
        maxHorizSpeed,
        airborneMaterials,
        landed,
        meanRearwardDist,
      };
    }

    const coast = runCase(0);
    const accel = runCase(1);

    expect(accel.result.launchedCount).toBeGreaterThan(coast.result.launchedCount * 3);
    expect(accel.result.launchIntensity).toBeGreaterThan(coast.result.launchIntensity * 3);
    expect(accel.result.launchedClods).toBeGreaterThan(0);
    expect(accel.result.dustEmitted).toBeGreaterThan(0);

    // At 20-voxel tire scale, accelerating dirt arcs clearly several voxels above ground and well behind the tire.
    expect(accel.maxApexY - 13).toBeGreaterThan(5);
    expect(accel.maxApexY).toBeGreaterThan(coast.maxApexY + 3);
    expect(accel.maxHorizSpeed).toBeGreaterThan(coast.maxHorizSpeed * 1.8);
    expect(accel.meanRearwardDist).toBeGreaterThan(coast.meanRearwardDist + 5);

    // Both Grass surface and underlying Earth are launched and settle back onto the course.
    expect(accel.airborneMaterials.has(MaterialId.Grass)).toBe(true);
    expect(accel.airborneMaterials.has(MaterialId.Earth)).toBe(true);
    const landedMaterials = new Set(accel.landed.map((c) => c.material));
    expect(landedMaterials.has(MaterialId.Grass)).toBe(true);
    expect(landedMaterials.has(MaterialId.Earth)).toBe(true);
    assertZeroFloatingVoxels(accel.world);
  });

  it.each([
    {
      name: "forward straight (+X drive throws toward -X)",
      heading: 0,
      steering: 0,
      throttle: 1,
      speed: 10,
    },
    {
      name: "reverse straight (-X drive throws toward +X)",
      heading: 0,
      steering: 0,
      throttle: -1,
      speed: -10,
    },
    {
      name: "standing-start reverse from rest",
      heading: Math.PI / 2,
      steering: 0,
      throttle: -1,
      speed: 0,
    },
    {
      name: "steered right while accelerating forward",
      heading: 0,
      steering: Math.PI / 6,
      throttle: 1,
      speed: 10,
    },
    {
      name: "steered left while accelerating forward on angled heading",
      heading: Math.PI / 3,
      steering: -Math.PI / 6,
      throttle: 1,
      speed: 10,
    },
    {
      name: "steered reverse",
      heading: Math.PI / 4,
      steering: Math.PI / 6,
      throttle: -1,
      speed: -8,
    },
  ])(
    "throws soil upward and predominantly opposite driven wheel direction: $name",
    ({ heading, steering, throttle, speed }) => {
      const world = dirtSlabWorld(96, 32, 96, 12, 404);
      const displaced = excavatePatch(world, 46, 49, 11, 12, 46, 49);
      const afterExcavation = snapshotFlatCells(world);

      const wheelHeading = heading + steering;
      const driveSign = Math.sign(throttle);
      const expectedDirX = -driveSign * Math.cos(wheelHeading);
      const expectedDirZ = -driveSign * Math.sin(wheelHeading);
      const perpX = -expectedDirZ;
      const perpZ = expectedDirX;

      const wheel: TireDirtWheelState = {
        contactX: 48,
        contactY: 13,
        contactZ: 48,
        contactMaterial: MaterialId.Earth,
        grounded: true,
        wheelRadius: 6,
        wheelHeading,
        speed,
      };

      const result = launchTireDirt(world, { wheel, throttle, displaced });
      expect(result.launchedCount).toBeGreaterThan(15);
      expect(result.throwDirX).toBeCloseTo(expectedDirX, 6);
      expect(result.throwDirZ).toBeCloseTo(expectedDirZ, 6);

      // Every launched ejecta and clod rises (+Y) and travels strictly along expected throw direction.
      let velAlongSum = 0;
      let velAcrossSum = 0;
      let bodies = 0;

      for (let i = 0; i < world.ejectaCount; i += 1) {
        const vx = world.ejecta.vx[i] ?? 0;
        const vy = world.ejecta.vy[i] ?? 0;
        const vz = world.ejecta.vz[i] ?? 0;
        expect(vy).toBeGreaterThan(0);
        const along = vx * expectedDirX + vz * expectedDirZ;
        expect(along).toBeGreaterThan(0);
        velAlongSum += along;
        velAcrossSum += vx * perpX + vz * perpZ;
        bodies += 1;
      }

      for (let c = 0; c < world.clodCount; c += 1) {
        const vx = world.clods.vx[c] ?? 0;
        const vy = world.clods.vy[c] ?? 0;
        const vz = world.clods.vz[c] ?? 0;
        expect(vy).toBeGreaterThan(0);
        const along = vx * expectedDirX + vz * expectedDirZ;
        expect(along).toBeGreaterThan(0);
        velAlongSum += along;
        velAcrossSum += vx * perpX + vz * perpZ;
        bodies += 1;
      }

      expect(bodies).toBeGreaterThan(0);
      expect(velAlongSum / bodies).toBeGreaterThan(Math.abs(velAcrossSum / bodies) * 3);

      // Trace through flight and landing: settled cells land predominantly opposite driven direction.
      settleWorld(world);
      assertZeroFloatingVoxels(world);

      const landed = collectLandedCells(world, afterExcavation);
      expect(landed.length).toBe(result.launchedCount);
      const meanAlong =
        landed.reduce(
          (sum, cell) =>
            sum +
            ((cell.x + 0.5 - wheel.contactX) * expectedDirX +
              (cell.z + 0.5 - wheel.contactZ) * expectedDirZ),
          0,
        ) / landed.length;
      const meanAcross =
        landed.reduce(
          (sum, cell) =>
            sum +
            ((cell.x + 0.5 - wheel.contactX) * perpX + (cell.z + 0.5 - wheel.contactZ) * perpZ),
          0,
        ) / landed.length;

      expect(meanAlong).toBeGreaterThan(4);
      expect(Math.abs(meanAcross)).toBeLessThan(meanAlong * 0.5);
    },
  );

  it("generates no new soil for idle, unsupported, liquid, and Stone contacts and accounts for every voxel", () => {
    const world = dirtSlabWorld(40, 24, 40, 10, 55);
    const displaced = excavatePatch(world, 18, 21, 9, 10, 18, 21);
    const afterExcavation = world.snapshot();

    const suppressedCases: Array<{
      label: string;
      wheel: TireDirtWheelState;
      throttle: number;
      expectedSuppression: "idle" | "unsupported" | "non_soil_contact";
    }> = [
      {
        label: "idle at rest",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Grass,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 0,
        },
        throttle: 0,
        expectedSuppression: "idle",
      },
      {
        label: "idle below deadzone",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Earth,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 0.1,
        },
        throttle: 0.02,
        expectedSuppression: "idle",
      },
      {
        label: "unsupported grounded=false",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Grass,
          grounded: false,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 14,
        },
        throttle: 1,
        expectedSuppression: "unsupported",
      },
      {
        label: "unsupported Empty material",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Empty,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 14,
        },
        throttle: 1,
        expectedSuppression: "unsupported",
      },
      {
        label: "unsupported Water liquid contact",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Water,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 14,
        },
        throttle: 1,
        expectedSuppression: "unsupported",
      },
      {
        label: "Stone contact",
        wheel: {
          contactX: 20,
          contactY: 11,
          contactZ: 20,
          contactMaterial: MaterialId.Stone,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 14,
        },
        throttle: 1,
        expectedSuppression: "non_soil_contact",
      },
    ];

    for (const c of suppressedCases) {
      const res = launchTireDirt(world, { wheel: c.wheel, throttle: c.throttle, displaced });
      expect(res.suppression, c.label).toBe(c.expectedSuppression);
      expect(res.launchedCount, c.label).toBe(0);
      expect(res.dustEmitted, c.label).toBe(0);
      expect(res.unlaunchedCount, c.label).toBe(displaced.length);
      expect(
        res.unlaunched.every((u, idx) => u.inputIndex === idx && u.reason === "suppressed"),
      ).toBe(true);
      expect(world.airborneVoxelCount, c.label).toBe(0);
      expect(world.dustCount, c.label).toBe(0);
      expect(world.matchesSnapshot(afterExcavation, false), c.label).toBe(true);
    }

    // Mixed payload on a valid Grass contact: rejects Stone, Water, Empty, and out-of-bounds voxels.
    const mixed: DisplacedSoilVoxel[] = [
      { x: 18, y: 10, z: 18, material: MaterialId.Grass, shade: 1 },
      { x: 19, y: 10, z: 18, material: MaterialId.Stone, shade: 0 },
      { x: 20, y: 10, z: 18, material: MaterialId.Water, shade: 0 },
      { x: 21, y: 10, z: 18, material: MaterialId.Empty, shade: 0 },
      { x: -1, y: 10, z: 18, material: MaterialId.Earth, shade: 2 },
      { x: 18, y: 9, z: 18, material: MaterialId.Earth, shade: 2 },
    ];
    const mixedRes = launchTireDirt(world, {
      wheel: {
        contactX: 20,
        contactY: 11,
        contactZ: 18,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10,
        wheelHeading: 0,
        speed: 14,
      },
      throttle: 1,
      displaced: mixed,
    });
    expect(mixedRes.launchedCount + mixedRes.unlaunchedCount).toBe(mixed.length);
    expect(mixedRes.launchedCount).toBe(2);
    const reasonByIdx = new Map(mixedRes.unlaunched.map((u) => [u.inputIndex, u.reason]));
    expect(reasonByIdx.get(1)).toBe("non_soil_material");
    expect(reasonByIdx.get(2)).toBe("non_soil_material");
    expect(reasonByIdx.get(3)).toBe("non_soil_material");
    expect(reasonByIdx.get(4)).toBe("out_of_bounds");
  });
});

describe("Tire dirt launch — exact accounting, edge cases, pool pressure, clear/reseed, and determinism", () => {
  it("preserves excavated materials and shades in flight and on the ground even with blocked shoulders", () => {
    for (const height of [32, 13]) {
      // At height 13 the turf reaches the ceiling. Even a rejected launch
      // must fit back in the rut with its exact material and shade.
      const world = dirtSlabWorld(112, height);
      const before = fullInventory(world);
      const buggy = new Buggy(world, { x: 56, y: 13, z: 32, heading: 0 });
      const tracks = new WheelTracks(world);
      buggy.speed = 25;
      const launch = vi.spyOn(world, "addDirectionalDebrisVoxel").mockReturnValueOnce(false);
      for (let tick = 0; tick < 10; tick++) {
        buggy.step({ throttle: 0.75, steer: 0, brake: 0 }, DT, tracks.onRoll);
      }
      expect(launch).toHaveBeenCalled();
      expect(world.airborneVoxelCount).toBeGreaterThan(0);
      expect(fullInventory(world)).toEqual(before);
      assertZeroFloatingVoxels(world);
    }
  });

  it("conserves every supplied voxel (material and shade) across launch, flight, and landing", () => {
    const world = dirtSlabWorld(80, 32, 64, 12, 909);
    const initialInv = fullInventory(world);
    const initialGrid = world.gridParticles;

    const displaced = excavatePatch(world, 42, 46, 11, 12, 30, 33);
    const gridAfterExcavation = world.gridParticles;
    expect(initialGrid - gridAfterExcavation).toBe(displaced.length);

    const wheel: TireDirtWheelState = {
      contactX: 44.5,
      contactY: 13,
      contactZ: 32,
      contactMaterial: MaterialId.Grass,
      grounded: true,
      wheelRadius: 10,
      wheelHeading: 0,
      speed: 12,
    };

    const res = launchTireDirt(world, { wheel, throttle: 0.75, displaced });
    expect(res.launchedCount).toBeGreaterThan(0);
    expect(res.launchedCount + res.unlaunchedCount).toBe(displaced.length);
    expect(res.launchedClodVoxels + res.launchedEjecta).toBe(res.launchedCount);
    expect(world.gridParticles).toBe(gridAfterExcavation);
    expect(world.airborneVoxelCount).toBe(res.launchedCount);

    // Every input index in unlaunched is distinct and valid.
    const unlaunchedIndices = new Set(res.unlaunched.map((u) => u.inputIndex));
    expect(unlaunchedIndices.size).toBe(res.unlaunchedCount);

    // Exact material + shade conservation immediately after launch.
    expect(fullInventory(world, res.unlaunched)).toEqual(initialInv);

    // Exact material + shade conservation on every single flight and settling tick.
    for (let tick = 0; tick < 300 && world.isSettling; tick += 1) {
      world.step(DT);
      expect(
        world.gridParticles -
          gridAfterExcavation +
          world.airborneVoxelCount +
          world.exitedDebrisVoxelCount +
          res.unlaunchedCount,
      ).toBe(displaced.length);
      expect(fullInventory(world, res.unlaunched)).toEqual(initialInv);
    }

    expect(world.isSettling).toBe(false);
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.exitedDebrisVoxelCount).toBe(0);
    expect(world.depositedDebrisVoxelCount).toBe(res.launchedCount);
    expect(world.gridParticles - gridAfterExcavation + res.unlaunchedCount).toBe(displaced.length);
    expect(fullInventory(world, res.unlaunched)).toEqual(initialInv);
    assertZeroFloatingVoxels(world);
  });

  it("accounts for every supplied voxel exactly once at the world edge (both outward exit and inward landing)", () => {
    // 1. Outward edge launch at x = 0..1 facing +X (throws backward into x < 0 open air).
    const outward = dirtSlabWorld(36, 24, 36, 10, 111);
    const outwardDisplaced = excavatePatch(outward, 0, 1, 9, 10, 16, 19);
    const gridAfterOutward = outward.gridParticles;

    const outRes = launchTireDirt(outward, {
      wheel: {
        contactX: 1,
        contactY: 11,
        contactZ: 18,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10,
        wheelHeading: 0,
        speed: 14,
      },
      throttle: 1,
      displaced: outwardDisplaced,
    });

    expect(outRes.launchedCount).toBeGreaterThan(0);
    expect(outRes.launchedCount + outRes.unlaunchedCount).toBe(outwardDisplaced.length);

    for (let tick = 0; tick < 300 && outward.isSettling; tick += 1) {
      outward.step(DT);
      const accounted =
        outward.gridParticles -
        gridAfterOutward +
        outward.airborneVoxelCount +
        outward.exitedDebrisVoxelCount +
        outRes.unlaunchedCount;
      expect(accounted).toBe(outwardDisplaced.length);
    }

    expect(outward.isSettling).toBe(false);
    expect(outward.exitedDebrisVoxelCount).toBeGreaterThan(0);
    expect(outward.depositedDebrisVoxelCount + outward.exitedDebrisVoxelCount).toBe(
      outRes.launchedCount,
    );
    expect(
      outward.gridParticles -
        gridAfterOutward +
        outward.exitedDebrisVoxelCount +
        outRes.unlaunchedCount,
    ).toBe(outwardDisplaced.length);
    assertZeroFloatingVoxels(outward);

    // 2. Inward edge launch at x = 0..1 reversing (throws into +X interior of course).
    const inward = dirtSlabWorld(48, 24, 36, 10, 222);
    const inwardBefore = fullInventory(inward);
    const inwardDisplaced = excavatePatch(inward, 0, 1, 9, 10, 16, 19);

    const inRes = launchTireDirt(inward, {
      wheel: {
        contactX: 1,
        contactY: 11,
        contactZ: 18,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 6,
        wheelHeading: 0,
        speed: -10,
      },
      throttle: -1,
      displaced: inwardDisplaced,
    });
    expect(inRes.launchedCount).toBeGreaterThan(0);
    settleWorld(inward);
    expect(inward.exitedDebrisVoxelCount).toBe(0);
    expect(inward.depositedDebrisVoxelCount).toBe(inRes.launchedCount);
    expect(fullInventory(inward, inRes.unlaunched)).toEqual(inwardBefore);
    assertZeroFloatingVoxels(inward);
  });

  it("accounts for every voxel under pool pressure (partial fill and full saturation) and respects per-call work bounds", () => {
    // Part A: Tight custom-capacity VoxelDebrisSystem testing exact pool overflow & full saturation.
    const world = dirtSlabWorld(48, 24, 48, 10, 333);
    const rng = new SeededRng(333);
    const tinyDebris = new VoxelDebrisSystem(world.size, 3, 1, 2);
    const tinyTarget: TireDirtTarget = {
      width: world.width,
      height: world.height,
      depth: world.depth,
      inBounds: (x, y, z) => world.inBounds(x, y, z),
      nextFloat: () => rng.nextFloat(),
      beginDirectionalDebrisBatch: (cfg) => tinyDebris.beginDirectionalBatch(cfg),
      addDirectionalDebrisVoxel: (x, y, z, mat, shade) =>
        tinyDebris.tryAddDirectionalVoxel(world, x, y, z, mat, shade),
      flushDirectionalDebrisBatch: (out) => tinyDebris.flushDirectionalBatch(world, out),
    };

    // Spread 16 voxels into distinct 2x2x2 buckets so clod capacity (1 slot) + ejecta capacity (3 slots)
    // can hold at most 4 voxels total.
    const spreadDisplaced: DisplacedSoilVoxel[] = [];
    for (let i = 0; i < 16; i += 1) {
      const x = 10 + i * 2;
      const shade = world.getShade(x, 10, 20);
      world.set(x, 10, 20, MaterialId.Empty);
      spreadDisplaced.push({ x, y: 10, z: 20, material: MaterialId.Grass, shade });
    }
    const gridAfterSpread = world.gridParticles;

    const wheel: TireDirtWheelState = {
      contactX: 26,
      contactY: 11,
      contactZ: 20,
      contactMaterial: MaterialId.Grass,
      grounded: true,
      wheelRadius: 8,
      wheelHeading: 0,
      speed: 14,
    };

    const partial = launchTireDirt(tinyTarget, { wheel, throttle: 1, displaced: spreadDisplaced });
    expect(partial.launchedCount).toBeGreaterThan(0);
    expect(partial.launchedCount).toBeLessThanOrEqual(4);
    expect(partial.launchedCount + partial.unlaunchedCount).toBe(spreadDisplaced.length);
    expect(tinyDebris.airborneVoxelCount).toBe(partial.launchedCount);
    expect(world.gridParticles).toBe(gridAfterSpread);
    expect(partial.unlaunched.some((u) => u.reason === "pool_full")).toBe(true);

    // Now both pools are 100% saturated: a second launch must accept 0 voxels and return all as pool_full.
    const saturated = launchTireDirt(tinyTarget, {
      wheel,
      throttle: 1,
      displaced: spreadDisplaced.slice(0, 6),
    });
    expect(saturated.launchedCount).toBe(0);
    expect(saturated.dustEmitted).toBe(0);
    expect(saturated.unlaunchedCount).toBe(6);
    expect(saturated.unlaunched.every((u) => u.reason === "pool_full")).toBe(true);
    expect(tinyDebris.airborneVoxelCount).toBe(partial.launchedCount);
    expect(world.gridParticles).toBe(gridAfterSpread);

    // Step tinyDebris to full settlement and verify exact conservation of the partial batch.
    for (let tick = 0; tick < 300 && tinyDebris.isActive; tick += 1) {
      tinyDebris.step(world, DT);
    }
    expect(tinyDebris.airborneVoxelCount).toBe(0);
    expect(
      world.gridParticles - gridAfterSpread + tinyDebris.exitedVoxelCount + partial.unlaunchedCount,
    ).toBe(spreadDisplaced.length);

    // Part B: Bounded work cap (MAX_TIRE_DIRT_VOXELS_PER_CALL and MAX_TIRE_DIRT_DUST_PER_CALL).
    const capWorld = dirtSlabWorld(96, 32, 64, 12, 444);
    const largePatch = excavatePatch(capWorld, 40, 51, 11, 12, 28, 33); // 12 * 2 * 6 = 144 voxels
    expect(largePatch.length).toBe(144);
    const capRes = launchTireDirt(capWorld, {
      wheel: {
        contactX: 46,
        contactY: 13,
        contactZ: 31,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10,
        wheelHeading: 0,
        speed: 18,
      },
      throttle: 1,
      displaced: largePatch,
    });
    expect(capRes.launchedCount).toBeLessThanOrEqual(MAX_TIRE_DIRT_VOXELS_PER_CALL);
    expect(capRes.launchedCount).toBe(MAX_TIRE_DIRT_VOXELS_PER_CALL);
    expect(capRes.dustEmitted).toBeLessThanOrEqual(MAX_TIRE_DIRT_DUST_PER_CALL);
    expect(capRes.launchedCount + capRes.unlaunchedCount).toBe(largePatch.length);
    expect(capRes.unlaunched.filter((u) => u.reason === "budget_capped").length).toBe(
      largePatch.length - MAX_TIRE_DIRT_VOXELS_PER_CALL,
    );

    // Part C: Real VoxelWorld full-capacity saturation test.
    const fullWorld = dirtSlabWorld(96, 32, 64, 12, 555);
    const totalPoolSlots = MAX_VOXEL_EJECTA + MAX_VOXEL_CLODS;
    // Fill ejecta and clods directly via single-bucket directional batches until full.
    let filled = 0;
    const fillerBatch: DisplacedSoilVoxel[] = [];
    for (let z = 2; z < 60 && fillerBatch.length < MAX_TIRE_DIRT_VOXELS_PER_CALL; z += 2) {
      for (let x = 10; x < 90 && fillerBatch.length < MAX_TIRE_DIRT_VOXELS_PER_CALL; x += 2) {
        fillerBatch.push({ x, y: 12, z, material: MaterialId.Earth, shade: 0 });
      }
    }
    const maxCalls = Math.ceil((totalPoolSlots + CLOD_MAX_VOXELS * MAX_VOXEL_CLODS) / 32) + 5;
    let sawPoolFullOnRealWorld = false;
    for (let call = 0; call < maxCalls; call += 1) {
      const r = launchTireDirt(fullWorld, {
        wheel: {
          contactX: 50,
          contactY: 13,
          contactZ: 30,
          contactMaterial: MaterialId.Earth,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: 0,
          speed: 18,
        },
        throttle: 1,
        displaced: fillerBatch,
      });
      filled += r.launchedCount;
      expect(r.launchedCount + r.unlaunchedCount).toBe(fillerBatch.length);
      expect(fullWorld.airborneVoxelCount).toBe(filled);
      if (r.unlaunched.some((u) => u.reason === "pool_full")) {
        sawPoolFullOnRealWorld = true;
        break;
      }
    }
    expect(sawPoolFullOnRealWorld).toBe(true);
  });

  it("removes airborne soil cleanly on clear(), seedDrivingCourse(), seedTerrain(), and resetImpact()", () => {
    const world = new VoxelWorld(96, 32, 64, 808);

    const launchIntoCourse = () => {
      const layout = world.seedDrivingCourse();
      const sx = Math.floor(layout.start.x);
      const sy = layout.corridor.surfaceY;
      const sz = Math.floor(layout.start.z);
      const displaced = excavatePatch(world, sx - 2, sx + 1, sy - 1, sy, sz - 1, sz + 1);
      const res = launchTireDirt(world, {
        wheel: {
          contactX: layout.start.x,
          contactY: layout.start.y,
          contactZ: layout.start.z,
          contactMaterial: MaterialId.Grass,
          grounded: true,
          wheelRadius: 10,
          wheelHeading: layout.start.heading,
          speed: 12,
        },
        throttle: 1,
        displaced,
      });
      expect(res.launchedCount).toBeGreaterThan(0);
      expect(world.airborneVoxelCount).toBe(res.launchedCount);
      expect(world.isSettling).toBe(true);
    };

    launchIntoCourse();
    world.clear();
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    expect(world.isSettling).toBe(false);
    expect(world.activeParticles).toBe(0);

    launchIntoCourse();
    world.seedDrivingCourse();
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.ejectaCount).toBe(0);
    expect(world.clodCount).toBe(0);
    expect(world.dustCount).toBe(0);
    expect(world.isSettling).toBe(false);

    launchIntoCourse();
    world.seedTerrain();
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.isSettling).toBe(false);

    launchIntoCourse();
    world.resetImpact();
    expect(world.airborneVoxelCount).toBe(0);
    expect(world.isSettling).toBe(false);
  });

  it("replays bit-for-bit identically for equal seeds, wheel inputs, and fixed ticks", () => {
    const runReplay = () => {
      const world = new VoxelWorld(300, 32, 120, 1337, 16);
      const layout = world.seedDrivingCourse();
      const buggy = new Buggy(world, { ...layout.start, x: layout.start.x + 30 });
      const command = { throttle: 1, steer: 0.35, brake: 0 };

      const snapshots: Array<{
        airborne: number;
        ejectaX: number[];
        ejectaY: number[];
        clodX: number[];
        clodQw: number[];
      }> = [];

      for (let tick = 0; tick < 12; tick += 1) {
        buggy.step(command, DT);
        // Keep existing dust-only cosmetic spray working alongside controlled tire-dirt launches.
        emitBuggyTireSpray(world, buggy, command, DT);

        if (tick === 4 || tick === 8) {
          const rearLeft = buggy.wheels[2];
          const cx = Math.floor(rearLeft.x);
          const cz = Math.floor(rearLeft.z);
          const sy = world.getSurfaceY(cx, cz);
          const displaced = excavatePatch(world, cx - 1, cx + 1, sy - 1, sy, cz - 1, cz + 1);
          const wheel = createTireDirtWheelState(buggy, rearLeft);
          launchTireDirt(world, {
            wheel,
            throttle: command.throttle,
            brake: command.brake,
            displaced,
          });
        }

        world.step(DT);
        snapshots.push({
          airborne: world.airborneVoxelCount,
          ejectaX: Array.from(world.ejecta.x.subarray(0, world.ejectaCount)),
          ejectaY: Array.from(world.ejecta.y.subarray(0, world.ejectaCount)),
          clodX: Array.from(world.clods.x.subarray(0, world.clodCount)),
          clodQw: Array.from(world.clods.qw.subarray(0, world.clodCount)),
        });
      }

      settleWorld(world);
      return {
        snapshots,
        world,
        deposited: world.depositedDebrisVoxelCount,
        exited: world.exitedDebrisVoxelCount,
        activeParticles: world.activeParticles,
      };
    };

    const first = runReplay();
    const second = runReplay();

    expect(first.deposited).toBeGreaterThan(0);
    expect(first.snapshots).toEqual(second.snapshots);
    expect(first.deposited).toBe(second.deposited);
    expect(first.exited).toBe(second.exited);
    expect(first.activeParticles).toBe(second.activeParticles);
    expect(first.world.matchesWorld(second.world, true)).toBe(true);
  });

  it("sanitizes invalid shade values and supports reusable displaced buffers via displacedCount", () => {
    const world = dirtSlabWorld(48, 24, 48, 10, 612);
    const buffer: DisplacedSoilVoxel[] = [
      { x: 24, y: 10, z: 24, material: MaterialId.Grass, shade: 99 },
      { x: 25, y: 10, z: 24, material: MaterialId.Earth, shade: -3 },
      { x: 26, y: 10, z: 24, material: MaterialId.Grass, shade: 0 },
      { x: 27, y: 10, z: 24, material: MaterialId.Earth, shade: 1 },
    ];
    for (let i = 0; i < 2; i += 1) {
      const v = buffer[i];
      if (v) world.set(v.x, v.y, v.z, MaterialId.Empty);
    }

    const res = launchTireDirt(world, {
      wheel: {
        contactX: 25,
        contactY: 11,
        contactZ: 24,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 8,
        wheelHeading: 0,
        speed: 12,
      },
      throttle: 1,
      displaced: buffer,
      displacedCount: 2,
    });
    expect(res.suppliedCount).toBe(2);
    expect(res.launchedCount + res.unlaunchedCount).toBe(2);
    expect(res.launchedCount).toBe(2);

    // Empty input is a clean no-op with empty_input suppression.
    const emptyRes = launchTireDirt(world, {
      wheel: {
        contactX: 25,
        contactY: 11,
        contactZ: 24,
        contactMaterial: MaterialId.Grass,
        grounded: true,
        wheelRadius: 10,
        wheelHeading: 0,
        speed: 12,
      },
      throttle: 1,
      displaced: [],
    });
    expect(emptyRes.suppression).toBe("empty_input");
    expect(emptyRes.launchedCount).toBe(0);
    expect(emptyRes.unlaunchedCount).toBe(0);

    for (let i = 0; i < world.ejectaCount; i += 1) {
      const mat = (world.ejecta.material[i] ?? MaterialId.Empty) as MaterialId;
      const shade = world.ejecta.shade[i] ?? 0;
      expect(shade).toBeGreaterThanOrEqual(0);
      expect(shade).toBeLessThan(MATERIALS[mat].palette.length);
    }
    for (let c = 0; c < world.clodCount; c += 1) {
      const vc = world.clods.voxelCount[c] ?? 0;
      const base = c * world.clods.maxVoxelsPerClod;
      for (let k = 0; k < vc; k += 1) {
        const mat = (world.clods.voxelMaterial[base + k] ?? MaterialId.Empty) as MaterialId;
        const shade = world.clods.voxelShade[base + k] ?? 0;
        expect(shade).toBeGreaterThanOrEqual(0);
        expect(shade).toBeLessThan(MATERIALS[mat].palette.length);
      }
    }
  });
});
