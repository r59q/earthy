import { describe, expect, it } from "vitest";
import { BuggyWallImpact } from "./buggyWallImpact.ts";
import { CourseBallSystem } from "./courseBalls.ts";
import { MaterialId } from "./materials.ts";
import {
  SKID_STEER_BOOM_GROUND,
  SKID_STEER_BOOM_MAX,
  SKID_STEER_BOOM_MIN,
  SKID_STEER_BUCKET_BOTTOM_OFFSET,
  SKID_STEER_BUCKET_CAPACITY,
  SKID_STEER_BUCKET_CURL_MAX,
  SKID_STEER_BUCKET_DUMP_MIN,
  SkidSteer,
} from "./skidSteer.ts";
import { bucketRetentionCapacity, SkidSteerTerrain } from "./skidSteerTerrain.ts";
import {
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
} from "./voxelCourse.ts";
import { VoxelWorld } from "./voxelWorld.ts";
import { WheelTracks } from "./wheelTracks.ts";

function buildStratifiedArena(width = 180, height = 64, depth = 120): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 0x7a31_9901, 16);
  for (let x = 0; x < width; x += 1) {
    for (let z = 0; z < depth; z += 1) {
      for (let y = 0; y < 3; y += 1) {
        world.set(x, y, z, MaterialId.Stone);
      }
      for (let y = 3; y < 9; y += 1) {
        world.set(x, y, z, MaterialId.Earth);
      }
      world.set(x, 9, z, MaterialId.Grass);
    }
  }
  return world;
}

describe("SkidSteer tracked loader & scoop terrain interaction", () => {
  it("drives straight, performs zero-radius counter-rotating skid turns, carves ground marks when rotating, and replays deterministically", () => {
    const run = () => {
      const world = buildStratifiedArena();
      const tracks = new WheelTracks(world);
      const initialTotal = world.gridParticles;
      const loader = new SkidSteer(world, { x: 60.5, y: 10, z: 60.5, heading: 0 });
      const startX = loader.chassis.x;
      const startZ = loader.chassis.z;

      // Zero-radius spin in place (steer right with zero throttle) over Grass/Earth.
      for (let i = 0; i < 60; i += 1) {
        loader.step({ throttle: 0, steer: 1 }, 1 / 60, tracks.onRoll);
        world.step(1 / 60);
      }
      const spinHeading = loader.chassis.heading;
      const spinDrift = Math.hypot(loader.chassis.x - startX, loader.chassis.z - startZ);
      const leftAfterSpin = loader.leftTrackScroll;
      const rightAfterSpin = loader.rightTrackScroll;

      // Count carved ground marks left in the turn ring around (60.5, 60.5).
      let carvedCells = 0;
      for (let x = 35; x <= 85; x += 1) {
        for (let z = 35; z <= 85; z += 1) {
          if (world.getSurfaceY(x, z) < 9) {
            carvedCells += 1;
          }
        }
      }
      const conservedAfterSpin =
        world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount ===
        initialTotal;

      // Drive forward along the new heading.
      for (let i = 0; i < 60; i += 1) {
        loader.step({ throttle: 1, steer: 0 }, 1 / 60, tracks.onRoll);
        world.step(1 / 60);
      }
      return {
        spinHeading,
        spinDrift,
        leftAfterSpin,
        rightAfterSpin,
        carvedCells,
        conservedAfterSpin,
        endX: loader.chassis.x,
        endZ: loader.chassis.z,
        endHeading: loader.chassis.heading,
      };
    };

    const a = run();
    const b = run();
    expect(a).toEqual(b);
    expect(a.spinHeading).toBeGreaterThan(0.8);
    expect(a.spinDrift).toBeLessThan(0.5);
    // Counter-rotating belts: left scrolled forward (+), right scrolled backward (-).
    expect(a.leftAfterSpin).toBeGreaterThan(10);
    expect(a.rightAfterSpin).toBeLessThan(-10);
    // Shared WheelTracks carves visible track marks into the ground while spinning in place!
    expect(a.carvedCells).toBeGreaterThan(8);
    expect(a.conservedAfterSpin).toBe(true);
    expect(Math.hypot(a.endX - 60.5, a.endZ - 60.5)).toBeGreaterThan(30);
  });

  it("articulates the boom and bucket across their full range and lifts the nose on ramps and solid ground", () => {
    const world = buildStratifiedArena(180, 64, 120);
    // Build a solid stone ramp directly ahead of the skid-steer.
    for (let x = 82; x < 130; x += 1) {
      const rampTop = Math.min(20, 10 + Math.floor((x - 82) * 0.45));
      for (let z = 30; z < 90; z += 1) {
        for (let y = 10; y <= rampTop; y += 1) {
          world.set(x, y, z, MaterialId.Stone);
        }
      }
    }

    const loader = new SkidSteer(world, { x: 56.5, y: 10, z: 60.5, heading: 0 });
    const restPitch = loader.chassis.pitch;
    const restFrontY = loader.tracks[0].y;

    // Lower boom all the way down onto the elevated ramp ahead -> nose must physically lift!
    for (let i = 0; i < 90; i += 1) {
      loader.step({ throttle: 0, steer: 0, boom: -1, bucketTilt: 0 });
    }
    expect(loader.bucket.boomAngle).toBeCloseTo(SKID_STEER_BOOM_MIN, 4);
    expect(loader.bucket.supportingNose).toBe(true);
    expect(loader.bucket.liftLoad).toBeGreaterThan(0.15);
    expect(loader.chassis.pitch).toBeGreaterThan(restPitch + 0.12);
    // Front tracks lifted cleanly off the ground while rear tracks remain planted!
    expect(loader.tracks[0].y).toBeGreaterThan(restFrontY + 3.5);
    expect(loader.tracks[0].grounded).toBe(false);
    expect(loader.tracks[1].grounded).toBe(false);
    expect(loader.tracks[2].grounded).toBe(true);
    expect(loader.tracks[3].grounded).toBe(true);

    // Raise boom back up -> nose settles cleanly back onto all four track corners.
    for (let i = 0; i < 110; i += 1) {
      loader.step({ throttle: 0, steer: 0, boom: 1, bucketTilt: 0 });
    }
    expect(loader.bucket.boomAngle).toBeCloseTo(SKID_STEER_BOOM_MAX, 4);
    expect(loader.bucket.supportingNose).toBe(false);
    expect(Math.abs(loader.chassis.pitch)).toBeLessThan(0.06);
    expect(loader.tracks.every((t) => t.grounded)).toBe(true);

    // Bucket curl and dump bounds.
    for (let i = 0; i < 90; i += 1) loader.step({ throttle: 0, steer: 0, bucketTilt: 1 });
    expect(loader.bucket.bucketAngle).toBeCloseTo(SKID_STEER_BUCKET_CURL_MAX, 4);
    for (let i = 0; i < 140; i += 1) loader.step({ throttle: 0, steer: 0, bucketTilt: -1 });
    expect(loader.bucket.bucketAngle).toBeCloseTo(SKID_STEER_BUCKET_DUMP_MIN, 4);
  });

  it("scoops dirt, keeps full controls & solid ground collision while loaded, and dumps a pile with exact conservation", () => {
    const world = buildStratifiedArena(200, 64, 120);
    // Place a soft dirt/sand mound ahead to scoop cleanly.
    for (let x = 86; x <= 110; x += 1) {
      for (let z = 44; z <= 76; z += 1) {
        const dx = (x - 98) / 12;
        const dz = (z - 60) / 16;
        const h = Math.round(5 * Math.max(0, 1 - dx * dx - dz * dz));
        for (let y = 10; y < 10 + h; y += 1) {
          world.set(x, y, z, y % 2 === 0 ? MaterialId.Earth : MaterialId.Sand);
        }
      }
    }
    const initialTotal = world.gridParticles;
    const tracks = new WheelTracks(world);
    const walls = new BuggyWallImpact(world);
    const terrain = new SkidSteerTerrain(world);
    const loader = new SkidSteer(world, { x: 48.5, y: 10, z: 60.5, heading: 0 });

    // Lower scoop to ground level and drive forward into the dirt mound to fill the bucket.
    loader.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    loader.bucket.bucketAngle = 0.08;
    for (let i = 0; i < 65; i += 1) {
      loader.step(
        { throttle: 0.7, steer: 0, bucketTilt: 0.15 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }

    const scooped = loader.bucket.cargoCount;
    expect(scooped).toBeGreaterThan(80);
    expect(
      world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount + scooped,
    ).toBe(initialTotal);

    // After picking up dirt, controls must remain fully responsive and chassis must stay solidly above ground!
    const loadedStartX = loader.chassis.x;
    let minLoadedChassisY = Number.POSITIVE_INFINITY;
    for (let i = 0; i < 85; i += 1) {
      loader.step(
        { throttle: -0.9, steer: 0, boom: 1, bucketTilt: 0.4 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
      minLoadedChassisY = Math.min(minLoadedChassisY, loader.chassis.y);
    }
    expect(loader.chassis.x).toBeLessThan(loadedStartX - 25);
    expect(minLoadedChassisY).toBeGreaterThan(16);
    expect(loader.tracks.every((t) => t.grounded)).toBe(true);

    const dumpZoneX = Math.floor(loader.bucket.edgeWorldX);
    const dumpZoneZ = Math.floor(loader.bucket.edgeWorldZ);
    const dumpMaxX = Math.min(82, dumpZoneX + 12);
    const beforeDumpMaxY = (() => {
      let m = 0;
      for (let x = dumpZoneX - 20; x <= dumpMaxX; x += 1) {
        for (let z = dumpZoneZ - 20; z <= dumpZoneZ + 20; z += 1) {
          if (world.inBounds(x, 0, z)) m = Math.max(m, world.getSurfaceY(x, z));
        }
      }
      return m;
    })();

    for (let i = 0; i < 90; i += 1) {
      loader.step(
        { throttle: 0, steer: 0, bucketTilt: -1 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    for (let i = 0; i < 150; i += 1) {
      world.step(1 / 60);
    }

    expect(loader.bucket.cargoCount).toBe(0);
    expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
      initialTotal,
    );

    let afterDumpMaxY = 0;
    for (let x = dumpZoneX - 20; x <= dumpMaxX; x += 1) {
      for (let z = dumpZoneZ - 20; z <= dumpZoneZ + 20; z += 1) {
        if (world.inBounds(x, 0, z)) {
          afterDumpMaxY = Math.max(afterDumpMaxY, world.getSurfaceY(x, z));
        }
      }
    }
    expect(afterDumpMaxY).toBeGreaterThan(beforeDumpMaxY);
  });

  it("flattens uneven bumpy dirt when grading with the scoop lowered", () => {
    const world = buildStratifiedArena(200, 64, 120);
    for (let x = 92; x <= 132; x += 1) {
      for (let z = 48; z <= 72; z += 1) {
        const wave = Math.round(2.5 * Math.sin(x * 0.25) * Math.cos((z - 60) * 0.12));
        if (wave > 0) {
          for (let y = 10; y < 10 + wave; y += 1) {
            world.set(x, y, z, MaterialId.Earth);
          }
        } else if (wave < 0) {
          for (let y = 9; y > 9 + wave; y -= 1) {
            world.set(x, y, z, MaterialId.Empty);
          }
        }
      }
    }
    const measureSpread = (): number => {
      let sum = 0;
      let n = 0;
      for (let x = 96; x <= 126; x += 1) {
        for (let z = 52; z <= 68; z += 1) {
          sum += world.getSurfaceY(x, z);
          n += 1;
        }
      }
      const mean = sum / n;
      let absDev = 0;
      for (let x = 96; x <= 126; x += 1) {
        for (let z = 52; z <= 68; z += 1) {
          absDev += Math.abs(world.getSurfaceY(x, z) - mean);
        }
      }
      return absDev / n;
    };

    const initialRoughness = measureSpread();
    const initialTotal = world.gridParticles;
    const tracks = new WheelTracks(world);
    const walls = new BuggyWallImpact(world);
    const terrain = new SkidSteerTerrain(world);
    const loader = new SkidSteer(world, { x: 52.5, y: 10, z: 60.5, heading: 0 });

    loader.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    loader.bucket.bucketAngle = -0.02;
    for (let i = 0; i < 95; i += 1) {
      loader.step(
        { throttle: 0.75, steer: 0 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    for (let i = 0; i < 85; i += 1) {
      loader.step(
        { throttle: -0.75, steer: 0 },
        1 / 60,
        tracks.onRoll,
        walls.onWallImpact,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    for (let i = 0; i < 90; i += 1) {
      world.step(1 / 60);
    }

    const gradedRoughness = measureSpread();
    expect(gradedRoughness).toBeLessThan(initialRoughness * 0.75);
    expect(
      world.gridParticles +
        world.airborneVoxelCount +
        world.exitedDebrisVoxelCount +
        loader.bucket.cargoCount,
    ).toBe(initialTotal);
  });

  it("pushes course balls cleanly via the shared CourseBallSystem and drives over the default course jump ramp without getting stuck", () => {
    // 1. CourseBallSystem interaction with skid-steer scoop & chassis.
    const arena = buildStratifiedArena(180, 64, 120);
    const balls = new CourseBallSystem(arena, [{ x: 108, z: 60.5, radius: 12, color: "amber" }]);
    const loader = new SkidSteer(arena, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    const startBallX = balls.balls[0]?.x ?? 0;
    for (let i = 0; i < 70; i += 1) {
      balls.prepareBuggySupport(loader);
      loader.step({ throttle: 1, steer: 0 }, 1 / 60);
      balls.step(loader, 1 / 60, 1);
    }
    expect((balls.balls[0]?.x ?? 0) - startBallX).toBeGreaterThan(25);

    // 2. Drive smoothly up, off, and past the default driving course jump ramp without getting stuck.
    const course = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = course.seedDrivingCourse();
    const jump = layout.jump;
    if (!jump) throw new Error("Expected default driving course jump");
    const jumpStart = jump.rampStartX - 60;
    const rampY = course.getSurfaceY(jumpStart, layout.corridor.centerZ) + 1;
    const jumper = new SkidSteer(course, {
      x: jumpStart,
      y: rampY,
      z: layout.corridor.centerZ,
      heading: 0,
    });
    const tracks = new WheelTracks(course);
    const terrain = new SkidSteerTerrain(course);
    for (let i = 0; i < 420; i += 1) {
      jumper.step({ throttle: 1, steer: 0 }, 1 / 60, tracks.onRoll, undefined, terrain.onStep);
      course.step(1 / 60);
      if (jumper.chassis.x > jump.landingEndX + 40) break;
    }
    expect(jumper.chassis.x).toBeGreaterThan(jump.landingEndX);
    expect(jumper.chassis.y).toBeGreaterThan(10);
  });

  it("never vacuums dirt through the closed back/heel when curled skyward, back-dragging, or pressing straight down", () => {
    // 1. User repro: curl bucket all the way upward so the rear heel scrapes the ground while
    //    the cutting teeth stay high in the air — driving forward (even holding curl) must NOT fill!
    const world1 = buildStratifiedArena(180, 64, 120);
    const initial1 = world1.gridParticles;
    const tracks1 = new WheelTracks(world1);
    const terrain1 = new SkidSteerTerrain(world1);
    const loader1 = new SkidSteer(world1, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    loader1.bucket.boomAngle = -0.74;
    loader1.bucket.bucketAngle = SKID_STEER_BUCKET_CURL_MAX;

    let minToothClearance = Number.POSITIVE_INFINITY;
    for (let i = 0; i < 65; i += 1) {
      loader1.step(
        { throttle: 0.75, steer: 0, bucketTilt: 1 },
        1 / 60,
        tracks1.onRoll,
        undefined,
        terrain1.onStep,
      );
      world1.step(1 / 60);
      minToothClearance = Math.min(minToothClearance, loader1.bucket.edgeWorldY - 10);
    }
    expect(minToothClearance).toBeGreaterThan(5);
    expect(loader1.bucket.cargoCount).toBe(0);
    expect(world1.gridParticles + world1.airborneVoxelCount + world1.exitedDebrisVoxelCount).toBe(
      initial1,
    );

    // 2. Reverse back-dragging over dirt must grade/scrape without vacuuming voxels into cargo.
    const world2 = buildStratifiedArena(180, 64, 120);
    for (let x = 60; x <= 90; x += 1) {
      for (let z = 48; z <= 72; z += 1) {
        world2.set(x, 10, z, MaterialId.Earth);
        world2.set(x, 11, z, MaterialId.Earth);
      }
    }
    const initial2 = world2.gridParticles;
    const terrain2 = new SkidSteerTerrain(world2);
    const loader2 = new SkidSteer(world2, { x: 64.5, y: 10, z: 60.5, heading: 0 });
    loader2.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    loader2.bucket.bucketAngle = 0.04;
    for (let i = 0; i < 50; i += 1) {
      loader2.step({ throttle: -0.75, steer: 0 }, 1 / 60, undefined, undefined, terrain2.onStep);
      world2.step(1 / 60);
    }
    expect(loader2.bucket.cargoCount).toBe(0);
    expect(world2.gridParticles + world2.airborneVoxelCount + world2.exitedDebrisVoxelCount).toBe(
      initial2,
    );

    // 3. Pressing the flat bottom plate straight down into soft dirt must never vacuum through steel.
    const world3 = buildStratifiedArena(180, 64, 120);
    const initial3 = world3.gridParticles;
    const terrain3 = new SkidSteerTerrain(world3);
    const loader3 = new SkidSteer(world3, { x: 52.5, y: 10, z: 60.5, heading: 0 });
    loader3.bucket.boomAngle = -0.45;
    loader3.bucket.bucketAngle = 0.0;
    for (let i = 0; i < 50; i += 1) {
      loader3.step(
        { throttle: 0, steer: 0, boom: -1 },
        1 / 60,
        undefined,
        undefined,
        terrain3.onStep,
      );
      world3.step(1 / 60);
    }
    expect(loader3.bucket.cargoCount).toBe(0);
    expect(world3.gridParticles + world3.airborneVoxelCount + world3.exitedDebrisVoxelCount).toBe(
      initial3,
    );
  });

  it("carves with tactile clod ejecta and cutting drag, and spills excess cargo smoothly by world-space pitch", () => {
    expect(SKID_STEER_BUCKET_CAPACITY).toBe(2250);

    // 1. Verify continuous gravity-based retention curve at full 2250-voxel capacity.
    expect(bucketRetentionCapacity(0.4, SKID_STEER_BUCKET_CAPACITY)).toBe(
      SKID_STEER_BUCKET_CAPACITY,
    );
    const levelHold = bucketRetentionCapacity(0, SKID_STEER_BUCKET_CAPACITY);
    expect(levelHold).toBeGreaterThan(1200);
    expect(levelHold).toBeLessThan(1700);
    expect(bucketRetentionCapacity(-0.25, SKID_STEER_BUCKET_CAPACITY)).toBeLessThan(levelHold);
    expect(bucketRetentionCapacity(-0.25, SKID_STEER_BUCKET_CAPACITY)).toBeGreaterThan(0);
    expect(bucketRetentionCapacity(-0.65, SKID_STEER_BUCKET_CAPACITY)).toBe(0);

    // 2. Compare carving into a dense dirt bank vs driving across open flat ground:
    //    carving must kick up airborne clods, slow the loader via cutting drag, and fill cargo.
    const flatWorld = buildStratifiedArena(200, 64, 120);
    const flatTerrain = new SkidSteerTerrain(flatWorld);
    const flatLoader = new SkidSteer(flatWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    flatLoader.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    flatLoader.bucket.bucketAngle = 0.05;

    const bankWorld = buildStratifiedArena(200, 64, 120);
    for (let x = 92; x <= 122; x += 1) {
      for (let z = 44; z <= 76; z += 1) {
        for (let y = 10; y <= 15; y += 1) {
          bankWorld.set(x, y, z, MaterialId.Earth);
        }
      }
    }
    const bankInitial = bankWorld.gridParticles;
    const bankTerrain = new SkidSteerTerrain(bankWorld);
    const bankLoader = new SkidSteer(bankWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    bankLoader.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    bankLoader.bucket.bucketAngle = 0.05;

    let peakAirborneDuringCarve = 0;
    for (let i = 0; i < 65; i += 1) {
      flatLoader.step(
        { throttle: 0.7, steer: 0, bucketTilt: 0.06 },
        1 / 60,
        undefined,
        undefined,
        flatTerrain.onStep,
      );
      flatWorld.step(1 / 60);

      bankLoader.step(
        { throttle: 0.7, steer: 0, bucketTilt: 0.06 },
        1 / 60,
        undefined,
        undefined,
        bankTerrain.onStep,
      );
      bankWorld.step(1 / 60);
      peakAirborneDuringCarve = Math.max(peakAirborneDuringCarve, bankWorld.airborneVoxelCount);
    }

    expect(bankLoader.bucket.cargoCount).toBeGreaterThan(100);
    expect(peakAirborneDuringCarve).toBeGreaterThan(8);
    expect(bankLoader.chassis.x).toBeLessThan(flatLoader.chassis.x - 3);
    expect(
      bankWorld.gridParticles +
        bankWorld.airborneVoxelCount +
        bankWorld.exitedDebrisVoxelCount +
        bankLoader.bucket.cargoCount,
    ).toBe(bankInitial);

    // 3. Partial gravity spill: fill to near-capacity curled back, then level out -> spills excess
    //    above the level repose limit while retaining the natural level wedge.
    const spillWorld = buildStratifiedArena(160, 64, 120);
    const spillTerrain = new SkidSteerTerrain(spillWorld);
    const spillLoader = new SkidSteer(spillWorld, { x: 60.5, y: 10, z: 60.5, heading: 0 });
    spillLoader.bucket.boomAngle = 0.1;
    spillLoader.bucket.bucketAngle = 0.45;
    for (let i = 0; i < 2100; i += 1) {
      spillLoader.pushCargo(MaterialId.Earth, 0);
    }
    const spillInitialTotal = spillWorld.gridParticles + spillLoader.bucket.cargoCount;

    // Hold curled back -> zero spill.
    for (let i = 0; i < 20; i += 1) {
      spillLoader.step(
        { throttle: 0, steer: 0 },
        1 / 60,
        undefined,
        undefined,
        spillTerrain.onStep,
      );
      spillWorld.step(1 / 60);
    }
    expect(spillLoader.bucket.cargoCount).toBe(2100);

    // Level bucket to 0 rad -> spills only the heaped excess above the level repose limit!
    spillLoader.bucket.bucketAngle = 0;
    for (let i = 0; i < 80; i += 1) {
      spillLoader.step(
        { throttle: 0, steer: 0 },
        1 / 60,
        undefined,
        undefined,
        spillTerrain.onStep,
      );
      spillWorld.step(1 / 60);
    }
    expect(spillLoader.bucket.cargoCount).toBeLessThan(1800);
    expect(spillLoader.bucket.cargoCount).toBeGreaterThan(1000);
    expect(
      spillWorld.gridParticles +
        spillWorld.airborneVoxelCount +
        spillWorld.exitedDebrisVoxelCount +
        spillLoader.bucket.cargoCount,
    ).toBe(spillInitialTotal);
  });

  it("never builds vertical dirt spires or violently jerks upward when scraping or filling near grade", () => {
    const world = buildStratifiedArena(180, 64, 120);
    // Carve a single small depression right under the center tooth (previously triggered vertical
    // column stacking in tryFillLowPocket) and add a soft dirt patch ahead.
    world.set(92, 9, 60, MaterialId.Empty);
    world.set(92, 8, 60, MaterialId.Empty);
    for (let x = 86; x <= 116; x += 1) {
      for (let z = 44; z <= 76; z += 1) {
        if (x === 92 && z === 60) continue;
        world.set(x, 10, z, MaterialId.Earth);
        world.set(x, 11, z, MaterialId.Grass);
      }
    }
    const initialTotal = world.gridParticles;
    const tracks = new WheelTracks(world);
    const terrain = new SkidSteerTerrain(world);
    const loader = new SkidSteer(world, { x: 50.5, y: 10, z: 60.5, heading: 0 });
    loader.bucket.boomAngle = SKID_STEER_BOOM_GROUND;
    loader.bucket.bucketAngle = -0.04;

    let maxStepJumpY = 0;
    let maxChassisY = loader.chassis.y;
    let prevY = loader.chassis.y;

    // Creep forward across the depression and soft dirt patch while near-grade, then pause with
    // bucket touching the ground — neither vertical dirt columns nor violent upward jerks may occur.
    for (let i = 0; i < 90; i += 1) {
      const throttle = i < 60 ? 0.55 : 0;
      loader.step({ throttle, steer: 0 }, 1 / 60, tracks.onRoll, undefined, terrain.onStep);
      world.step(1 / 60);
      maxStepJumpY = Math.max(maxStepJumpY, Math.abs(loader.chassis.y - prevY));
      maxChassisY = Math.max(maxChassisY, loader.chassis.y);
      prevY = loader.chassis.y;
    }

    // Drop a single stray 2-voxel dirt spike right under the cutting edge and step 20 ticks — must not jerk!
    const ex = Math.floor(loader.bucket.edgeWorldX);
    const ez = Math.floor(loader.bucket.edgeWorldZ);
    const topUnderEdge = world.getSurfaceY(ex, ez);
    if (topUnderEdge >= 0 && topUnderEdge + 2 < world.height) {
      world.set(ex, topUnderEdge + 1, ez, MaterialId.Earth);
      world.set(ex, topUnderEdge + 2, ez, MaterialId.Earth);
    }
    for (let i = 0; i < 20; i += 1) {
      loader.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, undefined, terrain.onStep);
      world.step(1 / 60);
      maxStepJumpY = Math.max(maxStepJumpY, Math.abs(loader.chassis.y - prevY));
      maxChassisY = Math.max(maxChassisY, loader.chassis.y);
      prevY = loader.chassis.y;
    }

    // No vertical dirt tower anywhere in the work zone (max ground surface stays well below 15).
    let maxSurfaceY = 0;
    for (let x = 40; x <= 140; x += 1) {
      for (let z = 35; z <= 85; z += 1) {
        maxSurfaceY = Math.max(maxSurfaceY, world.getSurfaceY(x, z));
      }
    }
    expect(maxSurfaceY).toBeLessThanOrEqual(14);
    expect(maxStepJumpY).toBeLessThan(0.25);
    expect(maxChassisY).toBeLessThan(25.5);
    // Exact conservation (accounting for the 2 manually placed test voxels).
    expect(
      world.gridParticles +
        world.airborneVoxelCount +
        world.exitedDebrisVoxelCount +
        loader.bucket.cargoCount,
    ).toBe(initialTotal + 2);

    // Lower a downward-tilted (-0.35 rad) bucket all the way into soft soil and drive forward:
    // chassis height & pitch must stay silky-smooth (no Euler chatter or positional teleporting).
    const smoothWorld = buildStratifiedArena(180, 64, 120);
    const smoothTracks = new WheelTracks(smoothWorld);
    const smoothTerrain = new SkidSteerTerrain(smoothWorld);
    const smoothLoader = new SkidSteer(smoothWorld, { x: 56.5, y: 10, z: 60.5, heading: 0 });
    smoothLoader.bucket.bucketAngle = -0.35;
    let smoothMaxDy = 0;
    let smoothMaxDpitch = 0;
    let lastY = smoothLoader.chassis.y;
    let lastPitch = smoothLoader.chassis.pitch;
    for (let i = 0; i < 95; i += 1) {
      smoothLoader.step(
        { throttle: i >= 35 ? 0.7 : 0, steer: 0, boom: i < 35 ? -1 : 0 },
        1 / 60,
        smoothTracks.onRoll,
        undefined,
        smoothTerrain.onStep,
      );
      smoothWorld.step(1 / 60);
      smoothMaxDy = Math.max(smoothMaxDy, Math.abs(smoothLoader.chassis.y - lastY));
      smoothMaxDpitch = Math.max(smoothMaxDpitch, Math.abs(smoothLoader.chassis.pitch - lastPitch));
      lastY = smoothLoader.chassis.y;
      lastPitch = smoothLoader.chassis.pitch;
    }
    expect(smoothMaxDy).toBeLessThan(0.22);
    expect(smoothMaxDpitch).toBeLessThan(0.015);
  });

  it("stacks discrete voxels spatially on the side of the bucket where they enter and pours them back from that side", () => {
    const world = buildStratifiedArena(120, 48, 120);
    const loader = new SkidSteer(world, { x: 60.5, y: 10, z: 60.5, heading: 0 });

    // Push 40 Grass voxels near the left cheek (localZ = -12) and 40 Sand voxels near the right (+12).
    for (let i = 0; i < 40; i += 1) {
      expect(loader.pushCargo(MaterialId.Grass, i % 3, -12)).toBe(true);
    }
    for (let i = 0; i < 40; i += 1) {
      expect(loader.pushCargo(MaterialId.Sand, i % 3, 12)).toBe(true);
    }
    expect(loader.bucket.cargoCount).toBe(80);
    expect(loader.cargoRevision).toBe(80);

    // Popped right-side Sand voxels come out with positive localZ; left-side Grass with negative localZ.
    const out = { material: MaterialId.Empty, shade: 0, localZ: 0 };
    let rightAvgZ = 0;
    for (let i = 0; i < 40; i += 1) {
      expect(loader.popCargo(out)).toBe(true);
      expect(out.material).toBe(MaterialId.Sand);
      rightAvgZ += out.localZ;
    }
    let leftAvgZ = 0;
    for (let i = 0; i < 40; i += 1) {
      expect(loader.popCargo(out)).toBe(true);
      expect(out.material).toBe(MaterialId.Grass);
      leftAvgZ += out.localZ;
    }
    expect(rightAvgZ / 40).toBeGreaterThan(6);
    expect(leftAvgZ / 40).toBeLessThan(-6);
    expect(loader.bucket.cargoCount).toBe(0);
  });

  it("back-dragging with bucket teeth pointed steeply downward drags dirt along the ground without spraying a fountain into the air", () => {
    const world = buildStratifiedArena(180, 64, 120);
    const initialTotal = world.gridParticles;
    const terrain = new SkidSteerTerrain(world);
    const loader = new SkidSteer(world, { x: 110.5, y: 10, z: 60.5, heading: 0 });

    // Point bucket teeth steeply downward (-1.05 rad) and lower boom so teeth contact ground while
    // the rear heel hovers ~11+ voxels in the air, then drive backward (back-drag).
    loader.bucket.bucketAngle = -1.05;
    loader.bucket.boomAngle = -0.3;

    let maxAirborneHeight = 0;
    let peakAirborneVoxels = 0;
    for (let i = 0; i < 80; i += 1) {
      const boom = i < 20 ? -1 : 0;
      const throttle = i >= 15 ? -0.75 : 0;
      loader.step({ throttle, steer: 0, boom }, 1 / 60, undefined, undefined, terrain.onStep);
      world.step(1 / 60);
      peakAirborneVoxels = Math.max(peakAirborneVoxels, world.airborneVoxelCount);
      for (let c = 0; c < world.clods.count; c += 1) {
        maxAirborneHeight = Math.max(maxAirborneHeight, world.clods.y[c] ?? 0);
      }
      for (let e = 0; e < world.ejecta.count; e += 1) {
        maxAirborneHeight = Math.max(maxAirborneHeight, world.ejecta.y[e] ?? 0);
      }
    }

    // Must never scoop & immediately dump, never teleport soil up to the raised heel (~y=21),
    // and keep exact voxel conservation.
    expect(loader.bucket.cargoCount).toBe(0);
    expect(maxAirborneHeight).toBeLessThan(14);
    expect(peakAirborneVoxels).toBeLessThanOrEqual(12);
    expect(
      world.gridParticles +
        world.airborneVoxelCount +
        world.exitedDebrisVoxelCount +
        loader.bucket.cargoCount,
    ).toBe(initialTotal);
  });

  it("auto-levels the bucket on a single tap, bulldozes a dirt pile forward across a ditch to flatten it, and digs forgivingly at shallow downward angles", () => {
    // 1. One-tap auto-level glides cleanly from steep dump & full curl back to horizon-level.
    const levelWorld = buildStratifiedArena(140, 48, 120);
    const levelLoader = new SkidSteer(levelWorld, { x: 60.5, y: 10, z: 60.5, heading: 0 });
    levelLoader.bucket.bucketAngle = -0.95;
    levelLoader.step({ throttle: 0, steer: 0, bucketLevel: true }, 1 / 60);
    for (let i = 0; i < 60; i += 1) {
      levelLoader.step({ throttle: 0, steer: 0 }, 1 / 60);
    }
    expect(Math.abs(levelLoader.bucket.worldPitch)).toBeLessThan(0.02);

    levelLoader.bucket.bucketAngle = SKID_STEER_BUCKET_CURL_MAX;
    levelLoader.step({ throttle: 0, steer: 0, bucketLevel: true }, 1 / 60);
    for (let i = 0; i < 60; i += 1) {
      levelLoader.step({ throttle: 0, steer: 0 }, 1 / 60);
    }
    expect(Math.abs(levelLoader.bucket.worldPitch)).toBeLessThan(0.02);

    // 2. Wave-front bulldozer push: push a dirt mound at x=[92..106] forward across a ditch at
    //    x=[110..116], filling the ditch flat and relocating a pushed mound ahead to x >= 117.
    const pushWorld = buildStratifiedArena(200, 64, 120);
    // Build dirt mound to push.
    for (let x = 92; x <= 106; x += 1) {
      for (let z = 48; z <= 72; z += 1) {
        const dx = (x - 99) / 8;
        const dz = (z - 60) / 13;
        const h = Math.round(4 * Math.max(0, 1 - dx * dx - dz * dz));
        for (let y = 10; y < 10 + h; y += 1) {
          pushWorld.set(x, y, z, MaterialId.Earth);
        }
      }
    }
    // Dig a 2-voxel-deep ditch right ahead of the mound.
    for (let x = 110; x <= 116; x += 1) {
      for (let z = 50; z <= 70; z += 1) {
        pushWorld.set(x, 9, z, MaterialId.Empty);
        pushWorld.set(x, 8, z, MaterialId.Empty);
      }
    }

    const measureMoundAbove9 = (x0: number, x1: number) => {
      let total = 0;
      for (let x = x0; x <= x1; x += 1) {
        for (let z = 42; z <= 78; z += 1) {
          total += Math.max(0, pushWorld.getSurfaceY(x, z) - 9);
        }
      }
      return total;
    };
    const measureDitchDeficit = () => {
      let def = 0;
      for (let x = 110; x <= 116; x += 1) {
        for (let z = 50; z <= 70; z += 1) {
          def += Math.max(0, 9 - pushWorld.getSurfaceY(x, z));
        }
      }
      return def;
    };

    const initialMound = measureMoundAbove9(92, 106);
    const initialDitch = measureDitchDeficit();
    const pushInitialTotal = pushWorld.gridParticles;
    const pushTerrain = new SkidSteerTerrain(pushWorld);
    const pushLoader = new SkidSteer(pushWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    // Tip bucket into Push / Dozer angle (-0.50 rad) skimming flush at grade (edgeY ≈ 10.1).
    pushLoader.bucket.boomAngle = -0.415;
    pushLoader.bucket.bucketAngle = -0.5;

    for (let i = 0; i < 110; i += 1) {
      pushLoader.step(
        { throttle: 0.7, steer: 0 },
        1 / 60,
        undefined,
        undefined,
        pushTerrain.onStep,
      );
      pushWorld.step(1 / 60);
    }
    for (let i = 0; i < 60; i += 1) {
      pushWorld.step(1 / 60);
    }

    const remainingOrigMound = measureMoundAbove9(92, 106);
    const remainingDitch = measureDitchDeficit();
    const pushedForwardMound = measureMoundAbove9(117, 160);

    expect(pushLoader.bucket.cargoCount).toBe(0);
    expect(remainingOrigMound).toBeLessThan(initialMound * 0.45);
    expect(remainingDitch).toBeLessThan(initialDitch * 0.5);
    expect(pushedForwardMound).toBeGreaterThan(60);
    expect(
      pushWorld.gridParticles +
        pushWorld.airborneVoxelCount +
        pushWorld.exitedDebrisVoxelCount +
        pushLoader.bucket.cargoCount,
    ).toBe(pushInitialTotal);

    // 3. Steep downward push (-0.85 rad): merges two separate mounds into ONE tall cohesive pile
    //    straight ahead of the blade without scattering everything out to the sides.
    const mergeWorld = buildStratifiedArena(220, 64, 120);
    for (const cx of [94, 122]) {
      for (let x = cx - 8; x <= cx + 8; x += 1) {
        for (let z = 48; z <= 72; z += 1) {
          const dx = (x - cx) / 8;
          const dz = (z - 60) / 13;
          const h = Math.round(4 * Math.max(0, 1 - dx * dx - dz * dz));
          for (let y = 10; y < 10 + h; y += 1) {
            mergeWorld.set(x, y, z, MaterialId.Earth);
          }
        }
      }
    }
    const mergeInitialTotal = mergeWorld.gridParticles;
    const mergeTerrain = new SkidSteerTerrain(mergeWorld);
    const mergeLoader = new SkidSteer(mergeWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    mergeLoader.bucket.boomAngle = -0.35;
    mergeLoader.bucket.bucketAngle = -0.85;
    for (let i = 0; i < 110; i += 1) {
      mergeLoader.step(
        { throttle: 0.7, steer: 0 },
        1 / 60,
        undefined,
        undefined,
        mergeTerrain.onStep,
      );
      mergeWorld.step(1 / 60);
    }
    for (let i = 0; i < 60; i += 1) {
      mergeWorld.step(1 / 60);
    }
    const mergeEdgeX = Math.floor(mergeLoader.bucket.edgeWorldX);
    let mergeAhead = 0;
    let mergeSideSpill = 0;
    let mergePeakY = 0;
    for (let x = 84; x <= 190; x += 1) {
      for (let z = 25; z <= 95; z += 1) {
        const sy = mergeWorld.getSurfaceY(x, z);
        const excess = Math.max(0, sy - 9);
        if (excess <= 0) continue;
        if (sy > mergePeakY) mergePeakY = sy;
        if (z < 42 || z > 78) mergeSideSpill += excess;
        else if (x >= mergeEdgeX - 2) mergeAhead += excess;
      }
    }
    expect(mergeLoader.bucket.cargoCount).toBe(0);
    expect(mergeAhead).toBeGreaterThan(600);
    expect(mergeAhead).toBeGreaterThan(mergeSideSpill * 20);
    expect(mergePeakY - 9).toBeGreaterThanOrEqual(6);
    // Pushed pile must hug right against the front of the bucket (no invisible multi-voxel gap!).
    const nearFrontMaxY = Math.max(
      mergeWorld.getSurfaceY(mergeEdgeX + 2, 60),
      mergeWorld.getSurfaceY(mergeEdgeX + 3, 60),
      mergeWorld.getSurfaceY(mergeEdgeX + 4, 60),
    );
    expect(nearFrontMaxY).toBeGreaterThanOrEqual(11);
    expect(
      mergeWorld.gridParticles +
        mergeWorld.airborneVoxelCount +
        mergeWorld.exitedDebrisVoxelCount +
        mergeLoader.bucket.cargoCount,
    ).toBe(mergeInitialTotal);

    // 4. Forgiving downward-angled digging (-0.24 rad ~ -14°): bites into dirt and fills cargo cleanly.
    const digWorld = buildStratifiedArena(180, 64, 120);
    const digTerrain = new SkidSteerTerrain(digWorld);
    const digLoader = new SkidSteer(digWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    digLoader.bucket.boomAngle = -0.54;
    digLoader.bucket.bucketAngle = -0.24;
    for (let i = 0; i < 55; i += 1) {
      digLoader.step({ throttle: 0.65, steer: 0 }, 1 / 60, undefined, undefined, digTerrain.onStep);
      digWorld.step(1 / 60);
    }
    expect(digLoader.bucket.cargoCount).toBeGreaterThan(80);
  });

  it("lets dirt physically enter the hollow bucket interior against the steel walls, scoops it on curl, collapses cleanly on release, and keeps heavy pushing planted", () => {
    const world = buildStratifiedArena(200, 64, 120);
    // Asymmetric 7-voxel dirt mound ahead of the skid-steer.
    for (let x = 88; x <= 116; x += 1) {
      for (let z = 44; z <= 74; z += 1) {
        const dx = (x - 102) / 14;
        const dz = (z - 58) / 15;
        const h = Math.round(7 * Math.max(0, 1 - dx * dx - dz * dz));
        for (let y = 10; y < 10 + h; y += 1) {
          world.set(x, y, z, MaterialId.Earth);
        }
      }
    }
    const initialTotal = world.gridParticles;
    const tracks = new WheelTracks(world);
    const terrain = new SkidSteerTerrain(world);
    const loader = new SkidSteer(world, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    loader.bucket.boomAngle = -0.35;
    loader.bucket.bucketAngle = -0.82;

    let maxAbsPitch = 0;
    let maxAbsBank = 0;
    let maxDy = 0;
    let prevY = loader.chassis.y;

    for (let i = 0; i < 65; i += 1) {
      loader.step({ throttle: 0.7, steer: 0 }, 1 / 60, tracks.onRoll, undefined, terrain.onStep);
      world.step(1 / 60);
      maxAbsPitch = Math.max(maxAbsPitch, Math.abs(loader.chassis.pitch));
      maxAbsBank = Math.max(maxAbsBank, Math.abs(loader.chassis.bank));
      maxDy = Math.max(maxDy, Math.abs(loader.chassis.y - prevY));
      prevY = loader.chassis.y;
    }

    // Transform world voxels near the bucket into bucket-local coordinates to verify dirt actually
    // fills the open hollow interior rather than stopping at an invisible front box plane.
    const b = loader.bucket;
    const fwd = { x: 0, y: 0, z: 0 };
    const up = { x: 0, y: 0, z: 0 };
    const right = { x: 0, y: 0, z: 0 };
    loader.rotateLocalToWorld(1, 0, 0, fwd);
    loader.rotateLocalToWorld(0, 1, 0, up);
    loader.rotateLocalToWorld(0, 0, 1, right);
    const cosB = Math.cos(b.bucketAngle);
    const sinB = Math.sin(b.bucketAngle);
    const bFwd = {
      x: fwd.x * cosB + up.x * sinB,
      y: fwd.y * cosB + up.y * sinB,
      z: fwd.z * cosB + up.z * sinB,
    };
    const bUp = {
      x: -fwd.x * sinB + up.x * cosB,
      y: -fwd.y * sinB + up.y * cosB,
      z: -fwd.z * sinB + up.z * cosB,
    };

    let hollowInteriorDirt = 0;
    let behindBackWallDirt = 0;
    const minX = Math.floor(b.hingeWorldX - 6);
    const maxX = Math.floor(b.hingeWorldX + 24);
    for (let x = minX; x <= maxX; x += 1) {
      for (let y = 10; y <= 26; y += 1) {
        if (world.get(x, y, 60) === MaterialId.Empty) continue;
        const dx = x + 0.5 - b.hingeWorldX;
        const dy = y + 0.5 - b.hingeWorldY;
        const dz = 60.5 - b.hingeWorldZ;
        const bX = dx * bFwd.x + dy * bFwd.y + dz * bFwd.z;
        const bY = dx * bUp.x + dy * bUp.y + dz * bUp.z;
        if (bY > -1.6 && bY <= 7.2 && bX > 2.4 && bX <= 12.5) {
          hollowInteriorDirt += 1;
        }
        if (bY >= -3.2 && bY <= 9.5 && bX >= -7 && bX < -1.2) {
          behindBackWallDirt += 1;
        }
      }
    }

    expect(hollowInteriorDirt).toBeGreaterThan(25);
    expect(behindBackWallDirt).toBe(0);
    // Heavy steel tracked loader stays planted while pushing an asymmetric mound (no wild pitch/roll).
    expect(maxAbsPitch).toBeLessThan(0.08);
    expect(maxAbsBank).toBeLessThan(0.04);
    expect(maxDy).toBeLessThan(0.12);

    // Curling the bucket upward from the pushed mound scoops the interior dirt into cargo!
    for (let i = 0; i < 60; i += 1) {
      loader.step(
        { throttle: 0, steer: 0, bucketTilt: 1 },
        1 / 60,
        tracks.onRoll,
        undefined,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    expect(loader.bucket.cargoCount).toBeGreaterThan(150);
    expect(loader.hasCargoAt(3.0, -1.3, 0)).toBe(true);
    expect(loader.hasCargoAt(16.0, 5.0, 0)).toBe(false);

    // Raising the boom & backing away lets all remaining terrain settle cleanly with zero floating voxels.
    for (let i = 0; i < 60; i += 1) {
      loader.step(
        { throttle: -0.6, steer: 0, boom: 1 },
        1 / 60,
        tracks.onRoll,
        undefined,
        terrain.onStep,
      );
      world.step(1 / 60);
    }
    for (let i = 0; i < 120; i += 1) {
      loader.step({ throttle: 0, steer: 0 }, 1 / 60, tracks.onRoll, undefined, terrain.onStep);
      world.step(1 / 60);
    }
    let floatingVoxels = 0;
    for (let x = 50; x <= 160; x += 1) {
      for (let z = 35; z <= 85; z += 1) {
        for (let y = 10; y <= 32; y += 1) {
          if (
            world.get(x, y, z) !== MaterialId.Empty &&
            world.get(x, y - 1, z) === MaterialId.Empty
          ) {
            floatingVoxels += 1;
          }
        }
      }
    }
    expect(floatingVoxels).toBe(0);
    expect(
      world.gridParticles +
        world.airborneVoxelCount +
        world.exitedDebrisVoxelCount +
        loader.bucket.cargoCount,
    ).toBe(initialTotal);
    terrain.dispose();
  });

  it("digs without wheelies or floor phasing, anchors under heavy mound overburden, and spills excess when lifting out", () => {
    // 1. Digging downward into deep grass/earth must keep front tracks planted (no wheelie)
    //    and clear the steel floor plate cleanly so dirt sits ABOVE or BELOW, never phasing through.
    const digWorld = new VoxelWorld(180, 64, 120, 0x5512_8821, 16);
    for (let x = 0; x < 180; x += 1) {
      for (let z = 0; z < 120; z += 1) {
        for (let y = 0; y < 3; y += 1) digWorld.set(x, y, z, MaterialId.Stone);
        for (let y = 3; y < 13; y += 1) digWorld.set(x, y, z, MaterialId.Earth);
        digWorld.set(x, 13, z, MaterialId.Grass);
      }
    }
    const digInitTotal = digWorld.gridParticles;
    const digTracks = new WheelTracks(digWorld);
    const digTerrain = new SkidSteerTerrain(digWorld);
    const digLoader = new SkidSteer(digWorld, { x: 48.5, y: 14, z: 60.5, heading: 0 });
    digLoader.bucket.bucketAngle = -0.35;

    let digMaxPitch = Number.NEGATIVE_INFINITY;
    let frontAirTicks = 0;
    for (let i = 0; i < 150; i += 1) {
      digLoader.step(
        { throttle: 0.75, steer: 0, boom: i < 45 ? -1 : 0 },
        1 / 60,
        digTracks.onRoll,
        undefined,
        digTerrain.onStep,
      );
      digWorld.step(1 / 60);
      digMaxPitch = Math.max(digMaxPitch, digLoader.chassis.pitch);
      if (!digLoader.tracks[0].grounded || !digLoader.tracks[1].grounded) {
        frontAirTicks += 1;
      }
    }

    // Count diggable voxels remaining inside the solid steel floor plate (must be zero!).
    const db = digLoader.bucket;
    const fwd = { x: 0, y: 0, z: 0 };
    const up = { x: 0, y: 0, z: 0 };
    const right = { x: 0, y: 0, z: 0 };
    digLoader.rotateLocalToWorld(1, 0, 0, fwd);
    digLoader.rotateLocalToWorld(0, 1, 0, up);
    digLoader.rotateLocalToWorld(0, 0, 1, right);
    const cosB = Math.cos(db.bucketAngle);
    const sinB = Math.sin(db.bucketAngle);
    const bFwd = {
      x: fwd.x * cosB + up.x * sinB,
      y: fwd.y * cosB + up.y * sinB,
      z: fwd.z * cosB + up.z * sinB,
    };
    const bUp = {
      x: -fwd.x * sinB + up.x * cosB,
      y: -fwd.y * sinB + up.y * cosB,
      z: -fwd.z * sinB + up.z * cosB,
    };
    let floorPhasingVoxels = 0;
    let dirtAboveFloor = 0;
    for (let x = Math.floor(db.hingeWorldX - 4); x <= Math.floor(db.hingeWorldX + 20); x += 1) {
      for (let z = Math.floor(db.hingeWorldZ - 20); z <= Math.floor(db.hingeWorldZ + 20); z += 1) {
        for (let y = 3; y <= 24; y += 1) {
          if (digWorld.get(x, y, z) === MaterialId.Empty) continue;
          const dx = x + 0.5 - db.hingeWorldX;
          const dy = y + 0.5 - db.hingeWorldY;
          const dz = z + 0.5 - db.hingeWorldZ;
          const bX = dx * bFwd.x + dy * bFwd.y + dz * bFwd.z;
          const bY = dx * bUp.x + dy * bUp.y + dz * bUp.z;
          const bZ = dx * right.x + dy * right.y + dz * right.z;
          if (bX >= 1 && bX <= 16.5 && Math.abs(bZ) <= 17) {
            // Visual steel floor plate spans `[BOTTOM_OFFSET, BOTTOM_OFFSET + 1.4]` (`skidSteerParts.ts`).
            const floorTop = SKID_STEER_BUCKET_BOTTOM_OFFSET + 1.4;
            if (bY >= SKID_STEER_BUCKET_BOTTOM_OFFSET && bY <= floorTop) {
              floorPhasingVoxels += 1;
            } else if (bY > floorTop && bY <= 14) {
              dirtAboveFloor += 1;
            }
          }
        }
      }
    }

    expect(frontAirTicks).toBe(0);
    expect(digMaxPitch).toBeLessThan(0.12);
    expect(floorPhasingVoxels).toBe(0);
    expect(dirtAboveFloor).toBeGreaterThan(200);
    expect(
      digWorld.gridParticles +
        digWorld.airborneVoxelCount +
        digWorld.exitedDebrisVoxelCount +
        digLoader.bucket.cargoCount,
    ).toBe(digInitTotal);
    digTerrain.dispose();

    // 2. Plunging into a huge 14-voxel mound anchors the skid-steer via above/below squeeze,
    //    resists pitching upward, and lifts out with full cargo while excess dirt spills back down.
    const moundWorld = buildStratifiedArena(220, 64, 120);
    for (let x = 90; x <= 140; x += 1) {
      for (let z = 36; z <= 84; z += 1) {
        const dx = (x - 115) / 25;
        const dz = (z - 60) / 24;
        const h = Math.round(14 * Math.max(0, 1 - dx * dx - dz * dz));
        for (let y = 10; y < 10 + h; y += 1) {
          moundWorld.set(x, y, z, MaterialId.Earth);
        }
      }
    }
    const moundInitTotal = moundWorld.gridParticles;
    const moundTracks = new WheelTracks(moundWorld);
    const moundTerrain = new SkidSteerTerrain(moundWorld);
    const moundLoader = new SkidSteer(moundWorld, { x: 48.5, y: 10, z: 60.5, heading: 0 });
    moundLoader.bucket.boomAngle = -0.56;
    moundLoader.bucket.bucketAngle = -0.15;

    let peakOverburden = 0;
    let peakAnchor = 0;
    let moundMaxPitch = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < 120; i += 1) {
      moundLoader.step(
        { throttle: 0.85, steer: 0 },
        1 / 60,
        moundTracks.onRoll,
        undefined,
        moundTerrain.onStep,
      );
      moundWorld.step(1 / 60);
      peakOverburden = Math.max(peakOverburden, moundLoader.bucket.overburdenLoad);
      peakAnchor = Math.max(peakAnchor, moundLoader.bucket.anchorLoad);
      moundMaxPitch = Math.max(moundMaxPitch, moundLoader.chassis.pitch);
    }

    // Anchored firmly under the mound: high overburden & anchor load, heavily damped speed, no wheelie!
    expect(peakOverburden).toBeGreaterThan(0.75);
    expect(peakAnchor).toBeGreaterThan(0.75);
    expect(moundLoader.speed).toBeLessThan(4.5);
    expect(moundMaxPitch).toBeLessThan(0.06);

    // Lifting and curling out fills the scoop cleanly while excess overburden tumbles back down.
    for (let i = 0; i < 90; i += 1) {
      moundLoader.step(
        { throttle: 0, steer: 0, boom: 1, bucketTilt: 0.6 },
        1 / 60,
        moundTracks.onRoll,
        undefined,
        moundTerrain.onStep,
      );
      moundWorld.step(1 / 60);
    }
    expect(moundLoader.bucket.cargoCount).toBeGreaterThan(1500);
    expect(moundLoader.bucket.overburdenLoad).toBeLessThan(0.1);
    expect(
      moundWorld.gridParticles +
        moundWorld.airborneVoxelCount +
        moundWorld.exitedDebrisVoxelCount +
        moundLoader.bucket.cargoCount,
    ).toBe(moundInitTotal);
    moundTerrain.dispose();
  });
});
