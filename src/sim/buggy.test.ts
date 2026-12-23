import { describe, expect, it } from "vitest";
import {
  BUGGY_CONTACT_PATCH_HALF_LENGTH,
  BUGGY_CONTACT_PATCH_HALF_WIDTH,
  BUGGY_MAX_CLIMB_STEP,
  BUGGY_RIDE_HEIGHT,
  BUGGY_SUSPENSION_TRAVEL,
  BUGGY_TRACK,
  BUGGY_WHEEL_RADIUS,
  BUGGY_WHEEL_WIDTH,
  BUGGY_WHEELBASE,
  Buggy,
  type DrivingCommand,
  emitBuggyTireSpray,
} from "./buggy.ts";
import { MATERIALS, MaterialId, type MaterialSpec } from "./materials.ts";
import {
  BUGGY_PLANNING_ENVELOPE,
  DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
  DEFAULT_DRIVING_COURSE_DEPTH,
  DEFAULT_DRIVING_COURSE_HEIGHT,
  DEFAULT_DRIVING_COURSE_WIDTH,
  VOXELS_PER_METER,
} from "./voxelCourse.ts";
import { VoxelWorld } from "./voxelWorld.ts";
import { WheelTracks } from "./wheelTracks.ts";

const FLAT_WIDTH = 220;
const FLAT_HEIGHT = 20;
const FLAT_DEPTH = 180;
const START = { x: 64.25, y: 1, z: 80.5, heading: 0 };
const FORWARD: DrivingCommand = { throttle: 1, brake: 0, steer: 0 };
const BRAKE: DrivingCommand = { throttle: 0, brake: 1, steer: 0 };
const REVERSE: DrivingCommand = { throttle: -1, brake: 0, steer: 0 };
const IDLE: DrivingCommand = { throttle: 0, brake: 0, steer: 0 };

function flatWorld(
  material: MaterialId,
  width = FLAT_WIDTH,
  height = FLAT_HEIGHT,
  depth = FLAT_DEPTH,
): VoxelWorld {
  const world = new VoxelWorld(width, height, depth, 0x517cc1b7, 16);
  for (let z = 0; z < world.depth; z += 1) {
    for (let x = 0; x < world.width; x += 1) {
      world.set(x, 0, z, material);
    }
  }
  return world;
}

function fillBox(
  world: VoxelWorld,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  minZ: number,
  maxZ: number,
  material: MaterialId,
): void {
  for (let y = minY; y <= maxY; y += 1) {
    for (let z = minZ; z <= maxZ; z += 1) {
      for (let x = minX; x <= maxX; x += 1) {
        if (world.inBounds(x, y, z)) {
          world.set(x, y, z, material);
        }
      }
    }
  }
}

function drive(buggy: Buggy, command: DrivingCommand, ticks: number, dtSeconds = 1 / 60): void {
  for (let i = 0; i < ticks; i += 1) {
    buggy.step(command, dtSeconds);
  }
}

function expectValidPose(buggy: Buggy): void {
  expect(Object.values(buggy.chassis).every(Number.isFinite)).toBe(true);
  expect(Number.isFinite(buggy.speed)).toBe(true);
  for (const wheel of buggy.wheels) {
    expect(
      [wheel.x, wheel.y, wheel.z, wheel.steering, wheel.roll, wheel.grip].every(Number.isFinite),
    ).toBe(true);
    expect(wheel.grounded).toBe(wheel.contact.count > 0);
    expect(wheel.contact.count).toBeGreaterThanOrEqual(0);
    expect(wheel.contact.grip).toBeGreaterThanOrEqual(0);
    expect(wheel.contact.grip).toBeLessThanOrEqual(1);
    expect(Number.isFinite(wheel.contact.contactY)).toBe(true);
  }
}

describe("Buggy scale and default driving course", () => {
  it("matches the 20-voxel tire proportions and starts supported at rest in the first section of the expanded default course", () => {
    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = world.seedDrivingCourse();
    const buggy = new Buggy(world, layout.start);
    const [fl, fr, rl] = buggy.wheels;

    expect(BUGGY_WHEEL_RADIUS * 2).toBeCloseTo(BUGGY_PLANNING_ENVELOPE.tireDiameter, 5);
    expect(BUGGY_WHEELBASE).toBeCloseTo(BUGGY_PLANNING_ENVELOPE.wheelbase, 5);
    expect(BUGGY_TRACK).toBeCloseTo(BUGGY_PLANNING_ENVELOPE.track, 5);
    expect(BUGGY_WHEELBASE + BUGGY_WHEEL_RADIUS * 2).toBeLessThanOrEqual(
      BUGGY_PLANNING_ENVELOPE.length,
    );
    expect(BUGGY_TRACK + BUGGY_WHEEL_WIDTH).toBeLessThanOrEqual(BUGGY_PLANNING_ENVELOPE.width);

    expect(buggy.speed).toBe(0);
    expect(buggy.chassis.x).toBe(layout.start.x);
    expect(buggy.chassis.z).toBe(layout.start.z);
    expect(buggy.chassis.y).toBeCloseTo(layout.start.y + BUGGY_RIDE_HEIGHT, 6);
    expect(buggy.chassis.pitch).toBe(0);
    expect(buggy.chassis.bank).toBe(0);

    expect(fl.x - rl.x).toBeCloseTo(BUGGY_WHEELBASE, 6);
    expect(fr.z - fl.z).toBeCloseTo(BUGGY_TRACK, 6);

    const firstSection = layout.sections[0];
    for (const wheel of buggy.wheels) {
      expect(wheel.radius).toBe(BUGGY_WHEEL_RADIUS);
      expect(wheel.width).toBe(BUGGY_WHEEL_WIDTH);
      expect(wheel.grounded).toBe(true);
      expect(wheel.material).toBe(firstSection.material);
      expect(wheel.grip).toBeCloseTo(MATERIALS[firstSection.material].tireGrip, 6);
      expect(wheel.y - wheel.radius).toBeCloseTo(layout.start.y, 6);
      expect(wheel.contact.count).toBeGreaterThan(20);
      expect(wheel.contact.minX).toBeGreaterThanOrEqual(firstSection.minX);
      expect(wheel.contact.maxX).toBeLessThan(firstSection.maxX);
      expect(wheel.contact.minZ).toBeGreaterThanOrEqual(firstSection.minZ);
      expect(wheel.contact.maxZ).toBeLessThan(firstSection.maxZ);
    }

    // Traverses Grass -> Sand -> Stone across the expanded default course at fixed ticks.
    const seenSections = new Set<MaterialId>([fl.material]);
    for (let tick = 0; tick < 2800; tick += 1) {
      buggy.step(FORWARD);
      if (fl.grounded) {
        seenSections.add(fl.material);
      }
      if (rl.grounded && rl.material === MaterialId.Stone) {
        break;
      }
    }
    expect(seenSections).toEqual(
      new Set([MaterialId.Grass, MaterialId.Sand, MaterialId.Snow, MaterialId.Stone]),
    );
    expect(buggy.wheels.every((wheel) => wheel.material === MaterialId.Stone)).toBe(true);
    expectValidPose(buggy);
  });

  it("launches all four wheels airborne over the jump, works the suspension across rough terrain, and delivers substantially longer driving time than the 480-wide course", () => {
    function simulateFullCourseRun(
      width: number,
      height: number,
      depth: number,
      chunkSize: number,
    ) {
      const world = new VoxelWorld(width, height, depth, 0x517cc1b7, chunkSize);
      const layout = world.seedDrivingCourse();
      const buggy = new Buggy(world, layout.start);
      const tracks = new WheelTracks(world);

      let maxConsecutiveAllAirTicks = 0;
      let currentAllAirTicks = 0;
      let maxMinWheelClearance = 0;
      let landedAfterJump = false;
      let sawPostJumpDrive = false;
      let minChassisYOnCourse = Number.POSITIVE_INFINITY;
      let reachedEdgeTick = -1;

      const roughStats = {
        minComp: Number.POSITIVE_INFINITY,
        maxComp: Number.NEGATIVE_INFINITY,
        maxAbsPitch: 0,
        maxAbsBank: 0,
        maxLeftRightDiff: 0,
        minSpeed: Number.POSITIVE_INFINITY,
        samples: 0,
      };
      const smoothStats = {
        minComp: Number.POSITIVE_INFINITY,
        maxComp: Number.NEGATIVE_INFINITY,
        maxAbsPitch: 0,
        maxAbsBank: 0,
        samples: 0,
      };
      const hillStats = {
        maxChassisY: Number.NEGATIVE_INFINITY,
        minComp: Number.POSITIVE_INFINITY,
        maxComp: Number.NEGATIVE_INFINITY,
        maxAbsPitch: 0,
        maxAbsBank: 0,
        maxLeftRightDiff: 0,
        reachedSummit: false,
        samples: 0,
      };
      const extremeStats = {
        maxAbsPitch: 0,
        maxAbsBank: 0,
        maxLeftRightDiff: 0,
        samples: 0,
        seenMaterials: new Set<MaterialId>(),
      };
      const seenMaterials = new Set<MaterialId>();

      for (let tick = 1; tick <= 4200; tick += 1) {
        world.step(1 / 60);
        buggy.step(FORWARD, 1 / 60, tracks.onRoll);
        const cx = buggy.chassis.x;

        if (cx < world.width - BUGGY_WHEELBASE * 0.5) {
          minChassisYOnCourse = Math.min(minChassisYOnCourse, buggy.chassis.y);
        }
        for (const wheel of buggy.wheels) {
          if (wheel.grounded) {
            seenMaterials.add(wheel.material);
          }
        }

        if (layout.jump && cx >= layout.jump.rampStartX && cx <= layout.jump.landingEndX + 40) {
          const allAirborne = buggy.wheels.every((w) => !w.grounded);
          if (allAirborne) {
            currentAllAirTicks += 1;
            maxConsecutiveAllAirTicks = Math.max(maxConsecutiveAllAirTicks, currentAllAirTicks);
            const flGround =
              world.getSurfaceY(Math.floor(buggy.wheels[0].x), Math.floor(buggy.wheels[0].z)) + 1;
            const rlGround =
              world.getSurfaceY(Math.floor(buggy.wheels[2].x), Math.floor(buggy.wheels[2].z)) + 1;
            const clearance = Math.min(
              buggy.wheels[0].y - buggy.wheels[0].radius - flGround,
              buggy.wheels[2].y - buggy.wheels[2].radius - rlGround,
            );
            maxMinWheelClearance = Math.max(maxMinWheelClearance, clearance);
          } else {
            if (currentAllAirTicks >= 5) {
              landedAfterJump = true;
            }
            currentAllAirTicks = 0;
          }
        }
        if (
          layout.jump &&
          landedAfterJump &&
          cx > layout.jump.landingEndX + 20 &&
          buggy.wheels.every((w) => w.grounded) &&
          buggy.speed > 20
        ) {
          sawPostJumpDrive = true;
        }

        if (layout.rough && cx >= layout.rough.minX + 10 && cx <= layout.rough.maxX - 10) {
          roughStats.samples += 1;
          for (const wheel of buggy.wheels) {
            roughStats.minComp = Math.min(roughStats.minComp, wheel.compression);
            roughStats.maxComp = Math.max(roughStats.maxComp, wheel.compression);
          }
          roughStats.maxAbsPitch = Math.max(roughStats.maxAbsPitch, Math.abs(buggy.chassis.pitch));
          roughStats.maxAbsBank = Math.max(roughStats.maxAbsBank, Math.abs(buggy.chassis.bank));
          roughStats.maxLeftRightDiff = Math.max(
            roughStats.maxLeftRightDiff,
            Math.abs(buggy.wheels[0].compression - buggy.wheels[1].compression),
            Math.abs(buggy.wheels[2].compression - buggy.wheels[3].compression),
          );
          roughStats.minSpeed = Math.min(roughStats.minSpeed, buggy.speed);
        }

        const stone = layout.sections.find((s) => s.material === MaterialId.Stone);
        const stoneFlatEndX = layout.hill
          ? Math.min(stone?.maxX ?? 0, layout.hill.minX)
          : (stone?.maxX ?? 0);
        if (stone && cx >= stone.minX + 60 && cx <= stoneFlatEndX - 60) {
          smoothStats.samples += 1;
          for (const wheel of buggy.wheels) {
            smoothStats.minComp = Math.min(smoothStats.minComp, wheel.compression);
            smoothStats.maxComp = Math.max(smoothStats.maxComp, wheel.compression);
          }
          smoothStats.maxAbsPitch = Math.max(
            smoothStats.maxAbsPitch,
            Math.abs(buggy.chassis.pitch),
          );
          smoothStats.maxAbsBank = Math.max(smoothStats.maxAbsBank, Math.abs(buggy.chassis.bank));
        }

        if (layout.hill && cx >= layout.hill.minX && cx < layout.hill.maxX) {
          hillStats.samples += 1;
          hillStats.maxChassisY = Math.max(hillStats.maxChassisY, buggy.chassis.y);
          for (const wheel of buggy.wheels) {
            hillStats.minComp = Math.min(hillStats.minComp, wheel.compression);
            hillStats.maxComp = Math.max(hillStats.maxComp, wheel.compression);
          }
          hillStats.maxAbsPitch = Math.max(hillStats.maxAbsPitch, Math.abs(buggy.chassis.pitch));
          hillStats.maxAbsBank = Math.max(hillStats.maxAbsBank, Math.abs(buggy.chassis.bank));
          hillStats.maxLeftRightDiff = Math.max(
            hillStats.maxLeftRightDiff,
            Math.abs(buggy.wheels[0].compression - buggy.wheels[1].compression),
            Math.abs(buggy.wheels[2].compression - buggy.wheels[3].compression),
          );
          if (cx >= layout.hill.summitStartX && buggy.wheels.some((w) => w.grounded)) {
            hillStats.reachedSummit = true;
          }
          if (
            layout.hill.extreme &&
            cx >= layout.hill.extreme.minX &&
            cx < layout.hill.extreme.maxX
          ) {
            extremeStats.samples += 1;
            extremeStats.maxAbsPitch = Math.max(
              extremeStats.maxAbsPitch,
              Math.abs(buggy.chassis.pitch),
            );
            extremeStats.maxAbsBank = Math.max(
              extremeStats.maxAbsBank,
              Math.abs(buggy.chassis.bank),
            );
            extremeStats.maxLeftRightDiff = Math.max(
              extremeStats.maxLeftRightDiff,
              Math.abs(buggy.wheels[0].compression - buggy.wheels[1].compression),
              Math.abs(buggy.wheels[2].compression - buggy.wheels[3].compression),
            );
            for (const wheel of buggy.wheels) {
              if (wheel.grounded) {
                extremeStats.seenMaterials.add(wheel.material);
              }
            }
          }
        }

        if (buggy.wheels[0].x >= world.width) {
          reachedEdgeTick = tick;
          break;
        }
      }

      return {
        layout,
        usableLength: world.width - layout.start.x,
        reachedEdgeTick,
        maxConsecutiveAllAirTicks,
        maxMinWheelClearance,
        landedAfterJump,
        sawPostJumpDrive,
        minChassisYOnCourse,
        roughStats,
        smoothStats,
        hillStats,
        extremeStats,
        seenMaterials,
        finalPose: { ...buggy.chassis },
      };
    }

    const original = simulateFullCourseRun(480, 32, 192, 16);
    const expanded = simulateFullCourseRun(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const replay = simulateFullCourseRun(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );

    // Substantially longer usable route and full-throttle driving time vs the 480-wide course.
    expect(original.reachedEdgeTick).toBeGreaterThan(0);
    expect(expanded.reachedEdgeTick).toBeGreaterThan(0);
    expect(expanded.usableLength).toBeGreaterThan(original.usableLength * 2);
    expect(expanded.reachedEdgeTick).toBeGreaterThan(original.reachedEdgeTick * 2);

    // Jump lifts all four wheels simultaneously, lands cleanly on the course without respawn, and continues driving.
    expect(expanded.maxConsecutiveAllAirTicks).toBeGreaterThanOrEqual(10);
    expect(expanded.maxMinWheelClearance).toBeGreaterThanOrEqual(4);
    expect(expanded.landedAfterJump).toBe(true);
    expect(expanded.sawPostJumpDrive).toBe(true);
    expect(expanded.minChassisYOnCourse).toBeGreaterThan(10);

    // Rough terrain visibly varies wheel compression and chassis attitude compared with the smooth stretch and stays passable.
    expect(expanded.roughStats.samples).toBeGreaterThan(100);
    expect(expanded.smoothStats.samples).toBeGreaterThan(100);
    const roughCompSpan = expanded.roughStats.maxComp - expanded.roughStats.minComp;
    const smoothCompSpan = expanded.smoothStats.maxComp - expanded.smoothStats.minComp;
    expect(roughCompSpan).toBeGreaterThan(smoothCompSpan + 4);
    expect(expanded.roughStats.maxLeftRightDiff).toBeGreaterThan(3);
    expect(expanded.roughStats.maxAbsPitch).toBeGreaterThan(
      expanded.smoothStats.maxAbsPitch + 0.03,
    );
    expect(expanded.roughStats.maxAbsBank).toBeGreaterThan(expanded.smoothStats.maxAbsBank + 0.045);
    expect(expanded.roughStats.minSpeed).toBeGreaterThan(25);

    // Climbs the >= 10 m hill-climb section over bumps and terraces all the way to the summit plateau.
    expect(expanded.layout.hill).not.toBeNull();
    expect(expanded.hillStats.samples).toBeGreaterThan(200);
    expect(expanded.hillStats.reachedSummit).toBe(true);
    expect(
      expanded.hillStats.maxChassisY - (expanded.layout.start.y + BUGGY_RIDE_HEIGHT),
    ).toBeGreaterThanOrEqual(10 * VOXELS_PER_METER);
    expect(expanded.hillStats.maxAbsPitch).toBeGreaterThan(0.2);
    expect(expanded.hillStats.maxComp - expanded.hillStats.minComp).toBeGreaterThan(4);

    // Traverses the extreme mixed-soil hilltop section atop the hill-climb with strong articulation across mixed soils.
    expect(expanded.layout.hill?.extreme).not.toBeNull();
    expect(expanded.extremeStats.samples).toBeGreaterThan(150);
    expect(expanded.extremeStats.maxAbsBank).toBeGreaterThan(0.2);
    expect(expanded.extremeStats.maxAbsPitch).toBeGreaterThan(0.18);
    expect(expanded.extremeStats.maxLeftRightDiff).toBeGreaterThan(4);
    expect(expanded.extremeStats.seenMaterials.size).toBeGreaterThanOrEqual(6);

    // Reaches Grass, Sand, and Stone in one continuous run and replays identically.
    expect(expanded.seenMaterials.has(MaterialId.Grass)).toBe(true);
    expect(expanded.seenMaterials.has(MaterialId.Sand)).toBe(true);
    expect(expanded.seenMaterials.has(MaterialId.Stone)).toBe(true);
    expect(replay.reachedEdgeTick).toBe(expanded.reachedEdgeTick);
    expect(replay.maxConsecutiveAllAirTicks).toBe(expanded.maxConsecutiveAllAirTicks);
    expect(replay.maxMinWheelClearance).toBeCloseTo(expanded.maxMinWheelClearance, 6);
    expect(replay.finalPose).toEqual(expanded.finalPose);
  }, 30_000);
  it("climbs all three hill-climb lanes (rock spine, dirt/grass moguls, and off-camber ridges) over 10 meters high", () => {
    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );
    const layout = world.seedDrivingCourse();
    const hill = layout.hill;
    if (!hill) throw new Error("Expected hill-climb section on default course");

    const baseChassisY = layout.start.y + BUGGY_RIDE_HEIGHT;
    const runLane = (laneZ: number) => {
      const startX = hill.minX - 60;
      const groundY = world.getSurfaceY(Math.floor(startX), Math.floor(laneZ)) + 1;
      const buggy = new Buggy(world, { x: startX, y: groundY, z: laneZ, heading: 0 });
      const tracks = new WheelTracks(world);
      let maxY = buggy.chassis.y;
      let maxAbsPitch = 0;
      let maxAbsBank = 0;
      let maxLeftRightDiff = 0;
      let reachedSummit = false;
      const seenMaterials = new Set<MaterialId>();

      for (let tick = 0; tick < 1800; tick += 1) {
        world.step(1 / 60);
        buggy.step(FORWARD, 1 / 60, tracks.onRoll);
        expectValidPose(buggy);
        maxY = Math.max(maxY, buggy.chassis.y);
        maxAbsPitch = Math.max(maxAbsPitch, Math.abs(buggy.chassis.pitch));
        maxAbsBank = Math.max(maxAbsBank, Math.abs(buggy.chassis.bank));
        maxLeftRightDiff = Math.max(
          maxLeftRightDiff,
          Math.abs(buggy.wheels[0].compression - buggy.wheels[1].compression),
          Math.abs(buggy.wheels[2].compression - buggy.wheels[3].compression),
        );
        for (const w of buggy.wheels) {
          if (w.grounded) seenMaterials.add(w.material);
        }
        if (
          buggy.chassis.x >= hill.summitStartX &&
          buggy.chassis.x < hill.maxX &&
          buggy.chassis.y >= baseChassisY + 10 * VOXELS_PER_METER
        ) {
          reachedSummit = true;
          break;
        }
      }
      return { maxY, maxAbsPitch, maxAbsBank, maxLeftRightDiff, reachedSummit, seenMaterials };
    };

    const leftDirt = runLane(layout.corridor.centerZ - 120);
    const rightOffCamber = runLane(layout.corridor.centerZ + 120);

    expect(leftDirt.reachedSummit).toBe(true);
    expect(leftDirt.maxY - baseChassisY).toBeGreaterThanOrEqual(10 * VOXELS_PER_METER);
    expect(leftDirt.maxAbsPitch).toBeGreaterThan(0.2);
    expect(leftDirt.maxLeftRightDiff).toBeGreaterThan(2.5);
    expect(
      leftDirt.seenMaterials.has(MaterialId.Grass) || leftDirt.seenMaterials.has(MaterialId.Earth),
    ).toBe(true);

    expect(rightOffCamber.reachedSummit).toBe(true);
    expect(rightOffCamber.maxY - baseChassisY).toBeGreaterThanOrEqual(10 * VOXELS_PER_METER);
    expect(rightOffCamber.maxAbsPitch).toBeGreaterThan(0.2);
    expect(rightOffCamber.maxAbsBank).toBeGreaterThan(0.06);
  });
});

describe("Buggy driving", () => {
  it("drives along the starting heading, brakes to rest and reverses wheel roll at the 20-voxel tire scale", () => {
    const buggy = new Buggy(flatWorld(MaterialId.Stone), { ...START, heading: Math.PI / 2 });
    const body = buggy.chassis;
    const [fl, fr, rl] = buggy.wheels;
    expect(buggy.speed).toBe(0);
    expect(fl.x).toBeGreaterThan(fr.x);
    expect(fl.z).toBeGreaterThan(rl.z);
    expect(body.y).toBeGreaterThan(fl.y);

    drive(buggy, FORWARD, 45);
    expect(body.x).toBeCloseTo(START.x, 5);
    expect(body.z).toBeGreaterThan(START.z + 10);
    expect(buggy.speed).toBeGreaterThan(0);
    for (const wheel of buggy.wheels) {
      expect(wheel.radius).toBe(BUGGY_WHEEL_RADIUS);
      expect(wheel.roll * wheel.radius).toBeCloseTo(body.z - START.z, 5);
      expect(wheel.y - wheel.radius).toBeCloseTo(START.y, 5);
    }

    const speed = buggy.speed;
    buggy.step(BRAKE);
    expect(buggy.speed).toBeLessThan(speed);
    expect(buggy.speed).toBeGreaterThan(0);
    drive(buggy, BRAKE, 40);
    expect(buggy.speed).toBe(0);

    const stoppedZ = body.z;
    const stoppedRoll = fl.roll;
    drive(buggy, BRAKE, 5);
    expect(body.z).toBe(stoppedZ);

    drive(buggy, REVERSE, 30);
    expect(buggy.speed).toBeLessThan(0);
    expect(body.z).toBeLessThan(stoppedZ);
    expect(fl.roll).toBeLessThan(stoppedRoll);

    drive(buggy, BRAKE, 40);
    expect(buggy.speed).toBe(0);
    expectValidPose(buggy);
  });

  it.each([-1, 1])("turns with steer %i and rolls the outside tires farther", (steer) => {
    const buggy = new Buggy(flatWorld(MaterialId.Grass), START);
    drive(buggy, { ...FORWARD, steer }, 60);
    const { heading, x, z } = buggy.chassis;
    const [fl, fr, rl, rr] = buggy.wheels;
    expect(x).toBeGreaterThan(START.x);
    expect((z - START.z) * steer).toBeGreaterThan(0);
    expect(heading * steer).toBeGreaterThan(0);
    expect(fl.steering * steer).toBeGreaterThan(0);
    expect(fr.steering).toBe(fl.steering);
    expect(rl.steering).toBe(0);
    expect(rr.steering).toBe(0);
    expect((fl.roll - fr.roll) * steer).toBeGreaterThan(0);
    expect((rl.roll - rr.roll) * steer).toBeGreaterThan(0);
    expect(Math.atan2(fl.z - rl.z, fl.x - rl.x)).toBeCloseTo(heading);
    expect((fl.x + rr.x) / 2).toBeCloseTo(x);
    expect((fl.z + rr.z) / 2).toBeCloseTo(z);
    expectValidPose(buggy);
  });

  it("replays the same commands with identical chassis, wheel, and contact footprint state at every tick", () => {
    const a = new Buggy(flatWorld(MaterialId.Sand), START);
    const b = new Buggy(flatWorld(MaterialId.Sand), START);
    for (const command of [FORWARD, { ...FORWARD, steer: 0.6 }, BRAKE, { ...REVERSE, steer: -1 }]) {
      for (let tick = 0; tick < 30; tick += 1) {
        a.step(command);
        b.step(command);
        expect(a.speed).toBe(b.speed);
        expect(a.chassis).toStrictEqual(b.chassis);
        expect(a.wheels).toStrictEqual(b.wheels);
      }
    }
  });
});

describe("Buggy multi-voxel tire contact", () => {
  it("travels measurably farther on grass than sand and farthest on stone under equal input", () => {
    function distanceOn(material: MaterialId): number {
      const buggy = new Buggy(flatWorld(material), START);
      drive(buggy, FORWARD, 60);
      return buggy.chassis.x - START.x;
    }

    const sand = distanceOn(MaterialId.Sand);
    const grass = distanceOn(MaterialId.Grass);
    const stone = distanceOn(MaterialId.Stone);
    expect(sand).toBeGreaterThan(5);
    expect(grass).toBeGreaterThan(sand + 2);
    expect(stone).toBeGreaterThan(grass + 2);
  });

  it("bridges a small depression under the hub using surrounding support, but loses contact over a hole wider than the tire patch", () => {
    const world = flatWorld(MaterialId.Grass);
    const buggy = new Buggy(world, START);
    const [fl, fr, rl, rr] = buggy.wheels;
    const hubX = Math.floor(fl.x);
    const hubZ = Math.floor(fl.z);
    const initialHubY = fl.y;
    const initialCount = fl.contact.count;

    // Carve a 3×3 depression directly under the front-left hub while leaving the rest of the patch intact.
    fillBox(world, hubX - 1, hubX + 1, 0, 0, hubZ - 1, hubZ + 1, MaterialId.Empty);
    buggy.step(IDLE);

    expect(fl.grounded).toBe(true);
    expect(fl.material).toBe(MaterialId.Grass);
    expect(fl.y).toBeCloseTo(initialHubY, 6);
    expect(fl.contact.count).toBeGreaterThan(0);
    expect(fl.contact.count).toBeLessThan(initialCount);
    // The carved hub column itself is excluded from the supported footprint.
    let foundHubHole = false;
    for (let i = 0; i < fl.contact.count; i += 1) {
      if (fl.contact.cellX[i] === hubX && fl.contact.cellZ[i] === hubZ) {
        foundHubHole = true;
      }
    }
    expect(foundHubHole).toBe(false);

    // Widen the hole beyond the full oriented tire contact patch -> front-left loses contact cleanly.
    const holeHalfX = Math.ceil(BUGGY_CONTACT_PATCH_HALF_LENGTH) + 2;
    const holeHalfZ = Math.ceil(BUGGY_CONTACT_PATCH_HALF_WIDTH) + 2;
    fillBox(
      world,
      hubX - holeHalfX,
      hubX + holeHalfX,
      0,
      0,
      hubZ - holeHalfZ,
      hubZ + holeHalfZ,
      MaterialId.Empty,
    );
    buggy.step(FORWARD);

    expect(fl.grounded).toBe(false);
    expect(fl.material).toBe(MaterialId.Empty);
    expect(fl.contact.count).toBe(0);
    expect(fl.grip).toBe(0);
    expect(fl.rollingSpeed).toBe(0);
    // Driven 4WD front-left wheel spins freely from the engine even while hanging over the hole.
    expect(fl.spin).toBeGreaterThan(0);
    expect(fl.roll).toBeGreaterThan(0);
    for (const wheel of [fr, rl, rr]) {
      expect(wheel.grounded).toBe(true);
      expect(wheel.roll).toBeGreaterThan(0);
    }

    // Refilling the hole under the front-left tire restores contact and roll on the very next tick.
    fillBox(
      world,
      hubX - holeHalfX,
      hubX + holeHalfX,
      0,
      0,
      hubZ - holeHalfZ,
      hubZ + holeHalfZ,
      MaterialId.Stone,
    );
    buggy.step(FORWARD);
    expect(fl.grounded).toBe(true);
    expect(fl.material).toBe(MaterialId.Stone);
    expect(fl.contact.count).toBeGreaterThan(0);
    expect(fl.roll).toBeGreaterThan(0);
    expectValidPose(buggy);
  });

  it("supports a tire from off-center terrain when the hub center column is empty", () => {
    const world = flatWorld(MaterialId.Grass);
    const buggy = new Buggy(world, START);
    const [fl] = buggy.wheels;
    const hubX = Math.floor(fl.x);
    const hubZ = Math.floor(fl.z);

    // Clear the entire front-left tire area, then leave only a lateral off-center Stone strip at v ≈ +3.
    fillBox(world, hubX - 8, hubX + 8, 0, 0, hubZ - 8, hubZ + 8, MaterialId.Empty);
    fillBox(world, hubX - 2, hubX + 2, 0, 0, hubZ + 2, hubZ + 3, MaterialId.Stone);
    buggy.step(IDLE);

    expect(world.get(hubX, 0, hubZ)).toBe(MaterialId.Empty);
    expect(fl.grounded).toBe(true);
    expect(fl.material).toBe(MaterialId.Stone);
    expect(fl.grip).toBeCloseTo(MATERIALS[MaterialId.Stone].tireGrip, 6);
    expect(fl.y - fl.radius).toBeCloseTo(1, 6);
    expect(fl.contact.count).toBeGreaterThan(0);
    for (let i = 0; i < fl.contact.count; i += 1) {
      expect(fl.contact.cellMaterial[i]).toBe(MaterialId.Stone);
      expect(fl.contact.cellZ[i]).toBeGreaterThanOrEqual(hubZ + 2);
    }

    // Move off-center support to the curved longitudinal leading edge (u ≈ +4.5): tire stays supported but dips slightly along the cylinder arc.
    fillBox(world, hubX - 8, hubX + 8, 0, 0, hubZ - 8, hubZ + 8, MaterialId.Empty);
    fillBox(world, hubX + 4, hubX + 4, 0, 0, hubZ - 2, hubZ + 2, MaterialId.Clay);
    buggy.step(IDLE);

    expect(fl.grounded).toBe(true);
    expect(fl.material).toBe(MaterialId.Clay);
    expect(fl.y - fl.radius).toBeLessThan(1);
    expect(fl.y - fl.radius).toBeGreaterThan(0);
    expectValidPose(buggy);
  });

  it("reflects live material changes across the tire patch in traction and material even when the center column stays unchanged", () => {
    const world = flatWorld(MaterialId.Sand);
    const mixed = new Buggy(world, START);
    const sand = new Buggy(flatWorld(MaterialId.Sand), START);
    const stone = new Buggy(flatWorld(MaterialId.Stone), START);

    // Replace the right-side tire patches with Stone while deliberately keeping each right hub's center column as Sand.
    for (const wheel of [mixed.wheels[1], mixed.wheels[3]]) {
      const hubX = Math.floor(wheel.x);
      const hubZ = Math.floor(wheel.z);
      fillBox(world, hubX - 6, hubX + 6, 0, 0, hubZ - 5, hubZ + 5, MaterialId.Stone);
      world.set(hubX, 0, hubZ, MaterialId.Sand);
    }

    mixed.step(FORWARD);
    sand.step(FORWARD);
    stone.step(FORWARD);

    // Dominant material on right wheels switches to Stone despite Sand directly under each hub.
    expect(mixed.wheels.map((wheel) => wheel.material)).toEqual([
      MaterialId.Sand,
      MaterialId.Stone,
      MaterialId.Sand,
      MaterialId.Stone,
    ]);
    // Because one column in each right patch is still Sand, mixed acceleration sits strictly between pure Sand and pure Stone.
    expect(mixed.speed).toBeGreaterThan(sand.speed);
    expect(mixed.speed).toBeLessThan(stone.speed);
    expect(mixed.wheels[1].grip).toBeGreaterThan(MATERIALS[MaterialId.Sand].tireGrip);
    expect(mixed.wheels[1].grip).toBeLessThan(MATERIALS[MaterialId.Stone].tireGrip);
  });

  it("rotates the front tire contact patch with steering angle", () => {
    const world = flatWorld(MaterialId.Empty);
    // Keep rear wheels and front-right wheel solidly supported on flat Grass so chassis height stays fixed.
    const probe = new Buggy(flatWorld(MaterialId.Grass), START);
    const [fl, fr, rl, rr] = probe.wheels;
    for (const wheel of [fr, rl, rr]) {
      const cx = Math.floor(wheel.x);
      const cz = Math.floor(wheel.z);
      fillBox(world, cx - 8, cx + 8, 0, 0, cz - 8, cz + 8, MaterialId.Grass);
    }

    // Place a Stone pad at local offset (+2.5, +5.2) from the unsteered front-left hub:
    // outside unsteered |v| <= 4, inside when steered right (+30°), outside when steered left (-30°).
    const padX = Math.floor(fl.x + 2.5);
    const padZ = Math.floor(fl.z + 5.2);
    world.set(padX, 0, padZ, MaterialId.Stone);

    const buggy = new Buggy(world, START);
    const frontLeft = buggy.wheels[0];
    expect(frontLeft.grounded).toBe(false);
    expect(frontLeft.contact.count).toBe(0);

    // A single steering tick rotates the steering column smoothly instead of snapping straight to full lock.
    buggy.step({ throttle: 0, brake: 0, steer: 1 });
    expect(frontLeft.steering).toBeGreaterThan(0);
    expect(frontLeft.steering).toBeLessThan(Math.PI / 12);
    expect(frontLeft.grounded).toBe(false);

    // Holding right smoothly turns the column to full lock, rotating the patch onto the Stone pad.
    drive(buggy, { throttle: 0, brake: 0, steer: 1 }, 40);
    expect(frontLeft.steering).toBeCloseTo(Math.PI / 6, 5);
    expect(frontLeft.grounded).toBe(true);
    expect(frontLeft.material).toBe(MaterialId.Stone);
    expect(frontLeft.contact.count).toBe(1);
    expect(frontLeft.contact.cellX[0]).toBe(padX);
    expect(frontLeft.contact.cellZ[0]).toBe(padZ);

    // Steering left smoothly turns the column back across center and clears the pad again.
    drive(buggy, { throttle: 0, brake: 0, steer: -1 }, 60);
    expect(frontLeft.steering).toBeLessThan(0);
    expect(frontLeft.grounded).toBe(false);
    expect(frontLeft.contact.count).toBe(0);
    expectValidPose(buggy);
  });

  it("climbs steps and ramps smoothly across the tire patch and updates chassis pitch", () => {
    const world = flatWorld(MaterialId.Grass);
    const stepX = 110;
    fillBox(world, stepX, world.width - 1, 1, 1, 0, world.depth - 1, MaterialId.Stone);

    const buggy = new Buggy(world, START);
    const initialY = buggy.chassis.y;
    let sawPartialClimb = false;
    let straddled = false;
    let frontCompression = 0;

    for (let tick = 0; tick < 180; tick += 1) {
      buggy.step(FORWARD);
      const [fl, fr, rl, rr] = buggy.wheels;
      for (const wheel of buggy.wheels) {
        expect(wheel.grounded).toBe(true);
        const bottom = wheel.y - wheel.radius;
        expect(bottom).toBeGreaterThanOrEqual(1 - 1e-6);
        expect(bottom).toBeLessThanOrEqual(2 + 1e-6);
        if (bottom > 1.05 && bottom < 1.95) {
          sawPartialClimb = true;
        }
      }
      frontCompression = Math.max(frontCompression, fl.compression);
      if (fl.x >= stepX + 3 && rl.x < stepX - 6) {
        straddled = true;
        expect(fl.material).toBe(MaterialId.Stone);
        expect(fr.material).toBe(MaterialId.Stone);
        expect(rl.material).toBe(MaterialId.Grass);
        expect(rr.material).toBe(MaterialId.Grass);
        expect(buggy.chassis.pitch).toBeGreaterThan(0);
        expect(buggy.chassis.bank).toBeCloseTo(0, 6);
        expect(buggy.chassis.y).toBeGreaterThan(initialY);
        expect(buggy.chassis.y).toBeLessThan(initialY + 1);
      }
      if (rl.x >= stepX + 6) {
        break;
      }
    }

    expect(sawPartialClimb).toBe(true);
    expect(straddled).toBe(true);
    expect(frontCompression).toBeGreaterThan(0);
    drive(buggy, BRAKE, 180);
    expect(buggy.chassis.y).toBeCloseTo(initialY + 1, 5);
    expect(buggy.chassis.pitch).toBeCloseTo(0, 6);
    expect(buggy.wheels.every((wheel) => wheel.material === MaterialId.Stone)).toBe(true);
    expectValidPose(buggy);
  });

  it("banks on a side slope, ignores liquid over solid, and tips over a sheer side drop instead of clamping tilt", () => {
    const world = flatWorld(MaterialId.Stone, FLAT_WIDTH, 48, FLAT_DEPTH);
    const probe = new Buggy(world, START);
    const [fl, fr, rl, rr] = probe.wheels;

    // Raise left side to y=2 (surfaceTop=3) with Water above it, and right side to y=6 (surfaceTop=7).
    for (const wheel of [fl, rl]) {
      const cx = Math.floor(wheel.x);
      const cz = Math.floor(wheel.z);
      fillBox(world, cx - 8, cx + 8, 1, 2, cz - 8, cz + 8, MaterialId.Grass);
      fillBox(world, cx - 8, cx + 8, 3, 4, cz - 8, cz + 8, MaterialId.Water);
    }
    for (const wheel of [fr, rr]) {
      const cx = Math.floor(wheel.x);
      const cz = Math.floor(wheel.z);
      fillBox(world, cx - 8, cx + 8, 1, 6, cz - 8, cz + 8, MaterialId.Stone);
    }

    const buggy = new Buggy(world, { ...START, y: 5 });
    const [bfl, bfr, brl, brr] = buggy.wheels;
    expect(bfl.grounded).toBe(true);
    expect(bfl.material).toBe(MaterialId.Grass);
    expect(bfl.y - bfl.radius).toBeCloseTo(3, 5);
    expect(bfr.y - bfr.radius).toBeCloseTo(7, 5);
    expect(buggy.chassis.bank).toBeGreaterThan(0);
    expect(buggy.chassis.pitch).toBeCloseTo(0, 6);

    // Raise the right side into a sheer vertical drop above the left side so the left tires drop
    // out of reach and the vehicle genuinely tips past 45° instead of clamping at a fixed bank limit.
    for (const wheel of [bfr, brr]) {
      const cx = Math.floor(wheel.x);
      const cz = Math.floor(wheel.z);
      fillBox(
        world,
        cx - 8,
        cx + 8,
        7,
        3 + Math.round(BUGGY_TRACK) + BUGGY_SUSPENSION_TRAVEL,
        cz - 8,
        cz + 8,
        MaterialId.Stone,
      );
    }
    drive(buggy, BRAKE, 20);
    expect(bfl.grounded).toBe(false);
    expect(brl.grounded).toBe(false);
    expect(bfl.contact.count).toBe(0);
    expect(brl.contact.count).toBe(0);
    expect(bfr.grounded).toBe(true);
    expect(brr.grounded).toBe(true);

    drive(buggy, BRAKE, 80);
    expect(Math.abs(buggy.chassis.bank)).toBeGreaterThan(Math.PI / 4);
    expect(bfl.grounded).toBe(false);
    expect(brl.grounded).toBe(false);
    expectValidPose(buggy);
  });

  it("tips over on high-speed turns and side-to-side swerves, rests on its roll cage without sinking, and can self-right", () => {
    const runRollover = () => {
      const world = flatWorld(MaterialId.Stone, 600, 32, 600);
      const buggy = new Buggy(world, { x: 80.5, y: 1, z: 300.5, heading: 0 });
      buggy.speed = 155;
      let peakAbsBank = 0;
      let minChassisY = Number.POSITIVE_INFINITY;
      for (let t = 0; t < 150; t += 1) {
        buggy.step({ throttle: 1, brake: 0, steer: 1 });
        peakAbsBank = Math.max(peakAbsBank, Math.abs(buggy.chassis.bank));
        minChassisY = Math.min(minChassisY, buggy.chassis.y);
      }
      // Settle on side or roof with no controls while continuing to track peak bank & min height.
      for (let t = 0; t < 210; t += 1) {
        buggy.step(IDLE);
        peakAbsBank = Math.max(peakAbsBank, Math.abs(buggy.chassis.bank));
        minChassisY = Math.min(minChassisY, buggy.chassis.y);
      }
      return { buggy, peakAbsBank, minChassisY };
    };

    const a = runRollover();
    const b = runRollover();
    expect(a.peakAbsBank).toBeGreaterThan((110 * Math.PI) / 180);
    expect(a.minChassisY).toBeGreaterThan(15);
    expect(a.buggy.speed).toBe(0);
    expect(Math.abs(a.buggy.chassis.bank)).toBeGreaterThan((80 * Math.PI) / 180);
    expect(a.buggy.suspension.hullLoad).toBeGreaterThan(0.5);
    expect(a.buggy.wheels.every((w) => !w.grounded)).toBe(true);
    // Deterministic replay.
    expect(a.buggy.chassis).toStrictEqual(b.buggy.chassis);
    expectValidPose(a.buggy);

    // Holding steering while stopped and tipped rocks the buggy smoothly back onto all four wheels.
    drive(a.buggy, { throttle: 0, brake: 0, steer: 1 }, 150);
    drive(a.buggy, IDLE, 90);
    expect(Math.abs(a.buggy.chassis.bank)).toBeLessThan(0.05);
    expect(a.buggy.wheels.every((w) => w.grounded)).toBe(true);
    expectValidPose(a.buggy);

    // Brisk turning on Grass (even at 120 vx/s) stays planted and slides cleanly instead of flipping.
    const moderate = new Buggy(flatWorld(MaterialId.Grass, 400, 32, 400), {
      x: 100.5,
      y: 1,
      z: 200.5,
      heading: 0,
    });
    moderate.speed = 120;
    let moderatePeak = 0;
    for (let t = 0; t < 120; t += 1) {
      moderate.step({ throttle: 0.6, brake: 0, steer: 1 });
      moderatePeak = Math.max(moderatePeak, Math.abs(moderate.chassis.bank));
    }
    expect(moderatePeak).toBeLessThan((15 * Math.PI) / 180);
    expect(moderate.wheels.every((w) => w.grounded)).toBe(true);

    // High-speed side-to-side swerves on lower-grip Grass and Sand slide wide laterally instead of
    // tripping over prematurely, while keeping all four tires planted.
    const runFlick = (mat: MaterialId) => {
      const world = flatWorld(mat, 512, 64, 512);
      const buggy = new Buggy(world, { x: 40.5, y: 1, z: 256.5, heading: 0 });
      drive(buggy, FORWARD, 108);
      drive(buggy, { throttle: 1, brake: 0, steer: -1 }, 20);
      let peakBank = 0;
      let peakLat = 0;
      for (let t = 0; t < 120; t += 1) {
        buggy.step({ throttle: 0.7, brake: 0, steer: t < 75 ? 1 : 0 });
        peakBank = Math.max(peakBank, Math.abs(buggy.chassis.bank));
        const cosH = Math.cos(buggy.chassis.heading);
        const sinH = Math.sin(buggy.chassis.heading);
        peakLat = Math.max(
          peakLat,
          Math.abs(-buggy.suspension.vx * sinH + buggy.suspension.vz * cosH),
        );
      }
      return { peakBank, peakLat, minUpY: buggy.suspension.upY };
    };

    const grassFlick = runFlick(MaterialId.Grass);
    const sandFlick = runFlick(MaterialId.Sand);
    expect(grassFlick.peakBank).toBeLessThan((20 * Math.PI) / 180);
    expect(grassFlick.peakLat).toBeGreaterThan(10);
    expect(sandFlick.peakBank).toBeLessThan((15 * Math.PI) / 180);
    expect(sandFlick.peakLat).toBeGreaterThan(10);
  });

  it("ignores free-falling unsupported soft soil voxels above a tire contact patch", () => {
    const world = flatWorld(MaterialId.Stone, 220, 32, 180);
    const buggy = new Buggy(world, START);
    const fl = buggy.wheels[0];
    const baseContactY = fl.contact.contactY;
    // Place an unsupported falling Earth grain hovering 3 voxels above the tire patch.
    world.set(Math.floor(fl.x), Math.floor(baseContactY) + 3, Math.floor(fl.z), MaterialId.Earth);
    buggy.step(IDLE);
    expect(fl.contact.contactY).toBeCloseTo(baseContactY, 4);
  });

  it("blocks vertical walls taller than max climb step without teleporting wheels onto the top", () => {
    const world = new VoxelWorld(220, 40, 220, 1, 16);
    const floorTop = 7;
    const wallX = 120;
    const wallTop = floorTop + BUGGY_MAX_CLIMB_STEP + 16; // 21-voxel sheer cliff
    fillBox(world, 0, wallX - 1, 0, floorTop - 1, 0, world.depth - 1, MaterialId.Stone);
    fillBox(world, wallX, world.width - 1, 0, wallTop - 1, 0, world.depth - 1, MaterialId.Stone);

    // Forward straight into the vertical wall stops at the wall face with zero upward wheel snap.
    const forwardBuggy = new Buggy(world, { x: 60, y: floorTop, z: 110, heading: 0 });
    let maxWheelBottom = 0;
    for (let t = 0; t < 200; t += 1) {
      forwardBuggy.step(FORWARD);
      for (const wheel of forwardBuggy.wheels) {
        maxWheelBottom = Math.max(maxWheelBottom, wheel.y - wheel.radius);
      }
    }
    expect(maxWheelBottom).toBeCloseTo(floorTop, 4);
    expect(forwardBuggy.wheels[0].x).toBeLessThan(wallX);
    expect(forwardBuggy.speed).toBe(0);
    expectValidPose(forwardBuggy);

    // Reversing away from the wall recovers immediately without snagging.
    const stoppedX = forwardBuggy.chassis.x;
    drive(forwardBuggy, REVERSE, 60);
    expect(forwardBuggy.chassis.x).toBeLessThan(stoppedX - 15);
    expectValidPose(forwardBuggy);

    // Reversing straight into the wall also stops cleanly without teleporting rear wheels up.
    const reverseBuggy = new Buggy(world, { x: 60, y: floorTop, z: 110, heading: Math.PI });
    let maxReverseBottom = 0;
    for (let t = 0; t < 200; t += 1) {
      reverseBuggy.step(REVERSE);
      for (const wheel of reverseBuggy.wheels) {
        maxReverseBottom = Math.max(maxReverseBottom, wheel.y - wheel.radius);
      }
    }
    expect(maxReverseBottom).toBeCloseTo(floorTop, 4);
    expect(reverseBuggy.wheels[2].x).toBeLessThan(wallX);
    expect(reverseBuggy.speed).toBe(0);
    expectValidPose(reverseBuggy);

    // Driving diagonally or steering hard into the wall never teleports wheels onto the ledge.
    const diagonalBuggy = new Buggy(world, { x: 60, y: floorTop, z: 80, heading: 0.6 });
    let maxDiagBottom = 0;
    for (let t = 0; t < 200; t += 1) {
      diagonalBuggy.step(FORWARD);
      for (const wheel of diagonalBuggy.wheels) {
        maxDiagBottom = Math.max(maxDiagBottom, wheel.y - wheel.radius);
      }
    }
    expect(maxDiagBottom).toBeCloseTo(floorTop, 4);
    expect(diagonalBuggy.chassis.z).toBeGreaterThan(85);
    expectValidPose(diagonalBuggy);

    const steerBuggy = new Buggy(world, { x: 96, y: floorTop, z: 110, heading: Math.PI / 2 });
    let maxSteerBottom = 0;
    for (let t = 0; t < 180; t += 1) {
      steerBuggy.step({ throttle: 1, steer: -1, brake: 0 });
      for (const wheel of steerBuggy.wheels) {
        maxSteerBottom = Math.max(maxSteerBottom, wheel.y - wheel.radius);
      }
    }
    expect(maxSteerBottom).toBeCloseTo(floorTop, 4);
    expectValidPose(steerBuggy);
  });

  it("pitches cleanly on a high ledge so both axles stay grounded instead of floating the lower wheels", () => {
    const world = new VoxelWorld(220, 40, 220, 1, 16);
    const lowerTop = 7;
    const ledgeTop = 28; // 21-voxel height difference (matching the jump ramp lip)
    const ledgeX = 110;
    fillBox(world, 0, ledgeX - 1, 0, lowerTop - 1, 0, world.depth - 1, MaterialId.Stone);
    fillBox(world, ledgeX, world.width - 1, 0, ledgeTop - 1, 0, world.depth - 1, MaterialId.Stone);

    // Front 2 wheels on the high ledge, rear 2 wheels over the lower ground -> pitches nose-up and grounds rear wheels.
    const noseUp = new Buggy(world, { x: ledgeX, y: ledgeTop, z: 110, heading: 0 });
    drive(noseUp, IDLE, 200);
    expect(noseUp.chassis.pitch).toBeGreaterThan((18 * Math.PI) / 180);
    expect(noseUp.wheels.every((wheel) => wheel.grounded)).toBe(true);
    expect(noseUp.wheels[0].y - noseUp.wheels[0].radius).toBeCloseTo(ledgeTop, 3);
    expect(noseUp.wheels[1].y - noseUp.wheels[1].radius).toBeCloseTo(ledgeTop, 3);
    expect(noseUp.wheels[2].y - noseUp.wheels[2].radius).toBeCloseTo(lowerTop, 3);
    expect(noseUp.wheels[3].y - noseUp.wheels[3].radius).toBeCloseTo(lowerTop, 3);
    expectValidPose(noseUp);

    // Rear 2 wheels on the high ledge, front 2 wheels over the lower ground -> pitches nose-down and grounds front wheels.
    const noseDown = new Buggy(world, { x: ledgeX, y: ledgeTop, z: 110, heading: Math.PI });
    drive(noseDown, IDLE, 200);
    expect(noseDown.chassis.pitch).toBeLessThan((-18 * Math.PI) / 180);
    expect(noseDown.wheels.every((wheel) => wheel.grounded)).toBe(true);
    expect(noseDown.wheels[0].y - noseDown.wheels[0].radius).toBeCloseTo(lowerTop, 3);
    expect(noseDown.wheels[1].y - noseDown.wheels[1].radius).toBeCloseTo(lowerTop, 3);
    expect(noseDown.wheels[2].y - noseDown.wheels[2].radius).toBeCloseTo(ledgeTop, 3);
    expect(noseDown.wheels[3].y - noseDown.wheels[3].radius).toBeCloseTo(ledgeTop, 3);
    expectValidPose(noseDown);
  });

  it("treats out-of-bounds space as open air and recovers cleanly after falling onto lower terrain", () => {
    // Position rear hubs slightly past x=0 so the rear patches are still partially over the edge,
    // then reverse until rear and front patches completely clear the world edge.
    const world = flatWorld(MaterialId.Stone);
    const buggy = new Buggy(world, { ...START, x: 24.75 });
    const [fl, fr, rl, rr] = buggy.wheels;
    expect(fl.grounded && fr.grounded).toBe(true);
    expect(rl.x).toBeCloseTo(-0.25, 5);
    // Front edge of the rear tire patch still overlaps x = 0..4 (off-center ledge support).
    expect(rl.grounded).toBe(true);
    expect(rr.grounded).toBe(true);

    // Move just past the patch half-length into negative X -> rear tires lose contact completely.
    const pastEdge = new Buggy(world, { ...START, x: 18.5 });
    expect(pastEdge.wheels[0].grounded && pastEdge.wheels[1].grounded).toBe(true);
    expect(pastEdge.wheels[2].x).toBeCloseTo(-6.5, 5);
    expect(pastEdge.wheels[2].grounded).toBe(false);
    expect(pastEdge.wheels[3].grounded).toBe(false);

    // Reverse completely off the world into open air.
    drive(pastEdge, REVERSE, 140);
    expect(pastEdge.wheels[0].x).toBeLessThan(-BUGGY_CONTACT_PATCH_HALF_LENGTH);
    const speed = pastEdge.speed;
    const height = pastEdge.chassis.y;
    drive(pastEdge, { ...REVERSE, steer: 1 }, 30);
    expect(pastEdge.chassis.y).toBeLessThan(height);
    expect(pastEdge.chassis.heading).toBe(0);
    expect(Math.abs(pastEdge.speed)).toBeLessThan(Math.abs(speed));
    for (const wheel of pastEdge.wheels) {
      expect(wheel.grounded).toBe(false);
      expect(wheel.material).toBe(MaterialId.Empty);
      expect(wheel.contact.count).toBe(0);
    }
    expectValidPose(pastEdge);

    // Freefall from well above terrain and land cleanly without snapping prematurely.
    const dropBuggy = new Buggy(world, { ...START, y: 18 });
    expect(dropBuggy.wheels.every((w) => !w.grounded)).toBe(true);
    let stayedAirborneWhileHigh = false;
    let landed = false;
    for (let tick = 0; tick < 120; tick += 1) {
      dropBuggy.step(IDLE);
      if (dropBuggy.chassis.y - BUGGY_RIDE_HEIGHT > 1 + BUGGY_SUSPENSION_TRAVEL / 2) {
        expect(dropBuggy.wheels.every((w) => !w.grounded)).toBe(true);
        stayedAirborneWhileHigh = true;
      }
      if (dropBuggy.wheels.every((w) => w.grounded)) {
        landed = true;
        break;
      }
    }
    expect(stayedAirborneWhileHigh).toBe(true);
    expect(landed).toBe(true);
    expect(dropBuggy.wheels[0].compression).toBeLessThan(0);
    drive(dropBuggy, IDLE, 10);
    expect(dropBuggy.wheels[0].compression).toBeGreaterThan(1);
    expect(dropBuggy.wheels[0].load).toBeGreaterThan(1);
    drive(dropBuggy, IDLE, 120);
    expect(dropBuggy.chassis.y).toBeCloseTo(1 + BUGGY_RIDE_HEIGHT, 5);
    expectValidPose(dropBuggy);
  });

  it("exposes an accurate supported footprint that agrees directly with terrain excavation", () => {
    const world = flatWorld(MaterialId.Earth, FLAT_WIDTH, 16, FLAT_DEPTH);
    fillBox(world, 0, world.width - 1, 1, 2, 0, world.depth - 1, MaterialId.Grass);
    const buggy = new Buggy(world, { ...START, y: 3, heading: 0.35 });
    buggy.step({ throttle: 0, brake: 0, steer: 0.5 });

    const [fl] = buggy.wheels;
    const { contact } = fl;
    expect(contact.count).toBeGreaterThan(20);
    expect(contact.heading).toBeCloseTo(buggy.chassis.heading + fl.steering, 6);
    expect(fl.y - fl.radius).toBeCloseTo(3, 6);

    // Every reported supporting column lies inside the reported bounds and oriented patch and matches live terrain.
    for (let i = 0; i < contact.count; i += 1) {
      const cx = contact.cellX[i] ?? -1;
      const cy = contact.cellY[i] ?? -1;
      const cz = contact.cellZ[i] ?? -1;
      const mat = (contact.cellMaterial[i] ?? MaterialId.Empty) as MaterialId;
      const u = contact.cellU[i] ?? 0;
      const v = contact.cellV[i] ?? 0;
      expect(cx).toBeGreaterThanOrEqual(contact.minX);
      expect(cx).toBeLessThanOrEqual(contact.maxX);
      expect(cz).toBeGreaterThanOrEqual(contact.minZ);
      expect(cz).toBeLessThanOrEqual(contact.maxZ);
      expect(Math.abs(u)).toBeLessThanOrEqual(contact.halfLength + 1e-5);
      expect(Math.abs(v)).toBeLessThanOrEqual(contact.halfWidth + 1e-5);
      expect(world.get(cx, cy, cz)).toBe(mat);
      expect(mat).toBe(MaterialId.Grass);
    }

    // Excavating the exact supporting footprint columns lowers the wheel onto the next layer on the very next tick.
    const snapshotX = Array.from(contact.cellX.subarray(0, contact.count));
    const snapshotY = Array.from(contact.cellY.subarray(0, contact.count));
    const snapshotZ = Array.from(contact.cellZ.subarray(0, contact.count));
    for (let i = 0; i < snapshotX.length; i += 1) {
      const sx = snapshotX[i];
      const sy = snapshotY[i];
      const sz = snapshotZ[i];
      if (sx !== undefined && sy !== undefined && sz !== undefined) {
        world.set(sx, sy, sz, MaterialId.Empty);
      }
    }
    buggy.step({ throttle: 0, brake: 0, steer: 0.5 });
    expect(fl.grounded).toBe(true);
    expect(fl.y - fl.radius).toBeLessThan(3);
    expectValidPose(buggy);
  });

  it("reads tire grip and liquid non-support directly from MaterialSpec for custom materials", () => {
    const lowGripSolid = 11 as MaterialId;
    const highGripSolid = 12 as MaterialId;
    const customLiquid = 13 as MaterialId;
    const registry = MATERIALS as Record<number, MaterialSpec>;
    registry[lowGripSolid] = {
      ...MATERIALS[MaterialId.Stone],
      id: lowGripSolid,
      key: "ice",
      label: "Ice",
      tireGrip: 0.25,
    };
    registry[highGripSolid] = {
      ...MATERIALS[MaterialId.Stone],
      id: highGripSolid,
      key: "asphalt",
      label: "Asphalt",
      tireGrip: 0.95,
    };
    registry[customLiquid] = {
      ...MATERIALS[MaterialId.Water],
      id: customLiquid,
      key: "oil",
      label: "Oil",
      tireGrip: 0,
    };

    try {
      const lowGripBuggy = new Buggy(flatWorld(lowGripSolid), START);
      const highGripBuggy = new Buggy(flatWorld(highGripSolid), START);
      drive(lowGripBuggy, FORWARD, 45);
      drive(highGripBuggy, FORWARD, 45);
      expect(highGripBuggy.chassis.x).toBeGreaterThan(lowGripBuggy.chassis.x + 5);

      // Tires ignore custom liquid voxels just like Water and rest on the solid layer beneath.
      const submergedWorld = flatWorld(highGripSolid);
      fillBox(
        submergedWorld,
        0,
        submergedWorld.width - 1,
        1,
        1,
        0,
        submergedWorld.depth - 1,
        customLiquid,
      );
      const wadingBuggy = new Buggy(submergedWorld, START);
      for (const wheel of wadingBuggy.wheels) {
        expect(wheel.grounded).toBe(true);
        expect(wheel.material).toBe(highGripSolid);
        expect(wheel.y - wheel.radius).toBeCloseTo(1, 5);
      }
    } finally {
      delete registry[lowGripSolid];
      delete registry[highGripSolid];
      delete registry[customLiquid];
    }
  });
});

describe("Buggy tire spray", () => {
  it("emits more spray on sand than grass, stays clean cruising on stone, and scuffs when braking", () => {
    function collectSpray(material: MaterialId, command: DrivingCommand, ticks: number) {
      const world = flatWorld(material);
      const beforeSnapshot = world.snapshot();
      const buggy = new Buggy(world, START);
      let spawned = 0;
      const materials = new Set<MaterialId>();

      const spyTarget = {
        nextFloat: () => world.nextFloat(),
        nextInt: (max: number) => world.nextInt(max),
        spawnDust: (
          x: number,
          y: number,
          z: number,
          vx: number,
          vy: number,
          vz: number,
          mat: MaterialId,
          shade: number,
          size: number,
          maxAge: number,
        ) => {
          spawned += 1;
          materials.add(mat);
          world.spawnDust(x, y, z, vx, vy, vz, mat, shade, size, maxAge);
        },
      };

      for (let i = 0; i < ticks; i += 1) {
        buggy.step(command);
        emitBuggyTireSpray(spyTarget, buggy, command);
      }
      expect(world.matchesSnapshot(beforeSnapshot, false)).toBe(true);
      return { world, buggy, spawned, materials };
    }

    const sand = collectSpray(MaterialId.Sand, FORWARD, 45);
    const grass = collectSpray(MaterialId.Grass, FORWARD, 45);
    const stone = collectSpray(MaterialId.Stone, FORWARD, 45);

    expect(sand.spawned).toBeGreaterThan(grass.spawned);
    expect(grass.spawned).toBeGreaterThan(0);
    expect(stone.spawned).toBe(0);
    expect(sand.materials).toEqual(new Set([MaterialId.Sand]));
    expect(grass.materials.has(MaterialId.Grass)).toBe(true);

    // Braking on stone from speed produces light stone scuff dust.
    const stoneBeforeBrake = stone.world.dustCount;
    for (let i = 0; i < 12; i += 1) {
      stone.buggy.step(BRAKE);
      emitBuggyTireSpray(stone.world, stone.buggy, BRAKE);
    }
    expect(stone.world.dustCount).toBeGreaterThan(stoneBeforeBrake);
    expect(stone.world.dust.material[0]).toBe(MaterialId.Stone);
  });

  it("emits nothing at rest or in air and replays deterministically", () => {
    const worldA = flatWorld(MaterialId.Sand);
    const worldB = flatWorld(MaterialId.Sand);
    const a = new Buggy(worldA, START);
    const b = new Buggy(worldB, START);

    emitBuggyTireSpray(worldA, a, IDLE);
    expect(worldA.dustCount).toBe(0);

    // Airborne over empty world emits nothing even under throttle.
    const empty = new VoxelWorld(64, 16, 64, 0x517cc1b7, 16);
    const falling = new Buggy(empty, START);
    falling.step(FORWARD);
    emitBuggyTireSpray(empty, falling, FORWARD);
    expect(empty.dustCount).toBe(0);

    for (let i = 0; i < 20; i += 1) {
      worldA.step();
      a.step(FORWARD);
      emitBuggyTireSpray(worldA, a, FORWARD);

      worldB.step();
      b.step(FORWARD);
      emitBuggyTireSpray(worldB, b, FORWARD);
    }
    expect(worldA.dustCount).toBeGreaterThan(0);
    expect(worldA.dustCount).toBe(worldB.dustCount);
    expect(worldA.dust.x.slice(0, worldA.dustCount)).toEqual(
      worldB.dust.x.slice(0, worldB.dustCount),
    );
    expect(worldA.dust.material.slice(0, worldA.dustCount)).toEqual(
      worldB.dust.material.slice(0, worldB.dustCount),
    );
  });
});

describe("Buggy deep self-dug rut trapping", () => {
  function resetCourseRun(world: VoxelWorld, hp = 240, friction = 0.4) {
    const layout = world.seedDrivingCourse();
    const buggy = new Buggy(world, layout.start);
    buggy.tuning.set("horsepower", hp);
    buggy.tuning.set("friction", friction);
    const tracks = new WheelTracks(world);
    return { world, layout, buggy, tracks };
  }

  function stepCoupled(
    run: ReturnType<typeof resetCourseRun>,
    command: DrivingCommand,
    ticks: number,
  ): void {
    for (let i = 0; i < ticks; i += 1) {
      run.world.step(1 / 60);
      run.buggy.step(command, 1 / 60, run.tracks.onRoll);
    }
  }

  function rockInPlace(run: ReturnType<typeof resetCourseRun>, cycles: number): void {
    for (let c = 0; c < cycles; c += 1) {
      stepCoupled(run, FORWARD, 15);
      stepCoupled(run, REVERSE, 15);
    }
    stepCoupled(run, BRAKE, 30);
  }

  it("traps the buggy in deep self-dug ruts while keeping shallow tracks drivable and freeing it once trapping terrain is removed", () => {
    const world = new VoxelWorld(
      DEFAULT_DRIVING_COURSE_WIDTH,
      DEFAULT_DRIVING_COURSE_HEIGHT,
      DEFAULT_DRIVING_COURSE_DEPTH,
      0x517cc1b7,
      DEFAULT_DRIVING_COURSE_CHUNK_SIZE,
    );

    // Fresh-ground control over 3 seconds (180 fixed ticks at 60 Hz).
    const fresh = resetCourseRun(world);
    stepCoupled(fresh, FORWARD, 180);
    const freshTravel = fresh.buggy.chassis.x - fresh.layout.start.x;
    expect(freshTravel).toBeGreaterThan(80);

    // Shallow tracks (2 rocking cycles) remain practical and drivable with the same controls.
    const shallow = resetCourseRun(world);
    rockInPlace(shallow, 2);
    const shallowStartX = shallow.buggy.chassis.x;
    stepCoupled(shallow, FORWARD, 180);
    const shallowTravel = shallow.buggy.chassis.x - shallowStartX;
    expect(shallowTravel).toBeGreaterThan(50);

    // Progressive digging across 20 rocking cycles deepens ruts until the buggy bogs in bounds.
    const trapped = resetCourseRun(world);
    const nominalTopY = trapped.layout.corridor.surfaceY + 1;
    const meanWheelDepth = () =>
      trapped.buggy.wheels.reduce((sum, w) => sum + (nominalTopY - w.contact.contactY), 0) / 4;

    rockInPlace(trapped, 2);
    const depthAfter2 = meanWheelDepth();
    rockInPlace(trapped, 3);
    const depthAfter5 = meanWheelDepth();
    rockInPlace(trapped, 15);
    const depthAfter20 = meanWheelDepth();

    expect(depthAfter2).toBeGreaterThan(0.5);
    expect(depthAfter5).toBeGreaterThan(depthAfter2 + 1.5);
    expect(depthAfter20).toBeGreaterThan(depthAfter5 + 0.5);
    expect(depthAfter20).toBeGreaterThan(5.5);

    // Sustained forward power over 3 seconds (180 ticks) yields negligible progress with strong wheel effort.
    const trappedStartX = trapped.buggy.chassis.x;
    const rollBefore = trapped.buggy.wheels.map((w) => w.roll);
    let maxRpm = 0;
    let maxTorque = 0;
    let maxPower = 0;
    let maxBellyLoad = 0;
    const wheelSlipSums = [0, 0, 0, 0];
    let slipSampleTicks = 0;

    for (let tick = 0; tick < 180; tick += 1) {
      trapped.world.step(1 / 60);
      trapped.buggy.step(FORWARD, 1 / 60, trapped.tracks.onRoll);
      expectValidPose(trapped.buggy);
      expect(trapped.buggy.chassis.y).toBeGreaterThan(20);
      expect(Number.isFinite(trapped.buggy.drivetrain.rpm)).toBe(true);
      expect(Number.isFinite(trapped.buggy.drivetrain.torque)).toBe(true);
      expect(Number.isFinite(trapped.buggy.suspension.bellyLoad)).toBe(true);
      maxRpm = Math.max(maxRpm, trapped.buggy.drivetrain.rpm);
      maxTorque = Math.max(maxTorque, trapped.buggy.drivetrain.torque);
      maxPower = Math.max(maxPower, trapped.buggy.drivetrain.power);
      maxBellyLoad = Math.max(maxBellyLoad, trapped.buggy.suspension.bellyLoad);
      if (tick >= 30) {
        slipSampleTicks += 1;
        for (let w = 0; w < trapped.buggy.wheels.length; w += 1) {
          wheelSlipSums[w] = (wheelSlipSums[w] ?? 0) + (trapped.buggy.wheels[w]?.slip ?? 0);
        }
      }
    }

    const trappedTravel = trapped.buggy.chassis.x - trappedStartX;
    const minRollDelta = Math.min(
      ...trapped.buggy.wheels.map((w, i) => w.roll - (rollBefore[i] ?? 0)),
    );
    const minMeanWheelSlip = Math.min(...wheelSlipSums) / Math.max(1, slipSampleTicks);
    expect(Math.abs(trappedTravel)).toBeLessThan(1);
    expect(freshTravel).toBeGreaterThan(Math.abs(trappedTravel) * 50);
    expect(minRollDelta).toBeGreaterThan(8);
    expect(minMeanWheelSlip).toBeGreaterThan(2);
    expect(maxRpm).toBeGreaterThan(5000);
    expect(maxTorque).toBeGreaterThan(0);
    expect(maxPower).toBeGreaterThan(0);
    expect(maxBellyLoad).toBeGreaterThan(0.2);

    // Continued sustained demand (reverse) stays trapped and finite.
    const reverseStartX = trapped.buggy.chassis.x;
    stepCoupled(trapped, REVERSE, 90);
    expect(Math.abs(trapped.buggy.chassis.x - reverseStartX)).toBeLessThan(1);
    expectValidPose(trapped.buggy);

    // Removing the trapping terrain (rut walls and center ridge) frees the exact same buggy immediately.
    const rutFloorY =
      Math.floor(Math.min(...trapped.buggy.wheels.map((w) => w.contact.contactY))) - 1;
    const startCenterZ = Math.floor(trapped.layout.start.z);
    for (let z = startCenterZ - 36; z <= startCenterZ + 36; z += 1) {
      for (let x = 20; x <= 260; x += 1) {
        for (let y = rutFloorY + 1; y < trapped.world.height; y += 1) {
          if (trapped.world.get(x, y, z) !== MaterialId.Empty) {
            trapped.world.set(x, y, z, MaterialId.Empty);
          }
        }
      }
    }
    const clearedStartX = trapped.buggy.chassis.x;
    stepCoupled(trapped, FORWARD, 180);
    expect(trapped.buggy.chassis.x - clearedStartX).toBeGreaterThan(80);
    expectValidPose(trapped.buggy);

    // Determinism: replaying the full excavation-to-stuck sequence reproduces identical state.
    const replayA = resetCourseRun(world);
    rockInPlace(replayA, 15);
    stepCoupled(replayA, FORWARD, 60);
    const snapshotA = {
      speed: replayA.buggy.speed,
      chassis: { ...replayA.buggy.chassis },
      rolls: replayA.buggy.wheels.map((w) => w.roll),
      contactYs: replayA.buggy.wheels.map((w) => w.contact.contactY),
    };
    const replayB = resetCourseRun(world);
    rockInPlace(replayB, 15);
    stepCoupled(replayB, FORWARD, 60);
    expect(replayB.buggy.speed).toBe(snapshotA.speed);
    expect(replayB.buggy.chassis).toStrictEqual(snapshotA.chassis);
    expect(replayB.buggy.wheels.map((w) => w.roll)).toStrictEqual(snapshotA.rolls);
    expect(replayB.buggy.wheels.map((w) => w.contact.contactY)).toStrictEqual(snapshotA.contactYs);
  }, 30_000);

  it("unloads tires when high-centered on a center ridge, recovers immediately on flat ground, and stays finite under extreme tuning", () => {
    const world = flatWorld(MaterialId.Stone, 220, 24, 160);
    fillBox(world, 0, world.width - 1, 1, 11, 0, world.depth - 1, MaterialId.Earth);
    // Cut two 7-voxel deep wheel channels leaving an intact center crown under the belly.
    const probe = new Buggy(world, { x: 80.5, y: 12, z: 80, heading: 0 });
    const leftZ = Math.floor(probe.wheels[0].z);
    const rightZ = Math.floor(probe.wheels[1].z);
    fillBox(world, 40, 120, 5, 11, leftZ - 4, leftZ + 4, MaterialId.Empty);
    fillBox(world, 40, 120, 5, 11, rightZ - 4, rightZ + 4, MaterialId.Empty);

    const buggy = new Buggy(world, { x: 80.5, y: 12, z: 80, heading: 0 });
    drive(buggy, IDLE, 30);
    expect(buggy.underbodyContact).toBe(1);
    expect(buggy.suspension.bellyLoad).toBeGreaterThan(0.5);
    expect(buggy.wheels.every((w) => w.load < 0.6)).toBe(true);

    // Under extreme stiffness/damping and coarse ticks while bellied out, state remains finite.
    buggy.tuning.set("stiffness", 2);
    buggy.tuning.set("damping", 0.2);
    for (let i = 0; i < 40; i += 1) {
      buggy.step(FORWARD, 0.25);
      expectValidPose(buggy);
      expect(Number.isFinite(buggy.suspension.bellyLoad)).toBe(true);
    }

    // Lowering the center ridge down to the channel floor immediately removes belly support.
    fillBox(world, 0, world.width - 1, 5, 11, 0, world.depth - 1, MaterialId.Empty);
    drive(buggy, IDLE, 60);
    expect(buggy.underbodyContact).toBe(0);
    expect(buggy.suspension.bellyLoad).toBe(0);
    expect(buggy.wheels.every((w) => w.load > 0.85)).toBe(true);
    const beforeX = buggy.chassis.x;
    drive(buggy, FORWARD, 60);
    expect(buggy.chassis.x - beforeX).toBeGreaterThan(20);
  });

  it("digs through a stratified Sand bed under repeated wheelspin until bogging in bounds", () => {
    const world = new VoxelWorld(220, 32, 140, 0x517cc1b7, 16);
    const surfaceY = 13;
    for (let z = 0; z < world.depth; z += 1) {
      for (let x = 0; x < world.width; x += 1) {
        for (let y = 0; y <= surfaceY; y += 1) {
          const mat =
            y >= 10
              ? MaterialId.Sand
              : y >= 7
                ? MaterialId.Earth
                : y >= 3
                  ? MaterialId.Clay
                  : MaterialId.Stone;
          world.set(x, y, z, mat);
        }
      }
    }
    for (let i = 0; i < 60 && world.activeChunkCount > 0; i += 1) {
      world.step(1 / 60);
    }

    const total = world.activeParticles + world.exitedDebrisVoxelCount;
    const sandStart = { x: 100.5, y: surfaceY + 1, z: 70, heading: 0 };
    const buggy = new Buggy(world, sandStart);
    buggy.tuning.set("horsepower", 240);
    buggy.tuning.set("friction", 0.4);
    const tracks = new WheelTracks(world);
    const run = { world, layout: null as never, buggy, tracks };

    const meanWheelDepth = () =>
      buggy.wheels.reduce((sum, w) => sum + (surfaceY + 1 - w.contact.contactY), 0) / 4;

    let depth10 = 0;
    for (let c = 1; c <= 40; c += 1) {
      stepCoupled(run, FORWARD, 15);
      stepCoupled(run, REVERSE, 15);
      if (c === 10) {
        depth10 = meanWheelDepth();
      }
    }
    stepCoupled(run, BRAKE, 30);
    const depth40 = meanWheelDepth();

    expect(depth10).toBeGreaterThan(2);
    expect(depth40).toBeGreaterThan(depth10 + 2);
    expect(depth40).toBeGreaterThan(5.5);
    expect(
      buggy.wheels.some((w) => w.material === MaterialId.Earth || w.material === MaterialId.Clay),
    ).toBe(true);

    const stuckStartX = buggy.chassis.x;
    const rollBefore = buggy.wheels.map((w) => w.roll);
    for (let i = 0; i < 180; i += 1) {
      world.step(1 / 60);
      buggy.step(FORWARD, 1 / 60, tracks.onRoll);
      expectValidPose(buggy);
    }

    const minRollDelta = Math.min(...buggy.wheels.map((w, i) => w.roll - (rollBefore[i] ?? 0)));
    expect(Math.abs(buggy.chassis.x - stuckStartX)).toBeLessThan(1);
    expect(minRollDelta).toBeGreaterThan(8);
    expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
      total,
    );
  });

  it("gives PackedSnow stronger braking traction than loose Snow and makes Ice markedly more slippery", () => {
    function brakeDistance(surface: MaterialId): number {
      const world = new VoxelWorld(240, 32, 96, 88);
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          world.fillColumnRange(x, z, 0, 8, surface);
        }
      }
      const buggy = new Buggy(world, { x: 40.5, y: 8, z: 48, heading: 0 });
      buggy.speed = 60;
      const startX = buggy.chassis.x;
      for (let i = 0; i < 240 && buggy.speed > 0; i += 1) {
        buggy.step(BRAKE, 1 / 60);
      }
      return buggy.chassis.x - startX;
    }

    const packedDist = brakeDistance(MaterialId.PackedSnow);
    const snowDist = brakeDistance(MaterialId.Snow);
    const iceDist = brakeDistance(MaterialId.Ice);

    expect(packedDist).toBeLessThan(snowDist);
    expect(snowDist).toBeLessThan(iceDist);
    expect(iceDist).toBeGreaterThan(packedDist * 2);
  });

  it("slows believably without dead-stopping when the underbody grazes a ridge or climbs a smooth berm", () => {
    // 1. Grazing a 7-voxel center Grass ridge at speed shaves through without slamming to zero speed,
    //    while an identical Stone ridge creates noticeably stronger scraping drag.
    const runRidgeGraze = (mat: MaterialId) => {
      const world = new VoxelWorld(300, 32, 160, 42, 16);
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          world.fillColumnRange(x, z, 0, 8, mat);
        }
      }
      for (let x = 115; x <= 165; x += 1) {
        const t = x < 125 ? (x - 114) / 11 : x > 155 ? (166 - x) / 11 : 1;
        const h = Math.round(7 * t);
        for (let z = 72; z <= 88; z += 1) {
          world.fillColumnRange(x, z, 8, 8 + h, mat);
        }
      }
      const buggy = new Buggy(world, { x: 70.5, y: 8, z: 80.5, heading: 0 });
      const tracks = new WheelTracks(world);
      buggy.speed = 50;
      let minSpeed = 50;
      let maxDrop = 0;
      let prevSpeed = 50;
      for (let tick = 0; tick < 120; tick += 1) {
        world.step(1 / 60);
        buggy.step({ throttle: 0.25, brake: 0, steer: 0 }, 1 / 60, tracks.onRoll);
        minSpeed = Math.min(minSpeed, buggy.speed);
        maxDrop = Math.max(maxDrop, prevSpeed - buggy.speed);
        prevSpeed = buggy.speed;
      }
      return { endX: buggy.chassis.x, minSpeed, maxDrop };
    };

    const grassGraze = runRidgeGraze(MaterialId.Grass);
    const stoneGraze = runRidgeGraze(MaterialId.Stone);
    expect(grassGraze.endX).toBeGreaterThan(180);
    expect(grassGraze.minSpeed).toBeGreaterThan(35);
    expect(grassGraze.maxDrop).toBeLessThan(8);
    expect(stoneGraze.minSpeed).toBeGreaterThan(15);
    expect(stoneGraze.minSpeed).toBeLessThan(grassGraze.minSpeed);

    // 2. Coasting over a smooth 9-voxel berm (~39° slope) never triggers an instant wall-stop.
    const bermWorld = new VoxelWorld(300, 32, 160, 42, 16);
    for (let z = 0; z < bermWorld.depth; z += 1) {
      for (let x = 0; x < bermWorld.width; x += 1) {
        bermWorld.fillColumnRange(x, z, 0, 8, MaterialId.Grass);
      }
    }
    for (let x = 120; x <= 140; x += 1) {
      const h = x <= 130 ? Math.round(((x - 119) / 11) * 9) : Math.round(((141 - x) / 10) * 9);
      for (let z = 0; z < bermWorld.depth; z += 1) {
        bermWorld.fillColumnRange(x, z, 8, 8 + h, MaterialId.Grass);
      }
    }
    const bermBuggy = new Buggy(bermWorld, { x: 80.5, y: 8, z: 80.5, heading: 0 });
    const bermTracks = new WheelTracks(bermWorld);
    bermBuggy.speed = 35;
    let prevBermSpeed = 35;
    let maxBermDrop = 0;
    for (let tick = 0; tick < 180; tick += 1) {
      bermWorld.step(1 / 60);
      bermBuggy.step(IDLE, 1 / 60, bermTracks.onRoll);
      maxBermDrop = Math.max(maxBermDrop, prevBermSpeed - bermBuggy.speed);
      prevBermSpeed = bermBuggy.speed;
    }
    expect(maxBermDrop).toBeLessThan(8);
    expect(bermBuggy.chassis.x).toBeGreaterThan(145);
  });

  it("keeps wheel hubs smooth without vertical chatter or grounded flicker while sinking and driving across loose Sand", () => {
    const runSandDrive = (throttle: number, steer: number) => {
      const world = new VoxelWorld(512, 40, 180, 42, 32);
      const surfaceY = 18;
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          world.fillColumnRange(x, z, 0, surfaceY - 5, MaterialId.Earth);
          world.fillColumnRange(x, z, surfaceY - 5, surfaceY + 1, MaterialId.Sand);
        }
      }
      const start = { x: 80.5, y: surfaceY + 1, z: 90.5, heading: 0 };
      const buggy = new Buggy(world, start);
      const tracks = new WheelTracks(world);

      const prevY = buggy.wheels.map((w) => w.y);
      const prevDy = [0, 0, 0, 0];
      let maxAbsDy = 0;
      let bigSignReversals = 0;
      let groundedFlips = 0;
      let maxSink = 0;
      const prevGrounded = buggy.wheels.map((w) => w.grounded);

      for (let tick = 0; tick < 160; tick += 1) {
        world.step(1 / 60);
        buggy.step({ throttle, brake: 0, steer }, 1 / 60, tracks.onRoll);
        if (tick > 10) {
          for (let i = 0; i < buggy.wheels.length; i += 1) {
            const wheel = buggy.wheels[i];
            if (!wheel) continue;
            const dy = wheel.y - (prevY[i] ?? wheel.y);
            const absDy = Math.abs(dy);
            if (absDy > maxAbsDy) maxAbsDy = absDy;
            if (
              tick > 11 &&
              dy * (prevDy[i] ?? 0) < 0 &&
              Math.min(absDy, Math.abs(prevDy[i] ?? 0)) > 0.25
            ) {
              bigSignReversals += 1;
            }
            if (wheel.grounded !== prevGrounded[i]) {
              groundedFlips += 1;
            }
            const sink = surfaceY + 1 - wheel.contact.contactY;
            if (sink > maxSink) maxSink = sink;
            prevDy[i] = dy;
          }
        }
        for (let i = 0; i < buggy.wheels.length; i += 1) {
          const wheel = buggy.wheels[i];
          if (!wheel) continue;
          prevY[i] = wheel.y;
          prevGrounded[i] = wheel.grounded;
        }
      }
      return {
        maxAbsDy,
        bigSignReversals,
        groundedFlips,
        maxSink,
        finalY: buggy.wheels.map((w) => w.y),
      };
    };

    const straight = runSandDrive(0.65, 0);
    const replay = runSandDrive(0.65, 0);
    const turning = runSandDrive(0.55, 0.35);

    // Smooth vertical hub tracking with zero >0.25-voxel sign-reversal jitter and zero grounded flicker.
    expect(straight.maxAbsDy).toBeLessThan(0.5);
    expect(straight.bigSignReversals).toBe(0);
    expect(straight.groundedFlips).toBe(0);
    expect(straight.maxSink).toBeGreaterThan(2.0);
    expect(replay.finalY).toStrictEqual(straight.finalY);

    expect(turning.maxAbsDy).toBeLessThan(0.5);
    expect(turning.bigSignReversals).toBe(0);
    expect(turning.groundedFlips).toBe(0);
    expect(turning.maxSink).toBeGreaterThan(2.0);
  });

  it("escapes a tiny soft dirt crest at the rear axle and narrow belly ridge instead of getting high-centered, while hard Stone still resists", () => {
    // 1. Pitched-up buggy with rear wheels in a dip behind a thin 3-voxel Grass/Earth crest
    //    sticking up at the rear axle & rear tire face (matching real uneven terrain snagging).
    const runRearAxleCrestEscape = (crestMat: MaterialId) => {
      const world = new VoxelWorld(240, 32, 140, 909, 16);
      // Base trough floor at y = 6 (surfaceTop = 7), gentle mound ahead for the front axle (y = 10..11).
      for (let z = 0; z < world.depth; z += 1) {
        for (let x = 0; x < world.width; x += 1) {
          let topY = 6;
          if (x >= 96 && x <= 145) {
            const u = (x - 96) / 49;
            topY = 6 + Math.round(Math.sin(u * Math.PI) * 4);
          }
          for (let y = 0; y <= topY; y += 1) {
            world.set(x, y, z, y === topY ? MaterialId.Sand : MaterialId.Earth);
          }
        }
      }
      // Build a narrow 3-voxel-thick dirt crest right ahead of the rear axle/tires (x = 74..76)
      // rising 7 voxels above the rear trough floor (above BUGGY_MAX_CLIMB_STEP = 5).
      const crestXMin = 74;
      const crestXMax = 76;
      const crestTopY = 13;
      const crestZMin = 52;
      const crestZMax = 88;
      for (let z = crestZMin; z <= crestZMax; z += 1) {
        for (let x = crestXMin; x <= crestXMax; x += 1) {
          for (let y = 7; y <= crestTopY; y += 1) {
            world.set(x, y, z, y >= crestTopY - 1 ? crestMat : MaterialId.Earth);
          }
        }
      }
      // Settle loose sand bed briefly before spawning.
      for (let i = 0; i < 60 && world.activeChunkCount > 0; i += 1) {
        world.step(1 / 60);
      }

      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      // Rear axle at x ≈ 65, front axle at x ≈ 115 (sitting on the mound), crest at x = 74..76.
      const buggy = new Buggy(world, { x: 90.5, y: 11, z: 70.5, heading: 0 });
      const tracks = new WheelTracks(world);
      const startX = buggy.chassis.x;

      let crestInitialVoxels = 0;
      for (let z = crestZMin; z <= crestZMax; z += 1) {
        for (let x = crestXMin; x <= crestXMax; x += 1) {
          crestInitialVoxels += Math.max(0, world.getSurfaceY(x, z) - 6);
        }
      }

      for (let tick = 0; tick < 180; tick += 1) {
        world.step(1 / 60);
        buggy.step(FORWARD, 1 / 60, tracks.onRoll);
        expectValidPose(buggy);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }

      let crestRemainingVoxels = 0;
      for (let z = crestZMin; z <= crestZMax; z += 1) {
        for (let x = crestXMin; x <= crestXMax; x += 1) {
          crestRemainingVoxels += Math.max(0, world.getSurfaceY(x, z) - 6);
        }
      }

      return {
        world,
        travel: buggy.chassis.x - startX,
        finalChassis: { ...buggy.chassis },
        crushedVoxels: crestInitialVoxels - crestRemainingVoxels,
      };
    };

    const grassA = runRearAxleCrestEscape(MaterialId.Grass);
    const grassB = runRearAxleCrestEscape(MaterialId.Grass);
    expect(grassA.travel).toBeGreaterThan(35);
    expect(grassA.crushedVoxels).toBeGreaterThan(15);
    expect(grassA.finalChassis).toStrictEqual(grassB.finalChassis);
    expect(grassA.world.matchesWorld(grassB.world, true)).toBe(true);

    // 2. Narrow 3-voxel-wide center spine under the belly: soft Grass fails in bearing shear
    //    instead of upholding the buggy, whereas solid Stone resists and carries higher belly load.
    const runNarrowSpine = (spineMat: MaterialId) => {
      const world = flatWorld(MaterialId.Stone, 220, 24, 140);
      fillBox(world, 0, world.width - 1, 1, 5, 0, world.depth - 1, MaterialId.Earth);
      // Narrow 3-voxel-wide spine along the centerline (hits only nr = 0 -> underbodyContact ≈ 0.33).
      fillBox(world, 55, 115, 6, 12, 69, 71, spineMat);
      const buggy = new Buggy(world, { x: 80.5, y: 12, z: 70.5, heading: 0 });
      const tracks = new WheelTracks(world);
      const total = world.activeParticles + world.exitedDebrisVoxelCount;
      let peakBellyLoad = 0;
      for (let tick = 0; tick < 45; tick += 1) {
        world.step(1 / 60);
        buggy.step(IDLE, 1 / 60, tracks.onRoll);
        peakBellyLoad = Math.max(peakBellyLoad, buggy.suspension.bellyLoad);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      const startX = buggy.chassis.x;
      for (let tick = 0; tick < 120; tick += 1) {
        world.step(1 / 60);
        buggy.step(FORWARD, 1 / 60, tracks.onRoll);
        expect(world.gridParticles + world.airborneVoxelCount + world.exitedDebrisVoxelCount).toBe(
          total,
        );
      }
      return {
        peakBellyLoad,
        travel: buggy.chassis.x - startX,
        stoneIntact: world.get(80, 12, 70) === MaterialId.Stone,
      };
    };

    const softSpine = runNarrowSpine(MaterialId.Grass);
    const stoneSpine = runNarrowSpine(MaterialId.Stone);
    expect(softSpine.peakBellyLoad).toBeLessThan(0.35);
    expect(softSpine.travel).toBeGreaterThan(40);
    expect(stoneSpine.peakBellyLoad).toBeGreaterThan(softSpine.peakBellyLoad + 0.15);
    expect(stoneSpine.stoneIntact).toBe(true);
  });
});
