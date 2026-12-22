import { describe, expect, it } from "vitest";
import { BUGGY_RIDE_HEIGHT, Buggy } from "./buggy.ts";
import { MAX_BUMP } from "./buggySuspension.ts";
import { MaterialId } from "./materials.ts";

const level = { getSurfaceY: () => 0, get: () => MaterialId.Stone };
const start = { x: 0, y: 1, z: 0, heading: 0 };
const launch = { throttle: 1, brake: 0, steer: 1 };
const brake = { throttle: 0, brake: 1, steer: 0 };

describe("buggy suspension", () => {
  it("transfers load, bends the antenna in both axes and rebounds after braking", () => {
    const buggy = new Buggy(level, start);
    const [front, , rear, inside] = buggy.wheels;
    const { antennaForward, antennaRight } = buggy.suspension;
    for (let i = 0; i < 12; i++) buggy.step(launch);
    expect(front.compression).toBeLessThan(0);
    expect(rear.compression).toBeGreaterThan(0);
    expect(rear.load).toBeGreaterThan(inside.load);
    expect(rear.flatLength).toBeGreaterThan(front.flatLength);
    expect(antennaForward.angle).toBeLessThan(0);
    expect(antennaRight.angle).toBeLessThan(0);
    for (let i = 0; i < 19; i++) buggy.step(brake);
    expect(front.compression).toBeGreaterThan(0);
    expect(antennaForward.angle).toBeGreaterThan(0);
    for (let i = 0; i < 240; i++) buggy.step(brake);
    expect(antennaForward.angle).toBeCloseTo(0, 3);
    expect(antennaRight.angle).toBeCloseTo(0, 3);
    expect(front.compression).toBeCloseTo(0, 5);
  });

  it("responds to spring rate, damping and tire pressure", () => {
    const soft = new Buggy(level, start);
    const firm = new Buggy(level, start);
    soft.tuning.set("pressure", 0.5);
    firm.tuning.set("pressure", 1.5);
    for (const buggy of [soft, firm]) buggy.step(brake);
    expect(soft.wheels[0].contact.count).toBeGreaterThan(firm.wheels[0].contact.count);

    soft.tuning.set("stiffness", 0.5);
    firm.tuning.set("stiffness", 2);
    for (const buggy of [soft, firm]) {
      for (let i = 0; i < 12; i++) buggy.step(launch);
    }
    expect(soft.chassis.pitch).toBeGreaterThan(firm.chassis.pitch);

    const rebound = (damping: number) => {
      const buggy = new Buggy(level, start);
      buggy.tuning.set("damping", damping);
      for (let i = 0; i < 12; i++) buggy.step(launch);
      for (let i = 0; i < 30; i++) buggy.step(brake);
      return Math.abs(buggy.wheels[0].compression);
    };
    expect(rebound(0.2)).toBeGreaterThan(rebound(1));
  });

  it("keeps the suspension bounded through coarse ticks and extreme inputs", () => {
    const buggy = new Buggy(level, start);
    buggy.tuning.set("stiffness", Number.MAX_VALUE);
    buggy.tuning.set("damping", Number.NaN);
    expect(buggy.tuning.stiffness).toBe(2);
    expect(buggy.tuning.damping).toBe(0.65);
    for (let i = 0; i < 100; i++) {
      buggy.step(i % 3 ? launch : brake, 0.25);
      for (const wheel of buggy.wheels) {
        expect(Math.abs(wheel.compression)).toBeLessThanOrEqual(4);
        expect(wheel.contact.contactY).toBeCloseTo(wheel.y - wheel.radius);
      }
    }
  });

  it("scales airborne fall time with gravity tuning and extends airborne wheel droop smoothly", () => {
    const dropFromAir = (gravity: number): number => {
      const buggy = new Buggy(level, { ...start, y: 20 });
      buggy.tuning.set("gravity", gravity);
      for (let tick = 1; tick <= 240; tick += 1) {
        buggy.step({ throttle: 0, brake: 0, steer: 0 });
        if (buggy.wheels.every((w) => w.grounded)) {
          return tick;
        }
      }
      return 240;
    };

    const lowG = dropFromAir(0.4);
    const normalG = dropFromAir(1);
    const highG = dropFromAir(2);
    expect(lowG).toBeGreaterThan(normalG);
    expect(normalG).toBeGreaterThan(highG);

    // Driving off a sudden drop extends airborne wheels smoothly rather than snapping instantly to -4 droop.
    const ledge = {
      getSurfaceY: (x: number) => (x < 30 ? 20 : 0),
      get: () => MaterialId.Stone,
    };
    const buggy = new Buggy(ledge, { x: 0, y: 21, z: 0, heading: 0 });
    buggy.speed = 100;
    let sawProgressiveDroop = false;
    for (let tick = 0; tick < 60; tick += 1) {
      buggy.step({ throttle: 0, brake: 0, steer: 0 });
      const front = buggy.wheels[0];
      if (!front.grounded && front.compression > -3.5) {
        sawProgressiveDroop = true;
        break;
      }
    }
    expect(sawProgressiveDroop).toBe(true);
  });

  it("stays planted during brisk cornering while allowing unconstrained rollover at extreme high-speed full lock", () => {
    // Brisk full-lock steering on Stone stays planted instead of tipping prematurely.
    const brisk = new Buggy(level, start);
    brisk.speed = 100;
    let briskMaxBank = 0;
    for (let tick = 0; tick < 120; tick += 1) {
      brisk.step({ throttle: 0.6, brake: 0, steer: 1 });
      briskMaxBank = Math.max(briskMaxBank, Math.abs(brisk.chassis.bank));
    }
    expect(briskMaxBank).toBeLessThan(Math.PI * 0.25);
    expect(brisk.wheels.every((w) => w.grounded)).toBe(true);

    // Extreme high-speed full-lock cornering on high-grip Stone still rolls freely past 90° without clamping.
    const buggy = new Buggy(level, start);
    buggy.speed = 155;
    let maxAbsBank = 0;
    for (let tick = 0; tick < 150; tick += 1) {
      buggy.step({ throttle: 1, brake: 0, steer: 1 });
      maxAbsBank = Math.max(maxAbsBank, Math.abs(buggy.chassis.bank));
    }
    expect(maxAbsBank).toBeGreaterThan(Math.PI * 0.55);
    expect(buggy.chassis.y).toBeGreaterThan(15);
    expect(Number.isFinite(buggy.chassis.bank)).toBe(true);
  });

  it("enforces hard mechanical bump stops so axles never clip into the chassis on steep slopes or hard landings", () => {
    // Steep 28° climbing slope (terrain rises much faster than the old 20 vx/s velocity bias cap).
    const steepSlope = {
      getSurfaceY: (x: number) => (x < 60 ? 0 : Math.floor((x - 60) * 0.45)),
      get: () => MaterialId.Stone,
    };
    const buggy = new Buggy(steepSlope, { x: 20, y: 1, z: 0, heading: 0 });
    buggy.speed = 150;
    let maxRawComp = 0;
    let maxLocalHubY = Number.NEGATIVE_INFINITY;
    for (let tick = 0; tick < 180; tick += 1) {
      buggy.step({ throttle: 1, brake: 0, steer: 0 });
      const { x, y, z, qx, qy, qz, qw } = buggy.chassis;
      const upX = 2 * (qx * qy - qw * qz);
      const upY = 1 - 2 * (qx * qx + qz * qz);
      const upZ = 2 * (qy * qz + qw * qx);
      const restBottom = y - BUGGY_RIDE_HEIGHT;
      for (const wheel of buggy.wheels) {
        if (!wheel.grounded) continue;
        const rawComp = wheel.contact.contactY - (restBottom + buggy.suspension.mountRise(wheel));
        maxRawComp = Math.max(maxRawComp, rawComp);
        const localHubY = (wheel.x - x) * upX + (wheel.y - y) * upY + (wheel.z - z) * upZ;
        maxLocalHubY = Math.max(maxLocalHubY, localHubY);
      }
    }
    expect(maxRawComp).toBeLessThanOrEqual(MAX_BUMP + 0.15);
    expect(maxLocalHubY).toBeLessThanOrEqual(
      -(BUGGY_RIDE_HEIGHT - (buggy.wheels[0]?.radius ?? 10)) + MAX_BUMP + 0.15,
    );

    // High drop landing onto flat Stone also keeps axles strictly at or below MAX_BUMP.
    const dropBuggy = new Buggy(level, { x: 0, y: 35, z: 0, heading: 0 });
    let maxDropComp = 0;
    for (let tick = 0; tick < 120; tick += 1) {
      dropBuggy.step({ throttle: 0, brake: 0, steer: 0 });
      const restBottom = dropBuggy.chassis.y - BUGGY_RIDE_HEIGHT;
      for (const wheel of dropBuggy.wheels) {
        if (!wheel.grounded) continue;
        const rawComp =
          wheel.contact.contactY - (restBottom + dropBuggy.suspension.mountRise(wheel));
        maxDropComp = Math.max(maxDropComp, rawComp);
      }
    }
    expect(maxDropComp).toBeLessThanOrEqual(MAX_BUMP + 0.15);
  });

  it("descends a steep downhill slope continuously without sudden barrel-roll yaw/roll spikes", () => {
    // Steep ~24° downhill slope with subtle uneven ripples across left/right tracks.
    const downhill = {
      getSurfaceY: (x: number, z: number) => {
        const slope = Math.max(0, Math.floor((x - 40) * 0.44));
        const ripple = x > 60 && x < 280 ? Math.round(Math.sin(x * 0.08 + z * 0.05)) : 0;
        return Math.max(0, slope + ripple);
      },
      get: () => MaterialId.Grass,
    };
    const buggy = new Buggy(downhill, {
      x: 320,
      y: downhill.getSurfaceY(320, 0) + 1,
      z: 0,
      heading: Math.PI,
    });
    let maxAbsBank = 0;
    let maxAngularSpeed = 0;
    for (let tick = 0; tick < 240; tick += 1) {
      buggy.step({ throttle: 1, brake: 0, steer: 0 });
      maxAbsBank = Math.max(maxAbsBank, Math.abs(buggy.chassis.bank));
      const { wx, wy, wz } = buggy.suspension;
      maxAngularSpeed = Math.max(maxAngularSpeed, Math.hypot(wx, wy, wz));
    }
    expect(maxAbsBank).toBeLessThan(Math.PI / 4);
    expect(maxAngularSpeed).toBeLessThan(2.5);
    expect(buggy.chassis.x).toBeLessThan(120);
  });

  it("arrests sideways drift and yaw spin under handbrake via friction-circle kinetic friction instead of spinning endlessly", () => {
    const earthFlat = { getSurfaceY: () => 5, get: () => MaterialId.Earth };
    const buggy = new Buggy(earthFlat, { x: 0, y: 6, z: 0, heading: 0 });
    buggy.speed = 110;

    for (let tick = 0; tick < 120; tick += 1) {
      buggy.step({ throttle: 0, brake: 0, steer: 1, handbrake: 1 });
    }

    const totalSpeed = Math.hypot(buggy.suspension.vx, buggy.suspension.vz);
    // Controlled rally tail-out slide (~40°..110°), NOT an ice-skating merry-go-round!
    expect(buggy.chassis.heading).toBeGreaterThan(0.5);
    expect(buggy.chassis.heading).toBeLessThan(2.0);
    // Locked rubber tires scrub both sideways slide and yaw spin completely to a planted stop.
    expect(totalSpeed).toBeLessThan(1.0);
    expect(Math.abs(buggy.suspension.wy)).toBeLessThan(0.05);
  });

  it("imparts zero roll or yaw torque from left/right steering while airborne and never catapults into a barrel roll on jump landings", () => {
    // 1. Pure airborne left/right steering imparts zero chassis roll or yaw impulse.
    const airBuggy = new Buggy(level, { x: 0, y: 120, z: 0, heading: 0 });
    airBuggy.speed = 130;
    for (let tick = 0; tick < 35; tick += 1) {
      airBuggy.step({ throttle: 1, brake: 0, steer: tick < 18 ? 1 : -1 });
      expect(airBuggy.wheels.every((w) => !w.grounded)).toBe(true);
      expect(Math.abs(airBuggy.chassis.bank)).toBeLessThan(1e-4);
      expect(Math.abs(airBuggy.suspension.wx)).toBeLessThan(1e-4);
      expect(Math.abs(airBuggy.suspension.wy)).toBeLessThan(1e-4);
    }

    // 2. Driving off a small lip on high-grip Stone and holding steering does not catapult upward
    //    or snap into a barrel roll when inside wheels unload/lift.
    const ramp = {
      getSurfaceY: (x: number) => (x >= 80 && x < 140 ? 5 + Math.floor(((x - 80) / 60) * 4) : 5),
      get: () => MaterialId.Stone,
    };
    const rampBuggy = new Buggy(ramp, { x: 20, y: 6, z: 0, heading: 0 });
    rampBuggy.speed = 110;
    let maxRampBank = 0;
    let maxRampVy = 0;
    for (let tick = 0; tick < 150; tick += 1) {
      const steer = rampBuggy.chassis.x >= 135 ? 1 : 0;
      rampBuggy.step({ throttle: 1, brake: 0, steer });
      maxRampBank = Math.max(maxRampBank, Math.abs(rampBuggy.chassis.bank));
      maxRampVy = Math.max(maxRampVy, rampBuggy.suspension.vy);
    }
    expect(maxRampBank).toBeLessThan((35 * Math.PI) / 180);
    expect(maxRampVy).toBeLessThan(16);

    // 3. Nose-up jump landing onto Grass at speed while holding full steering stays weighted and upright.
    const grassFlat = { getSurfaceY: () => 5, get: () => MaterialId.Grass };
    const landingBuggy = new Buggy(grassFlat, { x: 0, y: 26, z: 0, heading: 0 });
    landingBuggy.speed = 120;
    landingBuggy.chassis.pitch = (15 * Math.PI) / 180;
    landingBuggy.chassis.heading = 0.0001;
    let maxLandingBank = 0;
    let maxLandingRollRate = 0;
    for (let tick = 0; tick < 120; tick += 1) {
      landingBuggy.step({ throttle: 1, brake: 0, steer: 1 });
      maxLandingBank = Math.max(maxLandingBank, Math.abs(landingBuggy.chassis.bank));
      const rr = Math.abs(
        landingBuggy.suspension.wx * Math.cos(landingBuggy.chassis.heading) +
          landingBuggy.suspension.wz * Math.sin(landingBuggy.chassis.heading),
      );
      maxLandingRollRate = Math.max(maxLandingRollRate, rr);
    }
    expect(maxLandingBank).toBeLessThan((30 * Math.PI) / 180);
    expect(maxLandingRollRate).toBeLessThan(1.0);
  });
});
