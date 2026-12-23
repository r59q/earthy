import { describe, expect, it } from "vitest";
import type { Buggy } from "./buggy.ts";
import { computeCraterMapLayout } from "./craterMap.ts";
import { CraterObjectiveTracker } from "./craterObjective.ts";

function fakeVehicle(x: number, y: number, z: number): Buggy {
  return { chassis: { x, y, z } } as unknown as Buggy;
}

describe("CraterObjectiveTracker", () => {
  it("tracks each machine entering/leaving the roadside Collection Point and completes when all 3 arrive", () => {
    const layout = computeCraterMapLayout(512, 160, 512, 42);
    const zone = layout.collectionZone;
    const tracker = new CraterObjectiveTracker(zone);

    const buggy = fakeVehicle(
      layout.parking.buggy.x,
      layout.parking.buggy.y + 12,
      layout.parking.buggy.z,
    );
    const skidsteer = fakeVehicle(
      layout.parking.skidsteer.x,
      layout.parking.skidsteer.y + 12,
      layout.parking.skidsteer.z,
    );
    const excavator = fakeVehicle(
      layout.parking.excavator.x,
      layout.parking.excavator.y + 12,
      layout.parking.excavator.z,
    );
    const vehicles = { buggy, skidsteer, excavator };

    expect(
      tracker.step(
        vehicles,
        { x: layout.craterCenterX, y: layout.floorSurfaceY + 1, z: layout.craterCenterZ },
        1,
      ),
    ).toBe(false);
    const initial = tracker.getSnapshot();
    expect(initial.collectedCount).toBe(0);
    expect(initial.completed).toBe(false);
    expect(initial.elapsedSeconds).toBeCloseTo(1, 5);
    expect(initial.distanceMeters).toBeGreaterThan(5);
    expect(initial.elevationDeltaMeters).toBeGreaterThan(1.5);

    // Being inside the XZ footprint but deep underground below the pad must NOT count.
    buggy.chassis.x = zone.centerX;
    buggy.chassis.z = zone.centerZ;
    buggy.chassis.y = zone.groundY - 30;
    expect(tracker.step(vehicles, buggy.chassis, 0.5)).toBe(false);
    expect(tracker.collectedCount).toBe(0);

    // Raising the buggy onto the paved Collection Point counts as 1/3.
    buggy.chassis.y = zone.groundY + 14;
    expect(tracker.step(vehicles, buggy.chassis, 0.5)).toBe(true);
    expect(tracker.collectedCount).toBe(1);
    expect(tracker.isVehicleCollected("buggy")).toBe(true);
    expect(tracker.completed).toBe(false);

    // Bringing the skid-steer and excavator onto the pad completes the mission and freezes elapsed time.
    skidsteer.chassis.x = zone.centerX - 10;
    skidsteer.chassis.z = zone.centerZ - 25;
    skidsteer.chassis.y = zone.groundY + 12;
    excavator.chassis.x = zone.centerX + 10;
    excavator.chassis.z = zone.centerZ + 25;
    excavator.chassis.y = zone.groundY + 13;

    expect(tracker.step(vehicles, excavator.chassis, 2.0)).toBe(true);
    const done = tracker.getSnapshot();
    expect(done.collectedCount).toBe(3);
    expect(done.completed).toBe(true);
    expect(done.elapsedSeconds).toBeCloseTo(4.0, 5);

    // Timer remains frozen after completion.
    tracker.step(vehicles, excavator.chassis, 5.0);
    expect(tracker.elapsedSeconds).toBeCloseTo(4.0, 5);
  });
});
