import type { Buggy } from "./buggy.ts";
import { type CraterCollectionZone, isInsideCollectionZoneFootprint } from "./craterMap.ts";
import { DRIVE_VEHICLE_IDS, type DriveVehicleId } from "./vehicleParking.ts";
import { VOXELS_PER_METER } from "./voxelCourse.ts";

export interface CraterObjectiveVehicles {
  readonly buggy: Buggy;
  readonly skidsteer: Buggy;
  readonly excavator: Buggy;
}

export interface CraterObjectiveFocusPoint {
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface CraterObjectiveState {
  readonly collected: Readonly<Record<DriveVehicleId, boolean>>;
  readonly collectedCount: number;
  readonly totalCount: number;
  readonly completed: boolean;
  readonly elapsedSeconds: number;
  /** Horizontal distance in meters from the active player/vehicle to the collection zone center. */
  readonly distanceMeters: number;
  /** Vertical elevation gain in meters needed to reach the collection pad (`+` means climb up). */
  readonly elevationDeltaMeters: number;
}

/**
 * Maximum vertical tolerance below `zone.groundY` for a vehicle's chassis center to count as
 * resting inside the roadside Collection Point (vehicle chassis sits ~12–20 vx above ground).
 */
const MIN_CHASSIS_BELOW_PAD = 4;
/** Generous upper ceiling so bouncing or high suspension on the pad still counts cleanly. */
const MAX_CHASSIS_ABOVE_PAD = 96;

/**
 * Deterministic, DOM-free mission objective tracker for the Crater Escape map.
 * Checks each machine's live 3D position against the roadside Collection Point pad every tick,
 * tracks elapsed mission time (freezing on completion), and reports distance/elevation guidance.
 */
export class CraterObjectiveTracker {
  readonly zone: CraterCollectionZone;

  private readonly collectedMap: Record<DriveVehicleId, boolean> = {
    buggy: false,
    skidsteer: false,
    excavator: false,
  };
  private collectedCountValue = 0;
  private completedValue = false;
  private elapsedSecondsValue = 0;
  private distanceMetersValue = 0;
  private elevationDeltaMetersValue = 0;

  constructor(zone: CraterCollectionZone) {
    this.zone = zone;
  }

  get collectedCount(): number {
    return this.collectedCountValue;
  }

  get completed(): boolean {
    return this.completedValue;
  }

  get elapsedSeconds(): number {
    return this.elapsedSecondsValue;
  }

  isVehicleCollected(id: DriveVehicleId): boolean {
    return this.collectedMap[id];
  }

  /**
   * Advance objective tracking by `dtSeconds`.
   * Returns `true` whenever a machine enters or leaves the Collection Point (or completion toggles)
   * so the HUD can refresh immediately without waiting for the periodic telemetry interval.
   */
  step(
    vehicles: CraterObjectiveVehicles,
    focus: CraterObjectiveFocusPoint,
    dtSeconds: number,
  ): boolean {
    if (!this.completedValue && dtSeconds > 0) {
      this.elapsedSecondsValue += dtSeconds;
    }

    let changed = false;
    let count = 0;
    for (let i = 0; i < DRIVE_VEHICLE_IDS.length; i += 1) {
      const id = DRIVE_VEHICLE_IDS[i] as DriveVehicleId;
      const inside = this.isChassisInZone(vehicles[id].chassis);
      if (this.collectedMap[id] !== inside) {
        this.collectedMap[id] = inside;
        changed = true;
      }
      if (inside) {
        count += 1;
      }
    }

    this.collectedCountValue = count;
    const allCollected = count === DRIVE_VEHICLE_IDS.length;
    if (allCollected && !this.completedValue) {
      this.completedValue = true;
      changed = true;
    }

    const dx = this.zone.centerX - focus.x;
    const dz = this.zone.centerZ - focus.z;
    this.distanceMetersValue = Math.hypot(dx, dz) / VOXELS_PER_METER;
    this.elevationDeltaMetersValue = (this.zone.groundY - focus.y) / VOXELS_PER_METER;

    return changed;
  }

  /** Return a fresh immutable telemetry snapshot for HUD/overlay consumption. */
  getSnapshot(): CraterObjectiveState {
    return {
      collected: {
        buggy: this.collectedMap.buggy,
        skidsteer: this.collectedMap.skidsteer,
        excavator: this.collectedMap.excavator,
      },
      collectedCount: this.collectedCountValue,
      totalCount: DRIVE_VEHICLE_IDS.length,
      completed: this.completedValue,
      elapsedSeconds: this.elapsedSecondsValue,
      distanceMeters: this.distanceMetersValue,
      elevationDeltaMeters: this.elevationDeltaMetersValue,
    };
  }

  private isChassisInZone(chassis: {
    readonly x: number;
    readonly y: number;
    readonly z: number;
  }): boolean {
    if (!isInsideCollectionZoneFootprint(chassis.x, chassis.z, this.zone, 0)) {
      return false;
    }
    return (
      chassis.y >= this.zone.groundY - MIN_CHASSIS_BELOW_PAD &&
      chassis.y <= this.zone.groundY + MAX_CHASSIS_ABOVE_PAD
    );
  }
}
