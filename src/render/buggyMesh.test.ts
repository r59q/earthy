import * as THREE from "three";
import { describe, expect, it, vi } from "vitest";
import { Buggy } from "../sim/buggy.ts";
import { MaterialId } from "../sim/materials.ts";
import { BUGGY_PLANNING_ENVELOPE } from "../sim/voxelCourse.ts";
import { VoxelWorld } from "../sim/voxelWorld.ts";
import { BuggyMeshOverlay, type BuggyPoseSource, type BuggyWheelPose } from "./buggyMesh.ts";

interface RepresentativePoseParams {
  readonly radius: number;
  readonly wheelbase: number;
  readonly track: number;
  readonly rideHeight: number;
  readonly x?: number;
  readonly groundY?: number;
  readonly z?: number;
  readonly heading?: number;
  readonly steering?: number;
  readonly roll?: number;
  readonly pitchSlope?: number;
  readonly bankSlope?: number;
}

/**
 * Construct a representative kinematic pose obeying the same conventions as `Buggy`
 * (heading about -Y, pitch about local +Z, bank about local -X, upright world-space hubs).
 */
function createRepresentativePose(params: RepresentativePoseParams): {
  pose: BuggyPoseSource;
  groundHeights: readonly [number, number, number, number];
} {
  const x = params.x ?? 56.5;
  const groundY = params.groundY ?? 14;
  const z = params.z ?? 96;
  const heading = params.heading ?? 0;
  const steering = params.steering ?? 0;
  const roll = params.roll ?? 0;
  const pitchSlope = params.pitchSlope ?? 0;
  const bankSlope = params.bankSlope ?? 0;

  const cos = Math.cos(heading);
  const sin = Math.sin(heading);
  const halfWb = params.wheelbase * 0.5;
  const halfTrack = params.track * 0.5;
  const offsets: readonly [number, number, boolean][] = [
    [halfWb, -halfTrack, true],
    [halfWb, halfTrack, true],
    [-halfWb, -halfTrack, false],
    [-halfWb, halfTrack, false],
  ];

  const groundHeights: [number, number, number, number] = [0, 0, 0, 0];
  const wheels: BuggyWheelPose[] = offsets.map(([forward, right, isFront], index) => {
    const wheelGroundY = groundY + forward * pitchSlope + right * bankSlope;
    groundHeights[index] = wheelGroundY;
    return {
      x: x + forward * cos - right * sin,
      y: wheelGroundY + params.radius,
      z: z + forward * sin + right * cos,
      radius: params.radius,
      forward,
      right,
      steering: isFront ? steering : 0,
      roll,
    };
  });

  const avgGroundY =
    (groundHeights[0] + groundHeights[1] + groundHeights[2] + groundHeights[3]) * 0.25;
  const [fl, fr, rl, rr] = wheels as [
    BuggyWheelPose,
    BuggyWheelPose,
    BuggyWheelPose,
    BuggyWheelPose,
  ];
  const pitch = Math.atan2(fl.y + fr.y - (rl.y + rr.y), 2 * params.wheelbase);
  const bank = Math.atan2(fr.y + rr.y - (fl.y + rl.y), 2 * params.track);

  return {
    pose: {
      chassis: {
        x,
        y: avgGroundY + params.rideHeight,
        z,
        heading,
        pitch,
        bank,
      },
      wheels,
    },
    groundHeights,
  };
}

function getLinkEndpoints(axle: THREE.Mesh): [THREE.Vector3, THREE.Vector3] {
  axle.updateWorldMatrix(true, false);
  const left = new THREE.Vector3(0, 0, -0.5).applyMatrix4(axle.matrixWorld);
  const right = new THREE.Vector3(0, 0, 0.5).applyMatrix4(axle.matrixWorld);
  return [left, right];
}

function getMeshWorldMinY(mesh: THREE.Mesh): number {
  mesh.updateWorldMatrix(true, false);
  const pos = mesh.geometry.getAttribute("position");
  const v = new THREE.Vector3();
  let minY = Number.POSITIVE_INFINITY;
  for (let i = 0; i < pos.count; i += 1) {
    v.fromBufferAttribute(pos, i).applyMatrix4(mesh.matrixWorld);
    if (v.y < minY) minY = v.y;
  }
  return minY;
}

function expectVec3Close(actual: THREE.Vector3, expected: { x: number; y: number; z: number }) {
  expect(actual.x).toBeCloseTo(expected.x, 4);
  expect(actual.y).toBeCloseTo(expected.y, 4);
  expect(actual.z).toBeCloseTo(expected.z, 4);
}

describe("BuggyMeshOverlay", () => {
  it("keeps shocks and control arms pinned to each axle as the frame squats", () => {
    const world = new VoxelWorld(300, 20, 120, 0x517cc1b7, 16);
    const buggy = new Buggy(world, world.seedDrivingCourse().start);
    const overlay = new BuggyMeshOverlay(buggy);
    const lengths = overlay.links.map((link) => link.shock.scale.z);
    const angle = overlay.antenna[0]?.rotation.z ?? 0;
    for (let i = 0; i < 12; i++) buggy.step({ throttle: 1, brake: 0, steer: 0.6 });
    overlay.update();
    expect(overlay.antenna[0]?.rotation.z).toBeGreaterThan(angle);
    for (const [i, link] of overlay.links.entries()) {
      const [mount, foot] = getLinkEndpoints(link.shock);
      const [pivot, joint] = getLinkEndpoints(link.arm);
      expectVec3Close(mount, overlay.chassis.localToWorld(link.upper.clone()));
      expectVec3Close(pivot, overlay.chassis.localToWorld(link.pivot.clone()));
      expectVec3Close(foot, joint);
      const [left, right] = getLinkEndpoints(overlay.axles[i < 2 ? 0 : 1]);
      expect(
        new THREE.Line3(left, right)
          .closestPointToPoint(foot, true, new THREE.Vector3())
          .distanceTo(foot),
      ).toBeCloseTo(0);
      const change = link.shock.scale.z - (lengths[i] ?? 0);
      expect(i < 2 ? change : -change).toBeGreaterThan(0);
    }
    overlay.dispose();
  });

  it("rolls the tread through a fixed flat spot and restores unloaded tires", () => {
    const world = new VoxelWorld(300, 20, 120, 0x517cc1b7, 16);
    const buggy = new Buggy(world, world.seedDrivingCourse().start);
    const overlay = new BuggyMeshOverlay(buggy);
    const [wheel] = buggy.wheels;
    const [tire, other] = overlay.wheels;
    if (!tire || !other) throw new Error("Missing wheel");
    const position = tire.geometry.getAttribute("position");
    expect(position).not.toBe(other.geometry.getAttribute("position"));
    wheel.flatLength = 0;
    overlay.update();
    const round = position.array.slice();
    wheel.flatLength = 4;
    for (const roll of [0, Math.PI / 2, 2.4, -1.7]) {
      wheel.roll = roll;
      overlay.update();
      expect(getMeshWorldMinY(tire)).toBeCloseTo(wheel.contact.contactY, 4);
      expect(position.array.some((value, i) => value !== round[i])).toBe(true);
    }
    wheel.flatLength = 0;
    overlay.update();
    expect(position.array).toEqual(round);
    overlay.dispose();
  });

  it("applies chassis angles in local order and cambers wheels by live axle slope and suspension travel", () => {
    const world = new VoxelWorld(300, 20, 120, 0x517cc1b7, 16);
    const buggy = new Buggy(world, world.seedDrivingCourse().start);
    const overlay = new BuggyMeshOverlay(buggy);
    for (let i = 0; i < 30; i++) {
      buggy.step({ throttle: 1, steer: 0.6, brake: 0 });
    }
    const body = buggy.chassis;
    body.pitch = 0.2;
    body.bank = -0.3;
    overlay.update();
    expect(overlay.chassis.position.toArray()).toEqual([body.x, body.y, body.z]);
    const reference = new THREE.Object3D();
    reference.rotateY(-body.heading).rotateZ(body.pitch).rotateX(-body.bank);
    expect(overlay.chassis.quaternion.angleTo(reference.quaternion)).toBeCloseTo(0);

    for (const [i, wheel] of buggy.wheels.entries()) {
      const mesh = overlay.wheels[i];
      expect(mesh?.position.toArray()).toEqual([wheel.x, wheel.y, wheel.z]);
      expect(mesh?.scale.x).toBe(wheel.radius);
      const expectedCamber = -Math.sign(wheel.right) * wheel.compression * 0.022;
      reference.rotation.set(expectedCamber, -(body.heading + wheel.steering), -wheel.roll, "YXZ");
      expect(mesh?.quaternion.angleTo(reference.quaternion)).toBeCloseTo(0);
    }
    overlay.dispose();
  });

  it("unmounts all parts and frees individual and shared resources once", () => {
    const world = new VoxelWorld(300, 20, 120, 0x517cc1b7, 16);
    const overlay = new BuggyMeshOverlay(new Buggy(world, world.seedDrivingCourse().start));
    const overlayRoot = new THREE.Group();
    overlay.attach({
      overlayRoot,
      scene: new THREE.Scene(),
      camera: new THREE.PerspectiveCamera(),
    });
    expect(overlayRoot.children).toHaveLength(5);
    const tire = overlay.wheels[0]?.geometry;
    if (!tire) throw new Error("Missing wheel geometry");
    const axleGeo = overlay.axles[0].geometry;
    expect(overlay.axles[1].geometry).toBe(axleGeo);
    const disposeTire = vi.spyOn(tire, "dispose");
    const disposeAxle = vi.spyOn(axleGeo, "dispose");
    const disposeBody = vi.spyOn(overlay.chassis.geometry, "dispose");
    const disposeMaterial = vi.spyOn(overlay.chassis.material, "dispose");
    const sharedShock = overlay.links[0]?.shock.geometry;
    if (!sharedShock) throw new Error("Missing shock");
    const disposeShock = vi.spyOn(sharedShock, "dispose");
    const disposeColumn = vi.spyOn(overlay.steeringColumn.geometry, "dispose");
    const disposeTieRod = vi.spyOn(overlay.tieRod.geometry, "dispose");
    const disposeSteeringArm = vi.spyOn(overlay.steeringArms[0].geometry, "dispose");
    expect(overlay.dragLink.geometry).toBe(overlay.tieRod.geometry);
    expect(overlay.steeringArms[1].geometry).toBe(overlay.steeringArms[0].geometry);
    expect(overlay.pitmanArm.geometry).toBe(overlay.steeringArms[0].geometry);
    overlay.dispose();
    overlay.dispose();
    expect(overlayRoot.children).toHaveLength(0);
    expect(overlay.chassis.children).toHaveLength(0);
    expect(disposeTire).toHaveBeenCalledTimes(1);
    expect(disposeAxle).toHaveBeenCalledTimes(1);
    expect(disposeBody).toHaveBeenCalledTimes(1);
    expect(disposeMaterial).toHaveBeenCalledTimes(1);
    expect(disposeShock).toHaveBeenCalledTimes(1);
    expect(disposeColumn).toHaveBeenCalledTimes(1);
    expect(disposeTieRod).toHaveBeenCalledTimes(1);
    expect(disposeSteeringArm).toHaveBeenCalledTimes(1);
  });

  it("rotates the steering column around its tilted shaft axis and keeps the front steering linkage pinned to both knuckles", () => {
    const world = new VoxelWorld(300, 20, 120, 0x517cc1b7, 16);
    const buggy = new Buggy(world, world.seedDrivingCourse().start);
    const overlay = new BuggyMeshOverlay(buggy);
    try {
      const markerInChassis = () => {
        overlay.chassis.updateWorldMatrix(true, true);
        const worldPoint = new THREE.Vector3(0.22, 0.24, 0).applyMatrix4(
          overlay.steeringColumn.matrixWorld,
        );
        return overlay.chassis.worldToLocal(worldPoint);
      };
      const shaftTopInChassis = () => {
        overlay.chassis.updateWorldMatrix(true, true);
        const worldPoint = new THREE.Vector3(0, 0.24, 0).applyMatrix4(
          overlay.steeringColumn.matrixWorld,
        );
        return overlay.chassis.worldToLocal(worldPoint);
      };

      const restShaftTop = shaftTopInChassis();
      const restMarker = markerInChassis();
      const [restTieLeft, restTieRight] = getLinkEndpoints(overlay.tieRod);
      const restTieLength = restTieLeft.distanceTo(restTieRight);

      // Steer right to a quarter turn on the column (~+90°): 12 o'clock marker moves to driver's right (+Z).
      for (let i = 0; i < 8; i += 1) {
        buggy.step({ throttle: 0, brake: 0, steer: 1 });
      }
      overlay.update();
      expect(buggy.steering.columnAngle).toBeGreaterThan(0);
      expect(buggy.steering.columnAngle).toBeLessThan(Math.PI);
      expect(overlay.steeringColumn.rotation.y).toBeCloseTo(-buggy.steering.columnAngle, 6);
      expectVec3Close(shaftTopInChassis(), restShaftTop);
      expect(markerInChassis().z).toBeGreaterThan(restMarker.z);

      // Drive while steering left into full lock + body squat/bank and verify every steering link joint stays pinned.
      for (let i = 0; i < 45; i += 1) {
        buggy.step({ throttle: 1, brake: 0, steer: -1 });
      }
      overlay.update();
      expect(buggy.steering.columnAngle).toBeLessThan(0);
      expect(overlay.steeringColumn.rotation.y).toBeCloseTo(-buggy.steering.columnAngle, 6);
      expectVec3Close(shaftTopInChassis(), restShaftTop);

      const [frontAxleLeft, frontAxleRight] = getLinkEndpoints(overlay.axles[0]);
      const [leftArmBase, leftArmTip] = getLinkEndpoints(overlay.steeringArms[0]);
      const [rightArmBase, rightArmTip] = getLinkEndpoints(overlay.steeringArms[1]);
      const [tieLeft, tieRight] = getLinkEndpoints(overlay.tieRod);
      const [, pitmanTip] = getLinkEndpoints(overlay.pitmanArm);
      const [dragStart, dragEnd] = getLinkEndpoints(overlay.dragLink);

      // Knuckle arms stay pinned to the exact front-axle knuckle points and tie-rod ends.
      expectVec3Close(
        leftArmBase,
        new THREE.Vector3().lerpVectors(frontAxleLeft, frontAxleRight, 0.17),
      );
      expectVec3Close(
        rightArmBase,
        new THREE.Vector3().lerpVectors(frontAxleLeft, frontAxleRight, 0.83),
      );
      expectVec3Close(leftArmTip, tieLeft);
      expectVec3Close(rightArmTip, tieRight);
      // Tie rod matches the live front-knuckle span as the front wheels steer and articulate across terrain.
      const liveKnuckleSpan = leftArmBase.distanceTo(rightArmBase);
      expect(tieLeft.distanceTo(tieRight)).toBeCloseTo(liveKnuckleSpan, 4);
      expect(tieLeft.distanceTo(tieRight)).toBeCloseTo(restTieLength, 2);
      // Drag link connects the chassis pitman arm tip directly to the right tie-rod end.
      expectVec3Close(dragStart, pitmanTip);
      expectVec3Close(dragEnd, tieRight);
    } finally {
      overlay.dispose();
    }
  });

  it("scales chassis and axles proportionally from baseline 1.2-voxel tires to 20-voxel target tires", () => {
    const scale = BUGGY_PLANNING_ENVELOPE.tireDiameter / 1.2;
    const baseline = createRepresentativePose({
      radius: 0.6,
      wheelbase: 3,
      track: 2,
      rideHeight: 1.1,
    });
    const target = createRepresentativePose({
      radius: BUGGY_PLANNING_ENVELOPE.tireDiameter * 0.5,
      wheelbase: BUGGY_PLANNING_ENVELOPE.wheelbase,
      track: BUGGY_PLANNING_ENVELOPE.track,
      rideHeight: 1.1 * scale,
    });

    const baseOverlay = new BuggyMeshOverlay(baseline.pose);
    const targetOverlay = new BuggyMeshOverlay(target.pose);
    try {
      expect(baseOverlay.dimensions.scaleX).toBeCloseTo(1, 5);
      expect(baseOverlay.dimensions.scaleY).toBeCloseTo(1, 5);
      expect(baseOverlay.dimensions.bodyScaleZ).toBeCloseTo(1, 5);

      expect(targetOverlay.dimensions.scaleX).toBeCloseTo(scale, 5);
      expect(targetOverlay.dimensions.scaleY).toBeCloseTo(scale, 5);
      expect(targetOverlay.dimensions.bodyScaleZ).toBeCloseTo(scale, 5);
      expect(targetOverlay.dimensions.bodyOffsetY).toBeCloseTo(0, 5);

      baseOverlay.chassis.geometry.computeBoundingBox();
      targetOverlay.chassis.geometry.computeBoundingBox();
      const baseSize = baseOverlay.chassis.geometry.boundingBox?.getSize(new THREE.Vector3());
      const targetSize = targetOverlay.chassis.geometry.boundingBox?.getSize(new THREE.Vector3());
      if (!baseSize || !targetSize) throw new Error("Missing chassis bounding box");

      expect(targetSize.x / baseSize.x).toBeCloseTo(scale, 4);
      expect(targetSize.y / baseSize.y).toBeCloseTo(scale, 4);
      expect(targetSize.z / baseSize.z).toBeCloseTo(scale, 4);

      // Chassis body stays clear of inner tire treads while spanning the scaled wheelbase.
      const innerTireFaceZ =
        BUGGY_PLANNING_ENVELOPE.track * 0.5 - 0.4 * (BUGGY_PLANNING_ENVELOPE.tireDiameter * 0.5);
      expect(targetSize.z * 0.5).toBeLessThan(innerTireFaceZ);
      expect(targetSize.x).toBeGreaterThan(BUGGY_PLANNING_ENVELOPE.wheelbase);
      expect(targetSize.x).toBeLessThan(BUGGY_PLANNING_ENVELOPE.length);

      // Axles connect all four wheel hubs cleanly at both scales.
      for (const [overlay, pose] of [
        [baseOverlay, baseline.pose],
        [targetOverlay, target.pose],
      ] as const) {
        const [fl, fr, rl, rr] = pose.wheels as [
          BuggyWheelPose,
          BuggyWheelPose,
          BuggyWheelPose,
          BuggyWheelPose,
        ];
        const [frontLeft, frontRight] = getLinkEndpoints(overlay.axles[0]);
        const [rearLeft, rearRight] = getLinkEndpoints(overlay.axles[1]);
        expectVec3Close(frontLeft, fl);
        expectVec3Close(frontRight, fr);
        expectVec3Close(rearLeft, rl);
        expectVec3Close(rearRight, rr);
      }
    } finally {
      baseOverlay.dispose();
      targetOverlay.dispose();
    }
  });

  it.each([
    {
      label: "baseline (1.2-voxel tires)",
      radius: 0.6,
      wheelbase: 3,
      track: 2,
      rideHeight: 1.1,
    },
    {
      label: "target (20-voxel tires)",
      radius: BUGGY_PLANNING_ENVELOPE.tireDiameter * 0.5,
      wheelbase: BUGGY_PLANNING_ENVELOPE.wheelbase,
      track: BUGGY_PLANNING_ENVELOPE.track,
      rideHeight: (1.1 * BUGGY_PLANNING_ENVELOPE.tireDiameter) / 1.2,
    },
  ])(
    "preserves axle hub alignment and upright tire contact through turning, rolling, pitching, and banking at $label",
    ({ radius, wheelbase, track, rideHeight }) => {
      const scenarios = [
        {
          name: "level turn",
          heading: 0.75,
          steering: 0.45,
          roll: 2.3,
          pitchSlope: 0,
          bankSlope: 0,
        },
        {
          name: "pitch climb",
          heading: 0.2,
          steering: 0,
          roll: 1.4,
          pitchSlope: 0.22,
          bankSlope: 0,
        },
        {
          name: "side bank",
          heading: -0.6,
          steering: -0.3,
          roll: 3.1,
          pitchSlope: 0,
          bankSlope: 0.25,
        },
        {
          name: "combined turn + slope + bank",
          heading: 1.15,
          steering: 0.5,
          roll: -1.8,
          pitchSlope: -0.18,
          bankSlope: 0.2,
        },
      ];

      const initial = createRepresentativePose({ radius, wheelbase, track, rideHeight });
      const overlay = new BuggyMeshOverlay(initial.pose);
      try {
        for (const scenario of scenarios) {
          const next = createRepresentativePose({
            radius,
            wheelbase,
            track,
            rideHeight,
            ...scenario,
          });
          Object.assign(initial.pose.chassis, next.pose.chassis);
          for (let i = 0; i < initial.pose.wheels.length; i += 1) {
            const targetWheel = initial.pose.wheels[i];
            const sourceWheel = next.pose.wheels[i];
            if (targetWheel && sourceWheel) {
              Object.assign(targetWheel, sourceWheel);
            }
          }
          overlay.update();

          const [fl, fr, rl, rr] = initial.pose.wheels as [
            BuggyWheelPose,
            BuggyWheelPose,
            BuggyWheelPose,
            BuggyWheelPose,
          ];
          const [frontLeft, frontRight] = getLinkEndpoints(overlay.axles[0]);
          const [rearLeft, rearRight] = getLinkEndpoints(overlay.axles[1]);
          expectVec3Close(frontLeft, fl);
          expectVec3Close(frontRight, fr);
          expectVec3Close(rearLeft, rl);
          expectVec3Close(rearRight, rr);

          // Tire contact and camber: upright on level ground, cambered to follow side slopes on banked terrain.
          for (const [i, wheel] of initial.pose.wheels.entries()) {
            const mesh = overlay.wheels[i];
            if (!mesh) throw new Error(`Missing wheel mesh ${i}`);
            const minY = getMeshWorldMinY(mesh);
            const groundY = next.groundHeights[i] ?? 0;
            const hasSlope =
              Math.abs(scenario.bankSlope) > 0 ||
              (Math.abs(scenario.pitchSlope) > 0 && Math.abs(wheel.steering) > 0);
            if (hasSlope) {
              expect(Math.abs(mesh.rotation.x)).toBeGreaterThan(0.05);
              // Cambered tire's downhill tread edge hugs the lower side of the slope within ~0.12*R.
              expect(Math.abs(minY - groundY)).toBeLessThan(radius * 0.14);
            } else {
              expect(mesh.rotation.x).toBeCloseTo(0, 5);
              // Tread lugs have outer radius ~0.995..1.0005 of wheel.radius across the 20-lug perimeter.
              expect(Math.abs(minY - groundY)).toBeLessThan(radius * 0.02);
            }
            expect(mesh.position.y - wheel.radius).toBeCloseTo(groundY, 5);
          }
        }
      } finally {
        overlay.dispose();
      }
    },
  );

  it("adapts frame clearance cleanly for non-uniform track and ride height", () => {
    const { pose } = createRepresentativePose({
      radius: 10,
      wheelbase: 48,
      track: 28,
      rideHeight: 15,
    });
    const overlay = new BuggyMeshOverlay(pose);
    try {
      overlay.chassis.geometry.computeBoundingBox();
      const box = overlay.chassis.geometry.boundingBox;
      if (!box) throw new Error("Missing chassis bounding box");

      // Narrower track clamps body width inside the inner tire faces (14 - 4 = 10).
      expect(box.max.z).toBeLessThan(10);
      expect(box.min.z).toBeGreaterThan(-10);

      // Lower ride height shifts chassis frame so it stays above the axle centerline (-5).
      expect(box.min.y).toBeGreaterThan(overlay.dimensions.hubOffsetY);

      // Axles still span the full 28-voxel hub track exactly.
      const [frontLeft, frontRight] = getLinkEndpoints(overlay.axles[0]);
      expect(frontLeft.distanceTo(frontRight)).toBeCloseTo(28, 4);
    } finally {
      overlay.dispose();
    }
  });

  it("keeps axles, shocks, steering links, and wheel orientations aligned through a full rollover", () => {
    const flat = { getSurfaceY: () => 0, get: () => MaterialId.Stone };
    const buggy = new Buggy(flat, { x: 0, y: 1, z: 0, heading: 0 });
    const overlay = new BuggyMeshOverlay(buggy);
    try {
      const restTrack = overlay.dimensions.track;
      buggy.tuning.set("friction", 1.4);
      buggy.drivetrain.gear = 5;
      buggy.speed = 175;
      let checkedSide = false;
      let checkedInverted = false;
      for (let tick = 0; tick < 240; tick += 1) {
        const steer = tick < 110 ? 1 : 0;
        buggy.step({ throttle: steer, brake: 0, steer });
        overlay.update();
        const absBank = Math.abs(buggy.chassis.bank);
        if (!checkedSide && absBank > (85 * Math.PI) / 180 && absBank < (115 * Math.PI) / 180) {
          checkedSide = true;
          const [fl, fr] = getLinkEndpoints(overlay.axles[0]);
          const [rl, rr] = getLinkEndpoints(overlay.axles[1]);
          expect(fl.distanceTo(fr)).toBeCloseTo(restTrack, 1);
          expect(rl.distanceTo(rr)).toBeCloseTo(restTrack, 1);
          // Wheel local +Z (axle axis) tilts with the rolled axle instead of staying clamped upright.
          const wheelAxis = new THREE.Vector3(0, 0, 1).applyQuaternion(
            overlay.wheels[0]?.quaternion ?? new THREE.Quaternion(),
          );
          expect(Math.abs(wheelAxis.y)).toBeGreaterThan(0.8);
        }
        if (!checkedInverted && absBank > (150 * Math.PI) / 180) {
          checkedInverted = true;
          const [fl, fr] = getLinkEndpoints(overlay.axles[0]);
          expect(fl.distanceTo(fr)).toBeCloseTo(restTrack, 1);
          // Wheel local +Z (axle axis) points opposite chassis-right once rolled past 150°.
          const wheelAxis = new THREE.Vector3(0, 0, 1).applyQuaternion(
            overlay.wheels[2]?.quaternion ?? new THREE.Quaternion(),
          );
          const chassisRight = new THREE.Vector3(
            -Math.sin(buggy.chassis.heading),
            0,
            Math.cos(buggy.chassis.heading),
          );
          expect(wheelAxis.dot(chassisRight)).toBeLessThan(-0.85);
        }
      }
      expect(checkedSide).toBe(true);
      expect(checkedInverted).toBe(true);
    } finally {
      overlay.dispose();
    }
  });
});
