import { MathUtils, type Object3D } from "three";
import { clamp, smoothstep } from "../sim/math.ts";
import { PLAYER_JUMP_SPEED, type PlayerCharacter, playerStrideLength } from "../sim/player.ts";
import type { PlayerMeshOverlay } from "./playerMesh.ts";

const { lerp } = MathUtils;
export const THIGH = 7.6;
export const CALF = 7;
const SOLE = 2.1;
const TAU = 2 * Math.PI;

/** Ankle target in the walking plane (+X forward). The boot rolls about its heel and toe. */
class Step {
  x = 0;
  y = SOLE;
  pitch = 0;

  sample(phase: number, stride: number, sprint: number, stagger: number): void {
    const distance = playerStrideLength(sprint);
    const stance = 17.2 / distance;
    const support = phase / stance;
    const swing = clamp((phase - stance) / (1 - stance), 0, 1);
    const lift = Math.sin(Math.PI * swing) ** 2;

    // Linear travel cancels root motion during stance. The cubic returns the foot
    // to the next heel strike with matching velocity at both ends.
    const travel = 7.9 - 0.9 * sprint + distance * (smoothstep(swing) - phase);
    const heel = 1 - smoothstep(support / 0.22) + smoothstep((swing - 0.52) / 0.34);
    const toe = smoothstep((support - 0.65) / 0.35) * (1 - smoothstep((swing - 0.2) / 0.55));
    this.pitch = stride * (heel * (0.26 - 0.14 * sprint) - toe * (0.39 + sprint * 0.46));
    const pivot = this.pitch > 0 ? -1.65 : 3.45;
    const sin = Math.sin(this.pitch);
    const cos = Math.cos(this.pitch);
    this.x = lerp(stagger, travel, stride) + pivot * (1 - cos) - SOLE * sin;
    this.y = SOLE * cos - pivot * sin + stride * lift * (2.1 + 2.2 * sprint) * (1.48 - swing);
  }

  solve(
    thigh: Object3D,
    shin: Object3D,
    boot: Object3D,
    hips: Object3D,
    spread: number,
    toeOut: number,
  ): void {
    // Tilt the plane of the leg to cancel lateral weight shift at the foot.
    const lateral = hips.position.z + spread;
    const roll = Math.atan2(lateral, hips.position.y - this.y);
    const down = Math.hypot(hips.position.y - this.y, lateral);
    const cosKnee = (this.x * this.x + down * down - THIGH ** 2 - CALF ** 2) / (2 * THIGH * CALF);
    // Ease into full extension during flight so the knee never snaps straight.
    const softLimit = cosKnee > 0.87 ? 0.98 - 0.11 * Math.exp((0.87 - cosKnee) / 0.11) : cosKnee;
    const bend = Math.acos(clamp(softLimit, -1, 1));
    const hip =
      Math.atan2(this.x, down) + Math.atan2(CALF * Math.sin(bend), THIGH + CALF * Math.cos(bend));
    thigh.rotation.set(roll, 0, hip);
    shin.rotation.z = -bend;
    boot.rotation.set(-roll, toeOut, this.pitch - hip + bend, "ZXY");
  }
}

/** Persistent render-only motion state. Neither camera nor collision capsule inherits the bob. */
export class PlayerMotion {
  private readonly left = new Step();
  private readonly right = new Step();
  private heading = 0;
  private turn = 0;
  private air = 0;
  private lead = 1;
  private impact = 0;
  private landingTime = 0;
  private fallSpeed = 0;
  private grounded = true;

  reset(heading: number): void {
    this.heading = heading;
    this.turn = this.air = this.impact = this.fallSpeed = 0;
    this.grounded = true;
  }

  apply(rig: PlayerMeshOverlay, p: PlayerCharacter, time: number, dt: number): void {
    const delta = p.heading - this.heading;
    const turn = clamp(Math.atan2(Math.sin(delta), Math.cos(delta)) / (dt * 9), -1, 1);
    this.turn += (turn - this.turn) * (1 - Math.exp(-13 * dt));
    this.heading = p.heading;

    if (!p.grounded && this.grounded) {
      this.lead = Math.cos(p.walkCycle) >= 0 ? 1 : -1;
      this.impact = 0;
    }
    if (p.grounded && !this.grounded) {
      this.impact = clamp(this.fallSpeed / PLAYER_JUMP_SPEED, 0, 1);
      this.landingTime = 0;
    }
    this.grounded = p.grounded;
    this.fallSpeed = -p.vy;
    this.air += ((p.grounded ? 0 : 1) - this.air) * (1 - Math.exp(-(p.grounded ? 34 : 16) * dt));
    this.landingTime += dt;
    const t = this.landingTime * 14;
    const land = this.impact * t * Math.exp(1 - t);
    const rise = clamp(p.vy / PLAYER_JUMP_SPEED, -1, 1);
    const stride = p.strideAmplitude;
    const sprint = p.sprintBlend;
    const cycle = p.walkCycle;
    const air = this.air;
    const twist = Math.cos(cycle) * stride * (1 - air);
    const sway = Math.sin(cycle) * stride * (1 - air);
    const breath = Math.sin(time * 2.2) * (1 - stride) * (1 - air);
    const bank = this.turn * (0.35 + stride * 0.65);

    const walk = 15.34 - Math.cos(2 * cycle) * 0.96;
    const run = 14.55 - Math.sin(2 * cycle + 0.2) * 1.39;
    const height = lerp(16.32 + 0.08 * breath, lerp(walk, run, sprint), stride) - land * 2.65;
    const idle = (1 - stride) * (1 - air);
    const shift = Math.sin(time * 1.06) * idle;
    rig.hips.position.set(0, lerp(height, 16, air), -sway * 0.52 + shift * 0.35);
    rig.pelvis.rotation.set(sway * 0.05, -twist * 0.12, 0);

    const lean =
      -0.035 - stride * (0.07 + sprint * 0.16) - land * 0.24 - air * (0.09 + rise * 0.08);
    rig.torso.rotation.set(
      0.16 * bank + sway * 0.048 - shift * 0.025,
      twist * (0.13 + 0.09 * sprint) - 0.14 * bank,
      lean + breath * 0.012,
    );
    const glance = Math.sin(time * 0.93) * (1 - stride) * (1 - air);
    rig.head.rotation.set(
      -rig.torso.rotation.x * 0.65,
      -rig.torso.rotation.y * 0.7 - bank * 0.29 + glance * 0.1,
      -lean * 0.74 + rise * 0.14 - land * 0.11,
    );

    this.poseSide(rig, p, 1, rise, land, breath);
    this.poseSide(rig, p, -1, rise, land, breath);
  }

  private poseSide(
    rig: PlayerMeshOverlay,
    player: PlayerCharacter,
    side: 1 | -1,
    rise: number,
    land: number,
    breath: number,
  ): void {
    const { strideAmplitude: stride, sprintBlend: sprint, walkCycle: cycle } = player;
    const air = this.air;
    const left = side === 1;
    const step = left ? this.left : this.right;
    step.sample((cycle / TAU + (left ? 0 : 0.5)) % 1, stride, sprint, side * 1.15);
    const idle = (1 - stride) * (1 - air);
    const leading = side === this.lead;
    const tuck = smoothstep((rise + 0.85) / 1.25);
    step.x = lerp(step.x, leading ? 3 + 2 * tuck : -2 - 5 * tuck, air);
    step.y = lerp(step.y, SOLE + (leading ? 6.5 : 4.6) * tuck, air);
    step.pitch = lerp(step.pitch, (leading ? -0.24 : -1.05) * tuck, air);
    step.solve(
      left ? rig.leftLeg : rig.rightLeg,
      left ? rig.leftShin : rig.rightShin,
      left ? rig.leftBoot : rig.rightBoot,
      rig.hips,
      side * (0.72 * idle - stride * 0.42),
      side * idle * 0.16,
    );

    const swing = -side * Math.cos(cycle - 0.16);
    const arm = left ? rig.leftArm : rig.rightArm;
    const forearm = left ? rig.leftForearm : rig.rightForearm;
    const reach = -0.13 + stride * (swing * (0.46 + 0.32 * sprint) - 0.09 - 0.14 * sprint);
    const bend = 0.28 + stride * (0.23 + sprint * 0.77 + swing * 0.26);
    arm.rotation.set(
      side * (0.16 + breath * 0.018 + air * (0.58 - rise * 0.32) + land * 0.24),
      -side * stride * 0.12,
      lerp(reach, leading ? -0.85 : 0.68, air) - land * 0.4 + side * idle * 0.1,
    );
    forearm.rotation.z = lerp(bend, leading ? 0.54 : 1.15, air) + land * 0.35;
  }
}
