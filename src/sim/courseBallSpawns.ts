import type { CourseBallColorId, CourseBallSpawn } from "./courseBalls.ts";
import { MaterialId } from "./materials.ts";
import { clamp } from "./math.ts";
import type { DrivingCourseLayout } from "./voxelCourse.ts";

/** Minimum driving course dimensions required to spawn the default obstacle-course balls. */
const MIN_BALLS_COURSE_WIDTH = 900;
const MIN_BALLS_CORRIDOR_WIDTH = 140;

/**
 * Deterministically lay out interactive obstacle balls along the Drive course,
 * positioned cleanly outside the straight-line center strip and inside the corridor banks.
 */
export function createDefaultCourseBallSpawns(layout: DrivingCourseLayout): CourseBallSpawn[] {
  const { corridor, sections, jump, rough, hill, start } = layout;
  const courseWidth = corridor.maxX - corridor.minX;
  const corridorWidth = corridor.maxZ - corridor.minZ;
  if (courseWidth < MIN_BALLS_COURSE_WIDTH || corridorWidth < MIN_BALLS_CORRIDOR_WIDTH) {
    return [];
  }

  const cz = corridor.centerZ;
  const halfCorridor = corridorWidth * 0.5;
  // Place balls cleanly outside the straight-line center strip (centerZ ± 30) and inside the banks.
  const lateralOffset = (fraction: number, sign: -1 | 1): number => {
    const dist = clamp(halfCorridor * fraction, 42, Math.max(42, halfCorridor - 22));
    return cz + sign * dist;
  };

  const s0 = sections[0];
  const s1 = sections[1];
  const s2 = sections[2];
  if (!s0 || !s1 || !s2) {
    return [];
  }
  const snowSection = sections.find((section) => section.material === MaterialId.Snow);
  const stoneSection =
    sections.find((section) => section.material === MaterialId.Stone) ?? sections.at(-1) ?? s2;
  const approachEnd = jump ? jump.rampStartX - 30 : s0.maxX - 40;
  const approachSpan = Math.max(120, approachEnd - start.x);

  const spawns: CourseBallSpawn[] = [
    // Section 0 (Grass approach): immediately visible left & right of start so players can steer into or over them.
    {
      x: start.x + Math.min(105, approachSpan * 0.36),
      z: lateralOffset(0.28, -1),
      radius: 12,
      color: "coral",
    },
    {
      x: start.x + Math.min(125, approachSpan * 0.44),
      z: lateralOffset(0.27, 1),
      radius: 5.5,
      color: "amber",
    },
    {
      x: start.x + Math.min(150, approachSpan * 0.54),
      z: lateralOffset(0.34, 1),
      radius: 6.5,
      color: "sky",
    },
    {
      x: start.x + Math.min(175, approachSpan * 0.64),
      z: lateralOffset(0.25, 1),
      radius: 4.8,
      color: "mint",
    },
    {
      x: start.x + Math.min(210, approachSpan * 0.78),
      z: lateralOffset(0.36, -1),
      radius: 15,
      color: "violet",
    },
  ];

  // Jump landing basin toys (when jump exists with room)
  if (jump && jump.landingFlatEndX - jump.landingStartX >= 100) {
    const basinMidX = (jump.landingStartX + jump.landingFlatEndX) * 0.5;
    spawns.push(
      { x: basinMidX - 25, z: lateralOffset(0.32, -1), radius: 13, color: "amber" },
      { x: basinMidX + 20, z: lateralOffset(0.32, 1), radius: 6, color: "coral" },
      { x: basinMidX + 55, z: lateralOffset(0.4, 1), radius: 9, color: "mint" },
    );
  }

  // Section 1 (Sand entry & moguls)
  const sandEntryX = s1.minX + 55;
  spawns.push(
    { x: sandEntryX, z: lateralOffset(0.32, -1), radius: 14, color: "sky" },
    { x: sandEntryX + 18, z: lateralOffset(0.34, 1), radius: 7, color: "coral" },
  );
  if (rough && rough.maxX - rough.minX >= 200) {
    const roughSpan = rough.maxX - rough.minX;
    spawns.push(
      { x: rough.minX + roughSpan * 0.28, z: lateralOffset(0.38, -1), radius: 12, color: "mint" },
      { x: rough.minX + roughSpan * 0.55, z: lateralOffset(0.38, 1), radius: 15, color: "amber" },
      { x: rough.minX + roughSpan * 0.78, z: lateralOffset(0.3, -1), radius: 6, color: "violet" },
    );
  }

  // Snow section (when present): vibrant balls across the fresh white snowfield.
  if (snowSection) {
    const snowSpan = snowSection.maxX - snowSection.minX;
    spawns.push(
      {
        x: snowSection.minX + snowSpan * 0.25,
        z: lateralOffset(0.32, -1),
        radius: 13,
        color: "coral",
      },
      { x: snowSection.minX + snowSpan * 0.48, z: lateralOffset(0.3, 1), radius: 6, color: "sky" },
      {
        x: snowSection.minX + snowSpan * 0.72,
        z: lateralOffset(0.36, -1),
        radius: 11,
        color: "amber",
      },
    );
  }

  // Stone proving ground: keep giant punt balls and 6-ball billiards rack on the level pad before any hill.
  const stoneFlatEndX = hill ? Math.min(stoneSection.maxX, hill.minX - 24) : stoneSection.maxX;
  const stoneSpan = Math.max(120, stoneFlatEndX - stoneSection.minX);
  spawns.push(
    {
      x: stoneSection.minX + stoneSpan * 0.2,
      z: lateralOffset(0.38, -1),
      radius: 16,
      color: "coral",
    },
    {
      x: stoneSection.minX + stoneSpan * 0.5,
      z: lateralOffset(0.44, -1),
      radius: 13,
      color: "sky",
    },
  );

  const rackX = stoneSection.minX + stoneSpan * 0.3;
  const rackZ = lateralOffset(0.48, 1);
  const rackR = 9;
  const spacingX = rackR * 2.15;
  const spacingZ = rackR * 2.35;
  const rackColors: readonly CourseBallColorId[] = [
    "amber",
    "coral",
    "mint",
    "sky",
    "violet",
    "amber",
  ];
  let rackIdx = 0;
  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col <= row; col += 1) {
      const x = rackX + row * spacingX;
      const z = rackZ + (col - row * 0.5) * spacingZ;
      if (
        z - rackR > corridor.minZ &&
        z + rackR < corridor.maxZ &&
        x + rackR < stoneFlatEndX - 20
      ) {
        spawns.push({
          x,
          z,
          radius: rackR,
          color: rackColors[rackIdx % rackColors.length] ?? "amber",
        });
      }
      rackIdx += 1;
    }
  }

  // Summit overlook reward balls resting on the broad mountaintop plateau ready to punt downhill.
  if (hill && hill.summitEndX - hill.summitStartX >= 100) {
    const summitMidX = (hill.summitStartX + hill.summitEndX) * 0.5;
    spawns.push(
      { x: summitMidX, z: lateralOffset(0.36, -1), radius: 14, color: "amber" },
      { x: summitMidX + 16, z: lateralOffset(0.36, 1), radius: 12, color: "coral" },
    );
  }

  // Far summit overlook finish balls beyond the extreme mixed-soil hilltop proving ground.
  if (hill?.extreme && hill.maxX - hill.extreme.maxX >= 40) {
    const finishX = hill.extreme.maxX + 20;
    spawns.push(
      { x: finishX, z: lateralOffset(0.34, -1), radius: 13, color: "sky" },
      { x: finishX + 14, z: lateralOffset(0.34, 1), radius: 11, color: "violet" },
    );
  }

  return spawns;
}
