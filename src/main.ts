import "./style.css";
import { bindBuggyControls } from "./game/buggyControls.ts";
import {
  type CraterObjectiveState,
  type DriveMapId,
  type DriveVehicleId,
  EarthyGame,
  type GameHudSnapshot,
  type GameModeId,
  LIGHTING_PRESET_LABELS,
  type LightingPresetId,
  type TerrainStyle,
  VEHICLE_LABELS,
} from "./game/earthyGame.ts";
import { REDLINE } from "./sim/buggyDrivetrain.ts";
import { BRUSH_MATERIALS, MATERIALS, MaterialId } from "./sim/materials.ts";
import { VOXELS_PER_METER } from "./sim/voxelCourse.ts";

function queryRequired<T extends Element>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Missing required DOM element: ${selector}`);
  }
  return el;
}

const canvas = queryRequired<HTMLCanvasElement>("#sim-canvas");
const craterMapButton = queryRequired<HTMLButtonElement>("#btn-map-crater");
const courseMapButton = queryRequired<HTMLButtonElement>("#btn-map-course");
const sceneButton = queryRequired<HTMLButtonElement>("#btn-scene");
const craterObjectivePanel = queryRequired<HTMLElement>("#crater-objective");
const craterObjCount = queryRequired<HTMLSpanElement>("#crater-obj-count");
const craterObjNav = queryRequired<HTMLSpanElement>("#crater-obj-nav");
const craterObjHint = queryRequired<HTMLParagraphElement>("#crater-obj-hint");
const craterChips: Record<DriveVehicleId, HTMLSpanElement> = {
  excavator: queryRequired<HTMLSpanElement>("#crater-chip-excavator"),
  skidsteer: queryRequired<HTMLSpanElement>("#crater-chip-skidsteer"),
  buggy: queryRequired<HTMLSpanElement>("#crater-chip-buggy"),
};
const sandboxTools = queryRequired<HTMLDivElement>("#sandbox-tools");
const playerControls = queryRequired<HTMLDivElement>("#player-controls");
const driveControls = queryRequired<HTMLDivElement>("#drive-controls");
const skidSteerControls = queryRequired<HTMLDivElement>("#skidsteer-controls");
const excavatorControls = queryRequired<HTMLDivElement>("#excavator-controls");
const buggyHud = queryRequired<HTMLElement>("#buggy-hud");
const driveGauge = queryRequired<HTMLElement>("#drive-gauge");
const speedDisplay = queryRequired<HTMLElement>("#drive-speed");
const gear = queryRequired<HTMLElement>("#drive-gear");
const rpm = queryRequired<HTMLElement>("#drive-rpm");
const rpmBar = queryRequired<HTMLElement>("#rpm-bar");
const engineOutput = queryRequired<HTMLElement>("#drive-output");
const vehicleMountButton = queryRequired<HTMLButtonElement>("#btn-vehicle-mount");
const vehiclePrompt = queryRequired<HTMLButtonElement>("#vehicle-prompt");
const vehiclePromptLabel = queryRequired<HTMLSpanElement>("#vehicle-prompt-label");
const tuneButton = queryRequired<HTMLButtonElement>("#btn-tune");
const soundButton = queryRequired<HTMLButtonElement>("#btn-sound");
const tuningPanel = queryRequired<HTMLElement>("#tuning-panel");
const stageHint = queryRequired<HTMLDivElement>("#stage-hint");
const materialGroup = queryRequired<HTMLFieldSetElement>("#material-group");
const brushSlider = queryRequired<HTMLInputElement>("#brush-size");
const brushValue = queryRequired<HTMLSpanElement>("#brush-size-value");
const pauseButton = queryRequired<HTMLButtonElement>("#btn-pause");
const stepButton = queryRequired<HTMLButtonElement>("#btn-step");
const resetButton = queryRequired<HTMLButtonElement>("#btn-reset");
const clearButton = queryRequired<HTMLButtonElement>("#btn-clear");
const viewButton = queryRequired<HTMLButtonElement>("#btn-view");
const terrainStyleButton = queryRequired<HTMLButtonElement>("#btn-terrain-style");
const lightingButton = queryRequired<HTMLButtonElement>("#btn-lighting");
const immersiveButton = queryRequired<HTMLButtonElement>("#btn-immersive");
const appShell = queryRequired<HTMLDivElement>(".app-shell");
const statsText = queryRequired<HTMLSpanElement>("#hud-stats");
const fallbackBanner = queryRequired<HTMLDivElement>("#webgl-fallback");
const fallbackReasonText = queryRequired<HTMLParagraphElement>("#webgl-fallback-reason");

const uiAbortController = new AbortController();
const { signal } = uiAbortController;

const materialButtons = new Map<MaterialId, HTMLButtonElement>();

for (const spec of BRUSH_MATERIALS) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "tool-pill";
  button.dataset.material = spec.key;
  button.setAttribute("aria-pressed", "false");
  button.title = `${spec.label} (${spec.shortcut})`;

  const swatch = document.createElement("span");
  swatch.className = "tool-swatch";
  swatch.style.backgroundColor = spec.swatch;

  const label = document.createElement("span");
  label.textContent = spec.label;

  const keyHint = document.createElement("kbd");
  keyHint.textContent = spec.shortcut;

  button.append(swatch, label, keyHint);
  materialGroup.append(button);

  materialButtons.set(spec.id, button);
}

function showRendererFallback(reason: string): void {
  fallbackReasonText.textContent = reason;
  fallbackBanner.hidden = false;
}

function hideRendererFallback(): void {
  fallbackBanner.hidden = true;
  fallbackReasonText.textContent = "";
}

interface ModeHudConfig {
  readonly stageHint: string;
  readonly showDriveControls: boolean;
  formatStats(snapshot: GameHudSnapshot, fpsDisplay: string): string;
}

const MODE_HUD: Readonly<Record<GameModeId, ModeHudConfig>> = {
  sandbox: {
    stageHint: "Left-drag paint · Right-drag or Alt-drag orbit · Wheel zoom · V reset view",
    showDriveControls: false,
    formatStats(snapshot, fpsDisplay) {
      const countDisplay = snapshot.activeParticles.toLocaleString("en-US");
      return `${fpsDisplay} · ${countDisplay} voxels · ${snapshot.width}×${snapshot.height}×${snapshot.depth}`;
    },
  },
  drive: {
    stageHint: "Drag to orbit · Wheel zoom · V reset view · Enter enter/exit vehicle · R restart",
    showDriveControls: true,
    formatStats(snapshot, fpsDisplay) {
      if (!snapshot.drive) {
        return fpsDisplay;
      }
      const surfaces = Array.from(new Set(snapshot.drive.contacts), (id) =>
        id === MaterialId.Empty ? "Air" : MATERIALS[id].label,
      );
      const speed = Math.abs(snapshot.drive.speed) < 0.05 ? 0 : snapshot.drive.speed;
      const kmh = (Math.abs(speed) / VOXELS_PER_METER) * 3.6;
      if (snapshot.drive.vehicle === null) {
        const nearbyTag = snapshot.drive.nearbyVehicle
          ? ` · Near ${VEHICLE_LABELS[snapshot.drive.nearbyVehicle]}`
          : "";
        return `${fpsDisplay} · On foot · ${kmh.toFixed(0)} km/h${nearbyTag} · ${surfaces.join(" + ")}`;
      }
      if (snapshot.drive.vehicle === "skidsteer") {
        const fillPct = Math.round((snapshot.drive.scoopFill ?? 0) * 100);
        const liftTag = snapshot.drive.scoopSupporting ? " · Nose lift" : "";
        return `${fpsDisplay} · ${kmh.toFixed(0)} km/h · Scoop ${fillPct}%${liftTag} · ${surfaces.join(" + ")}`;
      }
      if (snapshot.drive.vehicle === "excavator") {
        const fillPct = Math.round((snapshot.drive.scoopFill ?? 0) * 100);
        const slewDeg = snapshot.drive.slewDeg ?? 0;
        const slewTag = slewDeg > 0 ? `+${slewDeg}°` : `${slewDeg}°`;
        const liftTag = snapshot.drive.scoopSupporting ? " · Arm lift" : "";
        return `${fpsDisplay} · ${kmh.toFixed(0)} km/h · Bucket ${fillPct}% · Slew ${slewTag}${liftTag} · ${surfaces.join(" + ")}`;
      }
      return `${fpsDisplay} · ${kmh.toFixed(0)} km/h (${speed.toFixed(1)} vx/s) · ${surfaces.join(" + ")}`;
    },
  },
};

let previousMode: GameModeId | undefined;
let previousDriveMap: DriveMapId | undefined;
let previousVehicle: DriveVehicleId | null | undefined;
let previousNearbyVehicle: DriveVehicleId | null | undefined;
let previousMaterial: MaterialId | undefined;
let previousBrushRadius: number | undefined;
let previousPaused: boolean | undefined;
let previousTerrainStyle: TerrainStyle | undefined;
let previousLightingPreset: LightingPresetId | undefined;
let previousFallback: string | null | undefined;
let previousSpeedText = "";
let previousGearText = "";
let previousRpmText = "";
let previousRpmScale = "";
let previousOutputText = "";
let previousStatsText = "";
let previousObjectiveHidden: boolean | undefined;
let previousObjectiveCount = "";
let previousObjectiveNav = "";
let previousObjectiveHint = "";
let previousObjectiveComplete: boolean | undefined;
const previousObjectiveChips: Record<DriveVehicleId, boolean | undefined> = {
  excavator: undefined,
  skidsteer: undefined,
  buggy: undefined,
};

function formatElapsedTime(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function updateCraterObjectiveHud(objective: CraterObjectiveState | null | undefined): void {
  if (!objective) {
    if (previousObjectiveHidden !== true) {
      previousObjectiveHidden = true;
      craterObjectivePanel.hidden = true;
    }
    return;
  }
  if (previousObjectiveHidden !== false) {
    previousObjectiveHidden = false;
    craterObjectivePanel.hidden = false;
  }

  const countText = `${objective.collectedCount} / ${objective.totalCount}`;
  if (countText !== previousObjectiveCount) {
    previousObjectiveCount = countText;
    craterObjCount.textContent = countText;
  }

  const elevSign =
    objective.elevationDeltaMeters >= 0.25
      ? "↑"
      : objective.elevationDeltaMeters <= -0.25
        ? "↓"
        : "·";
  const navText = objective.completed
    ? `Done · ${formatElapsedTime(objective.elapsedSeconds)}`
    : `${Math.round(objective.distanceMeters)} m · ${elevSign}${Math.abs(objective.elevationDeltaMeters).toFixed(1)} m`;
  if (navText !== previousObjectiveNav) {
    previousObjectiveNav = navText;
    craterObjNav.textContent = navText;
  }

  if (previousObjectiveComplete !== objective.completed) {
    previousObjectiveComplete = objective.completed;
    craterObjectivePanel.classList.toggle("is-complete", objective.completed);
  }

  for (const id of ["excavator", "skidsteer", "buggy"] as const) {
    const done = objective.collected[id];
    if (previousObjectiveChips[id] !== done) {
      previousObjectiveChips[id] = done;
      craterChips[id].classList.toggle("is-collected", done);
    }
  }

  const hintText = objective.completed
    ? "All machines reached the roadside Collection Point! Keep exploring or press R to replay."
    : objective.collectedCount === 0
      ? "Use the Excavator & Skid-steer to dig a ramp up the crater wall to the roadside Collection Point."
      : `${objective.totalCount - objective.collectedCount} machine${objective.totalCount - objective.collectedCount === 1 ? "" : "s"} left — press Enter to exit and bring the rest up to the pad.`;
  if (hintText !== previousObjectiveHint) {
    previousObjectiveHint = hintText;
    craterObjHint.textContent = hintText;
  }
}

function updateSceneButtons(mode: GameModeId, driveMap: DriveMapId): void {
  const isCrater = mode === "drive" && driveMap === "crater";
  const isCourse = mode === "drive" && driveMap === "proving-ground";
  const isSandbox = mode === "sandbox";

  craterMapButton.classList.toggle("is-active", isCrater);
  craterMapButton.setAttribute("aria-pressed", String(isCrater));
  courseMapButton.classList.toggle("is-active", isCourse);
  courseMapButton.setAttribute("aria-pressed", String(isCourse));
  sceneButton.classList.toggle("is-active", isSandbox);
  sceneButton.setAttribute("aria-pressed", String(isSandbox));
}

function updateHud(snapshot: GameHudSnapshot): void {
  const hud = MODE_HUD[snapshot.mode];
  if (previousMode !== snapshot.mode || previousDriveMap !== snapshot.driveMap) {
    previousMode = snapshot.mode;
    previousDriveMap = snapshot.driveMap;
    sandboxTools.hidden = !snapshot.capabilities.brush;
    clearButton.hidden = !snapshot.capabilities.clear;
    buggyHud.hidden = !hud.showDriveControls;
    if (!hud.showDriveControls) {
      playerControls.hidden = true;
      driveControls.hidden = true;
      skidSteerControls.hidden = true;
      excavatorControls.hidden = true;
      driveGauge.hidden = true;
      vehicleMountButton.hidden = true;
      vehiclePrompt.hidden = true;
      if (previousObjectiveHidden !== true) {
        previousObjectiveHidden = true;
        craterObjectivePanel.hidden = true;
      }
      previousVehicle = undefined;
      previousNearbyVehicle = undefined;
    }
    updateSoundButton();
    updateSceneButtons(snapshot.mode, snapshot.driveMap);
    canvas.classList.toggle("driving", snapshot.capabilities.primaryDragOrbits);
    stageHint.textContent = hud.stageHint;
  }
  if (snapshot.drive) {
    updateCraterObjectiveHud(snapshot.drive.objective);
    const drive = snapshot.drive;
    if (
      previousVehicle !== drive.vehicle ||
      previousNearbyVehicle !== drive.nearbyVehicle ||
      (playerControls.hidden &&
        driveControls.hidden &&
        skidSteerControls.hidden &&
        excavatorControls.hidden)
    ) {
      previousVehicle = drive.vehicle;
      previousNearbyVehicle = drive.nearbyVehicle;
      const isOnFoot = drive.vehicle === null;
      const isBuggy = drive.vehicle === "buggy";
      const isSkid = drive.vehicle === "skidsteer";
      const isExcavator = drive.vehicle === "excavator";

      playerControls.hidden = !isOnFoot;
      driveControls.hidden = !isBuggy;
      skidSteerControls.hidden = !isSkid;
      excavatorControls.hidden = !isExcavator;
      driveGauge.hidden = isOnFoot;

      if (isOnFoot) {
        if (drive.nearbyVehicle) {
          const label = `Enter ${VEHICLE_LABELS[drive.nearbyVehicle]}`;
          vehiclePromptLabel.textContent = label;
          vehiclePrompt.hidden = false;
          vehicleMountButton.textContent = label;
          vehicleMountButton.title = `${label} (Enter)`;
          vehicleMountButton.hidden = false;
        } else {
          vehiclePrompt.hidden = true;
          vehicleMountButton.hidden = true;
        }
      } else {
        const label = `Exit ${VEHICLE_LABELS[drive.vehicle]}`;
        vehiclePrompt.hidden = true;
        vehicleMountButton.textContent = label;
        vehicleMountButton.title = `${label} (Enter)`;
        vehicleMountButton.hidden = false;
      }

      tuneButton.hidden = !isBuggy;
      if (!isBuggy && !tuningPanel.hidden) {
        tuningPanel.hidden = true;
        tuneButton.setAttribute("aria-expanded", "false");
      }
    }
    if (drive.vehicle !== null) {
      const speedKmh = Math.round(
        ((Math.abs(drive.speed) < 0.05 ? 0 : Math.abs(drive.speed)) / VOXELS_PER_METER) * 3.6,
      );
      const speedText = String(speedKmh);
      if (speedText !== previousSpeedText) {
        previousSpeedText = speedText;
        speedDisplay.textContent = speedText;
      }
      const gearText =
        drive.vehicle === "skidsteer" || drive.vehicle === "excavator"
          ? drive.gear < 0
            ? "R"
            : "L"
          : drive.gear < 0
            ? "R"
            : String(drive.gear);
      if (gearText !== previousGearText) {
        previousGearText = gearText;
        gear.textContent = gearText;
      }
      const rpmText = `${Math.round(drive.rpm)} RPM`;
      if (rpmText !== previousRpmText) {
        previousRpmText = rpmText;
        rpm.textContent = rpmText;
      }
      const rpmMax =
        drive.vehicle === "excavator" ? 2500 : drive.vehicle === "skidsteer" ? 3000 : REDLINE;
      const rpmFillRatio = Math.min(1, Math.max(0, drive.rpm / rpmMax));
      const rpmScale = `scaleX(${rpmFillRatio.toFixed(3)})`;
      if (rpmScale !== previousRpmScale) {
        previousRpmScale = rpmScale;
        rpmBar.style.transform = rpmScale;
      }
      const pitchDeg = drive.scoopPitchDeg ?? 0;
      const slewDeg = drive.slewDeg ?? 0;
      const bucketMode =
        drive.vehicle === "excavator"
          ? pitchDeg <= -24
            ? (drive.scoopFill ?? 0) > 0.01
              ? "Dump"
              : "Open"
            : pitchDeg < 14
              ? "Dig"
              : "Carry"
          : pitchDeg <= -24
            ? (drive.scoopFill ?? 0) > 0.01
              ? "Dump"
              : "Push"
            : pitchDeg < -4
              ? "Dig"
              : pitchDeg <= 6
                ? "Level"
                : "Carry";
      const outputText =
        drive.vehicle === "excavator"
          ? `Bucket ${Math.round((drive.scoopFill ?? 0) * 100)}% · ${bucketMode} · Slew ${slewDeg > 0 ? `+${slewDeg}` : slewDeg}°`
          : drive.vehicle === "skidsteer"
            ? `Scoop ${Math.round((drive.scoopFill ?? 0) * 100)}% · ${bucketMode} ${pitchDeg > 0 ? `+${pitchDeg}` : pitchDeg}°`
            : `${Math.round(drive.power)} hp · ${Math.round(drive.torque)} N·m`;
      if (outputText !== previousOutputText) {
        previousOutputText = outputText;
        engineOutput.textContent = outputText;
      }
    }
  }
  if (previousMaterial !== snapshot.material) {
    previousMaterial = snapshot.material;
    for (const [id, button] of materialButtons) {
      const active = id === snapshot.material;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    }
  }

  if (previousBrushRadius !== snapshot.brushRadius) {
    previousBrushRadius = snapshot.brushRadius;
    brushSlider.value = String(snapshot.brushRadius);
    brushValue.textContent = `${snapshot.brushRadius} vx`;
  }

  if (previousPaused !== snapshot.paused) {
    previousPaused = snapshot.paused;
    pauseButton.textContent = snapshot.paused ? "Resume" : "Pause";
    pauseButton.classList.toggle("is-active", snapshot.paused);
    pauseButton.setAttribute("aria-pressed", String(snapshot.paused));
  }

  if (previousTerrainStyle !== snapshot.terrainStyle) {
    previousTerrainStyle = snapshot.terrainStyle;
    const isSmooth = snapshot.terrainStyle === "smooth";
    terrainStyleButton.textContent = isSmooth ? "Smooth" : "Blocky";
    terrainStyleButton.classList.toggle("is-active", isSmooth);
    terrainStyleButton.setAttribute("aria-pressed", String(isSmooth));
  }

  if (previousLightingPreset !== snapshot.lightingPreset) {
    previousLightingPreset = snapshot.lightingPreset;
    lightingButton.textContent = LIGHTING_PRESET_LABELS[snapshot.lightingPreset];
  }

  if (previousFallback !== snapshot.rendererFallback) {
    previousFallback = snapshot.rendererFallback;
    if (snapshot.rendererFallback !== null) {
      showRendererFallback(snapshot.rendererFallback);
    } else {
      hideRendererFallback();
    }
  }

  const fpsDisplay = snapshot.paused
    ? "PAUSED"
    : snapshot.fps > 0
      ? `${Math.round(snapshot.fps)} FPS`
      : "-- FPS";
  const nextStatsText = hud.formatStats(snapshot, fpsDisplay);
  if (nextStatsText !== previousStatsText) {
    previousStatsText = nextStatsText;
    statsText.textContent = nextStatsText;
  }
}

const params = new URLSearchParams(window.location.search);
const requestedMap = params.get("map");
const initialMode: GameModeId = requestedMap === "sandbox" ? "sandbox" : "drive";
const initialDriveMap: DriveMapId = requestedMap === "proving-ground" ? "proving-ground" : "crater";
const initialTerrainStyle: TerrainStyle = params.get("style") === "blocky" ? "blocky" : "smooth";

const game = new EarthyGame({
  canvas,
  initialMode,
  initialDriveMap,
  terrainStyle: initialTerrainStyle,
  onHudUpdate: updateHud,
  onRendererFallback: showRendererFallback,
});

craterMapButton.addEventListener(
  "click",
  () => {
    game.setDriveMap("crater");
    canvas.focus({ preventScroll: true });
  },
  { signal },
);
courseMapButton.addEventListener(
  "click",
  () => {
    game.setDriveMap("proving-ground");
    canvas.focus({ preventScroll: true });
  },
  { signal },
);
sceneButton.addEventListener(
  "click",
  () => {
    game.setMode("sandbox");
    canvas.focus({ preventScroll: true });
  },
  { signal },
);
vehicleMountButton.addEventListener(
  "click",
  () => {
    game.toggleVehicleMount();
    canvas.focus({ preventScroll: true });
  },
  { signal },
);
vehiclePrompt.addEventListener(
  "click",
  () => {
    game.toggleVehicleMount();
    canvas.focus({ preventScroll: true });
  },
  { signal },
);

function updateSoundButton(): void {
  const enabled = game.engineSoundEnabled;
  soundButton.setAttribute("aria-pressed", String(enabled));
  soundButton.textContent = enabled ? "Sound on" : "Sound off";
  soundButton.removeAttribute("title");
}

soundButton.hidden = typeof AudioContext === "undefined";
soundButton.addEventListener(
  "click",
  async () => {
    try {
      await game.toggleEngineSound();
      updateSoundButton();
    } catch {
      soundButton.textContent = "Audio blocked";
      soundButton.title = "Check your browser’s audio settings and try again";
    }
  },
  { signal },
);

bindBuggyControls(
  queryRequired("#buggy-sliders"),
  queryRequired("#btn-defaults"),
  game.buggyTuning,
  signal,
);
tuneButton.addEventListener(
  "click",
  () => {
    tuningPanel.hidden = !tuningPanel.hidden;
    tuneButton.setAttribute("aria-expanded", String(!tuningPanel.hidden));
  },
  { signal },
);

for (const [id, button] of materialButtons) {
  button.addEventListener("click", () => game.setMaterial(id), { signal });
}

brushSlider.addEventListener(
  "input",
  () => {
    game.setBrushRadius(Number(brushSlider.value));
  },
  { signal },
);

pauseButton.addEventListener(
  "click",
  () => {
    game.togglePaused();
  },
  { signal },
);

stepButton.addEventListener(
  "click",
  () => {
    game.stepOnce();
  },
  { signal },
);

resetButton.addEventListener(
  "click",
  () => {
    game.resetDemo();
  },
  { signal },
);

clearButton.addEventListener(
  "click",
  () => {
    game.clearWorld();
  },
  { signal },
);

viewButton.addEventListener(
  "click",
  () => {
    game.resetView();
  },
  { signal },
);

terrainStyleButton.addEventListener(
  "click",
  () => {
    game.toggleTerrainStyle();
  },
  { signal },
);

lightingButton.addEventListener(
  "click",
  () => {
    game.cycleLightingPreset();
    canvas.focus({ preventScroll: true });
  },
  { signal },
);

immersiveButton.addEventListener(
  "click",
  () => {
    const expanded = appShell.classList.toggle("is-immersive");
    immersiveButton.textContent = expanded ? "Compact" : "Expand";
    immersiveButton.classList.toggle("is-active", expanded);
    immersiveButton.setAttribute("aria-pressed", String(expanded));
    game.syncViewportSize();
    canvas.focus({ preventScroll: true });
  },
  { signal },
);

window.addEventListener(
  "keydown",
  (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) {
      return;
    }
    if (event.key === "Escape" && !buggyHud.hidden && !tuningPanel.hidden) {
      tuneButton.click();
      tuneButton.focus();
      return;
    }
    if (
      (event.key === " " || event.key === "Enter") &&
      event.target instanceof Element &&
      event.target.closest("input, button, #buggy-hud")
    ) {
      return;
    }
    if (
      game.handleShortcut(event.key, event.repeat) &&
      (event.key === " " || event.key === "Enter")
    ) {
      event.preventDefault();
    }
  },
  { signal },
);

game.start();
const requestedVehicle = params.get("vehicle");
if (
  requestedVehicle === "buggy" ||
  requestedVehicle === "skidsteer" ||
  requestedVehicle === "excavator"
) {
  game.enterVehicle(requestedVehicle, true);
}

if (import.meta.hot) {
  import.meta.hot.accept();
  import.meta.hot.dispose(() => {
    uiAbortController.abort();
    game.dispose();
    for (const button of materialButtons.values()) {
      button.remove();
    }
    materialButtons.clear();
  });
}
