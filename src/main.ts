import "./style.css";
import { bindBuggyControls } from "./game/buggyControls.ts";
import {
  type DriveVehicleId,
  EarthyGame,
  type GameHudSnapshot,
  type GameModeId,
  type TerrainStyle,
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
const sceneButton = queryRequired<HTMLButtonElement>("#btn-scene");
const sandboxTools = queryRequired<HTMLDivElement>("#sandbox-tools");
const driveControls = queryRequired<HTMLDivElement>("#drive-controls");
const skidSteerControls = queryRequired<HTMLDivElement>("#skidsteer-controls");
const buggyHud = queryRequired<HTMLElement>("#buggy-hud");
const speedDisplay = queryRequired<HTMLElement>("#drive-speed");
const gear = queryRequired<HTMLElement>("#drive-gear");
const rpm = queryRequired<HTMLElement>("#drive-rpm");
const rpmBar = queryRequired<HTMLElement>("#rpm-bar");
const engineOutput = queryRequired<HTMLElement>("#drive-output");
const vehicleButton = queryRequired<HTMLButtonElement>("#btn-vehicle");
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
  readonly switchButtonLabel: string;
  readonly stageHint: string;
  readonly showDriveControls: boolean;
  formatStats(snapshot: GameHudSnapshot, fpsDisplay: string): string;
}

const MODE_HUD: Readonly<Record<GameModeId, ModeHudConfig>> = {
  sandbox: {
    switchButtonLabel: "Drive buggy",
    stageHint: "Left-drag paint · Right-drag or Alt-drag orbit · Wheel zoom · V reset view",
    showDriveControls: false,
    formatStats(snapshot, fpsDisplay) {
      const countDisplay = snapshot.activeParticles.toLocaleString("en-US");
      return `${fpsDisplay} · ${countDisplay} voxels · ${snapshot.width}×${snapshot.height}×${snapshot.depth}`;
    },
  },
  drive: {
    switchButtonLabel: "Boulder demo",
    stageHint: "Drag to orbit · Wheel zoom · V reset view · Tab swap vehicle · R restart drive",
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
      if (snapshot.drive.vehicle === "skidsteer") {
        const fillPct = Math.round((snapshot.drive.scoopFill ?? 0) * 100);
        const liftTag = snapshot.drive.scoopSupporting ? " · Nose lift" : "";
        return `${fpsDisplay} · ${kmh.toFixed(0)} km/h · Scoop ${fillPct}%${liftTag} · ${surfaces.join(" + ")}`;
      }
      return `${fpsDisplay} · ${kmh.toFixed(0)} km/h (${speed.toFixed(1)} vx/s) · ${surfaces.join(" + ")}`;
    },
  },
};

let previousMode: GameModeId | undefined;
let previousVehicle: DriveVehicleId | undefined;
let previousMaterial: MaterialId | undefined;
let previousBrushRadius: number | undefined;
let previousPaused: boolean | undefined;
let previousTerrainStyle: TerrainStyle | undefined;
let previousFallback: string | null | undefined;
let previousSpeedText = "";
let previousGearText = "";
let previousRpmText = "";
let previousRpmClip = "";
let previousOutputText = "";
let previousStatsText = "";

function updateHud(snapshot: GameHudSnapshot): void {
  const hud = MODE_HUD[snapshot.mode];
  if (previousMode !== snapshot.mode) {
    previousMode = snapshot.mode;
    sandboxTools.hidden = !snapshot.capabilities.brush;
    clearButton.hidden = !snapshot.capabilities.clear;
    buggyHud.hidden = !hud.showDriveControls;
    if (!hud.showDriveControls) {
      driveControls.hidden = true;
      skidSteerControls.hidden = true;
    }
    updateSoundButton();
    sceneButton.textContent = hud.switchButtonLabel;
    canvas.classList.toggle("driving", snapshot.capabilities.primaryDragOrbits);
    stageHint.textContent = hud.stageHint;
  }
  if (snapshot.drive) {
    const drive = snapshot.drive;
    if (previousVehicle !== drive.vehicle || (driveControls.hidden && skidSteerControls.hidden)) {
      previousVehicle = drive.vehicle;
      const isSkid = drive.vehicle === "skidsteer";
      driveControls.hidden = isSkid;
      skidSteerControls.hidden = !isSkid;
      vehicleButton.textContent = isSkid ? "Buggy" : "Skid-steer";
      vehicleButton.title = isSkid ? "Swap to buggy (Tab)" : "Swap to skid-steer (Tab)";
      tuneButton.hidden = isSkid;
      if (isSkid && !tuningPanel.hidden) {
        tuningPanel.hidden = true;
        tuneButton.setAttribute("aria-expanded", "false");
      }
    }
    const speedKmh = Math.round(
      ((Math.abs(drive.speed) < 0.05 ? 0 : Math.abs(drive.speed)) / VOXELS_PER_METER) * 3.6,
    );
    const speedText = String(speedKmh);
    if (speedText !== previousSpeedText) {
      previousSpeedText = speedText;
      speedDisplay.textContent = speedText;
    }
    const gearText =
      drive.vehicle === "skidsteer"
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
    const rpmMax = drive.vehicle === "skidsteer" ? 3000 : REDLINE;
    const rpmFillPct = Math.min(100, Math.max(0, (drive.rpm / rpmMax) * 100));
    const rpmClip = `inset(0 ${(100 - rpmFillPct).toFixed(1)}% 0 0)`;
    if (rpmClip !== previousRpmClip) {
      previousRpmClip = rpmClip;
      rpmBar.style.clipPath = rpmClip;
    }
    const pitchDeg = drive.scoopPitchDeg ?? 0;
    const bucketMode =
      pitchDeg <= -24
        ? (drive.scoopFill ?? 0) > 0.01
          ? "Dump"
          : "Push"
        : pitchDeg < -4
          ? "Dig"
          : pitchDeg <= 6
            ? "Level"
            : "Carry";
    const outputText =
      drive.vehicle === "skidsteer"
        ? `Scoop ${Math.round((drive.scoopFill ?? 0) * 100)}% · ${bucketMode} ${pitchDeg > 0 ? `+${pitchDeg}` : pitchDeg}°`
        : `${Math.round(drive.power)} hp · ${Math.round(drive.torque)} N·m`;
    if (outputText !== previousOutputText) {
      previousOutputText = outputText;
      engineOutput.textContent = outputText;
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

const game = new EarthyGame({
  canvas,
  initialMode: "drive",
  onHudUpdate: updateHud,
  onRendererFallback: showRendererFallback,
});

sceneButton.addEventListener("click", () => game.toggleDrive(), { signal });
vehicleButton.addEventListener("click", () => game.toggleVehicle(), { signal });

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
      event.key === " " &&
      event.target instanceof Element &&
      event.target.closest("input, button, #buggy-hud")
    ) {
      return;
    }
    if (
      game.handleShortcut(event.key, event.repeat) &&
      (event.key === " " || event.key === "Tab")
    ) {
      event.preventDefault();
    }
  },
  { signal },
);

game.start();
const params = new URLSearchParams(window.location.search);
if (params.get("vehicle") === "skidsteer") {
  game.setVehicle("skidsteer");
}
if (params.get("style") === "blocky") {
  game.setTerrainStyle("blocky");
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
