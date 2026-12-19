import "./style.css";
import { bindBuggyControls } from "./game/buggyControls.ts";
import { EarthyGame, type GameHudSnapshot, type GameModeId } from "./game/earthyGame.ts";
import { REDLINE } from "./sim/buggyDrivetrain.ts";
import { BRUSH_MATERIALS, MATERIALS, MaterialId } from "./sim/materials.ts";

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
const buggyHud = queryRequired<HTMLElement>("#buggy-hud");
const gear = queryRequired<HTMLElement>("#drive-gear");
const rpm = queryRequired<HTMLElement>("#drive-rpm");
const rpmBar = queryRequired<HTMLElement>("#rpm-bar");
const engineOutput = queryRequired<HTMLElement>("#drive-output");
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
    stageHint: "Drag to orbit · Wheel zoom · V reset view · R restart drive",
    showDriveControls: true,
    formatStats(snapshot, fpsDisplay) {
      if (!snapshot.drive) {
        return fpsDisplay;
      }
      const surfaces = Array.from(new Set(snapshot.drive.contacts), (id) =>
        id === MaterialId.Empty ? "Air" : MATERIALS[id].label,
      );
      const speed = Math.abs(snapshot.drive.speed) < 0.05 ? 0 : snapshot.drive.speed;
      return `${fpsDisplay} · ${speed.toFixed(1)} vx/s · ${surfaces.join(" + ")}`;
    },
  },
};

let previousMode: GameModeId | undefined;

function updateHud(snapshot: GameHudSnapshot): void {
  const hud = MODE_HUD[snapshot.mode];
  if (previousMode !== snapshot.mode) {
    previousMode = snapshot.mode;
    sandboxTools.hidden = !snapshot.capabilities.brush;
    clearButton.hidden = !snapshot.capabilities.clear;
    driveControls.hidden = !hud.showDriveControls;
    buggyHud.hidden = !hud.showDriveControls;
    updateSoundButton();
    sceneButton.textContent = hud.switchButtonLabel;
    canvas.classList.toggle("driving", snapshot.capabilities.primaryDragOrbits);
    stageHint.textContent = hud.stageHint;
  }
  if (snapshot.drive) {
    const drive = snapshot.drive;
    gear.textContent = drive.gear < 0 ? "R" : String(drive.gear);
    rpm.textContent = `${Math.round(drive.rpm)} RPM`;
    rpmBar.style.width = `${(drive.rpm / REDLINE) * 100}%`;
    engineOutput.textContent = `${Math.round(drive.power)} hp · ${Math.round(drive.torque)} N·m`;
  }
  for (const [id, button] of materialButtons) {
    const active = id === snapshot.material;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  }

  brushSlider.value = String(snapshot.brushRadius);
  brushValue.textContent = `${snapshot.brushRadius} vx`;

  pauseButton.textContent = snapshot.paused ? "Resume" : "Pause";
  pauseButton.classList.toggle("is-active", snapshot.paused);
  pauseButton.setAttribute("aria-pressed", String(snapshot.paused));

  if (snapshot.rendererFallback !== null) {
    showRendererFallback(snapshot.rendererFallback);
  } else {
    hideRendererFallback();
  }

  const fpsDisplay = snapshot.paused
    ? "PAUSED"
    : snapshot.fps > 0
      ? `${Math.round(snapshot.fps)} FPS`
      : "-- FPS";
  statsText.textContent = hud.formatStats(snapshot, fpsDisplay);
}

const game = new EarthyGame({
  canvas,
  onHudUpdate: updateHud,
  onRendererFallback: showRendererFallback,
});

sceneButton.addEventListener("click", () => game.toggleDrive(), { signal });

function updateSoundButton(): void {
  const enabled = game.engineSoundEnabled;
  soundButton.setAttribute("aria-pressed", String(enabled));
  soundButton.textContent = enabled ? "Sound on" : "Sound off";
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
      event.target.closest("input, #buggy-hud")
    ) {
      return;
    }
    if (game.handleShortcut(event.key, event.repeat) && event.key === " ") {
      event.preventDefault();
    }
  },
  { signal },
);

game.start();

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
