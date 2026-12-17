import "./style.css";
import { EarthyGame, type GameHudSnapshot } from "./game/earthyGame.ts";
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
const shortcutToMaterial = new Map<string, MaterialId>();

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
  shortcutToMaterial.set(spec.shortcut, spec.id);
}

function showRendererFallback(reason: string): void {
  fallbackReasonText.textContent = reason;
  fallbackBanner.hidden = false;
}

function hideRendererFallback(): void {
  fallbackBanner.hidden = true;
  fallbackReasonText.textContent = "";
}

let previousDriving: boolean | undefined;

function updateHud(snapshot: GameHudSnapshot): void {
  const driving = snapshot.drive !== null;
  if (previousDriving !== driving) {
    previousDriving = driving;
    sandboxTools.hidden = driving;
    driveControls.hidden = !driving;
    sceneButton.textContent = driving ? "Boulder demo" : "Drive buggy";
    canvas.classList.toggle("driving", driving);
    stageHint.textContent = driving
      ? "Drag to orbit · Wheel zoom · V reset view · R restart drive"
      : "Left-drag paint · Right-drag or Alt-drag orbit · Wheel zoom · V reset view";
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
  if (snapshot.drive) {
    const surfaces = Array.from(new Set(snapshot.drive.contacts), (id) =>
      id === MaterialId.Empty ? "Air" : MATERIALS[id].label,
    );
    const speed = Math.abs(snapshot.drive.speed) < 0.05 ? 0 : snapshot.drive.speed;
    statsText.textContent = `${fpsDisplay} · ${speed.toFixed(1)} vx/s · ${surfaces.join(" + ")}`;
  } else {
    const countDisplay = snapshot.activeParticles.toLocaleString("en-US");
    statsText.textContent = `${fpsDisplay} · ${countDisplay} voxels · ${snapshot.width}×${snapshot.height}×${snapshot.depth}`;
  }
}

const game = new EarthyGame({
  canvas,
  onHudUpdate: updateHud,
  onRendererFallback: showRendererFallback,
});

sceneButton.addEventListener("click", () => game.toggleDrive(), { signal });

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
    if (event.target instanceof HTMLInputElement && event.key === " ") {
      return;
    }

    if (!game.buggy) {
      const mappedMaterial = shortcutToMaterial.get(event.key);
      if (mappedMaterial !== undefined) {
        game.setMaterial(mappedMaterial);
        return;
      }
      if (event.key === "[" || event.key === "]") {
        game.setBrushRadius(game.radius + (event.key === "[" ? -1 : 1));
        return;
      }
    }

    switch (event.key.toLowerCase()) {
      case " ":
        event.preventDefault();
        if (!event.repeat) game.togglePaused();
        break;
      case ".":
        game.stepOnce();
        break;
      case "r":
        game.resetDemo();
        break;
      case "c":
        game.clearWorld();
        break;
      case "v":
      case "0":
        game.resetView();
        break;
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
