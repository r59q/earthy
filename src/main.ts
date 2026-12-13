import "./style.css";
import { EarthyGame, type GameHudSnapshot } from "./game/earthyGame.ts";
import { BRUSH_MATERIALS, type MaterialId } from "./sim/materials.ts";

function queryRequired<T extends Element>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Missing required DOM element: ${selector}`);
  }
  return el;
}

const canvas = queryRequired<HTMLCanvasElement>("#sim-canvas");
const materialGroup = queryRequired<HTMLFieldSetElement>("#material-group");
const brushSlider = queryRequired<HTMLInputElement>("#brush-size");
const brushValue = queryRequired<HTMLSpanElement>("#brush-size-value");
const pauseButton = queryRequired<HTMLButtonElement>("#btn-pause");
const stepButton = queryRequired<HTMLButtonElement>("#btn-step");
const resetButton = queryRequired<HTMLButtonElement>("#btn-reset");
const clearButton = queryRequired<HTMLButtonElement>("#btn-clear");
const statsText = queryRequired<HTMLSpanElement>("#hud-stats");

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

function updateHud(snapshot: GameHudSnapshot): void {
  for (const [id, button] of materialButtons) {
    const active = id === snapshot.material;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  }

  brushSlider.value = String(snapshot.brushRadius);
  brushValue.textContent = `${snapshot.brushRadius}px`;

  pauseButton.textContent = snapshot.paused ? "Resume" : "Pause";
  pauseButton.classList.toggle("is-active", snapshot.paused);
  pauseButton.setAttribute("aria-pressed", String(snapshot.paused));

  const fpsDisplay = snapshot.paused
    ? "PAUSED"
    : snapshot.fps > 0
      ? `${Math.round(snapshot.fps)} FPS`
      : "-- FPS";
  const countDisplay = snapshot.activeParticles.toLocaleString("en-US");
  statsText.textContent = `${fpsDisplay} · ${countDisplay} particles · ${snapshot.width}×${snapshot.height}`;
}

const game = new EarthyGame({
  canvas,
  onHudUpdate: updateHud,
});

for (const [id, button] of materialButtons) {
  button.addEventListener("click", () => game.setMaterial(id));
}

brushSlider.addEventListener("input", () => {
  game.setBrushRadius(Number(brushSlider.value));
});

pauseButton.addEventListener("click", () => {
  game.togglePaused();
});

stepButton.addEventListener("click", () => {
  game.stepOnce();
});

resetButton.addEventListener("click", () => {
  game.resetDemo();
});

clearButton.addEventListener("click", () => {
  game.clearWorld();
});

window.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) {
    return;
  }
  if (event.target instanceof HTMLInputElement && event.key === " ") {
    return;
  }

  const mappedMaterial = shortcutToMaterial.get(event.key);
  if (mappedMaterial !== undefined) {
    game.setMaterial(mappedMaterial);
    return;
  }

  switch (event.key.toLowerCase()) {
    case " ":
      event.preventDefault();
      game.togglePaused();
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
    case "[":
      game.setBrushRadius(game.radius - 1);
      break;
    case "]":
      game.setBrushRadius(game.radius + 1);
      break;
  }
});

game.start();

if (import.meta.hot) {
  import.meta.hot.dispose(() => {
    game.dispose();
  });
}
