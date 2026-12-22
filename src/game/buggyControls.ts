import { BUGGY_RANGES, type BuggySetting, type BuggyTuning } from "../sim/buggyTuning.ts";

const groups: readonly (readonly [string, ...BuggySetting[]])[] = [
  ["Powertrain", "horsepower", "differential"],
  ["Suspension", "stiffness", "damping"],
  ["Steering", "steeringSpeed"],
  ["Tires", "friction", "pressure"],
  ["World", "gravity"],
];

const labels: Record<BuggySetting, string> = {
  horsepower: "Engine power",
  differential: "Limited slip",
  stiffness: "Spring rate",
  damping: "Damping",
  steeringSpeed: "Column speed",
  friction: "Friction",
  pressure: "Pressure",
  gravity: "Gravity",
};

function display(key: BuggySetting, value: number): string {
  if (key === "horsepower") return `${value} hp`;
  if (key === "steeringSpeed") return `${Math.round(value)} °/s`;
  if (key === "gravity") return `${value.toFixed(2)} g`;
  if (key === "differential" || key === "damping") return `${Math.round(value * 100)}%`;
  return `${value.toFixed(2)}×`;
}

export function bindBuggyControls(
  controls: HTMLElement,
  defaults: HTMLButtonElement,
  tuning: BuggyTuning,
  signal: AbortSignal,
): void {
  const resetters: Array<() => void> = [];
  for (const [title, ...keys] of groups) {
    const group = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = title;
    group.append(legend);
    for (const key of keys) {
      const row = document.createElement("label");
      const slider = document.createElement("input");
      const value = document.createElement("span");
      const { min, max, step, initial } = BUGGY_RANGES[key];
      slider.type = "range";
      slider.name = key;
      slider.min = String(min);
      slider.max = String(max);
      slider.step = String(step);
      slider.className = "brush-slider";
      slider.value = String(tuning[key]);
      value.setAttribute("aria-hidden", "true");
      function update() {
        tuning.set(key, slider.valueAsNumber);
        const text = display(key, tuning[key]);
        value.textContent = text;
        slider.setAttribute("aria-valuetext", text);
        slider.style.setProperty("--fill", `${((tuning[key] - min) / (max - min)) * 100}%`);
      }
      slider.addEventListener("input", update, { signal });
      resetters.push(() => {
        slider.value = String(initial);
        update();
      });
      update();
      row.append(labels[key], value, slider);
      group.append(row);
    }
    controls.append(group);
  }
  defaults.addEventListener(
    "click",
    () => {
      for (let i = 0; i < resetters.length; i += 1) {
        resetters[i]?.();
      }
    },
    { signal },
  );
  signal.addEventListener("abort", () => controls.replaceChildren(), { once: true });
}
