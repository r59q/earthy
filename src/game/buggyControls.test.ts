import { afterEach, describe, expect, it, vi } from "vitest";
import { BUGGY_RANGES, BuggyTuning } from "../sim/buggyTuning.ts";
import { bindBuggyControls } from "./buggyControls.ts";

class FakeElement extends EventTarget {
  readonly tagName: string;
  readonly children: (FakeElement | string)[] = [];
  readonly attributes = new Map<string, string>();
  readonly styleProps = new Map<string, string>();
  textContent = "";
  type = "";
  name = "";
  min = "";
  max = "";
  step = "";
  className = "";
  value = "";

  constructor(tagName: string) {
    super();
    this.tagName = tagName.toUpperCase();
  }

  get valueAsNumber(): number {
    return Number(this.value);
  }

  readonly style = {
    setProperty: (prop: string, val: string) => {
      this.styleProps.set(prop, val);
    },
  };

  setAttribute(name: string, val: string): void {
    this.attributes.set(name, val);
  }

  append(...nodes: (FakeElement | string)[]): void {
    this.children.push(...nodes);
  }

  replaceChildren(...nodes: (FakeElement | string)[]): void {
    this.children.length = 0;
    this.children.push(...nodes);
  }
}

function findElements(root: FakeElement, tagName: string): FakeElement[] {
  const result: FakeElement[] = [];
  for (const child of root.children) {
    if (child instanceof FakeElement) {
      if (child.tagName === tagName) {
        result.push(child);
      }
      result.push(...findElements(child, tagName));
    }
  }
  return result;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("bindBuggyControls", () => {
  it("renders a Steering Column speed slider, updates tuning live, restores defaults, and cleans up on abort", () => {
    vi.stubGlobal("document", {
      createElement: (tag: string) => new FakeElement(tag),
    });

    const controls = new FakeElement("div");
    const defaults = new FakeElement("button");
    const tuning = new BuggyTuning();
    const abort = new AbortController();

    bindBuggyControls(
      controls as unknown as HTMLElement,
      defaults as unknown as HTMLButtonElement,
      tuning,
      abort.signal,
    );

    const legends = findElements(controls, "LEGEND").map((el) => el.textContent);
    expect(legends).toContain("Steering");
    expect(legends).toContain("World");

    const sliders = findElements(controls, "INPUT");
    const steerSlider = sliders.find((el) => el.name === "steeringSpeed");
    expect(steerSlider).toBeDefined();
    if (!steerSlider) throw new Error("Missing steeringSpeed slider");

    const gravitySlider = sliders.find((el) => el.name === "gravity");
    expect(gravitySlider).toBeDefined();
    if (!gravitySlider) throw new Error("Missing gravity slider");
    expect(gravitySlider.min).toBe(String(BUGGY_RANGES.gravity.min));
    expect(gravitySlider.max).toBe(String(BUGGY_RANGES.gravity.max));
    expect(gravitySlider.step).toBe(String(BUGGY_RANGES.gravity.step));
    expect(gravitySlider.value).toBe(String(BUGGY_RANGES.gravity.initial));
    expect(gravitySlider.attributes.get("aria-valuetext")).toBe("1.00 g");

    gravitySlider.value = "0.5";
    gravitySlider.dispatchEvent(new Event("input"));
    expect(tuning.gravity).toBe(0.5);
    expect(gravitySlider.attributes.get("aria-valuetext")).toBe("0.50 g");

    expect(steerSlider.min).toBe(String(BUGGY_RANGES.steeringSpeed.min));
    expect(steerSlider.max).toBe(String(BUGGY_RANGES.steeringSpeed.max));
    expect(steerSlider.step).toBe(String(BUGGY_RANGES.steeringSpeed.step));
    expect(steerSlider.value).toBe(String(BUGGY_RANGES.steeringSpeed.initial));
    expect(steerSlider.attributes.get("aria-valuetext")).toBe(
      `${BUGGY_RANGES.steeringSpeed.initial} °/s`,
    );

    // Adjust slider -> updates BuggyTuning and formatted display immediately.
    steerSlider.value = "360";
    steerSlider.dispatchEvent(new Event("input"));
    expect(tuning.steeringSpeed).toBe(360);
    expect(steerSlider.attributes.get("aria-valuetext")).toBe("360 °/s");

    // Restore defaults resets steeringSpeed and gravity back to their initial values.
    defaults.dispatchEvent(new Event("click"));
    expect(tuning.steeringSpeed).toBe(BUGGY_RANGES.steeringSpeed.initial);
    expect(steerSlider.value).toBe(String(BUGGY_RANGES.steeringSpeed.initial));
    expect(steerSlider.attributes.get("aria-valuetext")).toBe(
      `${BUGGY_RANGES.steeringSpeed.initial} °/s`,
    );
    expect(tuning.gravity).toBe(BUGGY_RANGES.gravity.initial);
    expect(gravitySlider.value).toBe(String(BUGGY_RANGES.gravity.initial));
    expect(gravitySlider.attributes.get("aria-valuetext")).toBe("1.00 g");

    // Aborting tears down generated controls cleanly.
    abort.abort();
    expect(controls.children).toHaveLength(0);
  });
});
