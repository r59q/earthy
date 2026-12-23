import type { DrivingCommand } from "../sim/buggy.ts";
import type { ExcavatorCommand } from "../sim/excavator.ts";
import type { SkidSteerCommand } from "../sim/skidSteer.ts";

const DRIVE_KEYS = new Set([
  "w",
  "a",
  "s",
  "d",
  "b",
  "c",
  "q",
  "e",
  "f",
  "g",
  "i",
  "j",
  "k",
  "l",
  "u",
  "o",
  " ",
  "shift",
  "arrowup",
  "arrowleft",
  "arrowdown",
  "arrowright",
]);

/** A drive owns its held keys. Each fixed step reads the same command object. */
export class DrivingInput implements DrivingCommand, SkidSteerCommand, ExcavatorCommand {
  private readonly held = new Set<string>();
  private readonly events = new AbortController();
  private readonly ignoreSelector: string | null;

  constructor(ignoreSelector: string | null = "#buggy-hud") {
    this.ignoreSelector = ignoreSelector;
    if (typeof window === "undefined") {
      return;
    }
    const { signal } = this.events;
    window.addEventListener("keydown", this.onKeyDown, { signal });
    window.addEventListener("keyup", this.onKeyUp, { signal });
    window.addEventListener("blur", this.clear, { signal });
    window.document?.addEventListener("visibilitychange", this.clear, { signal });
  }

  get throttle(): number {
    return this.pressed("w", "arrowup") - this.pressed("s", "arrowdown");
  }

  get steer(): number {
    return this.pressed("d", "arrowright") - this.pressed("a", "arrowleft");
  }

  get brake(): number {
    return Number(this.held.has("b"));
  }

  get handbrake(): number {
    return Number(this.held.has(" "));
  }

  /** Loader boom raise (`E` -> `+1`) / lower (`Q` -> `-1`). */
  get boom(): number {
    return Number(this.held.has("e")) - Number(this.held.has("q"));
  }

  /** Loader bucket curl back (`F` -> `+1`) / dump forward (`G` -> `-1`). */
  get bucketTilt(): number {
    return Number(this.held.has("f")) - Number(this.held.has("g"));
  }

  /** One-tap bucket auto-level (`C`) bringing the cutting floor parallel to the horizon. */
  get bucketLevel(): boolean {
    return this.held.has("c");
  }

  /** Excavator turret slew right (`E` or `L` -> `+1`) / left (`Q` or `J` -> `-1`). */
  get slew(): number {
    return this.pressed("e", "l") - this.pressed("q", "j");
  }

  /** Excavator main boom raise (`I` -> `+1`) / lower (`K` -> `-1`). */
  get excavatorBoom(): number {
    return Number(this.held.has("i")) - Number(this.held.has("k"));
  }

  /** Excavator dipper stick extend out (`O` -> `+1`) / crowd in (`U` -> `-1`). */
  get stick(): number {
    return Number(this.held.has("o")) - Number(this.held.has("u"));
  }

  /** One-tap excavator arm & turret stow (`C`) returning to travel pose. */
  get stow(): boolean {
    return this.held.has("c");
  }

  /** On-foot forward/back movement (`W`/`Up` -> `+1`, `S`/`Down` -> `-1`). */
  get moveForward(): number {
    return this.throttle;
  }

  /** On-foot strafe right/left (`D`/`Right` -> `+1`, `A`/`Left` -> `-1`). */
  get moveRight(): number {
    return this.steer;
  }

  /** On-foot jump (`Space`). */
  get jump(): boolean {
    return this.held.has(" ");
  }

  /** On-foot sprint (`Shift`). */
  get sprint(): boolean {
    return this.held.has("shift");
  }

  /** Clear all currently held movement/driving keys. */
  resetKeys(): void {
    this.clear();
  }

  dispose(): void {
    this.events.abort();
    this.clear();
  }

  private pressed(letter: string, arrow: string): number {
    return Number(this.held.has(letter) || this.held.has(arrow));
  }

  private readonly onKeyDown = (event: KeyboardEvent): void => {
    const key = event.key.toLowerCase();
    if (event.metaKey || event.ctrlKey || event.altKey || !DRIVE_KEYS.has(key)) {
      return;
    }
    // Keep arrow keys available to adjust focused range controls, and Space available for focused buttons/sliders.
    const target = event.target as HTMLElement | null;
    if (key.startsWith("arrow") && target?.tagName === "INPUT") {
      return;
    }
    if (
      key === " " &&
      (target?.tagName === "BUTTON" ||
        target?.tagName === "INPUT" ||
        (this.ignoreSelector !== null &&
          typeof target?.closest === "function" &&
          target.closest(this.ignoreSelector) !== null))
    ) {
      return;
    }
    event.preventDefault();
    // A repeat after blur or a restart must not revive an old command.
    if (!event.repeat) {
      this.held.add(key);
    }
  };

  private readonly onKeyUp = (event: KeyboardEvent): void => {
    this.held.delete(event.key.toLowerCase());
  };

  private readonly clear = (): void => {
    this.held.clear();
  };
}
