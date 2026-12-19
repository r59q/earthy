import type { DrivingCommand } from "../sim/buggy.ts";

const DRIVE_KEYS = new Set([
  "w",
  "a",
  "s",
  "d",
  "b",
  "arrowup",
  "arrowleft",
  "arrowdown",
  "arrowright",
]);

/** A drive owns its held keys. Each fixed step reads the same command object. */
export class DrivingInput implements DrivingCommand {
  private readonly held = new Set<string>();
  private readonly events = new AbortController();

  constructor() {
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
    // Keep arrow keys available to adjust focused range controls.
    if (key.startsWith("arrow") && (event.target as HTMLElement | null)?.tagName === "INPUT") {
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
