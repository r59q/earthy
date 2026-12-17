export interface LoopCallbacks {
  update: (fixedDtSeconds: number) => void;
  render: (alpha: number, stats: LoopStats) => void;
}

export interface LoopStats {
  fps: number;
  stepsLastFrame: number;
  paused: boolean;
  /** Clamped frame delta in seconds from the scheduler timestamp (0 on the initial frame). */
  frameDeltaSeconds: number;
}

export interface LoopScheduler {
  requestFrame: (callback: (timestampMs: number) => void) => number;
  cancelFrame: (handle: number) => void;
}

export interface FixedTimestepLoopOptions {
  stepHz?: number;
  maxDeltaMs?: number;
  maxStepsPerFrame?: number;
  scheduler?: LoopScheduler;
}

const DEFAULT_SCHEDULER: LoopScheduler = {
  requestFrame: (callback) => globalThis.requestAnimationFrame(callback),
  cancelFrame: (handle) => globalThis.cancelAnimationFrame(handle),
};

/**
 * Deterministic fixed-timestep simulation loop with frame clamping and
 * smoothed FPS telemetry. Decoupled from the DOM for headless testing.
 */
export class FixedTimestepLoop {
  private readonly callbacks: LoopCallbacks;
  private readonly stepMs: number;
  private readonly stepSeconds: number;
  private readonly maxDeltaMs: number;
  private readonly maxStepsPerFrame: number;
  private readonly scheduler: LoopScheduler;

  private running = false;
  private paused = false;
  private rafHandle: number | null = null;
  private lastTimestampMs: number | null = null;
  private accumulatorMs = 0;
  private smoothedFps = 0;

  constructor(callbacks: LoopCallbacks, options: FixedTimestepLoopOptions = {}) {
    const stepHz = options.stepHz ?? 60;
    if (stepHz <= 0) {
      throw new RangeError("stepHz must be positive");
    }

    this.callbacks = callbacks;
    this.stepMs = 1000 / stepHz;
    this.stepSeconds = 1 / stepHz;
    this.maxDeltaMs = options.maxDeltaMs ?? 100;
    this.maxStepsPerFrame = options.maxStepsPerFrame ?? 5;
    this.scheduler = options.scheduler ?? DEFAULT_SCHEDULER;
  }

  get isRunning(): boolean {
    return this.running;
  }

  get isPaused(): boolean {
    return this.paused;
  }

  start(): void {
    if (this.running) {
      return;
    }
    this.running = true;
    this.lastTimestampMs = null;
    this.accumulatorMs = 0;
    this.rafHandle = this.scheduler.requestFrame(this.onFrame);
  }

  stop(): void {
    if (!this.running) {
      return;
    }
    this.running = false;
    if (this.rafHandle !== null) {
      this.scheduler.cancelFrame(this.rafHandle);
      this.rafHandle = null;
    }
    this.lastTimestampMs = null;
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (paused) {
      this.accumulatorMs = 0;
    }
  }

  togglePaused(): boolean {
    this.setPaused(!this.paused);
    return this.paused;
  }

  /** Advance exactly one fixed simulation tick and render the new authoritative state immediately. */
  stepOnce(): void {
    this.callbacks.update(this.stepSeconds);
    this.callbacks.render(1, {
      fps: this.smoothedFps,
      stepsLastFrame: 1,
      paused: this.paused,
      frameDeltaSeconds: this.stepSeconds,
    });
  }

  private readonly onFrame = (timestampMs: number): void => {
    if (!this.running) {
      return;
    }

    let steps = 0;
    let frameDeltaSeconds = 0;
    if (this.lastTimestampMs !== null) {
      const rawDeltaMs = Math.max(0, timestampMs - this.lastTimestampMs);
      frameDeltaSeconds = Math.min(rawDeltaMs, this.maxDeltaMs) * 0.001;
      if (rawDeltaMs > 0) {
        const instantFps = 1000 / rawDeltaMs;
        this.smoothedFps =
          this.smoothedFps === 0 ? instantFps : this.smoothedFps * 0.9 + instantFps * 0.1;
      }

      if (!this.paused) {
        const clampedDeltaMs = Math.min(rawDeltaMs, this.maxDeltaMs);
        this.accumulatorMs += clampedDeltaMs;

        while (this.accumulatorMs >= this.stepMs && steps < this.maxStepsPerFrame) {
          this.callbacks.update(this.stepSeconds);
          this.accumulatorMs -= this.stepMs;
          steps += 1;
        }

        if (steps === this.maxStepsPerFrame && this.accumulatorMs >= this.stepMs) {
          this.accumulatorMs = 0;
        }
      }
    }

    this.lastTimestampMs = timestampMs;
    const alpha = this.paused ? 1 : this.accumulatorMs / this.stepMs;

    this.callbacks.render(alpha, {
      fps: this.smoothedFps,
      stepsLastFrame: steps,
      paused: this.paused,
      frameDeltaSeconds,
    });

    this.rafHandle = this.scheduler.requestFrame(this.onFrame);
  };
}
