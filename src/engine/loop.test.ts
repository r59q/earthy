import { describe, expect, it } from "vitest";
import { FixedTimestepLoop, type LoopScheduler, type LoopStats } from "./loop.ts";

function createManualScheduler(): {
  scheduler: LoopScheduler;
  tick: (timestampMs: number) => void;
  hasPendingFrame: () => boolean;
} {
  let nextHandle = 1;
  let pending: { handle: number; callback: (timestampMs: number) => void } | null = null;

  return {
    scheduler: {
      requestFrame(callback) {
        const handle = nextHandle++;
        pending = { handle, callback };
        return handle;
      },
      cancelFrame(handle) {
        if (pending?.handle === handle) {
          pending = null;
        }
      },
    },
    tick(timestampMs) {
      const current = pending;
      pending = null;
      current?.callback(timestampMs);
    },
    hasPendingFrame: () => pending !== null,
  };
}

describe("FixedTimestepLoop", () => {
  it("accumulates frame deltas into fixed simulation steps", () => {
    const manual = createManualScheduler();
    const updates: number[] = [];
    const renders: LoopStats[] = [];

    const loop = new FixedTimestepLoop(
      {
        update: (dt) => updates.push(dt),
        render: (_alpha, stats) => renders.push(stats),
      },
      { stepHz: 50, scheduler: manual.scheduler },
    );

    loop.start();
    manual.tick(0);
    expect(updates).toHaveLength(0);
    expect(renders).toHaveLength(1);

    // 50ms at 50Hz (20ms/step) => 2 fixed steps with 10ms remainder.
    manual.tick(50);
    expect(updates).toEqual([0.02, 0.02]);
    expect(renders.at(-1)?.stepsLastFrame).toBe(2);

    // Next 10ms completes the 3rd step cleanly.
    manual.tick(60);
    expect(updates).toHaveLength(3);
    expect(renders.at(-1)?.stepsLastFrame).toBe(1);

    loop.stop();
    expect(manual.hasPendingFrame()).toBe(false);
  });

  it("clamps large frame spikes to prevent spiral of death", () => {
    const manual = createManualScheduler();
    let updateCount = 0;

    const loop = new FixedTimestepLoop(
      {
        update: () => {
          updateCount += 1;
        },
        render: () => {},
      },
      { stepHz: 60, maxDeltaMs: 100, maxStepsPerFrame: 3, scheduler: manual.scheduler },
    );

    loop.start();
    manual.tick(0);
    manual.tick(5_000);

    expect(updateCount).toBe(3);
    loop.stop();
  });

  it("skips simulation updates while paused, forwards interpolation alpha, and supports single-stepping", () => {
    const manual = createManualScheduler();
    let updateCount = 0;
    const alphas: number[] = [];

    const loop = new FixedTimestepLoop(
      {
        update: () => {
          updateCount += 1;
        },
        render: (alpha) => {
          alphas.push(alpha);
        },
      },
      { stepHz: 50, scheduler: manual.scheduler },
    );

    loop.start();
    manual.tick(0);
    // 10ms elapsed at 50Hz (20ms/step) -> fractional alpha = 0.5 with 0 simulation steps.
    manual.tick(10);
    expect(updateCount).toBe(0);
    expect(alphas.at(-1)).toBeCloseTo(0.5, 6);

    loop.setPaused(true);
    manual.tick(110);
    expect(updateCount).toBe(0);
    expect(alphas.at(-1)).toBe(1);

    loop.stepOnce();
    expect(updateCount).toBe(1);
    expect(alphas.at(-1)).toBe(1);

    loop.togglePaused();
    expect(loop.isPaused).toBe(false);
    loop.stop();
  });

  it("does not schedule a trailing animation frame when stop() is called inside render", () => {
    const manual = createManualScheduler();
    let renderCalls = 0;
    const loop = new FixedTimestepLoop(
      {
        update: () => {},
        render: () => {
          renderCalls += 1;
          loop.stop();
        },
      },
      { stepHz: 60, scheduler: manual.scheduler },
    );

    loop.start();
    expect(manual.hasPendingFrame()).toBe(true);

    manual.tick(100);
    expect(renderCalls).toBe(1);
    expect(loop.isRunning).toBe(false);
    expect(manual.hasPendingFrame()).toBe(false);
  });
});
