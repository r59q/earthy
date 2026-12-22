import { afterEach, describe, expect, it, vi } from "vitest";
import { EngineSound, fillEngineBuffer } from "./engineSound.ts";

afterEach(() => vi.unstubAllGlobals());

describe("buggy engine sound", () => {
  it.each([44100, 48000])("generates a centered, audible loop at %i Hz", (rate) => {
    const samples = new Float32Array(rate);
    fillEngineBuffer(samples);
    expect(samples.reduce((sum, x) => sum + x, 0) / rate).toBeCloseTo(0, 6);
    expect(samples.every((x) => Math.abs(x) <= 1)).toBe(true);
    expect(samples.some((x) => x > 0.25)).toBe(true);
    expect(samples.some((x) => x < -0.25)).toBe(true);
  });

  it("tracks RPM and torque, mutes while paused or hidden and tears down the graph", async () => {
    const page = Object.assign(new EventTarget(), { hidden: false });
    vi.stubGlobal("document", page);
    const rate = vi.fn();
    const cutoff = vi.fn();
    const gain = vi.fn();
    const stop = vi.fn();
    const close = vi.fn();
    const connect = (next: unknown) => next;
    const disconnect = vi.fn();
    vi.stubGlobal(
      "AudioContext",
      class {
        sampleRate = 44100;
        currentTime = 0;
        createBuffer = () => ({ getChannelData: () => new Float32Array(this.sampleRate) });
        createBufferSource = () => ({
          playbackRate: { setTargetAtTime: rate },
          start: vi.fn(),
          stop,
          connect,
          disconnect,
        });
        createBiquadFilter = () => ({
          frequency: { setTargetAtTime: cutoff },
          connect,
          disconnect,
        });
        createGain = () => ({ gain: { setTargetAtTime: gain }, connect, disconnect });
        resume = vi.fn();
        close = close;
      },
    );
    const sound = new EngineSound();
    await sound.start();
    sound.update(950, 0, false);
    sound.update(4200, 120, false);
    for (const param of [rate, cutoff, gain]) {
      expect(param.mock.calls[1]?.[0]).toBeGreaterThan(param.mock.calls[0]?.[0]);
    }
    sound.update(4200, 120, true);
    expect(gain.mock.lastCall?.[0]).toBe(0);
    page.hidden = true;
    page.dispatchEvent(new Event("visibilitychange"));
    expect(gain.mock.lastCall?.[0]).toBe(0);
    sound.dispose();
    // Repeated dispose calls must be idempotent and never double-close or throw.
    expect(() => sound.dispose()).not.toThrow();
    expect(stop).toHaveBeenCalledOnce();
    expect(close).toHaveBeenCalledOnce();
    expect(disconnect).toHaveBeenCalledTimes(3);
    gain.mockClear();
    page.dispatchEvent(new Event("visibilitychange"));
    expect(gain).not.toHaveBeenCalled();
  });
});
