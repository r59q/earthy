import { REDLINE } from "../sim/buggyDrivetrain.ts";
import { SeededRng } from "../sim/prng.ts";

const REFERENCE_RPM = 1800;

const cachedSamplesByRate = new Map<number, Float32Array>();

function getEngineSamples(sampleRate: number): Float32Array {
  let samples = cachedSamplesByRate.get(sampleRate);
  if (!samples) {
    samples = new Float32Array(sampleRate);
    fillEngineBuffer(samples);
    cachedSamplesByRate.set(sampleRate, samples);
  }
  return samples;
}

/** Synthesize a seamless second of uneven exhaust pulses from a four-stroke
 * inline four. Each firing excites a short, noisy, decaying resonance. */
export function fillEngineBuffer(samples: Float32Array): void {
  const rng = new SeededRng();
  const firings = REFERENCE_RPM / 30;
  const pulseLength = samples.length / firings;
  const tau = 2 * Math.PI;
  samples.fill(0);
  for (let i = 0; i < firings; i++) {
    const start = Math.round((i + rng.nextRange(0, 0.045)) * pulseLength);
    const strength = rng.nextRange(0.75, 1) * (i % 2 ? 0.78 : 1);
    for (let j = 0; j < pulseLength * 3; j++) {
      const t = j / pulseLength;
      const envelope = strength * (1 - Math.exp(-32 * t)) * Math.exp(-2.2 * t);
      const note = Math.sin(tau * t) + 0.65 * Math.sin(tau * 2.4 * t) + 0.3 * Math.sin(tau * 5 * t);
      const index = (start + j) % samples.length;
      samples[index] = (samples[index] ?? 0) + envelope * (note + rng.nextRange(-0.65, 0.65));
    }
  }
  // Remove the DC offset from the fast attack and longer decay of each pulse.
  let sum = 0;
  for (let i = 0; i < samples.length; i += 1) {
    sum += samples[i] ?? 0;
  }
  const mean = sum / samples.length;
  for (let i = 0; i < samples.length; i++) {
    samples[i] = ((samples[i] ?? 0) - mean) * 0.65;
  }
}

/** Created only by the sound button. The browser smooths targets between frames. */
export class EngineSound {
  private readonly context = new AudioContext();
  private readonly exhaust = this.context.createBufferSource();
  private readonly filter = this.context.createBiquadFilter();
  private readonly volume = this.context.createGain();
  private disposed = false;
  private lastPausedMuted = false;

  constructor() {
    const { context, exhaust, filter, volume } = this;
    const buffer = context.createBuffer(1, context.sampleRate, context.sampleRate);
    buffer.getChannelData(0).set(getEngineSamples(context.sampleRate));
    exhaust.buffer = buffer;
    exhaust.loop = true;
    filter.type = "lowpass";
    volume.gain.value = 0;
    exhaust.connect(filter).connect(volume).connect(context.destination);
    exhaust.start();
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", this.onVisibilityChange);
    }
  }

  start(): Promise<void> {
    return this.context.resume();
  }

  update(rpm: number, torque: number, paused: boolean): void {
    if (this.disposed) {
      return;
    }
    const hidden = typeof document !== "undefined" && document.hidden;
    const muted = paused || hidden;
    if (muted && this.lastPausedMuted) {
      return;
    }
    this.lastPausedMuted = muted;

    const now = this.context.currentTime;
    const load = Math.min(1, torque / 200);
    const gain = muted ? 0 : 0.055 + 0.06 * (rpm / REDLINE) + 0.17 * load;
    this.exhaust.playbackRate.setTargetAtTime(rpm / REFERENCE_RPM, now, 0.04);
    this.filter.frequency.setTargetAtTime(330 + rpm * 0.12 + 1200 * load, now, 0.035);
    this.volume.gain.setTargetAtTime(gain, now, 0.025);
  }

  private readonly onVisibilityChange = (): void => {
    if (typeof document !== "undefined" && document.hidden) {
      this.lastPausedMuted = true;
      this.volume.gain.setTargetAtTime(0, this.context.currentTime, 0.01);
    } else {
      this.lastPausedMuted = false;
    }
  };

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    if (typeof document !== "undefined") {
      document.removeEventListener("visibilitychange", this.onVisibilityChange);
    }
    this.exhaust.stop();
    this.exhaust.disconnect();
    this.filter.disconnect();
    this.volume.disconnect();
    void this.context.close();
  }
}
