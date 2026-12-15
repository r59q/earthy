import { afterEach, expect, it, vi } from "vitest";
import { EarthyGame } from "./earthyGame.ts";

afterEach(() => {
  vi.unstubAllGlobals();
});

it("renders the same demo on scheduled frames, Step, Reset and Clear", () => {
  let frame: FrameRequestCallback = vi.fn();
  vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
    frame = callback;
    return 1;
  });
  vi.stubGlobal("cancelAnimationFrame", vi.fn());

  // Capture the real CanvasWorldRenderer output without a browser or canvas dependency.
  const pixels = new Uint32Array(240 * 150);
  const context = {
    createImageData: () => ({ data: new Uint8ClampedArray(pixels.byteLength) }),
    putImageData: (image: ImageData) => pixels.set(new Uint32Array(image.data.buffer)),
  };
  const canvas = {
    getContext: () => context,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  } as unknown as HTMLCanvasElement;

  // A non-default rate catches a drop running on a separate 60 Hz clock.
  const game = new EarthyGame({ canvas, stepHz: 50 });
  const { world } = game;
  game.start();
  try {
    const initial = pixels.slice();
    const spawn = world.indexOf(120, 14);
    expect(initial[spawn]).not.toBe(initial[0]);
    frame(0);
    for (let t = 20; t <= 760; t += 20) frame(t);
    expect(world.tick).toBe(38);
    expect(world.boulder?.impact).toBeNull();
    expect(pixels[spawn]).toBe(initial[0]);

    game.stepOnce();
    expect(world.boulder?.impact?.step).toBe(39);
    expect(world.isSettling).toBe(true);
    expect(world.ejectaCount).toBeGreaterThan(0);
    const strike = pixels.slice();
    frame(900);
    expect(world.tick).toBe(39);
    expect(pixels).toEqual(strike);
    game.stepOnce();
    expect(world.tick).toBe(40);
    expect(pixels).not.toEqual(strike);

    game.resetDemo();
    expect(pixels).toEqual(initial);
    frame(1200);
    expect(world.tick).toBe(0);
    game.clearWorld();
    expect(pixels.every((color) => color === initial[0])).toBe(true);
    game.stepOnce();
    expect(pixels.every((color) => color === initial[0])).toBe(true);
  } finally {
    game.dispose();
  }
});
