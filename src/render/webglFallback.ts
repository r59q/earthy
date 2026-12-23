/**
 * Attempt to acquire a hardware-accelerated WebGL2 context from `canvas`.
 * Defaults to `antialias = false` because `PostProcessingPipeline` performs 4× MSAA offscreen
 * in WebGL2, avoiding an unused full-DPR hardware MSAA default backbuffer.
 * Returns `null` cleanly when WebGL2 is unavailable or throws in headless environments.
 */
export function tryAcquireWebGLContext(
  canvas: HTMLCanvasElement,
  antialias = false,
): WebGL2RenderingContext | null {
  if (typeof canvas.getContext !== "function") {
    return null;
  }
  const attrs: WebGLContextAttributes = {
    alpha: false,
    antialias,
    depth: true,
    stencil: false,
    powerPreference: "high-performance",
  };
  try {
    const gl2 = canvas.getContext("webgl2", attrs);
    if (gl2) {
      return gl2;
    }
  } catch {
    return null;
  }
  return null;
}

/**
 * Render a crisp 2D fallback notice onto `canvas` when WebGL2 initialization fails.
 * Safe no-op when the canvas lacks a 2D context (e.g. minimal mock canvases).
 */
export function renderWebGLFallbackNotice(
  canvas: HTMLCanvasElement,
  viewportWidth: number,
  viewportHeight: number,
  viewportDpr: number,
  message: string,
): void {
  if (typeof canvas.getContext !== "function") {
    return;
  }
  const width = Math.max(1, Math.round(viewportWidth * viewportDpr));
  const height = Math.max(1, Math.round(viewportHeight * viewportDpr));
  canvas.width = width;
  canvas.height = height;

  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = canvas.getContext("2d");
  } catch {
    ctx = null;
  }
  if (!ctx) {
    return;
  }

  ctx.fillStyle = "#161d27";
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = "#e6edf3";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const scale = viewportDpr;
  ctx.font = `600 ${Math.round(18 * scale)}px system-ui, -apple-system, sans-serif`;
  ctx.fillText("3D WebGL Renderer Unavailable", width * 0.5, height * 0.5 - 16 * scale);

  ctx.fillStyle = "#9aa7b8";
  ctx.font = `400 ${Math.round(13 * scale)}px system-ui, -apple-system, sans-serif`;
  ctx.fillText(message, width * 0.5, height * 0.5 + 14 * scale, Math.max(120, width - 48 * scale));
}
