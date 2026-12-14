import { FixedTimestepLoop, type LoopStats } from "../engine/loop.ts";
import { CanvasWorldRenderer, type WorldRenderer } from "../render/canvasRenderer.ts";
import { MaterialId } from "../sim/materials.ts";
import { ParticleWorld } from "../sim/world.ts";

export interface GameHudSnapshot {
  fps: number;
  activeParticles: number;
  width: number;
  height: number;
  paused: boolean;
  material: MaterialId;
  brushRadius: number;
}

export interface EarthyGameOptions {
  canvas: HTMLCanvasElement;
  width?: number;
  height?: number;
  stepHz?: number;
  onHudUpdate?: (snapshot: GameHudSnapshot) => void;
}

interface GridPoint {
  x: number;
  y: number;
}

const DEFAULT_WORLD_WIDTH = 240;
const DEFAULT_WORLD_HEIGHT = 150;
const HUD_UPDATE_INTERVAL_MS = 120;

/**
 * Coordinates the simulation world, fixed-timestep loop, renderer, and pointer
 * input for the initial Earthy hello-world sandbox template.
 */
export class EarthyGame {
  readonly world: ParticleWorld;

  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: WorldRenderer;
  private readonly loop: FixedTimestepLoop;
  private readonly onHudUpdate?: (snapshot: GameHudSnapshot) => void;

  private selectedMaterial: MaterialId = MaterialId.Sand;
  private brushRadius = 4;
  private activePointerId: number | null = null;
  private activeDrawMaterial: MaterialId = MaterialId.Sand;
  private pointerPoint: GridPoint | null = null;
  private lastHudPushMs = 0;

  constructor(options: EarthyGameOptions) {
    const width = options.width ?? DEFAULT_WORLD_WIDTH;
    const height = options.height ?? DEFAULT_WORLD_HEIGHT;

    this.canvas = options.canvas;
    this.world = new ParticleWorld(width, height);
    this.renderer = new CanvasWorldRenderer(this.canvas, width, height);
    if (options.onHudUpdate) {
      this.onHudUpdate = options.onHudUpdate;
    }

    this.world.seedDemoScene();

    this.loop = new FixedTimestepLoop(
      {
        update: () => this.onUpdate(),
        render: (_alpha, stats) => this.onRender(stats),
      },
      { stepHz: options.stepHz ?? 60 },
    );

    this.bindPointerEvents();
  }

  start(): void {
    this.renderer.render(this.world);
    this.emitHudSnapshot(0, true);
    this.loop.start();
  }

  dispose(): void {
    this.loop.stop();
    this.unbindPointerEvents();
  }

  get material(): MaterialId {
    return this.selectedMaterial;
  }

  setMaterial(material: MaterialId): void {
    this.selectedMaterial = material;
    this.emitHudSnapshot(0, true);
  }

  get radius(): number {
    return this.brushRadius;
  }

  setBrushRadius(radius: number): void {
    this.brushRadius = Math.max(1, Math.min(12, Math.round(radius)));
    this.emitHudSnapshot(0, true);
  }

  togglePaused(): boolean {
    const paused = this.loop.togglePaused();
    this.emitHudSnapshot(0, true);
    return paused;
  }

  stepOnce(): void {
    if (!this.loop.isPaused) {
      this.loop.setPaused(true);
    }
    this.loop.stepOnce();
    this.emitHudSnapshot(0, true);
  }

  resetDemo(): void {
    this.world.seedDemoScene();
    this.renderer.render(this.world);
    this.emitHudSnapshot(0, true);
  }

  clearWorld(): void {
    this.world.clear();
    this.renderer.render(this.world);
    this.emitHudSnapshot(0, true);
  }

  private onUpdate(): void {
    if (this.activePointerId !== null && this.pointerPoint !== null) {
      this.world.paintDisc(
        this.pointerPoint.x,
        this.pointerPoint.y,
        this.brushRadius,
        this.activeDrawMaterial,
      );
    }
    this.world.step();
  }

  private onRender(stats: LoopStats): void {
    this.renderer.render(this.world);

    const now = performance.now();
    if (now - this.lastHudPushMs >= HUD_UPDATE_INTERVAL_MS) {
      this.lastHudPushMs = now;
      this.emitHudSnapshot(stats.fps, false);
    }
  }

  private emitHudSnapshot(fps: number, force: boolean): void {
    if (!this.onHudUpdate) {
      return;
    }
    if (force) {
      this.lastHudPushMs = performance.now();
    }
    this.onHudUpdate({
      fps,
      activeParticles: this.world.activeParticles,
      width: this.world.width,
      height: this.world.height,
      paused: this.loop.isPaused,
      material: this.selectedMaterial,
      brushRadius: this.brushRadius,
    });
  }

  private bindPointerEvents(): void {
    this.canvas.addEventListener("pointerdown", this.onPointerDown);
    this.canvas.addEventListener("pointermove", this.onPointerMove);
    this.canvas.addEventListener("pointerup", this.onPointerUp);
    this.canvas.addEventListener("pointercancel", this.onPointerUp);
    this.canvas.addEventListener("contextmenu", this.onContextMenu);
  }

  private unbindPointerEvents(): void {
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("pointercancel", this.onPointerUp);
    this.canvas.removeEventListener("contextmenu", this.onContextMenu);
  }

  private readonly onContextMenu = (event: MouseEvent): void => {
    event.preventDefault();
  };

  private readonly onPointerDown = (event: PointerEvent): void => {
    if (event.button !== 0 && event.button !== 2) {
      return;
    }
    event.preventDefault();
    this.canvas.setPointerCapture(event.pointerId);
    this.activePointerId = event.pointerId;
    this.activeDrawMaterial = event.button === 2 ? MaterialId.Empty : this.selectedMaterial;

    const point = this.toGridPoint(event);
    this.pointerPoint = point;
    this.world.paintDisc(point.x, point.y, this.brushRadius, this.activeDrawMaterial);
    if (this.loop.isPaused) {
      this.renderer.render(this.world);
      this.emitHudSnapshot(0, true);
    }
  };

  private readonly onPointerMove = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }
    const nextPoint = this.toGridPoint(event);
    if (this.pointerPoint) {
      this.paintStroke(this.pointerPoint, nextPoint, this.activeDrawMaterial);
    } else {
      this.world.paintDisc(nextPoint.x, nextPoint.y, this.brushRadius, this.activeDrawMaterial);
    }
    this.pointerPoint = nextPoint;
    if (this.loop.isPaused) {
      this.renderer.render(this.world);
      this.emitHudSnapshot(0, true);
    }
  };

  private readonly onPointerUp = (event: PointerEvent): void => {
    if (this.activePointerId !== event.pointerId) {
      return;
    }
    if (this.canvas.hasPointerCapture(event.pointerId)) {
      this.canvas.releasePointerCapture(event.pointerId);
    }
    this.activePointerId = null;
    this.pointerPoint = null;
  };

  private paintStroke(from: GridPoint, to: GridPoint, material: MaterialId): void {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const steps = Math.max(Math.abs(dx), Math.abs(dy), 1);

    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      const x = Math.round(from.x + dx * t);
      const y = Math.round(from.y + dy * t);
      this.world.paintDisc(x, y, this.brushRadius, material);
    }
  }

  private toGridPoint(event: PointerEvent): GridPoint {
    const rect = this.canvas.getBoundingClientRect();
    const normX = rect.width > 0 ? (event.clientX - rect.left) / rect.width : 0;
    const normY = rect.height > 0 ? (event.clientY - rect.top) / rect.height : 0;

    return {
      x: Math.max(0, Math.min(this.world.width - 1, Math.floor(normX * this.world.width))),
      y: Math.max(0, Math.min(this.world.height - 1, Math.floor(normY * this.world.height))),
    };
  }
}
