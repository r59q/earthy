# AGENTS.md

Guidance for AI coding agents and contributors working on **Earthy**.

## Project Overview

**Earthy** is a browser-based voxel and particle simulation game exploring material science, emergent physical interactions, and responsive arcade feel.

Keep the codebase **ultra-neat, lean, and modular**. This repository is a clean foundation meant to grow gracefully into richer particle mechanics, material reactions, and higher-performance renderers or simulation backends (Web Workers, WASM, WebGL2/WebGPU).

## Tech Stack

- **Language:** TypeScript (strict mode, `ES2024`)
- **Build & Dev Server:** Vite (`vite.config.ts`)
- **Tests:** Vitest (`src/**/*.test.ts`, Node environment)
- **Lint & Format:** Biome (`biome.json`)
- **Runtime Dependencies:** None by default — keep runtime dependencies minimal and justified.

## Commands

| Command              | Purpose                                                             |
| -------------------- | ------------------------------------------------------------------- |
| `npm run dev`        | Start the local Vite dev server with HMR                            |
| `npm run build`      | Typecheck (`tsc --noEmit`) and create a production build in `dist/` |
| `npm run preview`    | Preview the production build locally                                |
| `npm run test`       | Run unit tests once via Vitest                                      |
| `npm run test:watch` | Run Vitest in watch mode                                            |
| `npm run typecheck`  | Run strict TypeScript checking without emitting files               |
| `npm run lint`       | Run Biome lint, format, and import-order checks                     |
| `npm run format`     | Format files in place with Biome                                    |
| `npm run check`      | Run all checks (`biome check`, `tsc --noEmit`, `vitest run`)        |

## Architecture & Module Boundaries

Preserve clear separation between simulation logic, timing, rendering, and browser UI:

```text
src/
├── engine/   # Fixed-timestep loop and runtime timing (DOM-free, unit-tested)
├── sim/      # Material specs and particle world state/rules (DOM-free, deterministic)
├── render/   # Visual backends implementing WorldRenderer (Canvas2D today; GPU-ready)
├── game/     # Interactive session controller wiring world, loop, renderer, and input
├── main.ts   # Thin browser bootstrap and HUD bindings
└── style.css # Minimal, cohesive studio styling
```

### Architectural Rules

1. **Keep `src/sim/` and `src/engine/` 100% DOM-free.** Never import `window`, `document`, `HTMLCanvasElement`, or rendering concerns inside `src/sim/` or `src/engine/`. Both layers must run headlessly in Node tests and remain portable to Web Workers or alternative backends.
2. **Keep simulation steps deterministic.** Use the world's seeded PRNG rather than `Math.random()` inside `src/sim/` so bugs and material behaviors can be reproduced reliably in tests.
3. **Favor data-oriented layouts in hot loops.** Store per-cell simulation data in flat typed arrays (`Uint8Array`, `Uint16Array`, `Float32Array`, etc.) and avoid heap allocations inside `world.step()` and `renderer.render()`.
4. **Decouple rendering behind interfaces.** Visual changes belong in `src/render/`. Material definitions in `src/sim/materials.ts` should remain renderer-agnostic (e.g., RGB tuples and physical properties, not packed pixel formats or canvas APIs).
5. **Keep UI chrome minimal and tactile.** Favor clean, high-contrast, accessible controls with keyboard shortcuts and crisp pixel presentation.

## Coding Standards

- Follow all `tsconfig.json` strict flags (`strict`, `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`, `noUnusedLocals`, `noUnusedParameters`).
- Format and lint with Biome (`npm run format`, `npm run lint`). Do not disable lint rules without a clear, documented reason.
- Keep modules small, focused, and readable. Prefer plain functions and straightforward classes over deep inheritance hierarchies or premature abstractions.
- Clean up event listeners, timers, and animation frames in `dispose()` methods so HMR and teardown never leak resources.

## Testing & Verification

Before finishing any change:

1. Add or update unit tests in `src/**/*.test.ts` for simulation rules, material interactions, and engine timing logic.
2. Run `npm run check` and ensure lint, typecheck, and all tests pass with zero warnings or errors.
3. Run `npm run build` to verify the production bundle compiles cleanly.
4. For UI, input, or rendering changes, verify the running app in a browser (checking rendering, interactions, and zero console errors).

## Git Hygiene

- Keep changes focused on the task at hand.
- Make small, logical commits with clear imperative messages (e.g., `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`).
- Never commit generated build artifacts (`dist/`), `node_modules/`, or credentials.
