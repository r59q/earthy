# Earthy

**Earthy** is a browser-based voxel and particle simulation sandbox exploring material science, emergent physics, and crisp arcade feel.

This initial template provides a minimal, modular TypeScript + Vite foundation with an interactive falling-sand / liquid-displacement starter scene (`Sand`, `Water`, `Stone`, `Erase`).

## Quick Start

Requires Node.js 20.19+ (or 22.12+).

```bash
npm install
npm run dev
```

Open the local URL printed by Vite (by default `http://localhost:5173`).

## Controls

| Input                 | Action                              |
| --------------------- | ----------------------------------- |
| Left-click & drag     | Paint selected material             |
| Right-click & drag    | Erase particles                     |
| `1` / `2` / `3` / `4` | Select Sand / Water / Stone / Erase |
| `[` / `]`             | Decrease / increase brush size      |
| `Space`               | Pause or resume simulation          |
| `.`                   | Step forward one simulation tick    |
| `R`                   | Reset starter demo scene            |
| `C`                   | Clear the world                     |

## Scripts

- `npm run dev` — start local dev server with HMR
- `npm run build` — run strict typecheck and production bundle (`dist/`)
- `npm run preview` — serve the production build locally
- `npm run test` — run Vitest unit tests
- `npm run lint` — run Biome lint & formatting checks
- `npm run format` — format files with Biome
- `npm run check` — run Biome check, TypeScript typecheck, and unit tests together

## Project Structure

```text
earthy/
├── AGENTS.md           # Engineering and agent guidelines
├── index.html          # Browser entry shell
├── src/
│   ├── engine/         # Fixed-timestep simulation loop
│   ├── sim/            # Material specs & cellular particle world (DOM-free)
│   ├── render/         # Decoupled Canvas2D pixel-buffer renderer
│   ├── game/           # Interactive sandbox controller & pointer input
│   ├── main.ts         # Thin bootstrap & HUD wiring
│   └── style.css       # Clean dark studio UI styling
├── biome.json          # Linter and formatter config
├── tsconfig.json       # Strict TypeScript config
└── vite.config.ts      # Vite and Vitest config
```

## License

[MIT](LICENSE)
