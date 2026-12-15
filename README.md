# Earthy

**Earthy** is a browser-based voxel and particle simulation sandbox exploring material science, emergent physics, and crisp arcade feel.

On launch, a boulder falls onto a square of grass, earth, clay and stone. It punches through the soft grass and earth, launches layered ballistic ejecta onto the crater rims, and embeds in the denser clay above the stone bedrock. The scene stays interactive after the debris settles. Reset starts a fresh drop and preserves the current pause state. Clear removes the entire scene so you can paint on an empty canvas.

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
| `R`                   | Reset the boulder drop              |
| `C`                   | Clear the world                     |

## Scripts

- `npm run dev` — start local dev server with HMR
- `npm run build` — run strict typecheck and production bundle (`dist/`)
- `npm run preview` — serve the production build locally
- `npm run test` — run Vitest unit tests
- `npm run lint` — run Biome lint & formatting checks
- `npm run format` — format files with Biome
- `npm run check` — run Biome check, TypeScript typecheck, and unit tests together

## Deployment

Earthy ships with a multi-stage `Dockerfile`, `docker-compose.yml`, and a GitHub Actions deployment workflow (`.github/workflows/deploy.yml`).

- **Container & Port:** Builds the static Vite bundle with Node 24 and serves `dist/` via `nginx:1-alpine` on novel internal port **`4719`** (health endpoint: `GET /healthz`).
- **Docker Compose & Reverse Proxy:** `docker-compose.yml` runs the `earthy` service (`container_name: earthy`, `restart: unless-stopped`) attached to the external `proxy` Docker network without exposing a host port publicly. Configure the external Nginx reverse proxy on the `proxy` network to forward traffic to:

```nginx
proxy_pass http://earthy:4719;
```

- **CI/CD Workflow:** Pushes to `main` / `master` (or manual `workflow_dispatch` runs) execute `npm ci`, `npm run check`, and `npm run build` before authenticating to HashiCorp Vault (`userpass`), bringing up WireGuard (`wg0`), deploying via SSH + `docker compose up -d --build --remove-orphans`, and unconditionally tearing down the tunnel and temporary secret files.

## Project Structure

```text
earthy/
├── .github/workflows/  # CI verification and production deployment workflow
├── docker/             # Production Nginx configuration
├── AGENTS.md           # Engineering and agent guidelines
├── Dockerfile          # Multi-stage Vite build + Nginx static runtime
├── docker-compose.yml  # Production service attached to external `proxy` network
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
