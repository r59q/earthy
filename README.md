# Earthy

**Earthy** is a browser-based 3D voxel and particle simulation sandbox exploring material science, emergent physical interactions, and crisp arcade feel.

On launch, a sculpted 3D boulder falls onto a stratified 3D diorama of grass, earth, clay, and stone. It punches through the soft grass and earth, carves an irregular 3D crater while launching tumbling multi-voxel clods, ballistic ejecta, and dust clouds onto the rims, and embeds in the denser clay above intact stone bedrock. The scene stays live and interactive after settling: orbit around the crater to inspect exposed strata, pour 3D sand or water, sculpt stone, or carve beneath the resting boulder. Reset starts a fresh drop while preserving the current camera angle and pause state. Clear removes the entire scene so you can paint onto an empty 3D stage.

## Quick Start

Requires Node.js 20.19+ (or 22.12+).

```bash
npm install
npm run dev
```

Open the local URL printed by Vite (by default `http://localhost:5173`).

## Controls

Select **Drive buggy** to load the course. Hold **W** to accelerate along the grass approach, launch off the jump ramp, cross the uneven sand moguls, and settle onto the stone runout. The readout shows signed speed in voxels per second and the surfaces touching the tires. Drag to orbit around the buggy and use the wheel to zoom, even while paused. Select **Boulder demo** to return to a fresh drop. Switching scenes resumes playback. If you drive off the edge, the buggy returns to the start at rest. Release and press the accelerator again to drive.

| Driving input           | Action                    |
| ----------------------- | ------------------------- |
| `W` / `↑`               | Accelerate forward        |
| `B`                     | Brake in either direction |
| `S` / `↓`               | Reverse                   |
| `A` / `←` and `D` / `→` | Steer left and right      |

### Buggy tuning

Open **Tune buggy** to adjust the car while driving. Changes take effect on the next simulation tick. **Reset** restarts the course with the same setup. **Restore defaults** resets the sliders. Your settings last until you reload the page.

| Control      | What to try                                                                                                                               |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Engine power | Raise the horsepower ceiling and watch for wheelspin on sand.                                                                             |
| Limited slip | Set it to 0% for an open differential. Raise it to let the tire with better grip pull harder when the two sides touch different surfaces. |
| Spring rate  | Soften the springs for more squat on launch and more dive under braking.                                                                  |
| Damping      | Lower it for a bouncier ride. At 100% the suspension uses critical damping.                                                               |
| Column speed | Adjust how quickly the steering column turns left, right, and back to center (`°/s`).                                                     |
| Friction     | Reduce tire grip to lengthen braking distances and make wheelspin easier.                                                                 |
| Pressure     | Lower it to flatten more tread against the terrain under load.                                                                            |

The gauge shows the automatic gear (1–4 or R), RPM, and current power and torque. Select **Sound off** to turn on synthesized engine audio. Listen for the revs to drop during shifts. Pausing silences the engine, and leaving Drive switches sound off.

With a slider focused, use the arrow keys to adjust it and WASD to drive. Press **Esc** to close the panel. To inspect the springs, accelerate, press **B**, then pause and use **Step** to follow the rebound.

### Repeating a deep rut in Drive

Coasting leaves the turf intact. Under power, loaded tires can push soil aside or throw it behind them. Wheelspin digs even at low speed. Clay resists the tread more than Earth, and Stone stays intact.

1. Select **Drive buggy**, restore defaults, set **Engine power** to **240 hp** and **Friction** to **0.40×**, then press **R** for fresh terrain.
2. Hold **S** without steering until the buggy reverses off the edge and respawns. Release **S** and wait two seconds (120 ticks). Repeat without resetting.
3. Pause after a pass and orbit to inspect the tracks. To test pulling out of a deep rut, resume and hold **W** after the last pass.

On the default course (seed `0x517cc1b7`, 60 Hz), the 40 columns under the starting rear-left tread (`x = 37–41`, `z = 75–82`) gave these settled depths below the original surface at `y = 13`.

| Reverse passes | Mean depth (voxels) | Depth range | Exposed material |
| -------------: | ------------------: | ----------: | ---------------- |
|              1 |               1.300 |         0–2 | Earth            |
|              3 |               2.775 |         2–3 | Earth and Clay   |
|              9 |               5.125 |         4–6 | Clay             |
|             15 |               8.250 |         7–9 | Clay and Stone   |

Run `npm run test -- src/game/earthyGame.test.ts -t "deepens the same tracks"` to replay the inputs headlessly and check the depth progression and reset.

#### Getting stuck in self-dug ruts and recovering

Deep pockets resist the leading tire arc and, once both axles sink past the underbody clearance, high-center the chassis on the undisturbed crown between the tracks. The unloaded tires lose traction and spin while forward progress stalls in bounds.

1. Select **Drive buggy**, open **Tune buggy**, restore defaults, set **Engine power** to **240 hp** and **Friction** to **0.40×**, then press **R** for fresh terrain.
2. Without steering, alternate short bursts of **W** and **S** over the same patch (~0.25 s / 15 ticks each, 20 cycles), then tap **B** (~0.5 s / 30 ticks) to settle.
3. Hold **W** continuously for 3 seconds (180 ticks). The engine revs near redline and all four tires spin in place inside the ~6–7 voxel ruts with negligible forward travel.
4. Press **R** to reset the course with fresh turf and the same tuning, then hold **W** for 3 seconds to confirm full forward travel returns.

On the default course (seed `0x517cc1b7`, 60 Hz, 240 hp, 0.40× friction), holding **W** for 3.0 s (180 ticks) produced:

| Surface state                      | Pre-hold mean rut depth (voxels) | 3.0 s forward travel (voxels) | Min tire roll (rad) |
| ---------------------------------- | -------------------------------: | ----------------------------: | ------------------: |
| Fresh turf (control)               |                             0.00 |                         90.01 |               16.97 |
| Shallow tracks (2 W/S cycles)      |                             2.22 |                         70.63 |               15.96 |
| Deep self-dug ruts (20 W/S cycles) |                             5.65 |                          0.02 |               11.54 |
| After Drive reset (`R`)            |                             0.00 |                         90.01 |               16.97 |

Run `npm run test -- src/game/earthyGame.test.ts -t "bogs the buggy in bounds"` to replay this sequence and reset check headlessly.

### Sandbox and playback

Brush and clear controls apply only in the sandbox. Playback and view controls work in both scenes.

| Input                                       | Action                                      |
| ------------------------------------------- | ------------------------------------------- |
| Left-click & drag                           | Apply active 3D brush (paint or erase)      |
| Right-drag, Middle-drag, or Alt + Left-drag | Smoothly orbit 3D camera around the diorama |
| Mouse wheel                                 | Zoom 3D camera in / out                     |
| `V` / `0`                                   | Reset the current camera view               |
| `1` / `2` / `3` / `4`                       | Select Sand / Water / Stone / Erase         |
| `[` / `]`                                   | Decrease / increase 3D brush voxel radius   |
| `Space`                                     | Pause or resume simulation                  |
| `.`                                         | Step forward one simulation tick            |
| `R`                                         | Restart the drive or boulder drop           |
| `C`                                         | Clear the sandbox world                     |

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
│   ├── engine/         # Fixed-timestep simulation loop (DOM-free)
│   ├── sim/            # Material specs, 3D voxel world, terrain, debris, & boulder physics (DOM-free)
│   ├── render/         # Decoupled Three.js WebGL2 chunked voxel, boulder, & instanced debris renderer
│   ├── game/           # Interactive 3D session controller, orbit camera, & 3D DDA raycasting
│   ├── main.ts         # Thin browser bootstrap, HUD bindings, & HMR cleanup
│   └── style.css       # Minimal dark studio UI styling & responsive 3D viewport
├── biome.json          # Linter and formatter config
├── tsconfig.json       # Strict TypeScript config
└── vite.config.ts      # Vite and Vitest config
```

## License

[MIT](LICENSE)
