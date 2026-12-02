# Tesla Dashcam Splat for Mac

Fan work, not affiliated with Tesla.

Native macOS app that turns TeslaCam folders into **3D Gaussian Splats** on Apple Silicon (M1–M4, macOS 14+). Geometry uses official **MapAnything** (PyTorch on MPS or CPU). Training uses Brush or msplat when Metal is available. CI and smoke runs use the seeded trainer. Held-out bench PSNR is a geometric proxy, not photometric render quality. Real TeslaCam clips are not validated in CI.

Inspired by the browser tool [aditano/tesla-dashcam-splat](https://github.com/aditano/tesla-dashcam-splat) and Ryan Vogel’s Tesla Reality View. Ideas and patterns also draw from [R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat) (Apache-2.0), credited wherever we reuse approaches (ego masks, mover filtering, per-camera timing). The public name is **Tesla Dashcam Splat for Mac** (repo slug `tesla-dashcam-splat-mac`). The binary and Python package remain `DashSplat` / `dashsplat` for path compatibility.

## What it does

1. Drop / pick a **TeslaCam** root, `SavedClips`, `SentryClips`, `RecentClips`, a single event folder, or loose MP4s.
2. Lists every **separate event** (date/time, duration, cameras, location from `event.json`). Multi-select / `--all` queues a batch. Events stay strictly separated.
3. **Preview** (~estimate: 2 min / 1-min event on Max-class), then **Refine to full** (~estimate: 10–15 min). Stage progress + ETA in the sidebar. Results land in an in-app library.
4. Per selected event the pipeline:
   - Detects encrypted clips / missing SEI with a clear message.
   - Parses Tesla **SEI telemetry** (firmware 2025.44.25+, [teslamotors/dashcam](https://github.com/teslamotors/dashcam) protobuf) → **ENU** trajectory.
   - Distance keyframes (Preview ~1/3 m max 60/cam. Full ~1/1 m max 300/cam). Skip blurry + hard turns. ~100 m tiles / 20 m overlap.
   - **MapAnything** via official PyTorch package `facebookresearch/map-anything` 1.1.4 with HF weights `facebook/map-anything-apache` (Apache-2.0), preferring MPS on Apple Silicon. Feeds HW3 intrinsics + SEI poses in 16-view multi-camera windows. NC weights are opt-in only. Falls back to a loud synthetic pointmap when the package is unavailable.
   - Masks: HW3 ego-car + skyseg-coreml + RF-DETR movers (parked cars kept). No ultralytics.
   - Per-camera color/exposure match + time-offset table.
   - Trains with **Brush** (default, Apache-2.0 Metal) or **msplat** (speed). **seeded** fallback for CI / missing Metal.

## Install (dev)

```bash
# Python pipeline
cd python
python3 -m pip install -e ".[dev]"
# On Mac, for MapAnything (PyTorch):
# python3 -m pip install -e ".[dev,mapanything]"

# Synthetic fixtures + tests
python3 tools/generate_synthetic_clip.py --out ../fixtures/synthetic
python3 -m pytest -q
# expect exit code 0

# CLI
export PYTHONPATH=$PWD
python3 -m dashsplat.cli list ../fixtures/sample_teslacam
python3 -m dashsplat.cli build ../fixtures/sample_teslacam --all --tier preview --no-mlx --force-fallback-trainer --out /tmp/dashsplat-out
python3 -m dashsplat.cli refine ../fixtures/sample_teslacam --event <ID> --no-mlx --force-fallback-trainer --out /tmp/dashsplat-out
python3 -m dashsplat.cli bench ../fixtures/sample_teslacam --event <ID> --trainer seeded
```

`--no-mlx` still means “skip real MapAnything / model download” (legacy flag name). Geometry then uses the synthetic fallback.

### macOS app

```bash
brew install xcodegen
./scripts/build_app.sh
# → dist/DashSplat-unsigned.zip
```

### Open an unsigned app

1. Unzip `DashSplat-unsigned.zip`.
2. **Right-click** `DashSplat.app` → **Open** (don’t double-click the first time).
3. Confirm Gatekeeper dialog. Or: System Settings → Privacy & Security → Open Anyway.

First launch runs `dashsplat bootstrap` into  
`~/Library/Application Support/DashSplat/` (venv + models + trainers). Progress shows in the sidebar.

## CLI

```bash
dashsplat list <folder> [--json]
dashsplat build <folder> [--event ID] [--all] [--tier preview|full] [--trainer brush|msplat|seeded]
dashsplat refine <folder> --event ID   # forces --tier full
dashsplat bench <folder> --event ID
dashsplat doctor [--text]
dashsplat bootstrap
```

HW3 is first-class (4 cams). See [docs/HW3.md](docs/HW3.md) for cited resolution/FPS, layout, and approximate extrinsics. HW4 (6 cams with pillars) is auto-detected.

**Ego vehicle in the viewer:** a path-following low-poly sedan/crossover GLB (MIT, `viewer/assets/ego/`) sits on the SEI trajectory with a timeline scrubber and show/hide toggle. The mesh is a placeholder. A later version can swap Model 3/Y/S/X + paint via `ego_vehicle.manifest.json`. See [docs/EGO_VEHICLE.md](docs/EGO_VEHICLE.md).

Exit codes: `0` ok · `2` no events · `3` no frames · `4` encrypted / blocked · `130` cancelled · other = tool failure.

## Trainer choice

**Default: Brush (Apache-2.0, Metal)** with masks + splat cap. **msplat** is the speed option. **seeded** keeps CI/smoke green when Metal trainers are absent. OpenSplat / gsplat-mps (AGPL) are not used. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Note: **mpsplat** is Apache-2.0. **gsplat-mps** is AGPL.

## Expected runtime (estimates)

Targets for a ~1-minute four-camera event on an **M-series Max** (base chips slower. UI shows ETA):

| Tier | Estimate |
| --- | --- |
| Preview | ~2 min |
| Full (Refine) | ~10–15 min |

These are **estimates** from research notes, not measured CI numbers. Seeded fallback used in CI is typically &lt;30 s. Measure with `dashsplat bench`.

## Project layout

```
Apps/DashSplat/     SwiftUI front end + WKWebView viewer
python/dashsplat/   SEI, events, MapAnything (PyTorch), trainers, masks, CLI
viewer/viewer.html  Orbit / drag splat viewer
scripts/            build_app.sh, run_tests.sh
.github/workflows/  macos-15 CI (pytest + xcodebuild + .app zip, app still targets macOS 14+)
docs/research/      Method notes (2026-11-22 / 2026-11-23)
```

## Screenshots

![Preview / Refine flow](docs/screenshots/app-main.png)

![Results library](docs/screenshots/app-library.png)

![Splat viewer (orbit)](docs/screenshots/viewer-orbit.png)

![Ego car on SEI path](docs/screenshots/ego-vehicle-path.png)

UI chrome matches the Tesla-style dark web tool. The viewer shot is a live WebGL orbit of a smoke-pipeline `.ply`. The unsigned `.app` zip is produced by the macOS CI job (`DashSplat-unsigned` artifact).

### Third-party / bundled assets

| Asset | License | Notes |
| --- | --- | --- |
| `viewer/assets/ego/sedan_crossover.glb` | MIT | Original low-poly sedan/crossover placeholder. See `viewer/assets/ego/LICENSE.txt` |

## Limitations (honest v1)

- Brush / msplat must be bootstrapped on a Mac. CI uses the **seeded** fallback.
- Skyseg Core ML + RF-DETR weights are optional. Geometric / stub masks run when models are missing.
- Moving-object **per-track splat groups** remain stubbed (static-first path ships. Parked cars kept).
- Stub `.spz` is JSON-gzip when Metal trainers do not emit Niantic SPZ.
- Held-out **PSNR in `bench` is a geometric proxy**, not photometric render PSNR.
- HW3 extrinsics are approximate. Edit `python/dashsplat/cameras.py`.
- Preview/Refine ETA priors are estimates until local `bench` calibrates them.
- Real TeslaCam footage (encrypted clips, HW3 color, multi-event library UX) needs on-device validation. Not covered by CI fixtures.

## License notes

- App + pipeline: [GNU GPL-3.0-or-later](LICENSE). Copyright (C) 2026 Anthony DiTano. See [NOTICE](NOTICE).
- MapAnything Apache weights: Apache-2.0 (`facebook/map-anything-apache` via official PyTorch package). NC weights: personal-use toggle only.
- Brush / msplat / mpsplat: Apache-2.0. OpenSplat and ultralytics are **not** dependencies.
- Credit: [R44VC0RP/dashsplat](https://github.com/R44VC0RP/dashsplat) (Apache-2.0).
