# Architecture

## Overview

```
TeslaCam folder
    │
    ▼
SwiftUI app (DashSplat)  ──subprocess──►  dashsplat CLI (uv Python env)
    │                                         │
    │                                         ├─ events.py         group clips / event.json
    │                                         ├─ sei.py / detect.py  Tesla SEI + encrypted-clip check
    │                                         ├─ trajectory.py     GPS→ENU poses
    │                                         ├─ keyframes.py      distance keyframes, blur/turn skip
    │                                         ├─ tiles.py          ~100 m route tiles / 20 m overlap
    │                                         ├─ frames.py         ffmpeg + timing_offsets
    │                                         ├─ color_match.py    per-camera affine to front
    │                                         ├─ ego_vehicle.py    path-following GLB proxy (swap-ready)
    │                                         ├─ masks/            ego + skyseg + RF-DETR movers
    │                                         ├─ mapanything.py    PyTorch MapAnything (Apache, NC opt-in)
    │                                         ├─ trainers/         Brush (default) | msplat | seeded
    │                                         └─ bench.py          held-out proxy PSNR + stage timings
    ▼
WKWebView orbit viewer  ◄── splat.ply / splat.spz + cameras.json
Results library         ◄── jobs/<folder>/library/<event>/<preview|full>/
```

## Trainer choice (no OpenSplat)

OpenSplat was removed (AGPL-3.0). Trainers are pluggable via `dashsplat.trainers`:

| Trainer | License | Role |
| --- | --- | --- |
| **Brush** (default) | Apache-2.0 | Native Metal, image masks, splat cap |
| **msplat** ([rayanht/msplat](https://github.com/rayanht/msplat)) | Apache-2.0 | Speed option (Metal). CLI name `--trainer msplat`. |
| **seeded** | in-repo | MapAnything-point fallback for CI / no-Metal |

**Name note:** the trainer is **msplat**, not mpsplat. [zacsmms/mpsplat](https://github.com/zacsmms/mpsplat) is a different Apache-2.0 gsplat-on-MPS project and is **not** a dependency. [iffyloop/gsplat-mps](https://github.com/iffyloop/gsplat-mps) is AGPL and is **not** used.

Bootstrap installs trainers into `~/Library/Application Support/DashSplat/{venv,bin}` on first run (same pattern as models).

## Quality tiers (Preview → Refine)

No modes picker beyond this flow:

| Tier | Keyframe spacing | Cap / cam | Train iters | Splat cap | ETA prior (Max-class, estimate) |
| --- | --- | --- | --- | --- | --- |
| Preview | ~1 / 3 m | 60 | 2500 | 300k | ~2 min / 1-min event |
| Full | ~1 / 1 m | 300 | 7000 | 1M | ~10–15 min / 1-min event |

ETA priors are labeled estimates. Base chips are slower. The UI shows stage progress + remaining-time estimate. Route tiles are ~100 m with 20 m overlap.

## MapAnything

Default backend: official PyTorch package [`facebookresearch/map-anything`](https://github.com/facebookresearch/map-anything) **1.1.4** (`3d10cf7`) with HF weights [`facebook/map-anything-apache`](https://huggingface.co/facebook/map-anything-apache) (Apache-2.0). Device preference is MPS, then CUDA, then CPU (`mapanything_torch_device()`). The optional `mlx` extra is legacy. mlx-vlm has no MapAnything model.

Always passes HW3 intrinsics + SEI poses when available, 16-view windows mixing all 4 cameras, confidence filtering, per-tile init cloud. CC BY-NC weights are an **off-by-default** personal-use toggle (`--nc-mapanything`). When the package is missing, geometry falls back to a loud synthetic flat-plane pointmap.

## Masks

1. Fixed per-camera HW3 ego-car masks  
2. Sky via `skyseg-coreml` (MIT) when available. Geometric fallback otherwise.  
3. Moving objects via RF-DETR (Apache-2.0). Parked cars kept static.  

No ultralytics / AGPL YOLO.

## HW3 / HW4

See [HW3.md](HW3.md). Auto-detect: four cams ⇒ HW3. Pillars present ⇒ HW4. Intrinsics/extrinsics in `cameras.py` are labeled approximations.

## Apple Silicon acceleration

`dashsplat doctor` reports chip, RAM (`hw.memsize`), optional MLX probe, Core ML compute units (`all` = ANE+GPU), Metal, VideoToolbox. Decode prefers `ffmpeg -hwaccel videotoolbox` with parallel cameras. MapAnything windows scale with RAM. Trainers prefer Metal (seeded CPU fallback is logged, not silent). Stage devices are written to `devices.json` / bench.

## First-run bootstrap

`dashsplat bootstrap` creates:

`~/Library/Application Support/DashSplat/{venv,models,cache,jobs,bin}`

## Expected runtime (Apple Silicon), estimates only

Targets for a ~1-minute four-camera event on an **M-series Max** (base chips slower):

| Stage | Preview (est.) | Full (est.) |
| --- | --- | --- |
| Ingest + keyframes | seconds | seconds |
| Masks | seconds | tens of seconds |
| MapAnything | tens of seconds | tens of seconds |
| Train (Brush/msplat) | ~1–2 min total pipeline | ~10–15 min total pipeline |
| Seeded fallback only | &lt; 10 s | &lt; 10 s |

Numbers above are **estimates** from the 2026-11-23 research note, not measured CI timings. Use `dashsplat bench <folder> --event ID` for measured stage timings + held-out proxy PSNR.
