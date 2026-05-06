# mars-ground-ortho-sr — Phase 0 prototype

CPU-only **paradigm-flip** prototype: Mastcam-Z stereo + SPICE pose → bird's-eye-view ortho → HiRISE overlay (rover footprint sub-decimeter target).

> *"Idea 03 — GROUND-ORTHO-SR. ★3.5 / 3순위 동률"* (`CARSON_FINAL_5IDEA_VERDICT.md`).
> 5개 idea 중 **Carson 강점 ★4-5** 가장 직접 활용: HiRISE↔Mastcam-Z 정합 + SPICE pose + stereo 경험 (SAR transfer) + periglacial 도메인.
> Mars Sample Return mission narrative (NASA/ESA, 2030+) precision targeting tool. Phase 0 prototype = pipeline skeleton + synthetic stereo end-to-end.

## Status

| Gate | Target | Result |
|---|---|---|
| G1 unit + integration tests | ≥12 pass | **37 pass** |
| G2 synthetic smoke wall-clock | <60s | **~5s** |
| G3 near-zone RMSE / coverage | <0.5m, >0.001 | **0.448m / 0.002** |
| G4 src coverage | >60% | **73%** |
| G5 real dry-run handles missing dirs | graceful | **OK** |

### Smoke 결과

```
SGBM valid coverage:   0.568   (256x256 stereo, 96 disparities)
Per-zone 3D-world Z RMSE:
  near (≤5m):   0.448 m   ← G3 binding
  mid  (5-20m): 0.247 m
  far  (>20m):  0.645 m
  all:          0.455 m
BEV 600×600 at 5 cm/px (30m × 30m), near-zone coverage 0.002
Effective ground-projected pixel size:
  at 5m  → 0.83 cm/px
  at 20m → 3.33 cm/px
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CPU-only — no deep stereo (PSMNet/RAFT-Stereo), no NeRF, no Gaussian splatting.

## Run

```bash
# synthetic (default)
python run.py --synthetic

# real dry-run
python run.py --real --dry-run \
    --mastcamz /disk1/cspark/mastcam/coregister_data/output/mastcamz \
    --hirise   /disk1/cspark/mastcam/coregister_data/output/hirise
```

Output:
- `artifacts/disparity.npz`, `depth.npz`, `point_cloud.npz`, `bev.npz`, `overlay.npz`
- `artifacts/metrics.json` — per-zone RMSE / coverage / effective GSD
- `logs/ground_ortho_sr.log`

## Layout

```
src/
├── constants.py        Mastcam-Z baseline, HiRISE GSD, zone cutoffs
├── data/
│   ├── synthetic.py    rectified stereo + GT depth + mock HiRISE
│   └── real_reader.py  Carson-pipeline manifest (Phase 0: dry-run)
├── stereo/
│   └── sgbm.py         OpenCV StereoSGBM wrapper + valid mask
├── geometry/
│   ├── camera.py       Intrinsics + KnownPoseProvider (Spice stub)
│   ├── backproject.py  pixel + disparity → camera xyz → world xyz
│   └── ortho.py        world xyz → BEV grid + zone masks
├── overlay/
│   └── hirise.py       HiRISE patch upsample to BEV + side-by-side composite
├── eval/
│   └── metrics.py      per-zone (near/mid/far) RMSE + coverage + effective GSD
└── utils/              seed, io, logging, cpu-only guard, runtime budget
```

See `ARCHITECTURE.md`, `PRD.md`, `DECISIONS.md`, `TODO.md`.

## What this is *not*

- **Not paper-ready**. Synthetic stereo is a textured terrain model, not real Jezero rocks.
- BEV near-zone coverage 0.002 (0.2%) is structurally bounded — a forward stereo fan can't fill a disk around the camera. Real Mastcam-Z full-resolution + multi-frame mosaicing achieves much higher useful coverage.
- Carson follow-up: spiceypy SPICE integration, real Mastcam-Z stereo PNG ingest, HiRISE rasterio + GeoTIFF export, Mars Sample Return narrative.

## Spec sources

1. `~/mars-auto/context/CARSON_FINAL_5IDEA_VERDICT.md` — ranking
2. `~/mars-auto/context/3VARIANTS_DESIGN.md` §5 — paradigm-flip variant
3. `~/mars-auto/context/codex-3-new-variants-deepdive.md` §3.3 — prior art + framing options A/B/C
4. `/disk1/cspark/mastcam/research/{00..09}_*.md` + `SUMMARY.md` — Carson 도메인

License: research prototype.
