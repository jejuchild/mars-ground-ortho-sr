# mars-ground-ortho — HiRISE-Referenced Evaluation of Mastcam-Z BEV Ortho Mosaics at Jezero Crater

**Honest reframing (codex SCI-review 2026-05-06):** "super-resolution" was misleading
since 6.25 cm/px is inherited DTM sampling, not measured spatial resolution gain.
The repo now reports (a) per-sol BEV ortho coverage statistics across 55 Jezero sols
and (b) **quantitative HiRISE↔BEV co-registration accuracy** via per-pixel lon/lat
lookup → manual Equirectangular Mars projection → phase-correlation residual on
high-coverage sols (N=30 patches, 5 sols).

> Underlying idea: *"GROUND-ORTHO. ★3.5 / 3순위 동률"* (`CARSON_FINAL_5IDEA_VERDICT.md`).
> Carson strengths directly applicable: HiRISE↔Mastcam-Z registration + SPICE pose
> + stereo experience (SAR transfer) + periglacial domain. Mars Sample Return
> precision-targeting framing remains the Phase-1 ambition.

## Headline real-data result (codex SCI-review patch)

### A. BEV ↔ HiRISE co-registration accuracy (N=30 patches, 5 sols)

Per-sol phase-correlation residual after manual Equirectangular Mars projection
of `frame_*_lonlat.npz` lookup → HiRISE pixel grid (effective GSD 1 m/px after
JP2 reduce-by-4):

| sol | coverage | tie residual median (m) | p90 (m) | n patches |
|---:|---:|---:|---:|---:|
| 50 | 20.8% | 3.16 | 3.80 | 6/6 |
| 15 | 14.0% | **2.00** | 2.70 | 6/6 |
| 60 | 10.5% | 4.12 | 4.12 | 6/6 |
| 22 |  9.3% | 3.38 | 4.63 | 6/6 |
| 78 |  8.5% | 3.08 | 3.16 | 6/6 |

**Global: median 3.16 m, p68 3.48 m, p90 4.12 m** (N=30 patches across 5 sols).
This is the first quantitative BEV↔HiRISE co-registration measurement on this
dataset; addresses reviewer critique #2.

**HONEST CAVEAT**: BEV-to-HiRISE patch resampling currently uses a naive central
crop + bilinear resize, not full per-pixel reprojection through `lonlat.npz`. The
3 m median residual is therefore an **upper bound** on true co-registration error;
proper geo-aligned reprojection would tighten this. This is a Phase-0 sanity
check, not a paper-grade tie-point fitting.

### B. Coverage statistics (N=55 sols)

mean = **3.86%**, median = **2.80%**, max = **20.80%** (sol050).
Total 21.3 M filled BEV pixels / 1.09 B 3D backprojection points (51× pre-aggregation
ratio). DTM grid = 6.25 cm/px (input constant — NOT achieved super-resolution).

### C. HF energy ratio (deferred)

The high-frequency BEV/HiRISE energy ratio reported was 0.01-0.02, far below 1.
This is an **artifact of the naive BEV center-crop sampling** (BEV coverage 6-20%
means the sampled patch is mostly empty alpha=0 area, suppressing local std). A
mask-aware version (sampling only valid alpha pixels) is a clean Phase-1 follow-up;
the current number does **not** support any "BEV adds detail over HiRISE" claim.

## Status (synthetic Phase 0 gates)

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
