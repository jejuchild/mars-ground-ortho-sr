# ARCHITECTURE — `mars-ground-ortho-sr` Phase 0 prototype

작성: 2026-05-06 (Phase 2)
입력: PRD.md §7 + codex critique (`/tmp/codex-out-03-arch.txt`)
방침: codex tree 채택 + 30분 budget 위해 일부 simplify (overlay 1 모듈, transforms는 geometry 안에).

## 1. CRITICAL issues

Codex CRITICAL 비어있음. self-check:
- ✅ deep stereo / NeRF / 3DGS 0건 (MD §⑥.3 강제)
- ✅ spiceypy 미사용 (Phase 0 known pose, Phase 1 stub만 마련)
- ✅ synthetic primary, real dry-run only
- ✅ rasterio는 optional (overlay에서만, 부재 시 numpy fallback)

## 2. Module tree (확정)

```
ideas/03-ground-ortho-sr/
├── PRD.md
├── ARCHITECTURE.md
├── README.md / DECISIONS.md / TODO.md / requirements.txt   # phase 5
├── configs/
│   └── phase0.yaml
├── src/
│   ├── __init__.py
│   ├── constants.py      # Mastcam-Z baseline, focal length, zone cutoffs
│   ├── data/
│   │   ├── __init__.py
│   │   ├── synthetic.py  # PRIMARY: rectified stereo pair + ground-truth depth + mock HiRISE
│   │   └── real_reader.py# Carson pipeline manifest (dry-run)
│   ├── stereo/
│   │   ├── __init__.py
│   │   └── sgbm.py       # OpenCV StereoSGBM wrapper + disparity postprocess + valid mask
│   ├── geometry/
│   │   ├── __init__.py
│   │   ├── camera.py     # intrinsics + extrinsics + KnownPoseProvider stub
│   │   ├── backproject.py# pixel + disparity + intrinsics → camera xyz; → world xyz via extrinsics
│   │   └── ortho.py      # world xyz → BEV grid (configurable cm/px)
│   ├── overlay/
│   │   ├── __init__.py
│   │   └── hirise.py     # HiRISE patch upsample + side-by-side composite (numpy array)
│   ├── eval/
│   │   ├── __init__.py
│   │   └── metrics.py    # per-zone (near/mid/far) RMSE + coverage + effective_gsd
│   └── utils/
│       ├── __init__.py
│       ├── seed.py
│       ├── io.py
│       ├── logging.py
│       └── checks.py
├── tests/
│   ├── __init__.py
│   ├── test_synthetic.py
│   ├── test_stereo.py
│   ├── test_geometry.py
│   ├── test_overlay.py
│   ├── test_eval.py
│   └── test_smoke_run.py
└── run.py
```

## 3. Data flow

### Synthetic (Phase 0 primary)

```
configs/phase0.yaml
  → utils.seed.set_global_seed(42)
  → data.synthetic.make_stereo_scene(
        H=256, W=256, baseline_m=0.242, focal_px=600, seed=42)
       returns:
         left_img       (H, W) float32 grayscale, rectified
         right_img      (H, W) float32 grayscale, rectified
         depth_truth    (H, W) float32 m (GT, near 1-30 m range)
         disparity_truth(H, W) float32
         intrinsics     (4,) fx, fy, cx, cy
         extrinsics     (4, 4) rover→world
         hirise_patch   (Hh, Wh) float32 (mock HiRISE 25 cm/px overlay)
  → stereo.sgbm.compute_disparity(left, right, ...) → disp + valid_mask
  → geometry.backproject.disparity_to_world(disp, intrinsics, extrinsics, baseline) → xyz_world
  → geometry.ortho.world_to_bev(xyz_world, valid_mask, cm_per_px=5, bbox=...) → bev (Hb, Wb)
  → overlay.hirise.composite(bev, hirise_patch) → side_by_side
  → eval.metrics.summarize(xyz_world, depth_truth, valid_mask, zones) → per-zone JSON
  → io: artifacts/{disparity,depth,point_cloud,bev,overlay}.npz + metrics.json
```

### Real (dry-run inventory only)

```
data.real_reader.discover_stereo_inputs(mastcamz_dir, hirise_dir, spice_kernel)
  → manifest dict {stereo_pair_candidates, hirise_files, spice_present, missing_dirs}
  → if --dry-run: print + exit 0
  → else:        raise NotImplementedError("Phase 0: real ingest is Carson follow-up")
```

## 4. CPU-only guards (utils/checks.py)

1. `assert_cpu_only()` — no torch.cuda
2. config-level `matcher: opencv_sgbm` 만 허용 (deep stereo 명시 거부)
3. Image size cap: 512×512 (Phase 0)
4. spiceypy import는 try/except, 실패해도 known-pose path 동작
5. `os.environ['CUDA_VISIBLE_DEVICES'] = ''`

## 5. Sub-phase split

| sub-phase | 모듈 | acceptance | tag |
|---|---|---|---|
| **3a** | `data/synthetic.py`, `data/real_reader.py`, `constants.py`, `utils/*.py`, `configs/phase0.yaml` | `pytest tests/test_synthetic.py -v` ≥3 pass | -3a-done |
| **3b** | `stereo/sgbm.py` | `pytest tests/test_stereo.py -v` ≥3 pass; SGBM determinism | -3b-done |
| **3c** | `geometry/{camera,backproject,ortho}.py` | `pytest tests/test_geometry.py -v` ≥4 pass; planar-scene round-trip | -3c-done |
| **3d** | `overlay/hirise.py` + `eval/metrics.py` | `pytest tests/test_overlay.py tests/test_eval.py -v` ≥4 pass | -3d-done |
| **3e** | `run.py` integration + `tests/test_smoke_run.py` | `python run.py --synthetic` < 60s, near-zone RMSE < 0.5 m + coverage > 50% | -3-done |

## 6. configs/phase0.yaml schema

```yaml
seed: 42
data:
  mode: synthetic
  synthetic:
    height: 256
    width: 256
    baseline_m: 0.242     # Mastcam-Z 실제 stereo baseline
    focal_px: 600
    near_distance_m: 1.5  # synthetic terrain start
    far_distance_m: 30
  real:
    mastcamz_dir: ../../data/Mastcam-Z
    hirise_dir: ../../data/HiRISE
    spice_kernel: ../../data/SPICE/m2020_coregister.tm
stereo:
  matcher: opencv_sgbm
  sgbm:
    minDisparity: 0
    numDisparities: 64
    blockSize: 5
    P1: 80
    P2: 320
    disp12MaxDiff: 1
    uniquenessRatio: 10
    speckleWindowSize: 50
    speckleRange: 2
geometry:
  zone_cutoffs_m: [5.0, 20.0]   # near ≤5, mid 5-20, far >20
ortho:
  near_grid_cm_per_px: 5
  mid_grid_cm_per_px: 25
  bev_extent_m: 30
overlay:
  hirise_gsd_m_per_px: 0.25
eval:
  near_rmse_target_m: 0.5
  near_coverage_target: 0.5
runtime:
  cpu_only: true
  budget_seconds: 60
output:
  artifacts_dir: artifacts
  log_dir: logs
```

## 7. Test coverage map (G4 ≥60%)

| 모듈 | tests | boundary |
|---|---|---|
| data/synthetic | shape, determinism, depth in valid range | extreme params |
| data/real_reader | dry-run manifest | missing dirs |
| stereo/sgbm | determinism on same input, valid_mask coverage | tiny image |
| geometry/camera | KnownPoseProvider stub | no SPICE |
| geometry/backproject | pixel→world round-trip on planar | zero disparity → invalid |
| geometry/ortho | BEV grid coverage on known plane | empty point cloud |
| overlay/hirise | shape match | size mismatch |
| eval/metrics | per-zone RMSE/coverage on synthetic | empty zone |

## 8. Out-of-scope reaffirm

- No deep stereo / NeRF / Gaussian splatting
- No `spiceypy` (Phase 0 known pose only)
- No real PNG/GeoTIFF raster export (numpy npz dump)
- No Mars Sample Return narrative content
- No physics BRDF correction

---

**End of ARCHITECTURE.**
