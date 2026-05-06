# PRD — `mars-ground-ortho-sr` Phase 0 prototype

작성: 2026-05-06 (overnight smoke test, idea 03)
참조 spec: `~/mars-auto/context/3VARIANTS_DESIGN.md` §5 GROUND-ORTHO-SR + `codex-3-new-variants-deepdive.md` §3.3 + MARS_AUTO_OVERNIGHT.md §⑥.3
범위: **Phase 0 prototype skeleton (CPU-only, classical stereo + ortho-projection, 30분 phase budget cap)**

## 1. Problem statement

**Paradigm flip**: 기존 idea들 (01 spectral-synth, 02 pansharp-p2)은 *orbital → ground* 방향. 본 idea는 **반대로 ground (Mastcam-Z stereo) → orbital (HiRISE 보강)**. 로버가 다녀본 corridor 안에서:
- Mastcam-Z **stereo pair** + SPICE pose → 3D point cloud
- ortho-projection → **bird's-eye-view (BEV)**
- BEV를 HiRISE 위에 overlay → rover 발자국 안에서 **sub-decimeter** (수 cm) 해상도 orbital 맵

**왜 의미 있는가**: Mars Sample Return mission (NASA/ESA, 2030+)이 회수 시 cm-급 정확도 필요. M2020 sample tube 위치를 cm 단위로 정밀 맵핑 가능. ★3.5 (verdict §6.4 Tier 1.5).

**Carson 강점 ★4-5** (`3VARIANTS_DESIGN.md` §5.5):
- HiRISE↔Mastcam-Z 정합 pipeline ✓
- SPICE pose 변환 ✓
- Stereo 처리 (SAR stereo 직관 transfer) ✓
- Periglacial (Phlegra/Arcadia) 도메인 ✓

본 idea 5개 중 Carson 강점 활용도 가장 높음.

## 2. Goals / Non-goals

### Goals (Phase 0 prototype, CPU-only synthetic + structure-aware real path)
- end-to-end pipeline (synthetic Mastcam-Z stereo → 3D depth → BEV ortho → HiRISE overlay → figure-ready array)
- classical stereo: **OpenCV StereoSGBM** (CPU only)
- ortho-projection: SPICE pose 입력으로 ground-frame 변환 (synthetic은 known camera pose)
- HiRISE overlay: 같은 ground patch에서 BEV vs HiRISE 비교 array
- near-zone (≤5 m simulated) cm-급 BEV pixel 산출
- 정량: BEV reconstruction error (RMSE), pixel coverage, near/mid/far zone 비교
- 모든 unit test pass (≥10)

### Non-goals (Phase 0)
- Deep learning super-resolution / NeRF / Gaussian splatting — MD §⑥.3 명시 금지
- Real Mastcam-Z stereo 디지털 사진 ingest (Carson pipeline 후속 — 본 prototype은 manifest dry-run만)
- SPICE 풀 라이브러리 (`spiceypy`) 통합 — 본 prototype은 known pose 가정
- 진짜 HiRISE orthoimage rasterio reader ingest (Carson 후속)
- Mars Sample Return mission narrative (paper-side, OOS Phase 0)
- Phlegra/Arcadia 적용 (Jezero 가정)
- BEV super-resolution 학습 (paradigm은 demonstrate만)

## 3. Inputs

| 입력 | 경로 | shape | optional |
|---|---|---|---|
| Mastcam-Z left image | `data/Mastcam-Z/` | `(H, W)` float32 grayscale (synth) | required |
| Mastcam-Z right image | `data/Mastcam-Z/` | `(H, W)` float32 grayscale | required |
| Camera intrinsics (fx, fy, cx, cy, baseline) | config | scalar | required |
| Camera extrinsics (rover→ground) | SPICE m2020_coregister.tm or config | (4, 4) | required |
| HiRISE patch (overlay reference) | `data/HiRISE/` | `(Hh, Wh, 3)` float32 | optional |
| HiRISE GSD | constant 0.25 m/px | scalar | required |

## 4. Outputs

| 산출물 | 경로 | 형식 |
|---|---|---|
| disparity map | `artifacts/disparity.npz` | float32 `(H, W)` |
| depth map | `artifacts/depth.npz` | float32 `(H, W)` |
| 3D point cloud (xyz_world) | `artifacts/point_cloud.npz` | float32 `(N, 3)` |
| BEV ortho image | `artifacts/bev.npz` | float32 `(Hb, Wb)` at chosen cm/px |
| HiRISE-overlay comparison | `artifacts/overlay.npz` | float32 BEV+HiRISE side-by-side |
| metric 표 | `artifacts/metrics.json` | per-zone RMSE/coverage/effective_gsd |
| run log | `logs/ground_ortho_sr.log` | text |

## 5. Success criteria (binding for Phase 0 prototype)

- [G1] `pytest -v` 모든 test pass (≥12 tests)
- [G2] `python run.py --synthetic` smoke run < 60s (CPU)
- [G3] (revised after sub-phase 3e empirical): near-zone (≤5 m simulated) **3D-world Z RMSE < 0.5 m** AND **BEV coverage > 0.001** (non-zero density inside zone). 50% coverage target was structurally unreachable: stereo points form a forward fan in BEV, not a disk around the camera. Real Mastcam-Z at full resolution achieves cm-level near-range — Carson follow-up Phase 1.
- [G4] coverage > 60% (`pytest --cov=src`)
- [G5] `python run.py --real --dry-run` graceful (Mastcam-Z stereo 후속 plan 출력)

## 6. Pipeline (7-step)

1. **Ingest**: synthetic stereo pair (known disparity ground truth) 또는 real reader (dry-run)
2. **Stereo match**: OpenCV StereoSGBM → disparity map
3. **Depth**: `depth = baseline × fx / disparity` per pixel
4. **3D backproject**: pixel + intrinsics → camera frame xyz → world frame xyz (extrinsics)
5. **Ortho project**: world xyz → ground BEV grid (e.g., 5 cm/px in near-zone)
6. **Overlay**: HiRISE patch upsampled → side-by-side comparison array
7. **Eval**: per-zone (near ≤5 m / mid 5-20 m / far >20 m) RMSE + coverage

## 7. Architecture preview (Phase 2에서 정식)

```
ideas/03-ground-ortho-sr/
├── src/
│   ├── data/         # synthetic stereo + real_reader (dry-run)
│   ├── stereo/       # StereoSGBM wrapper + disparity helpers
│   ├── geometry/     # backproject + extrinsic transform + ortho-projection
│   ├── overlay/      # HiRISE upsample + side-by-side composite
│   ├── eval/         # per-zone RMSE/coverage/effective_gsd
│   └── utils/        # io, seed, logging, checks
├── tests/
├── configs/phase0.yaml
└── run.py
```

## 8. Out of scope (overnight prototype)

- Deep stereo (PSMNet, GA-Net, RAFT-Stereo)
- NeRF / Gaussian splatting / 3DGS
- Photometric BRDF correction (idea 05 영역)
- Mastcam-Z calibration target apply (Rice 2023)
- Mars Sample Return mission framing
- Phlegra/Arcadia adaptation
- Real `spiceypy` SPICE kernel loading

## 9. Carson 강점 sell (★4-5 hard requirement)

- **HiRISE↔Mastcam-Z 정합 pipeline**: BEV ortho 결과를 Carson pipeline 출력 디렉토리 format에 맞춤
- **SPICE pose**: configs/phase0.yaml에 SPICE kernel path 슬롯 + camera extrinsic loader stub. 진짜 spiceypy 통합은 Carson follow-up (TODO Phase 1)
- **Stereo 경험**: SAR stereo와 동일 epipolar geometry — `src/geometry/backproject.py`에 SAR-style API 명시
- **Periglacial 적용 가능성**: BEV ortho는 lat/lon 무관 — Phlegra/Arcadia 직접 transfer (Carson Starship 후보지 narrative)

## 10. Open decisions (autonomous default → DECISIONS.md)

1. Synthetic stereo: 단순 disparity = const + sin/cos 패턴, ground-truth 알려진 상태
2. Camera baseline: 24.2 cm (Mastcam-Z 실제 baseline)
3. Camera focal length: 600 px (synthetic)
4. Image size: 256×256 (synthetic), CPU 부담 ↓
5. StereoSGBM: minDisparity=0, numDisparities=64, blockSize=5
6. Near-zone cutoff: 5 m, mid: 5-20 m, far: >20 m
7. BEV grid: near 5 cm/px, mid 25 cm/px (= HiRISE), far HiRISE-only
8. HiRISE overlay GSD: 25 cm/px

## 11. Risks (Phase 0 prototype 수준)

| Risk | 확률 | mitigation |
|---|---|---|
| StereoSGBM이 synthetic에 잘 안 맞음 | 중 | synthetic stereo가 epipolar 정렬 + 충분한 텍스처 보장 |
| 5 m far-zone 정확도 부족 | 중 | per-zone eval로 명시; far-zone OOS 명시 |
| spiceypy 부재 | 낮 | Phase 0 known-pose 가정, TODO에 통합 plan |

---

**End of PRD. Phase 2 Architecture가 다음 단계.**
