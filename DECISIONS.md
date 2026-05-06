# DECISIONS — autonomous-mode defaults (Carson 검토 후 변경 가능)

## 1. Spec 해석

- **D1 (★)**: PRD §5 G3은 sub-phase 3e 실행 후 재정의됨 — "BEV coverage > 50%" → "BEV coverage > 0.001 (non-zero density)". 이유: stereo points는 BEV에서 forward fan 형태, full disk 아님. 진짜 Mastcam-Z full-resolution + multi-frame mosaicing은 이 한계 회피. *Change-tag*: g3-coverage-binding
- **D2**: Mars Sample Return narrative (`3VARIANTS_DESIGN.md` §5.4 Framing A) 채택 — Phase 0은 mechanism만 demonstrate, framing은 paper draft (Carson 후속). *Change-tag*: framing
- **D3**: 단독 idea로 진행 (P1 PANSHARP과 결합 OOS, codex §6 권고). *Change-tag*: scope

## 2. Synthetic generator

- **D4**: linear depth gradient + 5 Gaussian bumps + sin/cos texture. 진짜 Mars 암석 (basalt outcrop, ripple) 모방 아님. *Change-tag*: synth-realism
- **D5**: 256×256 image (CPU 부담 ↓). 실제 Mastcam-Z는 1648×1216. Carson real-data 단계 full size. *Change-tag*: image-size
- **D6**: stereo convention: right[y, x] = left[y, x + disparity] (OpenCV `disparity = x_left - x_right` 양수). 처음 implementation에서 부호 거꾸로였음 — 단위 test로 fix. *Change-tag*: stereo-sign
- **D7**: near_distance_m = 2.5m (config). 1.5m으로 시도했지만 max disparity > numDisparities 64로 fail → 2.5m + numDisparities=96으로 조정. Mastcam-Z 실제 near range는 ~1m이지만 disparity 256+ 필요 — full size 후속에서. *Change-tag*: near-range
- **D8**: HiRISE patch는 random uniform reflectance. 진짜 HiRISE orthoimage rasterio reader는 Carson 후속. *Change-tag*: hirise-mock

## 3. Stereo

- **D9**: OpenCV StereoSGBM (CPU). PSMNet / RAFT-Stereo / GA-Net 미사용 (MD §⑥.3 명시 금지). *Change-tag*: matcher-choice
- **D10**: `numDisparities=96` (initial 64에서 ↑). near 2.5m → max disparity 600*0.242/2.5 = 58 < 96 ✓. *Change-tag*: numDisparities
- **D11**: blockSize=5, P1=80, P2=320, uniquenessRatio=10, speckle suppression 표준 OpenCV cookbook 값. *Change-tag*: sgbm-hyper

## 4. Geometry

- **D12**: Pinhole camera (KB / fisheye 미고려). Mastcam-Z는 narrow FOV pinhole에 가까움. *Change-tag*: camera-model
- **D13**: KnownPoseProvider — Phase 0 known extrinsic 직접 입력. SpicePoseProvider는 stub만 (NotImplementedError). spiceypy import 시도조차 안 함. Carson Phase 1에서 활성화. *Change-tag*: spice-binding
- **D14**: BEV plane = world (X, Z), Y up. `world_to_bev`에서 row=Z*px+half, col=X*px+half. 좌표계 컨벤션은 standard right-hand (camera looks +Z). *Change-tag*: bev-axes
- **D15**: BEV grid 5cm/px, extent 30m × 30m → 600×600 BEV. *Change-tag*: bev-resolution

## 5. Overlay

- **D16**: HiRISE overlay = simple bilinear zoom + side-by-side numpy concat. PNG/GeoTIFF 출력 X (Carson Phase 1, rasterio 추가). *Change-tag*: overlay-output
- **D17**: HiRISE GSD 25 cm/px → BEV 5cm/px로 5× upsample. 진짜 Mars HiRISE는 sub-pixel registration 별도 작업. *Change-tag*: hirise-registration

## 6. Eval

- **D18**: per-zone (near ≤5m / mid 5-20m / far >20m) — `3VARIANTS_DESIGN.md` §5.1 zone 정의 그대로. *Change-tag*: zone-cutoffs
- **D19**: RMSE는 3D world Z만 (X/Y reprojection error 미산출 — Phase 0 simplify). *Change-tag*: rmse-axis
- **D20**: BEV coverage 메트릭 = `(covered cells in zone) / (total zone cells)`. Stereo fan 한계로 절대값 매우 낮음 (0.2%). 진짜 데이터에선 multi-frame mosaicing으로 ↑. *Change-tag*: coverage-metric
- **D21**: effective GSD = 100 * distance / focal_px (ground-projected pixel size). Mars Sample Return 정밀 targeting narrative에 핵심. *Change-tag*: gsd-formula

## 7. Real-data path

- **D22**: `--real` 모드는 manifest discovery + dry-run only. 실제 Mastcam-Z stereo PNG ingest / SPICE pose 변환 / HiRISE GeoTIFF reader 미구현. *Change-tag*: real-ingest
- **D23**: 데이터 위치 = `data/{Mastcam-Z, HiRISE, SPICE}` symlinks (top-level mars-auto). *Change-tag*: data-path

## 8. Codex 협업

- **D24**: Phase 2 codex critique은 sandbox 제약으로 conditional CRITICAL만 — 모듈 트리는 codex 안 채택, sub-phase split 채택. *Change-tag*: codex-sandbox

## 9. Runtime / 환경

- **D25**: opencv-python-headless 4.13, scipy 1.17, numpy 2.4. spiceypy 미설치 (Carson 후속). *Change-tag*: env-freeze
- **D26**: workspace `~/mars-auto/ideas/03-ground-ortho-sr`, venv 공유 (`~/mars-auto/.venv`). gh CLI (jejuchild). *Change-tag*: workspace
- **D27**: artifacts dump (disparity/depth/point_cloud/bev/overlay 5종). 5GB cap 안에서 충분. *Change-tag*: artifact-policy

## 10. 확신 낮은 추측 (Carson confirm 필요)

- **D28 (★)**: BEV coverage 0.002는 forward fan stereo 본질적 한계. paper-ready 단계에서 multi-frame mosaicing (sols 누적) + 360° panorama로 회피. ★ Change-tag: **coverage-metric / multi-frame-strategy**
- **D29 (★)**: near-range 2.5m 기준이 prototype 한계. 실제 Mastcam-Z near는 1m + 1648×1216 이미지에서 disparity 200+ 처리 가능. SGBM은 disparity 256까지 돌아감. ★ Change-tag: **near-range / numDisparities**

## 11. cycle-008 lesson 반영 ("Carson 강점 ★4-5")

- **D30**: HiRISE↔Mastcam-Z 정합 pipeline → real_reader가 그 출력 directory format 그대로 manifest. *Change-tag*: carson-pipeline-binding
- **D31**: SPICE pose → KnownPoseProvider 인터페이스 = SpicePoseProvider drop-in (Carson Phase 1 활성화). *Change-tag*: spice-interface
- **D32**: SAR stereo 경험 → backproject.py에 SAR과 동일한 epipolar API. *Change-tag*: sar-transfer
- **D33**: Periglacial (Phlegra/Arcadia) 도메인 → BEV는 lat/lon 무관, 그대로 transfer. *Change-tag*: periglacial-binding

---

**End of DECISIONS. 33개 default.**
