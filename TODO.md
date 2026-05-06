# TODO — Carson 다음 작업 (Phase 1~3, paper-ready)

본 Phase 0 prototype 위에 320-420h 추가 작업 (`3VARIANTS_DESIGN.md` §5 reduced timeline).

## 즉시 (week 1, ~10h)

- [ ] **DECISIONS.md 검토** — 33개 default. 특히 ★ D28 (coverage-metric) + ★ D29 (near-range)
- [ ] **spiceypy 설치 + SpicePoseProvider 구현** — `data/SPICE/m2020_coregister.tm` 로딩 + 특정 sol의 rover pose 추출 + 4×4 extrinsic 변환. 인터페이스는 KnownPoseProvider drop-in
- [ ] **Mastcam-Z 실제 stereo PNG reader** — Carson pipeline output (`/disk1/cspark/mastcam/coregister_data/output/mastcamz/`)에 left/right pair 실제 위치 파악 + sol×frame indexing
- [ ] **HiRISE GeoTIFF reader** — rasterio + GDAL 기반, Jezero region patch query

## Phase 1 (week 2-4, ~25h) — Real-data POC on single sol

- [ ] sol 11 (또는 다른 결정된 sol) Mastcam-Z stereo full-res (1648×1216) ingest
- [ ] SPICE pose 추출 + extrinsic 적용
- [ ] StereoSGBM `numDisparities=256+ ` (full-res 기준) 또는 cv2 ximgproc disparityWLSFilter 추가
- [ ] HiRISE Jezero 같은 sol footprint patch overlay
- [ ] **Phase 1 gate**: real near-range 1m에서 RMSE < 0.1m (cm급) + 진짜 BEV에 sample tube target visible

## Phase 2 (month 2-3, ~25h) — multi-frame mosaicing + figure quality

- [ ] sols 5-10건 누적 multi-frame BEV (D28 한계 해결)
- [ ] 360 panorama orthorectification (results/ 디렉토리에 이미 360 panorama JPG 있음)
- [ ] Cheyava Falls / Bright Angel anchor figure (Mars Sample Return narrative)
- [ ] HiRISE residual heatmap (BEV vs HiRISE difference)

## Phase 3 (month 4-9) — paper / submission

- [ ] **Phase 0/1 게이트** (`3VARIANTS_DESIGN.md` §5.4):
  - Framing A (Mars Sample Return precision targeting) → ICARUS / Acta Astronautica
  - Framing B (Mastcam-Z BEV as vicarious cal for HiRISE) → IEEE TGRS
  - Framing C (Future mission site reconnaissance, Phlegra/Arcadia) → Carson lab strong fit
- [ ] paper draft (≈350-400h with figures + revisions)

## Engineering follow-up

- [ ] cv2 ximgproc disparity WLS filter + left-right consistency
- [ ] Multi-resolution BEV (5/10/25 cm/px tiers, codec § 5.1)
- [ ] Confidence map (per-pixel disparity uncertainty → BEV uncertainty propagation)
- [ ] Real GeoTIFF output (rasterio) — overlay/render.py 추가
- [ ] CI: `pytest -v --cov=src` GitHub Actions
- [ ] D11 SGBM hyper-parameter sweep on real data (Mars rocky vs sandy terrain)

## 알려진 한계 (수정 안 함, 명시만)

- BEV coverage 0.002는 single-frame stereo의 forward fan 한계 (D28). multi-frame mosaicing으로만 회피
- 256×256 prototype은 disparity 96 cap → near 2.5m. 실 데이터는 1648×1216 + disparity 256+ 필요
- Mars Sample Return narrative는 paper draft 단계 작업 (prototype은 mechanism만)
- spiceypy 통합은 Phase 1 dependency (현재 stub)

## 호들갑 금지

cycle-008 lesson:
- ★4-5 Carson 강점 (HiRISE↔Mastcam-Z 정합 + SPICE + stereo + periglacial 4가지 모두) 가 main contribution
- novelty ★3 paradigm-flip — IEEE TGRS / ICARUS short publishable
- Deep stereo / NeRF 진입은 advisor 협의 후
