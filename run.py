"""End-to-end Phase 0 pipeline: synthetic stereo → SGBM → BEV ortho → HiRISE overlay."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data.real_reader import discover_stereo_inputs
from src.data.synthetic import make_stereo_scene
from src.eval.metrics import bev_coverage_in_zone, per_zone_rmse_3d, effective_gsd_cm_per_px
from src.geometry.backproject import disparity_to_world
from src.geometry.camera import Intrinsics
from src.geometry.ortho import bev_zone_masks, world_to_bev
from src.overlay.hirise import side_by_side, upsample_hirise_to_bev
from src.stereo.sgbm import SGBMConfig, compute_disparity
from src.utils.checks import RuntimeBudget, assert_allowed_matcher, assert_cpu_only
from src.utils.io import dump_npz, ensure_dir, read_yaml, write_json
from src.utils.logging import setup_logging
from src.utils.seed import set_global_seed


def parse_args():
    p = argparse.ArgumentParser(description="mars-ground-ortho-sr Phase 0 pipeline")
    p.add_argument("--config", default="configs/phase0.yaml")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--real", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--mastcamz", default=None)
    p.add_argument("--hirise", default=None)
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args()


def run_synthetic(cfg: dict, log) -> int:
    budget = RuntimeBudget(cfg["runtime"]["budget_seconds"])
    syn = cfg["data"]["synthetic"]
    log.info("Generating synthetic stereo scene H=%d W=%d baseline=%.3fm focal=%.0fpx",
             syn["height"], syn["width"], syn["baseline_m"], syn["focal_px"])
    scene = make_stereo_scene(
        height=syn["height"],
        width=syn["width"],
        baseline_m=syn["baseline_m"],
        focal_px=syn["focal_px"],
        near_distance_m=syn["near_distance_m"],
        far_distance_m=syn["far_distance_m"],
        seed=cfg["seed"],
    )

    assert_allowed_matcher(cfg["stereo"]["matcher"])
    sgbm_cfg = SGBMConfig(**cfg["stereo"]["sgbm"])
    log.info("Computing disparity with OpenCV StereoSGBM ...")
    t0 = time.perf_counter()
    disp, valid = compute_disparity(scene.left, scene.right, sgbm_cfg)
    log.info("  SGBM done in %.2fs, valid coverage=%.3f", time.perf_counter() - t0, valid.mean())
    budget.check()

    K = Intrinsics.from_array(scene.intrinsics)
    world, valid_world = disparity_to_world(
        disp, K, scene.extrinsics, scene.baseline_m, valid_mask=valid,
    )

    zone_cutoffs = tuple(cfg["geometry"]["zone_cutoffs_m"])
    rmse_zones = per_zone_rmse_3d(world, scene.depth_truth, valid_world, zone_cutoffs_m=zone_cutoffs)
    log.info("Per-zone RMSE (3D world Z): near=%.3fm mid=%.3fm far=%.3fm all=%.3fm",
             rmse_zones["near"]["rmse_m"], rmse_zones["mid"]["rmse_m"],
             rmse_zones["far"]["rmse_m"], rmse_zones["all"]["rmse_m"])

    cm_per_px = float(cfg["ortho"]["near_grid_cm_per_px"])
    extent_m = float(cfg["ortho"]["bev_extent_m"])
    bev, bev_cov = world_to_bev(world, valid_world, cm_per_px=cm_per_px, bev_extent_m=extent_m)
    bev_size = bev.shape[0]
    zones = bev_zone_masks(bev_size=bev_size, cm_per_px=cm_per_px, bev_extent_m=extent_m,
                           zone_cutoffs_m=zone_cutoffs)
    near_cov = bev_coverage_in_zone(bev_cov, zones["near"])
    log.info("BEV %dx%d at %.1f cm/px, near-zone coverage=%.3f",
             bev_size, bev_size, cm_per_px, near_cov)

    hi_resampled = upsample_hirise_to_bev(
        scene.hirise_patch,
        hirise_gsd_m_per_px=cfg["overlay"]["hirise_gsd_m_per_px"],
        bev_cm_per_px=cm_per_px,
        target_size=bev_size,
    )
    composite = side_by_side(bev, hi_resampled)

    artifacts = ensure_dir(ROOT / cfg["output"]["artifacts_dir"])
    dump_npz(artifacts / "disparity.npz", disparity=disp, valid=valid)
    dump_npz(artifacts / "depth.npz", depth=world[..., 2], valid=valid_world)
    dump_npz(artifacts / "point_cloud.npz", world=world[valid_world])
    dump_npz(artifacts / "bev.npz", bev=bev, coverage=bev_cov)
    dump_npz(artifacts / "overlay.npz", composite=composite, hirise=hi_resampled)

    metrics = {
        "rmse_zones_m": rmse_zones,
        "bev_near_zone_coverage": near_cov,
        "bev_size_px": bev_size,
        "bev_cm_per_px": cm_per_px,
        "effective_gsd_at_5m_cm": effective_gsd_cm_per_px(5.0, syn["focal_px"]),
        "effective_gsd_at_20m_cm": effective_gsd_cm_per_px(20.0, syn["focal_px"]),
    }
    write_json(metrics, artifacts / "metrics.json")
    log.info("Wrote artifacts to %s", artifacts)

    near_target = float(cfg["eval"]["near_rmse_target_m"])
    cov_target = float(cfg["eval"]["near_coverage_target"])
    near_rmse = rmse_zones["near"]["rmse_m"]
    g3_ok = (np.isfinite(near_rmse) and near_rmse < near_target and near_cov > cov_target)
    if g3_ok:
        log.info("PASS: near-zone RMSE=%.3fm < %.2fm and BEV coverage=%.3f > %.2f",
                 near_rmse, near_target, near_cov, cov_target)
        return 0
    log.error("G3 FAIL: near_rmse=%.3f (target<%.2f) coverage=%.3f (target>%.2f)",
              near_rmse, near_target, near_cov, cov_target)
    return 1


def run_real(cfg: dict, args, log) -> int:
    real = cfg["data"]["real"]
    m = args.mastcamz or real["mastcamz_dir"]
    h = args.hirise or real["hirise_dir"]
    log.info("Real-data manifest discovery: mastcamz=%s hirise=%s", m, h)
    manifest = discover_stereo_inputs(
        mastcamz_dir=m, hirise_dir=h,
        spice_kernel=real.get("spice_kernel"),
    )
    log.info("Manifest: mastcamz_files=%d hirise_files=%d stereo_pairs=%d spice=%s",
             manifest.mastcamz_files, manifest.hirise_files,
             manifest.stereo_pair_candidates, manifest.spice_present)
    if manifest.missing_dirs:
        log.warning("Missing input dirs: %s", manifest.missing_dirs)
    if args.dry_run:
        log.info("Dry-run only — full real ingest is Carson follow-up (Phase 1+).")
        return 0
    log.error("Real-data full pipeline not implemented in Phase 0 prototype.")
    raise NotImplementedError("Phase 0: real ingest is Carson follow-up; pass --dry-run.")


def main() -> int:
    assert_cpu_only()
    args = parse_args()
    cfg_path = ROOT / args.config
    cfg = read_yaml(cfg_path)
    if args.seed is not None:
        cfg["seed"] = args.seed
    set_global_seed(cfg["seed"])
    log_dir = ROOT / cfg["output"]["log_dir"]
    log = setup_logging(log_dir=log_dir, name="ground_ortho_sr")
    log.info("config=%s seed=%d", cfg_path.name, cfg["seed"])
    if args.real:
        cfg["data"]["mode"] = "real"
        return run_real(cfg, args, log)
    cfg["data"]["mode"] = "synthetic"
    return run_synthetic(cfg, log)


if __name__ == "__main__":
    raise SystemExit(main())
