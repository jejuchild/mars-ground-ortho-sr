"""Discover Carson-pipeline Mastcam-Z stereo + HiRISE inputs (dry-run only Phase 0)."""
from dataclasses import dataclass
from pathlib import Path


@dataclass
class StereoManifest:
    mastcamz_dir: Path
    hirise_dir: Path
    mastcamz_files: int
    hirise_files: int
    stereo_pair_candidates: int
    spice_present: bool
    missing_dirs: list


def discover_stereo_inputs(mastcamz_dir, hirise_dir, spice_kernel=None) -> StereoManifest:
    m = Path(mastcamz_dir)
    h = Path(hirise_dir)
    missing = []
    if not m.exists():
        missing.append(str(m))
    if not h.exists():
        missing.append(str(h))

    mastcamz_files = sum(1 for _ in m.rglob("*") if _.is_file()) if m.exists() else 0
    hirise_files = sum(1 for _ in h.rglob("*") if _.is_file()) if h.exists() else 0
    pairs = 0
    if m.exists():
        for f in m.rglob("*left*"):
            mate = Path(str(f).replace("left", "right"))
            if mate.exists() and mate != f:
                pairs += 1

    def _present(p):
        if p is None:
            return False
        try:
            return Path(p).exists()
        except OSError:
            return False

    return StereoManifest(
        mastcamz_dir=m,
        hirise_dir=h,
        mastcamz_files=mastcamz_files,
        hirise_files=hirise_files,
        stereo_pair_candidates=pairs,
        spice_present=_present(spice_kernel),
        missing_dirs=missing,
    )
