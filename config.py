"""Project-wide paths and constants.

All paths are built from the location of this file, so they work on any
machine with the same repo layout, whatever the working directory.
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# DexYCB
DATASETS_DIR = REPO_ROOT / "datasets"
DEXYCB_DIR = DATASETS_DIR / "dex-ycb-10pct"   # the 100 sequences
CALIB_DIR = DATASETS_DIR / "calibration"      # intrinsics + MANO betas

# HaMeR
HAMER_DIR = REPO_ROOT / "third_party" / "hamer"
HAMER_DATA_DIR = HAMER_DIR / "_DATA"
HAMER_CKPT = HAMER_DATA_DIR / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
MANO_DIR = HAMER_DATA_DIR / "data" / "mano"   # converted MANO_{RIGHT,LEFT}.pkl


