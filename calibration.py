from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from config import CALIB_DIR


@lru_cache(maxsize=None)
def load_intrinsics(serial, calib_dir=CALIB_DIR):
    """Return the color camera matrix K, float32 array of shape (3, 3) """
    path = Path(calib_dir)/"intrinsics"/f"{serial}_640x480.yml"
    with open(path) as f:
        c = yaml.load(f, Loader=yaml.FullLoader)["color"]

    return np.array([[c["fx"], 0.0, c["ppx"]],
                     [0.0, c["fy"], c["ppy"]],
                     [0.0, 0.0, 1.0]], dtype=np.float32)


@lru_cache(maxsize=None)
def load_betas(mano_calib, calib_dir=CALIB_DIR):
    """Return the subjects's MANO shape parameters, float32 array of  shape (10,)"""

    path = Path(calib_dir)/f"mano_{mano_calib}" / "mano.yml"
    with open(path) as f:
        betas = yaml.safe_load(f)["betas"]

    return np.array(betas, dtype=np.float32)
