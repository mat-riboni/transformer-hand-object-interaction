"""Sanity check: project DexYCB joint_3d with K and compare with joint_2d; check betas.

Run from the repo root:  python -m tests.test_calibration
"""
import numpy as np
import yaml

from calibration import load_betas, load_intrinsics
from config import DEXYCB_DIR

SEQ = DEXYCB_DIR / "20200709_141754"                     # any sequence
SERIAL = "836212060125"                                  # any camera of that sequence

# labels of one frame
labels = np.load(SEQ / SERIAL / "labels_000020.npz")
j3d = labels["joint_3d"][0]  # (21, 3), meters, color camera frame
j2d = labels["joint_2d"][0]  # (21, 2), pixels

# intrinsics
K = load_intrinsics(SERIAL)
fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

# projection
X, Y, Z = j3d[:, 0], j3d[:, 1], j3d[:, 2]
proj = np.stack([fx * X / Z + cx, fy * Y / Z + cy], axis=1)

# comparison (frames without a visible hand have joints set to -1)
err = np.linalg.norm(proj - j2d, axis=1)
print("K:\n", K)
print(f"mean error: {err.mean():.3f} px, max: {err.max():.3f} px")

# betas
with open(SEQ / "meta.yml") as f:
    meta = yaml.safe_load(f)
betas = load_betas(meta["mano_calib"][0])
print("betas shape:", betas.shape, "min/max:", betas.min(), betas.max())
