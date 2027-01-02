from pathlib import Path
import torch
import yaml
from hamer.models.mano_wrapper import MANO
from smplx.lbs import batch_rodrigues
from calibration import load_betas
from config import CALIB_DIR, MANO_DIR
import numpy as np
from functools import lru_cache


def load_meta(seq_dir):
    with open(Path(seq_dir) / "meta.yml") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=None)
def get_mano(mano_root, is_rhand):
    return MANO(str(mano_root), is_rhand, use_pca=True, num_pca_comps=45, flat_hand_mean=False)


def get_gt_mesh(frame_path, calib_dir=CALIB_DIR, mano_root=MANO_DIR):
    """Return (vertices (778, 3), joints (21, 3), mano_pose(48, ), betas(10, ) faces (1538, 3)) in meters."""
    frame_path = Path(frame_path)
    idx = frame_path.stem.split("_")[-1]
    meta = load_meta(frame_path.parent.parent)
    with np.load(frame_path.with_name(f"labels_{idx}.npz")) as labels:
        return mesh_from_pose(labels["pose_m"], meta, calib_dir, mano_root)


def mesh_from_pose(pose_m, meta, calib_dir=CALIB_DIR, mano_root=MANO_DIR):
    """Build the GT mesh from an already loaded DexYCB pose and sequence metadata."""
    if np.all(pose_m == 0):
        return None

    betas = load_betas(meta["mano_calib"][0], calib_dir)  # (10,)
    is_rhand = meta["mano_sides"][0] == "right"
    mano = get_mano(mano_root, is_rhand)

    pose = torch.from_numpy(pose_m[:, :48]).float()  # global rotation+ 45 PCA weights
    trans = torch.from_numpy(pose_m[:, 48:])  # translation

    # HaMeR's MANO only takes rotation matrices: PCA -> axis-angle (+ mean hand) -> 3x3
    pca_basis = torch.from_numpy(mano.np_hand_components).float()  # (45, 45)
    pose = torch.cat([pose[:, :3], pose[:, 3:] @ pca_basis], dim=1) + mano.pose_mean
    rotmat = batch_rodrigues(pose.reshape(-1, 3)).reshape(1, 16, 3, 3)

    with torch.no_grad():
        out = mano(global_orient=rotmat[:, :1], hand_pose=rotmat[:, 1:],
                   betas=torch.from_numpy(betas)[None], transl=trans)

    # smplx returns meters
    return (out.vertices[0].numpy(), out.joints[0].numpy(), pose[0].numpy(), betas,
            mano.faces.astype(np.int64))
