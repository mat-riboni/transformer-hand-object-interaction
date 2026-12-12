"""Helpers shared by the HaMeR scripts (sanity checks, inference, later fine-tuning)."""
import hamer.configs
import torch
from hamer.models import load_hamer
from hamer.utils.renderer import cam_crop_to_full

from calibration import load_intrinsics
from config import DEXYCB_DIR, HAMER_CKPT, HAMER_DATA_DIR
from dataset import DexYCBDataset
from hamer_dataset import HamerDexYCB

SPLIT_SEED = 67  # same seed as EDA.ipynb: always use this one


def load_model(ckpt=HAMER_CKPT, device="cuda"):
    """Load HaMeR from a checkpoint, on `device` and in eval mode. Returns (model, model_cfg)."""
    # HaMeR looks for its files in ./_DATA by default: point it to our copy
    hamer.configs.CACHE_DIR_HAMER = str(HAMER_DATA_DIR)
    model, model_cfg = load_hamer(str(ckpt))
    return model.to(device).eval(), model_cfg


def load_split(model_cfg, split="test"):
    """Return (DexYCBDataset, HamerDexYCB) for 'train', 'val' or 'test'."""
    splits = DexYCBDataset.load_and_split_dataset(DEXYCB_DIR, False, False, seed=SPLIT_SEED)
    base = dict(zip(["train", "val", "test"], splits))[split]
    return base, HamerDexYCB(base, model_cfg)


def to_camera(out, batch):
    """HaMeR output -> (pred_verts, pred_joints) in meters, in DexYCB camera coordinates.

    out:   the model's output dict for the batch
    batch: the batch from HamerDexYCB (needs right, camera, box_center, box_size)
    """
    device = out["pred_vertices"].device

    # Undo the left-hand mirror: x->-x when right=0
    mult = 2 * batch["right"].to(device).float() - 1  # 1 right, -1 left
    pred_joints = out["pred_keypoints_3d"].clone()
    pred_verts = out["pred_vertices"].clone()
    pred_joints[..., 0] *= mult[:, None]
    pred_verts[..., 0] *= mult[:, None]
    pred_cam = out["pred_cam"].clone()  # (B, 3): s, tx, ty (scale, move_x, move_y) in the crop
    pred_cam[:, 1] *= mult

    # Crop camera -> real camera translation, using the true intrinsics
    K = torch.stack([torch.from_numpy(load_intrinsics(c)) for c in batch["camera"]]).to(device)
    fx = K[:, 0, 0]
    # cam_crop_to_full puts the optical center at img_size/2:
    # passing 2*principal point makes it use the real one instead of the image center
    img_size = 2 * K[:, :2, 2]
    cam_t = cam_crop_to_full(
        pred_cam,
        batch["box_center"].float().to(device),
        batch["box_size"].float().to(device),
        img_size,
        fx,
    )

    return pred_verts + cam_t[:, None], pred_joints + cam_t[:, None]
