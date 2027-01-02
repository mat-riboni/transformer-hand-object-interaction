"""Helpers shared by the HaMeR scripts (sanity checks, inference, later fine-tuning)."""
import os
import sys

if sys.platform == "win32":
    os.environ.setdefault("PYOPENGL_PLATFORM", "win32")

import hamer.configs
import torch
from hamer.models import load_hamer
from hamer.utils.renderer import cam_crop_to_full

if sys.platform == "win32" and os.environ.get("PYOPENGL_PLATFORM") == "win32":
    os.environ.pop("PYOPENGL_PLATFORM", None)
from torchvision.transforms import v2
from calibration import load_intrinsics
from config import DEXYCB_DIR, HAMER_CKPT, HAMER_DATA_DIR
from hamer_dataset import DexYCBDataset, HamerDexYCB

SPLIT_SEED = 67  # same seed as EDA.ipynb: always use this one


def load_model(ckpt=HAMER_CKPT, device=None):
    """Load HaMeR from a checkpoint, on `device` and in eval mode. Returns (model, model_cfg)."""
    # HaMeR looks for its files in ./_DATA by default: point it to our copy
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hamer.configs.CACHE_DIR_HAMER = str(HAMER_DATA_DIR)
    model, model_cfg = load_hamer(str(ckpt))
    return model.to(device).eval(), model_cfg


def load_backbone(checkpoint_name=None):
    """Load only the pretrained ViT, without instantiating the demo renderer."""
    from hamer.models.backbones import create_backbone

    checkpoint = HAMER_CKPT.with_name(checkpoint_name) if checkpoint_name else HAMER_CKPT
    if not zipfile.is_zipfile(checkpoint) and checkpoint.name in {"hamer.ckpt", "hamer_verified.ckpt"}:
        alternate = "hamer_verified.ckpt" if checkpoint == HAMER_CKPT else "hamer.ckpt"
        checkpoint = HAMER_CKPT.with_name(alternate)
    if not zipfile.is_zipfile(checkpoint):
        raise FileNotFoundError(f"Missing or invalid HaMeR checkpoint in {checkpoint.parent}")
    cfg = hamer.configs.get_config(str(checkpoint.parent.parent / "model_config.yaml"))
    # Match the crop override in HaMeR's load_hamer.
    if "BBOX_SHAPE" not in cfg.MODEL:
        cfg.defrost()
        cfg.MODEL.BBOX_SHAPE = [192, 256]
        cfg.freeze()
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)["state_dict"]
    weights = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
    backbone = create_backbone(cfg)
    backbone.load_state_dict(weights, strict=True, assign=True)
    return backbone, cfg, checkpoint


def load_base_splits(augment=False, seed=SPLIT_SEED):
    """Use identical sequence splits and training augmentation in HaMeR and HOI."""
    transforms = None
    if augment:
        transforms = [
            v2.ColorJitter(brightness=0.4, contrast=0.3, saturation=0.4),
            v2.GaussianBlur(kernel_size=9, sigma=2.0),
            v2.GaussianNoise(sigma=0.04),
        ]
    return DexYCBDataset.load_and_split_dataset(DEXYCB_DIR, transforms, 0.5, seed=seed)


def load_split(model_cfg, split="test", augment=False):
    """Return (DexYCBDataset, HamerDexYCB) for 'train', 'val' or 'test'."""
    splits = load_base_splits(augment)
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


def to_hamer_targets(batch, device=None):
    """DexYCB GT -> the targets of HaMeR's compute_loss (the opposite of to_camera)."""

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    right = batch["right"].to(device).float()
    B = right.shape[0]
    mult = 2 * right - 1  # 1 right, -1 left

    # 2D: full-image pixels -> crop coords in [-0.5, 0.5], then mirror x for left hands
    center = batch["box_center"].to(device).float()
    size = batch["box_size"].to(device).float()
    j2d = (batch["joints_2d"].to(device).float() - center[:, None]) / size[:, None, None]
    j2d[..., 0] *= mult[:, None]

    # 3D: mirror x for left hands. No translation needed: the 3D loss subtracts the wrist
    j3d = batch["gt_joints"].to(device).float().clone()
    j3d[..., 0] *= mult[:, None]

    conf = torch.ones(B, 21, 1, device=device)  # confidence: all 21 joints are valid

    # MANO: mirroring a rotation in axis-angle is (x, y, z) -> (x, -y, -z)
    pose = batch["mano_pose"].to(device).float().reshape(B, 16, 3).clone()
    pose[..., 1:] *= mult[:, None, None]
    pose = pose.reshape(B, 48)

    has = torch.ones(B, device=device)  # set to 0 to skip the MANO loss on a sample
    return {
        "keypoints_2d": torch.cat([j2d, conf], dim=-1),  # [B,21,3]
        "keypoints_3d": torch.cat([j3d, conf], dim=-1),  # [B,21,4]
        "mano_params": {
            "global_orient": pose[:, :3],
            "hand_pose": pose[:, 3:],
            "betas": batch["betas"].to(device).float(),
        },
        "has_mano_params": {"global_orient": has, "hand_pose": has, "betas": has},
        "mano_params_is_axis_angle": {
            "global_orient": torch.ones(B, dtype=torch.bool, device=device),
            "hand_pose": torch.ones(B, dtype=torch.bool, device=device),
            "betas": torch.zeros(B, dtype=torch.bool, device=device),
        },
    }
