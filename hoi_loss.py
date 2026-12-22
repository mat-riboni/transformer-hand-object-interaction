"""Differentiable MANO reconstruction and multi-task supervision for HOIModel."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from config import MANO_DIR


class HandMesh(nn.Module):
    """Decode 16 axis-angle rotations and a camera-space translation for either hand."""

    def __init__(self):
        super().__init__()
        from gt_mesh import get_mano

        # The dataset's cached layers must stay on CPU, even with num_workers=0.
        self.layers = nn.ModuleList([
            deepcopy(get_mano(MANO_DIR, right)) for right in (False, True)
        ])
        self.requires_grad_(False)
        self.eval()

    def forward(self, pose, translation, betas, right):
        from smplx.lbs import batch_rodrigues

        # Dataset poses already include PCA expansion and the mean hand pose.
        rotations = batch_rodrigues(pose.reshape(-1, 3)).reshape(-1, 16, 3, 3)
        vertices = pose.new_empty(len(pose), 778, 3)
        joints = pose.new_empty(len(pose), 21, 3)
        for side, layer in enumerate(self.layers):
            idx = (right.long() == side).nonzero(as_tuple=True)[0]
            if not idx.numel():
                continue
            hand = layer(global_orient=rotations[idx, :1], hand_pose=rotations[idx, 1:],
                         betas=betas[idx], transl=translation[idx])
            vertices[idx] = hand.vertices
            joints[idx] = hand.joints
        return vertices, joints


def quaternion_mse(pred, target):
    """Pick the closer of q and -q separately for each pair of unit quaternions."""
    positive = (pred - target).square().mean(dim=-1)
    negative = (pred + target).square().mean(dim=-1)
    return torch.minimum(positive, negative).mean()


def loss_terms(pred, batch, vertices):
    relative = pred["object_translation"] - pred["hand_translation"]
    return {
        "mesh": F.mse_loss(vertices, batch["gt_verts"]),
        "pose": F.mse_loss(pred["mano_pose"], batch["mano_pose"]),
        "joints": F.mse_loss(pred["relative_joints"], batch["relative_joints"]),
        "hand_translation": F.mse_loss(pred["hand_translation"], batch["hand_translation"]),
        "object_translation": F.mse_loss(pred["object_translation"], batch["object_translation"]),
        "object_rotation": quaternion_mse(pred["object_rotation"], batch["object_rotation"]),
        "relative_translation": F.mse_loss(relative, batch["relative_translation"]),
    }


@torch.no_grad()
def validation_metrics(pred, batch, vertices, mano_joints):
    """Camera-space errors in mm and object orientation error in degrees."""
    def mm(delta):
        return 1000 * delta.norm(dim=-1).mean()

    # MANO translation is not the wrist position. Use the predicted MANO wrist.
    wrist = mano_joints[:, :1]
    absolute_joints = pred["relative_joints"] + wrist
    gt_wrist = batch["gt_joints"][:, :1]
    dot = (pred["object_rotation"] * batch["object_rotation"]).sum(dim=-1)
    return {
        "mpjpe_mm": mm(absolute_joints - batch["gt_joints"]),
        "mpvpe_mm": mm(vertices - batch["gt_verts"]),
        "rrj_mm": mm((absolute_joints - absolute_joints[:, :1]) - batch["relative_joints"]),
        "rrv_mm": mm((vertices - wrist) - (batch["gt_verts"] - gt_wrist)),
        "object_translation_mm": mm(pred["object_translation"] - batch["object_translation"]),
        "object_rotation_deg": torch.rad2deg(2 * dot.abs().clamp(max=1).acos()).mean(),
    }
