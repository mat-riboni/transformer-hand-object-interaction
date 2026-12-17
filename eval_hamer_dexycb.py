"""
Task 2 - Evaluate HaMeR (pretrained or fine-tuned) on the DexYCB slice.
Uses the camera intrinsics and MANO beta calibrations distributed with DexYCB:

  * color-camera intrinsics are loaded per camera serial from calibration/intrinsics
  * MANO betas are loaded from calibration/mano_<mano_calib>/mano.yml
  * the calibration residual is reported by comparing MANO joints (given pose_m)
    against joint_3d; the betas are used to build the GT mesh (778 vertices)

Metrics (mm, camera space):
    MPJPE / MPVPE : mean error, no alignment (absolute)
    RRJ   / RRV   : root-relative (wrist subtracted from pred and GT)
    PAJ   / PAV   : Procrustes-aligned (scale + rotation + translation)
    AUCJ  / AUCV  : normalised area under PCK curve, thresholds 0-50 mm

Usage (from this project root):
    python eval_hamer_dexycb.py --data /path/20200709-subject-01 \
        --mano_dir _DATA/data/mano --calibration_dir /path/calibration \
        --out results_pretrained.json
    python eval_hamer_dexycb.py --data ... --checkpoint <finetuned.ckpt> --out results_ft.json
"""

import argparse
import json
import random

# HaMeR imports pyrender for visualization, which is not used during evaluation.
# import sys
from collections import defaultdict
from pathlib import Path

# from unittest.mock import MagicMock
import numpy as np
import smplx
import torch
import yaml
from torch.utils.data import DataLoader, default_collate
from tqdm import tqdm

from dataset import DexYCBDataset, collate_hoi  # <- your dataloader file
from hamer.datasets.vitdet_dataset import ViTDetDataset
from hamer.models import load_hamer

THRESHOLDS = torch.linspace(0, 50, 101, dtype=torch.float64)  # mm
BOX_RESCALE = 2.5  # same value as HaMeR demo
# smplx MANO joints (16 + 5 tips) -> OpenPose/DexYCB order (wrist, thumb, index, middle, ring, pinky)
MANO_TO_OPENPOSE = [
    0,
    13,
    14,
    15,
    16,
    1,
    2,
    3,
    17,
    4,
    5,
    6,
    18,
    10,
    11,
    12,
    19,
    7,
    8,
    9,
    20,
]
MANO_TIP_VERTEX_IDS = (744, 320, 443, 554, 671)  # thumb, index, middle, ring, pinky


# ----------------------------------------------------------------------------
# Metric helpers
# ----------------------------------------------------------------------------
def procrustes_align(pred, gt):
    """Similarity (s, R, t) alignment of pred onto gt. pred, gt: [B, N, 3]."""
    pred, gt = pred.double(), gt.double()
    mu_p, mu_g = pred.mean(1, keepdim=True), gt.mean(1, keepdim=True)
    p, g = pred - mu_p, gt - mu_g
    var_p = (p**2).sum((1, 2))
    H = p.transpose(1, 2) @ g
    U, S, Vh = torch.linalg.svd(H)
    d = torch.sign(torch.det(U @ Vh))  # fix reflections
    ones = torch.ones_like(d)
    D = torch.diag_embed(torch.stack([ones, ones, d], -1))
    Rt = U @ D @ Vh  # R^T for row vectors
    scale = (S[:, 0] + S[:, 1] + S[:, 2] * d) / var_p
    return scale[:, None, None] * (p @ Rt) + mu_g


def l2(a, b):
    return torch.linalg.norm(a.double() - b.double(), dim=-1)  # [B, N]


class MetricAccumulator:
    """Streaming accumulation of mean errors and PCK counts."""

    def __init__(self, name):
        self.name = name  # "J" or "V"
        self.sum = {"abs": 0.0, "rr": 0.0, "pa": 0.0}
        self.pck = {
            "abs": torch.zeros_like(THRESHOLDS),
            "pa": torch.zeros_like(THRESHOLDS),
        }
        self.n_items = 0
        self.n_samples = 0

    @torch.no_grad()
    def update(self, pred, gt, pred_root, gt_root):
        """pred, gt: [B, N, 3] (mm); *_root: [B, 1, 3] (mm)."""
        e_abs = l2(pred, gt).cpu()
        e_rr = l2(pred - pred_root, gt - gt_root).cpu()
        e_pa = l2(procrustes_align(pred, gt), gt).cpu()
        for k, e in (("abs", e_abs), ("rr", e_rr), ("pa", e_pa)):
            self.sum[k] += e.sum().item()
        for k, e in (("abs", e_abs), ("pa", e_pa)):
            self.pck[k] += (e.reshape(-1, 1) <= THRESHOLDS[None]).sum(0)
        self.n_items += e_abs.numel()
        self.n_samples += e_abs.shape[0]

    def _auc(self, key):
        pck = self.pck[key] / self.n_items
        return (torch.trapz(pck, THRESHOLDS) / THRESHOLDS[-1]).item()

    def result(self):
        if self.n_items == 0:
            raise ValueError(
                f"No valid samples were accumulated for {self.name} metrics"
            )
        n, s = self.n_items, self.name
        return {
            "MPVPE" if s == "V" else "MPJPE": self.sum["abs"] / n,
            f"RR{s}": self.sum["rr"] / n,
            f"PA{s}": self.sum["pa"] / n,
            f"AUC{s}": self._auc("abs"),  # AUC on absolute error
            f"AUC{s}_pa": self._auc("pa"),  # extra: AUC on Procrustes error
        }


# ----------------------------------------------------------------------------
# Camera intrinsics from DexYCB calibration
# ----------------------------------------------------------------------------
class _DexYCBIntrinsicsLoader(yaml.SafeLoader):
    pass


_DexYCBIntrinsicsLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: loader.construct_sequence(node),
)


def load_camera_intrinsics(dataset, calibration_dir):
    """Load color-camera intrinsics, keyed by camera serial."""
    cameras = {sample.parent.name for sample in dataset.samples}
    intr = {}
    for camera in sorted(cameras):
        calibration_file = calibration_dir / "intrinsics" / f"{camera}_640x480.yml"
        if not calibration_file.is_file():
            raise FileNotFoundError(
                f"Missing DexYCB camera calibration file: {calibration_file}. "
                "Check the calibration directory and camera image resolution."
            )
        with calibration_file.open() as f:
            calibration = yaml.load(f, Loader=_DexYCBIntrinsicsLoader)

        color = calibration.get("color") if isinstance(calibration, dict) else None
        if not isinstance(color, dict):
            raise TypeError(f"Missing color intrinsics in {calibration_file}")
        try:
            fx, fy, cx, cy = (float(color[key]) for key in ("fx", "fy", "ppx", "ppy"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid color intrinsics in {calibration_file}") from exc
        if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
            raise ValueError(f"Invalid color intrinsics in {calibration_file}")

        intr[camera] = (fx, fy, cx, cy)
        print(f"[calib] {camera}: fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
    return intr


class ManoGT:
    """GT MANO layers (DexYCB convention: 45 PCA comps, flat_hand_mean=False)."""

    def __init__(self, mano_dir, device):
        self.mano_dir, self.device, self._m = mano_dir, device, {}

    def layer(self, side):
        if side not in self._m:
            self._m[side] = (
                smplx.MANO(
                    model_path=self.mano_dir,
                    is_rhand=(side == "right"),
                    use_pca=True,
                    num_pca_comps=45,
                    flat_hand_mean=False,
                )
                .to(self.device)
                .eval()
            )
        return self._m[side]

    def pca_to_axis_angle(self, side, pca):
        """45 PCA coefficients [B,45] -> axis-angle hand pose [B,45].
        With num_pca_comps=45 smplx silently sets use_pca=False and reads
        hand_pose as axis-angle, so the PCA basis is applied here by hand
        (the mean hand is still added by smplx since flat_hand_mean=False)."""
        basis = torch.as_tensor(
            self.layer(side).np_hand_components, dtype=pca.dtype, device=pca.device
        )
        return pca @ basis

    @torch.no_grad()
    def vertices(self, pose_m, betas, sides):
        """pose_m [B,51], betas [B,10] -> vertices [B,778,3] in metres (camera frame)."""
        out = torch.zeros(len(sides), 778, 3, device=self.device)
        for side in set(sides):
            idx = [i for i, s in enumerate(sides) if s == side]
            m = pose_m[idx].to(self.device).float()
            o = self.layer(side)(
                betas=betas[idx].to(self.device),
                global_orient=m[:, :3],
                hand_pose=self.pca_to_axis_angle(side, m[:, 3:48]),
                transl=m[:, 48:51],
            )
            out[idx] = o.vertices
        return out


def load_calibrated_betas(dataset, calibration_dir):
    """Load DexYCB's calibrated MANO betas for each calibration and hand side."""
    betas_by_calib = {}
    groups = {
        (meta["mano_calib"][0], meta["mano_sides"][0]) for meta in dataset.meta.values()
    }
    for calib, side in sorted(groups):
        if side not in ("left", "right"):
            raise ValueError(f"Unknown MANO hand side {side!r} for {calib}")
        calibration_file = calibration_dir / f"mano_{calib}" / "mano.yml"
        if not calibration_file.is_file():
            raise FileNotFoundError(
                f"Missing DexYCB MANO calibration file: {calibration_file}. "
                "Download/extract the DexYCB calibration archive or pass its "
                "directory with --calibration_dir."
            )
        with calibration_file.open() as f:
            calibration = yaml.safe_load(f)
        if not isinstance(calibration, dict) or "betas" not in calibration:
            raise ValueError(f"Invalid MANO calibration file: {calibration_file}")
        betas = np.asarray(calibration["betas"], dtype=np.float32)
        if betas.shape != (10,) or not np.isfinite(betas).all():
            raise ValueError(
                f"Expected 10 finite MANO betas in {calibration_file}, "
                f"got shape {betas.shape}"
            )
        betas_by_calib[(calib, side)] = torch.from_numpy(betas)
        print(f"[calib] loaded MANO betas for {calib} ({side})")
    return betas_by_calib


def report_calibration_residuals(
    dataset, mano, betas_by_calib, device, n_frames=300, seed=0
):
    """Report label-to-MANO residuals using the official calibrated betas."""
    rng = random.Random(seed)
    groups = defaultdict(set)
    for seq, meta in dataset.meta.items():
        groups[(meta["mano_calib"][0], meta["mano_sides"][0])].add(seq)

    for calib, side in sorted(groups):
        seqs = groups[(calib, side)]
        paths = [p for p in dataset.samples if p.parent.parent in seqs]
        rng.shuffle(paths)
        pose, j3d = [], []
        for p in paths:
            with np.load(p) as a:
                j2, j3, pm = a["joint_2d"][0], a["joint_3d"][0], a["pose_m"][0]
            if (j2 != -1).all() and np.abs(pm).sum() > 0:
                pose.append(pm)
                j3d.append(j3)
            if len(pose) >= n_frames:
                break
        if not pose:
            raise ValueError(
                f"No valid MANO residual-check frames found for {calib} ({side})"
            )
        pose = torch.tensor(np.stack(pose), dtype=torch.float32, device=device)
        j3d = torch.tensor(np.stack(j3d), dtype=torch.float32, device=device)
        F = pose.shape[0]

        layer = mano.layer(side)
        beta = betas_by_calib[(calib, side)].to(device)
        o = layer(
            betas=beta.expand(F, 10),
            global_orient=pose[:, :3],
            hand_pose=mano.pca_to_axis_angle(side, pose[:, 3:48]),
            transl=pose[:, 48:51],
        )
        joints = torch.cat((o.joints, o.vertices[:, MANO_TIP_VERTEX_IDS]), dim=1)
        errors = torch.linalg.norm(joints[:, MANO_TO_OPENPOSE] - j3d, dim=-1)
        res_mm = errors.mean().item() * 1000
        print(
            f"[calib] official betas for {calib} ({side}) checked on {F} frames, "
            f"joint residual = {res_mm:.2f} mm"
        )
        if res_mm > 5:
            print(
                "[calib] WARNING: residual > 5 mm -> check joint order / MANO files / hand side"
            )


# ----------------------------------------------------------------------------
# HaMeR helpers
# ----------------------------------------------------------------------------
def hand_box_from_joints(joints_2d, valid, min_size=20):
    """Tight box around GT 2D joints (no detector, standard for DexYCB eval)."""
    pts = joints_2d[valid]
    x0, y0 = pts.min(0).values.tolist()
    x1, y1 = pts.max(0).values.tolist()
    if x1 - x0 < min_size:
        cx = (x0 + x1) / 2
        x0, x1 = cx - min_size / 2, cx + min_size / 2
    if y1 - y0 < min_size:
        cy = (y0 + y1) / 2
        y0, y1 = cy - min_size / 2, cy + min_size / 2
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def cam_crop_to_full_real(pred_cam, box_center, box_size, fx, cx, cy):
    """HaMeR weak-perspective camera -> full-image camera translation with real intrinsics."""
    bs = box_size * pred_cam[:, 0] + 1e-9
    tz = 2 * fx / bs
    tx = 2 * (box_center[:, 0] - cx) / bs + pred_cam[:, 1]
    ty = 2 * (box_center[:, 1] - cy) / bs + pred_cam[:, 2]
    return torch.stack([tx, ty, tz], dim=-1)


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, model_cfg = load_hamer(args.checkpoint)
    model = model.to(device).eval()

    train_set, val_set, test_set = DexYCBDataset.load_and_split_dataset(
        args.data, None, 0.0, seed=args.seed
    )
    dataset = {"train": train_set, "val": val_set, "test": test_set}[args.split]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_hoi,
    )

    # ---- load MANO betas from DexYCB calibration
    mano = ManoGT(args.mano_dir, device)
    calibration_dir = (
        Path(args.calibration_dir)
        if args.calibration_dir
        else Path(args.data).resolve().parent / "calibration"
    )
    intr = load_camera_intrinsics(dataset, calibration_dir)
    betas_by_calib = load_calibrated_betas(dataset, calibration_dir)
    report_calibration_residuals(dataset, mano, betas_by_calib, device)
    seq_calib = {
        seq.name: (m["mano_calib"][0], m["mano_sides"][0])
        for seq, m in dataset.meta.items()
    }

    acc_j, acc_v = MetricAccumulator("J"), MetricAccumulator("V")
    skipped = 0

    for batch in tqdm(loader, desc=f"HaMeR on DexYCB/{args.split}"):
        B = batch["rgb"].shape[0]
        keep, items = [], []

        for i in range(B):
            valid = batch["valid_2d"][i]
            if not valid.any():  # hand not visible -> no GT
                skipped += 1
                continue
            rgb = batch["rgb"][i]  # [3,H,W] RGB in [0,1]
            bgr = (
                (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[..., ::-1]
            )
            bgr = np.ascontiguousarray(bgr)
            box = hand_box_from_joints(batch["joints_2d"][i], valid)
            is_right = np.array([1.0 if batch["hand_side"][i] == "right" else 0.0])
            items.append(
                ViTDetDataset(
                    model_cfg, bgr, box[None], is_right, rescale_factor=BOX_RESCALE
                )[0]
            )
            keep.append(i)

        if not keep:
            continue

        inp = default_collate(items)
        inp = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}
        out = model(inp)

        fx = torch.tensor([intr[batch["camera"][i]][0] for i in keep], device=device)
        cx = torch.tensor([intr[batch["camera"][i]][2] for i in keep], device=device)
        cy = torch.tensor([intr[batch["camera"][i]][3] for i in keep], device=device)

        # ---- left hands: HaMeR predicts a right hand on the flipped crop
        mult = 2 * inp["right"].float() - 1  # +1 right, -1 left
        pred_cam = out["pred_cam"].clone()
        pred_cam[:, 1] = mult * pred_cam[:, 1]
        cam_t = cam_crop_to_full_real(
            pred_cam, inp["box_center"].float(), inp["box_size"].float(), fx, cx, cy
        )

        pv = out["pred_vertices"].clone()
        pj = out["pred_keypoints_3d"].clone()
        pv[:, :, 0] *= mult[:, None]
        pj[:, :, 0] *= mult[:, None]
        pv = (pv + cam_t[:, None]) * 1000  # -> mm
        pj = (pj + cam_t[:, None]) * 1000

        # ---- ground truth (mm)
        sel = torch.tensor(keep)
        sides = [batch["hand_side"][i] for i in keep]
        betas = torch.stack(
            [betas_by_calib[seq_calib[batch["sequence"][i]]] for i in keep]
        )
        gt_v = mano.vertices(batch["mano"][sel], betas, sides) * 1000
        gt_j = batch["joints_3d"][sel].to(device).float() * 1000

        acc_j.update(pj, gt_j, pj[:, :1], gt_j[:, :1])
        acc_v.update(pv, gt_v, pj[:, :1], gt_j[:, :1])  # root = wrist joint
        break

    return {
        **acc_v.result(),
        **acc_j.result(),
        "n_samples": acc_j.n_samples,
        "n_skipped_no_hand": skipped,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        required=True,
        help="folder that contains the sequences (e.g. 20200709-subject-01)",
    )
    ap.add_argument(
        "--mano_dir",
        default="third_party/hamer/_DATA/data/mano",
        help="folder with MANO_RIGHT.pkl (MANO_LEFT.pkl if needed)",
    )
    ap.add_argument(
        "--calibration_dir",
        default=None,
        help="DexYCB calibration folder (defaults to <parent of --data>/calibration)",
    )
    ap.add_argument(
        "--checkpoint",
        default="third_party/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt",
        help="pretrained (default) or your fine-tuned .ckpt",
    )
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader workers (0 avoids shared-memory limits in containers)",
    )
    ap.add_argument("--seed", type=int, default=67, help="must match the split seed")
    ap.add_argument("--out", default="hamer_results.json")
    args = ap.parse_args()

    print(f"Evaluating HaMeR on DexYCB/{args.split} with checkpoint {args.checkpoint}")
    res = evaluate(args)
    Path(args.out).write_text(json.dumps(res, indent=2))

    order = ["MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ"]
    print("\n" + " | ".join(f"{k:>7}" for k in order))
    print(
        " | ".join(
            f"{res[k]:7.2f}" if "AUC" not in k else f"{res[k]:7.3f}" for k in order
        )
    )
    print(
        f"\nsamples: {res['n_samples']}  (skipped without visible hand: {res['n_skipped_no_hand']})"
    )


if __name__ == "__main__":
    main()
