import contextlib
import io
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, default_collate


# Standard YCB objects mapping: ID -> Name
YCB_CLASSES = {
    1: "002_master_chef_can",
    2: "003_cracker_box",
    3: "004_sugar_box",
    4: "005_tomato_soup_can",
    5: "006_mustard_bottle",
    6: "007_tuna_fish_can",
    7: "008_pudding_box",
    8: "009_gelatin_box",
    9: "010_potted_meat_can",
    10: "011_banana",
    11: "019_pitcher_base",
    12: "021_bleach_cleanser",
    13: "024_bowl",
    14: "025_mug",
    15: "035_power_drill",
    16: "036_wood_block",
    17: "037_scissors",
    18: "040_large_marker",
    19: "051_large_clamp",
    20: "052_extra_large_clamp",
    21: "061_foam_brick",
}


class DexYCBDataset(Dataset):
    """Full DexYCB frames for exploration, including frames without a hand."""

    def __init__(self, sequences, rgb_transform=None, transform_prob=0.3):
        self.rgb_transform = rgb_transform
        self.transform_prob = transform_prob
        self.meta = {}
        self.samples = []

        for seq in sequences:
            with (seq / "meta.yml").open() as f:
                self.meta[seq] = yaml.safe_load(f)
            self.samples.extend(sorted(seq.glob("*/labels_*.npz")))

    def __len__(self):
        return len(self.samples)

    def read_hand(self, path, labels):
        """Read the fields shared by exploration and HaMeR from an open label file."""
        camera = path.parent
        seq = camera.parent
        frame = path.stem.removeprefix("labels_")
        color_path = camera / f"color_{frame}.jpg"
        rgb = cv2.imread(str(color_path), cv2.IMREAD_COLOR_RGB)
        if rgb is None:
            raise OSError(f"Cannot read {color_path}")

        rgb = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        if self.rgb_transform is not None and random.random() < self.transform_prob:
            transform = self.rgb_transform
            if isinstance(transform, list):
                transform = random.choice(transform)
            rgb = transform(rgb)

        return {
            "rgb": rgb,  # [3, H, W] in [0, 1]
            "joints_2d": torch.from_numpy(labels["joint_2d"][0]),
            "hand_side": self.meta[seq]["mano_sides"][0],
            "sequence": seq.name,
            "camera": camera.name,
            "frame": int(frame),
        }

    def __getitem__(self, index):
        path = self.samples[index]
        meta = self.meta[path.parent.parent]
        frame = path.stem.removeprefix("labels_")
        depth_path = path.with_name(f"aligned_depth_to_color_{frame}.png")
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise OSError(f"Cannot read {depth_path}")

        with np.load(path) as labels:
            hand = self.read_hand(path, labels)
            return {
                **hand,
                "depth": torch.from_numpy(depth.astype(np.int32)),
                "seg": torch.from_numpy(labels["seg"]),
                "valid_mask": (hand["joints_2d"] != -1).all(dim=-1),  # [21] annotated
                "joints_3d": torch.from_numpy(labels["joint_3d"][0]),
                "mano": torch.from_numpy(labels["pose_m"][0]),
                "objects": {
                    "ids": torch.tensor(meta["ycb_ids"]),
                    "poses": torch.from_numpy(labels["pose_y"]),
                },
                "grasp_candidate_id": meta["ycb_ids"][meta["ycb_grasp_ind"]],
            }

    @classmethod
    def load_and_split_dataset(cls, path, train_transform=None, transform_prob=0.3, seed=67):
        """Split by sequence (80/10/10) and apply RGB augmentation only to training."""
        sequences = sorted(seq for seq in Path(path).iterdir() if (seq / "meta.yml").is_file())
        random.Random(seed).shuffle(sequences)
        train_end = len(sequences) * 8 // 10
        val_end = len(sequences) * 9 // 10
        return (
            cls(sequences[:train_end], rgb_transform=train_transform, transform_prob=transform_prob),
            cls(sequences[train_end:val_end]),
            cls(sequences[val_end:]),
        )


class HamerDexYCB(Dataset):
    """Adapt one DexYCB split to HaMeR, keeping only annotated hands."""

    mirror_left = True

    def __init__(self, base: DexYCBDataset, model_cfg, *, rescale_factor=2.5):
        if not np.isfinite(rescale_factor) or rescale_factor <= 0:
            raise ValueError("rescale_factor must be finite and positive")
        self.base = base
        self.model_cfg = model_cfg
        self.rescale_factor = rescale_factor
        self.valid = []
        for i, path in enumerate(base.samples):
            with np.load(path) as labels:
                joints = labels["joint_2d"][0]
                if not np.all(joints == -1):
                    self._index_hand(i, joints, labels)

    def _index_hand(self, index, joints, labels):
        self.valid.append(index)

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, index):
        # Keep HaMeR and MANO optional for the EDA notebook.
        from hamer.datasets.vitdet_dataset import ViTDetDataset

        path = self.base.samples[self.valid[index]]
        with np.load(path) as labels:
            hand = self.base.read_hand(path, labels)
            targets = self._targets(path, labels, labels["pose_m"])

        rgb = hand.pop("rgb")
        img = (rgb.permute(1, 2, 0).clamp(0, 1) * 255).round().byte().numpy()
        img_bgr = np.ascontiguousarray(img[..., ::-1])
        joints = np.asarray(hand["joints_2d"], dtype=np.float32)
        box = np.concatenate([joints.min(axis=0), joints.max(axis=0)])[None]
        right = np.float32(hand["hand_side"] == "right")
        # ViTDet uses right=0 to mirror the crop. Preserve the actual side below.
        crop_side = np.array([right if self.mirror_left else 1], dtype=np.float32)

        # ViTDetDataset prints the downsampling factor for every crop.
        with contextlib.redirect_stdout(io.StringIO()):
            item = ViTDetDataset(
                self.model_cfg, img_bgr, box, crop_side, rescale_factor=self.rescale_factor
            )[0]
        return {**item, **hand, **targets, "right": right}

    def _targets(self, path, labels, pose_m):
        from gt_mesh import mesh_from_pose

        mesh = mesh_from_pose(pose_m, self.base.meta[path.parent.parent])
        if mesh is None:
            raise ValueError(f"Missing MANO pose for annotated hand in {path}")
        gt_verts, gt_joints, mano_pose, betas, _ = mesh
        return {
            "gt_verts": gt_verts,
            "gt_joints": gt_joints,
            "mano_pose": mano_pose,
            "betas": betas,
        }


class HOIDataset(HamerDexYCB):
    """Hand-centered crops and grasp-candidate targets in camera coordinates.

    Use the default DataLoader collator. Object IDs are 1-based for HOIModel,
    translations are in meters and unit quaternions are ordered (w, x, y, z).
    object_coverage_pct is the percentage of visible object pixels retained
    by the ViT crop. An empty full-frame mask gives 0% and object_visible_in_frame=False.
    min_object_coverage_pct is inclusive. By default all annotated hands are kept.
    """

    # A horizontal flip would also reflect the object and change its orientation.
    mirror_left = False

    def __init__(self, base, model_cfg, *, rescale_factor=2.5, min_object_coverage_pct=0.0):
        if not 0 <= min_object_coverage_pct <= 100:
            raise ValueError("min_object_coverage_pct must be between 0 and 100")
        self.min_object_coverage_pct = min_object_coverage_pct
        self.object_coverage_pct = []
        self.object_visible_in_frame = []
        super().__init__(base, model_cfg, rescale_factor=rescale_factor)

    def _index_hand(self, index, joints, labels):
        # Read segmentation once at indexing time, before loading any RGB or MANO data.
        meta = self.base.meta[self.base.samples[index].parent.parent]
        object_id = meta["ycb_ids"][meta["ycb_grasp_ind"]]
        mask = labels["seg"] == object_id
        total = np.count_nonzero(mask)
        coverage = 0.0
        if total:
            x0, y0, x1, y1 = self._vit_bounds(joints)
            retained = np.count_nonzero(mask[y0:y1, x0:x1])
            coverage = 100.0 * retained / total
        if coverage >= self.min_object_coverage_pct:
            self.valid.append(index)
            self.object_coverage_pct.append(np.float32(coverage))
            self.object_visible_in_frame.append(total > 0)

    def _vit_bounds(self, joints):
        """Half-open bounds in source pixels, excluding padding outside the frame."""
        low, high = joints.min(axis=0), joints.max(axis=0)
        center = (low + high) / 2
        # ViTDet expands the hand box to BBOX_SHAPE, then takes a square crop.
        width, height = self.rescale_factor * (high - low)
        cfg = self.model_cfg.MODEL
        shape = cfg.get("BBOX_SHAPE")
        side = max(width, height)
        if shape is not None:
            w, h = shape
            side = max(side, width * h / w, height * w / h)
        # HOIModel removes 32 columns on each side of the resized square.
        half = side / 2 * np.array([1 - 64 / cfg.IMAGE_SIZE, 1])
        bounds = np.concatenate([center - half, center + half])
        return np.maximum(0, np.ceil(bounds).astype(int))

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["object_coverage_pct"] = self.object_coverage_pct[index]
        item["object_visible_in_frame"] = self.object_visible_in_frame[index]
        return item

    def _targets(self, path, labels, pose_m):
        from scipy.spatial.transform import Rotation
        from calibration import load_intrinsics

        targets = super()._targets(path, labels, pose_m)
        joints = targets["gt_joints"]
        meta = self.base.meta[path.parent.parent]
        idx = meta["ycb_grasp_ind"]
        object_id = meta["ycb_ids"][idx]
        pose = labels["pose_y"][idx]
        rotation = Rotation.from_matrix(pose[:, :3])
        hand_t = pose_m[0, 48:51].astype(np.float32)
        object_t = pose[:, 3].astype(np.float32)

        return {
            **targets,
            "object_id": object_id,
            "hand_translation": hand_t,
            "relative_joints": joints - joints[:1],  # wrist-relative, [21, 3]
            "object_translation": object_t,
            "object_rotation": rotation.as_quat(canonical=True, scalar_first=True).astype(np.float32),
            "relative_translation": object_t - hand_t,
            "intrinsics": load_intrinsics(path.parent.name),  # full RGB frame
        }


def collate_hoi(samples):
    """Stack frame fields but keep the variable number of objects per frame."""
    batch = default_collate([
        {k: v for k, v in sample.items() if k != "objects"}
        for sample in samples
    ])
    batch["objects"] = [sample["objects"] for sample in samples]
    return batch
