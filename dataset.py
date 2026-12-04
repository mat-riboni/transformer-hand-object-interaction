from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, default_collate


class DexYCBDataset(Dataset):
    def __init__(self, sequences, rgb_transform=None):
        self.rgb_transform = rgb_transform
        self.meta = {}
        self.samples = []

        for seq in sequences:
            with (seq / "meta.yml").open() as f:
                self.meta[seq] = yaml.safe_load(f)

            self.samples.extend(sorted(seq.glob("*/labels_*.npz")))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path = self.samples[index]
        camera = path.parent
        seq = camera.parent
        frame = path.stem.removeprefix("labels_")
        meta = self.meta[seq]

        color_path = camera / f"color_{frame}.jpg"
        depth_path = camera / f"aligned_depth_to_color_{frame}.png"

        rgb = cv2.imread(str(color_path), cv2.IMREAD_COLOR_RGB)
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if rgb is None or depth is None:
            raise OSError(f"Impossible to read {path}")

        rgb = torch.from_numpy(rgb)
        rgb = rgb.permute(2, 0, 1).float().div_(255)
        if self.rgb_transform is not None:
            rgb = self.rgb_transform(rgb)

        with np.load(path) as a:
            joints_2d = torch.from_numpy(a["joint_2d"][0])

            return {
                "rgb": rgb,                                        # [3, H, W], in [0, 1]
                "depth": torch.from_numpy(depth.astype(np.int32)), # [H, W], original values
                "seg": torch.from_numpy(a["seg"]),                 # [H, W], segmentation
                "joints_2d": joints_2d,                            # [21, 2], pixel (x, y)
                "valid_2d": ~(joints_2d == -1).all(dim=-1),        # [21] true if there is at least one joint in the frame
                "joints_3d": torch.from_numpy(a["joint_3d"][0]),   # [21, 3] 3d joints
                "mano": torch.from_numpy(a["pose_m"][0]),          # [51]
                "hand_side": meta["mano_sides"][0],                # Right or left
                "objects": {                                       # Object in the scene
                    "ids": torch.tensor(meta["ycb_ids"]),
                    "poses": torch.from_numpy(a["pose_y"]),        # [N, 3, 4]
                },
                "grasp_candidate_id": meta["ycb_ids"][meta["ycb_grasp_ind"]],
                "sequence": seq.name,
                "camera": camera.name,
                "frame": int(frame),
            }


def collate_hoi(samples):
    batch = default_collate([
        {k: v for k, v in sample.items() if k != "objects"}
        for sample in samples
    ])
    batch["objects"] = [sample["objects"] for sample in samples]
    return batch