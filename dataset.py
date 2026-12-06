from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, default_collate
import random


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
    def __init__(self, sequences, rgb_transform=None, transform_prob=0.3):
        """
        rgb_transform: list of transformations
        transform_prob: probability of applying the transformation on the sample
        """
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
        if self.rgb_transform is not None and random.random() < self.transform_prob:
            if isinstance(self.rgb_transform, list):
                transform = random.choice(self.rgb_transform)
                rgb = transform(rgb)
            else:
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


    @staticmethod
    def load_and_split_dataset(path, train_transform, transform_prob, seed=17):
        """
        args: path of the dataset (string or Path object)
        returns: train set, validation set, test set
        """

        if not isinstance(path, Path):
            path = Path(path)
        sequences = []

        # Paths of the sequences
        for sequence in path.iterdir():  
            if (sequence / "meta.yml").is_file():
                sequences.append(sequence)

        sequences.sort()
 
        random.Random(seed).shuffle(sequences) # Random shuffle by sequence

        # train = 80, val = 10, test = 10
        n = len(sequences)
        train_end = n * 8 // 10
        val_end = n * 9 // 10

        train_data = DexYCBDataset(sequences[:train_end], rgb_transform=train_transform, transform_prob=transform_prob)
        val_data = DexYCBDataset(sequences[train_end:val_end])
        test_data = DexYCBDataset(sequences[val_end:])

        return (train_data, val_data, test_data)


def collate_hoi(samples):
    batch = default_collate([
        {k: v for k, v in sample.items() if k != "objects"}
        for sample in samples
    ])
    batch["objects"] = [sample["objects"] for sample in samples]
    return batch