"""Dataset contract tests without a HaMeR installation or MANO weights."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from hamer_dataset import DexYCBDataset, HamerDexYCB, collate_hoi


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        seq = Path(tmp.name) / "sequence"
        self.camera = seq / "camera"
        self.camera.mkdir(parents=True)
        meta = {"mano_sides": ["left"], "ycb_ids": [2], "ycb_grasp_ind": 0}
        (seq / "meta.yml").write_text(yaml.safe_dump(meta))

        for frame in ("000000", "000001"):
            joints = np.arange(42, dtype=np.float32).reshape(1, 21, 2)
            if frame == "000000":
                joints.fill(-1)
            np.savez(
                self.camera / f"labels_{frame}.npz",
                joint_2d=joints, joint_3d=np.zeros((1, 21, 3)),
                pose_m=np.ones((1, 51)), pose_y=np.zeros((1, 3, 4)),
                seg=np.zeros((48, 48), dtype=np.uint8),
            )
            cv2.imwrite(str(self.camera / f"color_{frame}.jpg"), np.zeros((48, 48, 3), np.uint8))
        self.base = DexYCBDataset([seq])

    def test_eda_keeps_unannotated_frames(self):
        for frame in ("000000", "000001"):
            depth = np.ones((48, 48), np.uint16)
            cv2.imwrite(str(self.camera / f"aligned_depth_to_color_{frame}.png"), depth)

        batch = next(iter(DataLoader(self.base, batch_size=2, collate_fn=collate_hoi)))
        self.assertEqual(batch["valid_mask"].shape, (2, 21))
        self.assertEqual(batch["valid_mask"].sum(dim=1).tolist(), [0, 21])
        self.assertEqual(batch["depth"].dtype, torch.int32)
        self.assertEqual(len(batch["objects"]), 2)
        self.assertNotIn("img", batch)

    def test_hamer_filters_and_batches_without_depth(self):
        cfg = object()
        ds = HamerDexYCB(self.base, cfg)
        self.assertEqual(ds.valid, [1])
        crop = Mock(return_value=[{"img": np.zeros((3, 256, 256)), "right": 0.0}])
        mesh = Mock(return_value=(np.zeros((778, 3)), np.zeros((21, 3)),
                                  np.zeros(48), np.zeros(10), None))
        with patch.dict(sys.modules, {
            "hamer.datasets.vitdet_dataset": Mock(ViTDetDataset=crop),
            "gt_mesh": Mock(mesh_from_pose=mesh),
        }):
            batch = next(iter(DataLoader(ds, batch_size=1)))

        config, _, box, right = crop.call_args.args
        self.assertIs(config, cfg)
        np.testing.assert_array_equal(box, [[0, 1, 40, 41]])
        np.testing.assert_array_equal(right, [0.0])
        self.assertEqual(batch["sequence"], ["sequence"])
        self.assertEqual(batch["camera"], ["camera"])
        self.assertEqual(batch["frame"].tolist(), [1])
        self.assertEqual(batch["gt_verts"].shape, (1, 778, 3))
        self.assertNotIn("rgb", batch)
        self.assertNotIn("objects", batch)
