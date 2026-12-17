from torch.utils.data import Dataset
import numpy as np
from hamer.datasets.vitdet_dataset import ViTDetDataset
import gt_mesh
import contextlib
import io



class HamerDexYCB(Dataset):
    def __init__(self, base, model_cfg):
        self.base = base    #DexYCBDataset
        self.model_cfg = model_cfg  #from load_hamer

        #keep only frame with an annotated hand
        self.valid = [i for i, path in enumerate(base.samples)
                      if not np.all(np.load(path)["joint_2d"]==-1)]

    def __len__(self):
        return len(self.valid)

    def __getitem__(self, idx):
        i=self.valid[idx]
        sample= self.base[i]
        rgb=sample["rgb"]
        joints_2d=sample["joints_2d"] 
        hand_side=sample["hand_side"]
        sequence=sample["sequence"]
        camera=sample["camera"] 
        frame=sample["frame"] 

        img=(rgb.permute(1, 2, 0).clamp(0, 1)*255).round().byte().numpy()
        img_bgr = np.ascontiguousarray(img[..., ::-1])

        #box around the 21 joints
        j2d = np.asarray(joints_2d, dtype=np.float32)
        box = np.concatenate([j2d.min(axis=0), j2d.max(axis=0)])[None]
        right = np.array([1.0 if hand_side == "right" else 0.0], dtype=np.float32)

        # HaMeR's own preprocessing (crop x2.5, resize 256, flip left hands, normalize)
        with contextlib.redirect_stdout(io.StringIO()):
            item = ViTDetDataset(self.model_cfg, img_bgr, box, right)[0]  # out: dict with img, personid, box_center, box_size, img_size, right

        gt_verts, gt_joints, mano_pose, betas, _ = gt_mesh.get_gt_mesh(self.base.samples[i])
        item.update(gt_verts=gt_verts, gt_joints=gt_joints, sequence=sequence,
                    camera=camera, frame=frame, hand_side=hand_side, mano_pose=mano_pose, betas=betas, joints_2d=joints_2d)
        return item
