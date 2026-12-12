from pathlib import Path

import cv2
import numpy as np
from config import HAMER_CKPT, HAMER_DATA_DIR, DEXYCB_DIR

from hamer.datasets.vitdet_dataset import DEFAULT_MEAN, DEFAULT_STD
from hamer.models import load_hamer

import hamer.configs

from dataset import DexYCBDataset
from hamer_dataset import HamerDexYCB


hamer.configs.CACHE_DIR_HAMER = str(HAMER_DATA_DIR)

_, model_cfg = load_hamer(str(HAMER_CKPT))
_, _, test_data = DexYCBDataset.load_and_split_dataset(DEXYCB_DIR, False,False, seed=67)  
ds = HamerDexYCB(test_data, model_cfg)

# frames from a left-hand sequence + 4 from the others
paths = [str(test_data.samples[i]) for i in ds.valid]
left = [k for k, p in enumerate(paths) if "20200709_142446" in p][::25][:4]
right = [k for k, p in enumerate(paths) if "20200709_142802" in p][::25][:4]

out_dir = Path("crop_checks")
out_dir.mkdir(exist_ok=True)
for k in left + right:
    item = ds[k]
    img = np.asarray(item["img"])  # (3, 256, 256), normalized RGB
    print(k, item["hand_side"], img.shape)

    img = img * np.asarray(DEFAULT_STD)[:, None, None] + np.asarray(DEFAULT_MEAN)[:, None, None]
    img = np.clip(img, 0, 255).astype(np.uint8).transpose(1, 2, 0)
    cv2.imwrite(str(out_dir / f"{k}_{item['hand_side']}.jpg"), img[..., ::-1])  # RGB -> BGR for cv2