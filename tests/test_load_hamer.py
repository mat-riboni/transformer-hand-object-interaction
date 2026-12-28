# Smoke test: load pretrained HaMeR on the GPU and run it on a random image.
# Run from the repo root:
#   python -m tests.test_load_hamer

import hamer.configs
from hamer.models import load_hamer

import torch

from config import HAMER_CKPT, HAMER_DATA_DIR


hamer.configs.CACHE_DIR_HAMER = str(HAMER_DATA_DIR)

device = torch.device("cuda")

model, model_cfg = load_hamer(str(HAMER_CKPT))
model.to(device).eval()

img = torch.rand(1, 3, 256, 256, device=device)

with torch.no_grad():
    out = model({"img": img})

print(out["pred_vertices"].shape)      # expected [1, 778, 3]
print(out["pred_keypoints_3d"].shape)  # expected [1, 21, 3]
print(out["pred_cam_t"].shape)         # expected [1, 3]
print(next(model.parameters()).device)  # expected cuda:0
