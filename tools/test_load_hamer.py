# Smoke test: load pretrained HaMeR on the GPU and run it on a random image.
# Run from third_party/hamer (config paths like _DATA/... are relative):
#   cd third_party/hamer && python ../../tools/test_load_hamer.py

from hamer.models import load_hamer

import torch 

model, model_cfg=load_hamer("_DATA/hamer_ckpts/checkpoints/hamer.ckpt")
model.to("cuda").eval()

img=torch.rand(1, 3, 256, 256, device="cuda")

with torch.no_grad():
    out=model({"img": img})

print(out["pred_vertices"].shape)      # expected [1, 778, 3]
print(out["pred_keypoints_3d"].shape)  # expected [1, 21, 3]
print(out["pred_cam_t"].shape)         # expected [1, 3]
print(next(model.parameters()).device) # expected cuda:0