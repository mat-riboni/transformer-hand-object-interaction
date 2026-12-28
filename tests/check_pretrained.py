# Sanity check of pretrained HaMeR on 8 test frames (4 left, 4 right).
# Run from the repo root:
#   python -m tests.check_pretrained

import torch
from torch.utils.data import DataLoader, Subset

from hamer_utils import load_model, load_split, to_camera


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg = load_model(device=device)
    test_data, ds = load_split(model_cfg, "test")

    # frames from a left-hand sequence + 4 from the others
    paths = [str(test_data.samples[i]) for i in ds.valid]
    left = [k for k, p in enumerate(paths) if "20200709_142446" in p][::25][:4]
    right = [k for k, p in enumerate(
        paths) if "20200709_142802" in p][::25][:4]

    indices = left+right

    loader = DataLoader(Subset(ds, indices), batch_size=8, shuffle=False)
    batch = next(iter(loader))
    with torch.no_grad():
        out = model({"img": batch["img"].to(device)})

    pred_verts_cam, pred_joints_cam = to_camera(out, batch)

    # Root-relative MPJPE (mm) + absolute wrist error as a check on the translation
    gt_joints = batch["gt_joints"].to(device).float()
    pred_rr = pred_joints_cam - pred_joints_cam[:, :1]
    gt_rr = gt_joints - gt_joints[:, :1]
    mpjpe_rr = (pred_rr - gt_rr).norm(dim=-1).mean(dim=1) * 1000
    root_err = (pred_joints_cam[:, 0] - gt_joints[:, 0]).norm(dim=-1) * 1000
    for k, side, e, r in zip(indices, batch["hand_side"], mpjpe_rr.tolist(), root_err.tolist()):
        print(f"{k:6d} {side:5s}  MPJPE-RR {e:6.1f} mm   wrist abs {r:6.1f} mm")
    print(f"mean MPJPE-RR: {mpjpe_rr.mean():.1f} mm")


if __name__ == "__main__":
    main()
