"""Run HaMeR on a DexYCB split and save the predictions for the evaluation.
Output: predictions/<run>/<split>.npz with
    pred_verts [N,778,3], pred_joints [N,21,3], gt_verts, gt_joints  (meters, camera coords)
    sequence, camera, frame, hand_side                                (to identify each frame)
"""
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import HAMER_CKPT, REPO_ROOT
from hamer_utils import load_model, load_split, to_camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(HAMER_CKPT), help="HaMeR checkpoint")
    parser.add_argument("--run", default="hamer_pretrained", help="name of the output folder")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--head", type=str)
    parser.add_argument("--limit", type=int, help="Only infer on the first N frames for a quick check")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg = load_model(args.ckpt, device)
    if args.head:
        head = torch.load(args.head, map_location=device)
        model.mano_head.load_state_dict(head)

    _, ds = load_split(model_cfg, args.split)
    if args.limit is not None:
        ds = Subset(ds, range(min(args.limit, len(ds))))
    print(f"{args.split}: {len(ds)} frames with a hand")

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    keys = ["pred_verts", "pred_joints", "gt_verts", "gt_joints",
            "sequence", "camera", "frame", "hand_side"]
    results = {k: [] for k in keys}

    for batch in tqdm(loader):
        with torch.no_grad():
            out = model({"img": batch["img"].to(device)})
        pred_verts, pred_joints = to_camera(out, batch)

        results["pred_verts"].append(pred_verts.cpu().numpy())
        results["pred_joints"].append(pred_joints.cpu().numpy())
        results["gt_verts"].append(batch["gt_verts"].numpy())
        results["gt_joints"].append(batch["gt_joints"].numpy())
        results["sequence"].append(np.array(batch["sequence"]))
        results["camera"].append(np.array(batch["camera"]))
        results["frame"].append(batch["frame"].numpy())
        results["hand_side"].append(np.array(batch["hand_side"]))

    results = {k: np.concatenate(v) for k, v in results.items()}
    for k in ["pred_verts", "pred_joints", "gt_verts", "gt_joints"]:
        results[k] = results[k].astype(np.float32)

    out_dir = REPO_ROOT / "predictions" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.split if args.limit is None else f"{args.split}_first{args.limit}"
    out_path = out_dir / f"{name}.npz"
    np.savez(out_path, **results)
    print(f"saved {out_path}  ({len(results['frame'])} frames)")


if __name__ == "__main__":
    main()
