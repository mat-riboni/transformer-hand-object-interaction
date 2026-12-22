"""Run an HOI checkpoint on a DexYCB split. Output uses meters, camera axes and wxyz."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import REPO_ROOT
from hamer_dataset import HOIDataset
from hoi_loss import HandMesh, validation_metrics
from hoi_model import HOIModel
from hoi_training import select_device


def restore_model(path, device):
    from hamer_utils import load_backbone

    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    config = snapshot["config"]
    name = Path(config["ckpt"]).name
    backbone, crop_cfg, _ = load_backbone(name)
    model = HOIModel(backbone, config.get("dropout", 0.2))
    heads = snapshot["model"]
    expected = {key for key in model.state_dict() if not key.startswith("backbone.")}
    if heads.keys() != expected:
        raise ValueError(f"Incompatible HOI checkpoint. Mismatched keys: {sorted(expected ^ heads.keys())}")
    model.load_state_dict(heads, strict=False)  # Only the frozen ViT is omitted.
    return model.to(device).eval(), crop_cfg, config


@torch.inference_mode()
def predict(model, mesh, loader, device):
    results, totals = defaultdict(list), defaultdict(float)
    count = 0
    for raw in tqdm(loader, desc="HOI inference"):
        fields = ("img", "object_id", "right", "betas", "gt_verts", "gt_joints",
                  "relative_joints", "object_translation", "object_rotation")
        batch = {key: raw[key].to(device) for key in fields}
        pred = model(batch["img"], batch["object_id"])
        verts, mano_joints = mesh(pred["mano_pose"], pred["hand_translation"],
                                  batch["betas"], batch["right"])
        n = len(verts)
        for key, value in validation_metrics(pred, batch, verts, mano_joints).items():
            totals[key] += value.item() * n
        count += n

        # Use the same predicted wrist as validation, never the annotated wrist.
        pred["verts"] = verts
        pred["mano_joints"] = mano_joints
        pred["joints"] = pred["relative_joints"] + mano_joints[:, :1]
        pred["relative_translation"] = pred["object_translation"] - pred["hand_translation"]
        for key, value in pred.items():
            results[f"pred_{key}"].append(value.cpu().numpy())
        for key in ("mano_pose", "relative_joints", "hand_translation", "object_translation",
                    "object_rotation", "relative_translation"):
            results[f"gt_{key}"].append(raw[key].numpy())
        for key in ("sequence", "camera", "frame", "hand_side", "object_id", "intrinsics",
                    "gt_verts", "gt_joints", "betas", "object_coverage_pct", "object_visible_in_frame"):
            results[key].append(np.asarray(raw[key]))
    if not count:
        raise ValueError("No annotated hands in the selected split")
    return ({k: np.concatenate(v) for k, v in results.items()},
            {k: total / count for k, total in totals.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="checkpoints/hoi-<run-id>/best.pt")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--limit", type=int, help="Only infer on the first N frames for a quick check")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    from hamer_utils import load_base_splits
    device = select_device()
    model, crop_cfg, config = restore_model(args.checkpoint, device)
    splits = load_base_splits(seed=config["split_seed"])
    base = dict(zip(("train", "val", "test"), splits))[args.split]
    dataset = HOIDataset(base, crop_cfg, rescale_factor=config["rescale_factor"])
    if args.limit:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    print(f"{device} | {args.split} | {len(dataset)} frames")
    loader = DataLoader(dataset, batch_size=32 if device.type == "cuda" else 8, shuffle=False)
    results, metrics = predict(model, HandMesh().to(device), loader, device)
    folder = REPO_ROOT / "predictions" / args.checkpoint.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    name = args.split
    if args.checkpoint.stem != "best":
        name += f"_{args.checkpoint.stem}"
    if args.limit:
        name += f"_first{args.limit}"
    np.savez(folder / f"{name}.npz", **results)
    summary = dict(checkpoint=str(args.checkpoint), split=args.split, frames=len(dataset),
                   rescale_factor=config["rescale_factor"], metrics=metrics)
    (folder / f"{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved {folder / name}.npz and .json")


if __name__ == "__main__":
    main()
