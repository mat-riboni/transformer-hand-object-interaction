"""Run with python hoi_training.py. Use WANDB_MODE=offline for local tracking."""
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import REPO_ROOT
from hamer_dataset import HOIDataset
from hoi_loss import HandMesh, loss_terms, validation_metrics
from hoi_model import HOIModel

PROJECT = "HaMeR-DexYCB"
DEFAULT_WEIGHTS = dict(mesh=1., pose=0.01, joints=10., hand_translation=1.,
                       object_translation=1., object_rotation=0.01, relative_translation=1.)
CONFIG = dict(epochs=20, batch_size=32 if torch.cuda.is_available() else 8,
              lr=3e-4, weight_decay=1e-4, dropout=0.2, seed=67, augment=False,
              rescale_factor=2.5, min_object_coverage_pct=0., weights=DEFAULT_WEIGHTS)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def make_loaders(cfg, config, device):
    from hamer_utils import load_base_splits

    train, val, _ = load_base_splits(config.augment)

    train = HOIDataset(train, cfg, rescale_factor=config.rescale_factor,
                       min_object_coverage_pct=config.min_object_coverage_pct)

    val = HOIDataset(val, cfg, rescale_factor=config.rescale_factor)

    if not len(train) or not len(val):
        raise ValueError("Empty split. Check DEXYCB_DIR and min_object_coverage_pct.")
    cuda = device.type == "cuda"
    options = dict(batch_size=config.batch_size, num_workers=4 if cuda else 0,
                   persistent_workers=cuda, pin_memory=cuda)
    return DataLoader(train, shuffle=True, **options), DataLoader(val, **options)


TARGET_FIELDS = ("object_id", "right", "betas", "gt_verts", "gt_joints", "mano_pose",
                 "relative_joints", "hand_translation", "object_translation", "object_rotation",
                 "relative_translation")


def run_epoch(model, mesh, loader, device, weights, optimizer=None):
    training = optimizer is not None
    model.train(training)
    model.backbone.eval()  # Keep stochastic depth disabled in the frozen ViT.
    totals, count = {}, 0
    for raw in tqdm(loader, desc="train" if training else "val"):
        batch = {key: raw[key].to(device, non_blocking=True) for key in TARGET_FIELDS}
        with torch.set_grad_enabled(training):
            if "pooled" in raw:
                pred = model.forward_heads(raw["pooled"].to(device), batch["object_id"])
            else:
                pred = model(raw["img"].to(device, non_blocking=True), batch["object_id"])
            vertices, joints = mesh(pred["mano_pose"], pred["hand_translation"],
                                    batch["betas"], batch["right"])
            terms = loss_terms(pred, batch, vertices)
            loss = sum(weights[key] * value for key, value in terms.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite HOI loss after {count} samples")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                terms.update(validation_metrics(pred, batch, vertices, joints))
        terms["loss"] = loss
        n = len(batch["object_id"])
        count += n
        for key, value in terms.items():
            totals[key] = totals.get(key, 0) + value.detach() * n
    return {key: total.item() / count for key, total in totals.items()}


def fit(run, device, backbone, checkpoint, train_loader, val_loader):
    from hamer_utils import SPLIT_SEED

    cfg = run.config
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model, mesh = HOIModel(backbone, cfg.dropout).to(device), HandMesh().to(device)

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)

    run.config.update(dict(device=device.type, ckpt=checkpoint.name, split_seed=SPLIT_SEED,
                           train_frames=len(train_loader.dataset), val_frames=len(val_loader.dataset)))
    folder = REPO_ROOT / "checkpoints" / f"hoi-{run.id}"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Checkpoints: {folder}")
    history, best = [], float("inf")
    for epoch in range(1, cfg.epochs + 1):
        print(f"Epoch {epoch}/{cfg.epochs}")
        training = run_epoch(model, mesh, train_loader, device, cfg.weights, optimizer)
        val = run_epoch(model, mesh, val_loader, device, cfg.weights)
        run.log({"epoch": epoch, **{f"train/{k}": v for k, v in training.items()},
                 **{f"val/{k}": v for k, v in val.items()}}, step=epoch)
        print(f"Train {training['loss']:.5f} | Val {val['loss']:.5f} | "
              f"MPJPE {val['mpjpe_mm']:.2f} mm | MPVPE {val['mpvpe_mm']:.2f} mm")
        history.append(dict(epoch=epoch, train=training, val=val))
        (folder / "history.json").write_text(json.dumps(history, indent=2))
        heads = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
        snapshot = dict(model=heads, epoch=epoch, config=dict(cfg), val=val)
        torch.save(dict(snapshot, optimizer=optimizer.state_dict()), folder / "last.pt")
        if val["loss"] < best:
            best = val["loss"]
            torch.save(snapshot, folder / "best.pt")
            run.summary.update({"best_epoch": epoch, "best_val_loss": best})
    return best, folder / "best.pt"


def main():
    import wandb
    from hamer_utils import load_backbone

    device = select_device()
    print(f"Training HOI on {device}", flush=True)
    with wandb.init(project=PROJECT, job_type="hoi", config=CONFIG) as run:
        backbone, crop_cfg, checkpoint = load_backbone()
        print("Indexing DexYCB and computing crop coverage...", flush=True)
        loaders = make_loaders(crop_cfg, run.config, device)
        fit(run, device, backbone, checkpoint, *loaders)


if __name__ == "__main__":
    main()
