import argparse
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.optim as optim
import wandb
from config import HAMER_CKPT, REPO_ROOT
from hamer_utils import load_model, load_split, to_hamer_targets, to_camera


def validation(model, loader, device):
    model.eval()
    err_joints = err_verts = num_el = 0
    with torch.no_grad():
        vbar = tqdm(loader, desc="val")
        for b in vbar:
            out = model({"img": b["img"].to(device)})
            pred_verts, pred_joints = to_camera(out, b)

            gt_joints = b["gt_joints"].float().to(device)
            gt_verts = b["gt_verts"].float().to(device)
            pred_root = pred_joints[:, :1]
            gt_root = gt_joints[:, :1]
            pred_joints = pred_joints-pred_root
            pred_verts = pred_verts-pred_root
            gt_joints = gt_joints-gt_root
            gt_verts = gt_verts-gt_root

            err_joints += torch.linalg.norm(pred_joints-gt_joints, dim=-1).mean(dim=1).sum().item()
            err_verts += torch.linalg.norm(pred_verts-gt_verts, dim=-1).mean(dim=1).sum().item()
            num_el += pred_joints.shape[0]

    return (err_joints/num_el)*1000, (err_verts/num_el)*1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(HAMER_CKPT), help="HaMeR checkpoint")
    parser.add_argument("--run", default="hamer_finetuned", help="name of the output folder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    args = parser.parse_args()

    wandb.init(project="HaMeR-DexYCB", name=args.run, config=vars(args))
    if wandb.run.sweep_id is not None:
        # inside a sweep every run would share args.run: make it unique
        args.run = f"{args.run}-{wandb.run.id}"
        wandb.run.name = args.run
        wandb.config.update({"run": args.run}, allow_val_change=True)
    wandb.define_metric("global_step")
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="global_step")
    wandb.define_metric("train/epoch_loss", step_metric="epoch")
    wandb.define_metric("val/*", step_metric="epoch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg = load_model(args.ckpt, device)
    model.backbone.requires_grad_(False)

    print(f"total parameters:{sum(p.numel() for p in model.parameters())}")
    print(f"total training parameters:{sum(p.numel() for p in model.mano_head.parameters())}")
    _, ds_train = load_split(model_cfg, "train", augment=True)
    _, ds_val = load_split(model_cfg, "val")
    print(f"train: {len(ds_train)} frames with a hand")
    print(f"val: {len(ds_val)} frames with a hand")

    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True)
    loader_val = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    optimizer = optim.AdamW(model.mano_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ckpt_dir = REPO_ROOT / "checkpoints" / args.run
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mpjpe, mpvpe = validation(model, loader_val, device)
    print(f"pretrained  val MPJPE: {mpjpe:.2f} mm  MPVPE: {mpvpe:.2f} mm")
    best = mpjpe
    wandb.run.summary["best_val_mpjpe"] = best
    wandb.run.summary["best_epoch"] = 0
    wandb.log({"val/mpvpe": mpvpe, "val/mpjpe": mpjpe, "epoch": 0})
    history = [{"epoch": 0, "train_loss": None, "val_mpjpe": mpjpe, "val_mpvpe": mpvpe}]

    for e in range(args.epochs):
        model.mano_head.train()
        total_loss = 0
        pbar = tqdm(loader_train, desc=f"Epoch {e+1}/{args.epochs}")
        for i, batch in enumerate(pbar):
            targets = to_hamer_targets(batch, device)
            out = model({"img": batch["img"].to(device)})
            loss = model.compute_loss(targets, out)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if i % 50 == 0:
                log = {"train/loss": loss.item(), "global_step": e * len(loader_train) + i}
                for k, v in out["losses"].items():
                    if k != "loss":
                        log[f"train/{k}"] = v.item()
                wandb.log(log)
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss/(i+1):.4f}")

        train_loss = total_loss / len(loader_train)
        mpjpe, mpvpe = validation(model, loader_val, device)
        print(f"Epoch {e+1}/{args.epochs}  train loss: {train_loss:.4f}  "
              f"val MPJPE: {mpjpe:.2f} mm  MPVPE: {mpvpe:.2f} mm")
        wandb.log({"train/epoch_loss": train_loss, "val/mpvpe": mpvpe, "val/mpjpe": mpjpe, "epoch": e+1})

        history.append({"epoch": e + 1, "train_loss": train_loss,
                        "val_mpjpe": mpjpe, "val_mpvpe": mpvpe})
        with open(ckpt_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        if mpjpe < best:
            best = mpjpe
            torch.save(model.mano_head.state_dict(), ckpt_dir / "best_head.pt")
            print(f"  new best ({best:.2f} mm), saved {ckpt_dir / 'best_head.pt'}")
            wandb.run.summary["best_val_mpjpe"] = best
            wandb.run.summary["best_epoch"] = e + 1

    print(f"done. best val MPJPE: {best:.2f} mm")

    best_path = ckpt_dir / "best_head.pt"
    if best_path.exists():
        artifact = wandb.Artifact(f"{args.run}-best-head", type="model",
                                  metadata={"best_val_mpjpe": best})
        artifact.add_file(str(best_path))
        wandb.log_artifact(artifact, aliases=["best"])
    else:
        print("no epoch beat the pretrained model: nothing to upload")
    wandb.finish()


if __name__ == "__main__":
    main()
