import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.optim as optim

from config import HAMER_CKPT, REPO_ROOT
from hamer_utils import load_model, load_split, to_hamer_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(HAMER_CKPT), help="HaMeR checkpoint")
    parser.add_argument("--run", default="hamer_finetuned", help="name of the output folder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda")
    model, model_cfg = load_model(args.ckpt, device)
    model.backbone.requires_grad_(False)
    model.mano_head.train()
    print(f"total parameters:{sum(p.numel() for p in model.parameters())}")
    print(f"total training parameters:{sum(p.numel() for p in model.mano_head.parameters()) }")
    _, ds_train = load_split(model_cfg, "train", augment=True)
    _, ds_val= load_split(model_cfg, "val")
    print(f"train: {len(ds_train)} frames with a hand")
    print(f"val: {len(ds_val)} frames with a hand")

    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    loader_val= DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    optimizer = optim.AdamW(model.mano_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    
    for e in range(args.epochs):
        total_loss=0
        pbar= tqdm(loader_train, desc=f"Epoch {e+1}/{args.epochs}")
        for i, batch in enumerate(pbar):
            targets=to_hamer_targets(batch, device)
            out = model({"img": batch["img"].to(device)})
            loss=model.compute_loss(targets, out)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss+=loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{total_loss/(i+1):.4f}")

        
        print(f'Epoch [{e+1}/{args.epochs}], Loss: {total_loss/len(loader_train):.4f}')

            


if __name__ == "__main__":
    main()
