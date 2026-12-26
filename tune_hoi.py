"""Compare HOI heads on identical frozen features, with one W&B run per trial."""
import json
import random
from collections import defaultdict
from datetime import datetime
from itertools import product
from types import SimpleNamespace

import torch
import wandb
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import yaml

from config import REPO_ROOT
from hoi_model import HOIModel
from hoi_training import CONFIG, PROJECT, TARGET_FIELDS, fit, make_loaders, select_device

##SWEEP = yaml.safe_load((REPO_ROOT / "sweeps" / "hoi.yaml").read_text())
#COUNT = 15
#EPOCHS = 10
#TRAIN_PER_SEQUENCE = 32
VAL_PER_SEQUENCE = None

SWEEP = yaml.safe_load((REPO_ROOT / "sweeps" / "hoi_full.yaml").read_text())
COUNT = 1
EPOCHS = 20
TRAIN_PER_SEQUENCE = None



def sample_sequences(dataset, limit, seed):
    if limit is None:
        return dataset
    by_sequence = defaultdict(list)
    for i, index in enumerate(dataset.valid):
        by_sequence[dataset.base.samples[index].parent.parent].append(i)
    rng = random.Random(seed)
    indices = [i for group in by_sequence.values() for i in rng.sample(group, min(limit, len(group)))]
    return Subset(dataset, indices)


def cache_features(model, dataset, limit, device):
    subset = sample_sequences(dataset, limit, CONFIG["seed"])
    loader = DataLoader(subset, batch_size=CONFIG["batch_size"], num_workers=4 if device.type == "cuda" else 0)
    samples = []
    for batch in tqdm(loader, desc="ViT features"):
        pooled = model.encode(batch["img"].to(device)).cpu()
        for i, features in enumerate(pooled):
            samples.append({"pooled": features, **{k: batch[k][i] for k in TARGET_FIELDS}})
    return samples


def save_ranking(path, settings, ranking):
    fixed = {k: v for k, v in settings.items() if k not in ("lr", "dropout")}
    ranking.sort(key=lambda trial: trial["best_val_loss"])
    path.write_text(json.dumps({"settings": fixed, "ranking": ranking}, indent=2))


def main():
    from hamer_utils import load_backbone

    device = select_device()
    group = datetime.now().strftime("hoi-search-%Y%m%d-%H%M%S")
    settings = dict(CONFIG, epochs=EPOCHS, augment=False, train_per_sequence=TRAIN_PER_SEQUENCE,
                    val_per_sequence=VAL_PER_SEQUENCE)
    backbone, cfg, checkpoint = load_backbone()
    encoder = HOIModel(backbone).to(device).eval()
    train, val = make_loaders(cfg, SimpleNamespace(**settings), device)
    train_data = cache_features(encoder, train.dataset, TRAIN_PER_SEQUENCE, device)
    val_data = cache_features(encoder, val.dataset, VAL_PER_SEQUENCE, device)

    ranking = []
    report = REPO_ROOT / "checkpoints" / f"{group}.json"
    def trial():
        with wandb.init(project=PROJECT, group=group, job_type="hoi-tuning", config=settings) as run:
            config = run.config
            # Reset shuffle order and weights for each trial, independently of other trials.
            generator = torch.Generator().manual_seed(config["seed"])
            train_loader = DataLoader(train_data, config["batch_size"], shuffle=True, generator=generator)
            val_loader = DataLoader(val_data, config["batch_size"])
            score, path = fit(run, device, backbone, checkpoint, train_loader, val_loader)
            best = torch.load(path, map_location="cpu", weights_only=True)
            ranking.append(dict(**{k: config[k] for k in SWEEP["parameters"]}, best_val_loss=score,
                                epoch=best["epoch"], metrics=best["val"],
                                checkpoint=str(path.relative_to(REPO_ROOT))))
        save_ranking(report, settings, ranking)

    sweep_id = wandb.sweep(SWEEP, project=PROJECT)
    wandb.agent(sweep_id, function=trial, project=PROJECT, count=COUNT)
    winner = ranking[0]
    print(f"Results: {report}\nBest: lr={winner['lr']}, dropout={winner['dropout']}, "
          f"val loss={winner['best_val_loss']:.5f}")


if __name__ == "__main__":
    main()
