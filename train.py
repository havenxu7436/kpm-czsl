"""Train the three KPM projections and select an epoch on closed-world validation."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from kpm.engine import Cache, evaluate


def train(train_cache, val_cache, out, seed=None, epochs=10, device="cpu"):
    train_data, val = Cache(train_cache), Cache(val_cache)
    if train_data.identity() != val.identity() or (
        val.meta["world"],
        val.meta["split"],
    ) != (
        "cw",
        "val",
    ):
        raise ValueError(
            "Use train and closed-world validation from the same backbone checkpoint"
        )
    if train_data.meta["split"] != "train" or not train_data.seen.all():
        raise ValueError("Training requires only seen pairs")
    seed = (
        (0 if train_data.meta["backbone"] == "troika" else 3351)
        if seed is None
        else seed
    )
    config = dict(seed=seed, rank=32, gain=0.1, temperature=0.05)
    config["init_seed"] = (
        seed if train_data.meta["backbone"] == "troika" else 700000 + seed
    )
    head = train_data.head(config, device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-4, weight_decay=5e-5)
    rng = torch.Generator().manual_seed(seed)
    batch = 32 if train_data.meta["dataset"] == "mit-states" else 64
    pairs = train_data.pairs.to(device)
    best = float("-inf")
    if out.exists():
        raise FileExistsError(f"Choose a new output path: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        head.train()
        for idx in torch.randperm(len(train_data.labels), generator=rng).split(batch):
            features = train_data.features[idx].to(device)
            logits = head.fuse(
                train_data.scores[idx].to(device),
                features,
                pairs,
                backbone=train_data.meta["backbone"],
                training_logits=True,
            )
            loss = F.cross_entropy(logits, train_data.labels[idx].to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite composition loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        auc = evaluate(val, head, device)["AUC"]
        print(f"Epoch {epoch:2d}  validation AUC {auc:.3f}", flush=True)
        if auc > best:
            best = auc
            state = {
                name: parameter.detach().cpu()
                for name, parameter in head.named_parameters()
            }
            snapshot = dict(
                config=config, identity=val.identity(), epoch=epoch, weights=state
            )
            temp = out.with_suffix(out.suffix + ".tmp")
            torch.save(snapshot, temp)
            temp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    train(args.train, args.val, args.out, args.seed, device=args.device)
