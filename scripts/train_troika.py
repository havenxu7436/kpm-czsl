"""Train the upstream Troika backbone and keep the validation-selected weights."""

import argparse
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader


def train(args):
    code = args.code.resolve()
    sys.path.insert(0, str(code))
    from dataset import CompositionDataset
    from model.model_factory import get_model
    from parameters import parser
    from train import evaluate
    from utils import get_optimizer, get_scheduler, load_args, set_seed, step_scheduler

    config = parser.parse_args([])
    load_args(str(code / "config/troika" / f"{args.dataset}.yml"), config)
    config.dataset_path = str(args.data.resolve())
    config.clip_arch = str(args.pretrained.resolve())
    config.seed, config.num_workers = args.seed, args.workers
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.train_batch_size = config.eval_batch_size = args.batch_size
    if args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)
    set_seed(args.seed)
    data = CompositionDataset(
        config.dataset_path, "train", same_prim_sample=config.same_prim_sample
    )
    val = CompositionDataset(config.dataset_path, "val")
    attrs = [a.replace(".", " ").lower() for a in data.attrs]
    objs = [o.replace(".", " ").lower() for o in data.objs]
    model = get_model(config, attributes=attrs, classes=objs, offset=len(attrs)).cuda()
    optimizer = get_optimizer(model, config)
    loader = DataLoader(
        data, batch_size=config.train_batch_size, shuffle=True, num_workers=args.workers
    )
    scheduler = get_scheduler(optimizer, config, len(loader))
    pairs = torch.tensor(
        [(data.attr2idx[a], data.obj2idx[o]) for a, o in data.train_pairs]
    ).cuda()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best = -float("inf")
    # Follow the mode transitions in the pinned upstream training loop.
    model.train()
    for epoch in range(1, config.epochs + 1):
        for i, batch in enumerate(loader):
            loss = (
                model.loss_calu(model(batch, pairs), batch)
                / config.gradient_accumulation_steps
            )
            loss.backward()
            if (i + 1) % config.gradient_accumulation_steps == 0 or i + 1 == len(
                loader
            ):
                optimizer.step()
                optimizer.zero_grad()
            scheduler = step_scheduler(scheduler, config, i, len(loader))
        values = evaluate(model, val, config)
        # Upstream returns "loss" for the MIT-States "best_loss" selection rule.
        score = (
            -float(values["loss"])
            if config.val_metric == "best_loss"
            else values[config.val_metric]
        )
        if score > best:
            best = score
            temp = args.checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(args.checkpoint)
        print(f"Completed backbone epoch {epoch}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["ut-zappos", "mit-states", "cgqa"])
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    train(p.parse_args())
