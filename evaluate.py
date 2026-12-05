"""Evaluate a selected KPM head on closed- or open-world candidates."""

import argparse
import json

import torch

from kpm.engine import Cache, evaluate


def main(args):
    data = Cache(args.cache)
    if data.meta["split"] == "train":
        raise ValueError("Evaluate on a validation or test split")
    head = data.load_head(args.head, args.device)
    metrics = evaluate(
        data,
        head,
        args.device,
        feasibility=args.feasibility,
        threshold=args.threshold,
        trials=args.threshold_trials,
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--feasibility")
    p.add_argument("--threshold", type=float)
    p.add_argument("--threshold-trials", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
