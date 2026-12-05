"""Evaluate a selected KPM head on closed- or open-world candidates."""

import argparse
import json

import torch

from kpm.engine import Cache, evaluate


def main(args):
    data = Cache(args.cache)
    checkpoint = torch.load(args.head, map_location="cpu", weights_only=True)
    if data.meta["split"] == "train" or data.identity() != checkpoint["identity"]:
        raise ValueError("Use a validation/test cache matching the head and frozen backbone")
    head = data.head(checkpoint["config"], args.device)
    state = head.state_dict()
    if set(checkpoint["weights"]) != set(dict(head.named_parameters())):
        raise ValueError("Expected the visual, object and attribute projections")
    state.update(checkpoint["weights"])
    head.load_state_dict(state)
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
