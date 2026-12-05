"""Fit and evaluate a knowledge head using frozen image features and scores."""

import json
from pathlib import Path

import numpy as np
import torch

from .head import KnowledgePairHead
from .knowledge import load_bank
from .metrics import calibrated_metrics, native_curve


class Cache:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / "metadata.json").read_text())

        def tensor(name):
            return torch.from_numpy(np.load(folder / (name + ".npy"), mmap_mode="c"))

        self.features, self.scores, self.labels = map(tensor, ("features", "scores", "labels"))
        with np.load(folder / "candidates.npz") as ids:
            self.pairs, self.seen, self.allowed = [
                torch.from_numpy(ids[k]) for k in ("pairs", "seen", "allowed")
            ]
        if self.scores.shape != (len(self.features), len(self.pairs)) or len(self.labels) != len(
            self.features
        ):
            raise ValueError("Cache dimensions do not match")

    def identity(self):
        return {
            k: self.meta[k] for k in ("backbone", "dataset", "attrs", "objs", "checkpoint_sha256")
        }

    def head(self, config, device):
        bank = load_bank(self.meta["dataset"], self.meta["attrs"], self.meta["objs"])
        return KnowledgePairHead(self.features.shape[1] // 2, bank, config).to(device)


@torch.no_grad()
def evaluate(cache, head, device, *, feasibility=None, trials=50, threshold=None):
    troika = cache.meta["backbone"] == "troika"
    head.eval()
    scale = 1.0 if troika else 0.05
    # Troika's evaluator uses native CPU topk to break exact ties. CPF-family
    # evaluators only need the best seen/unseen scores for each image.
    scores = cache.scores.clone() if troika else None
    seen = cache.seen.to(device)
    allowed = cache.allowed.to(device)
    truth = cache.labels
    stats = []
    for start in range(0, len(truth), 32):
        rows = slice(start, start + 32)
        q = head.query(cache.features[rows].to(device))
        base = cache.scores[rows].to(device, copy=True)
        for col in range(0, len(cache.pairs), 512):
            cols = slice(col, col + 512)
            table = head.dictionary(cache.pairs[cols].to(device))
            base[:, cols] += scale * head.evidence(q, table)
        if troika:
            scores[rows] = base.cpu()
        else:
            s, si = base.masked_fill(~(seen & allowed), -torch.inf).max(1)
            u, ui = base.masked_fill(~(~seen & allowed), -torch.inf).max(1)
            gt = base.gather(1, truth[rows].to(device)[:, None]).flatten()
            stats.append((s.cpu(), si.cpu(), u.cpu(), ui.cpu(), gt.cpu()))
    if troika:
        from .troika_metrics import BiasSweep

        sweep = BiasSweep(cache.seen, cache.allowed)
        if cache.meta["world"] == "ow":
            if feasibility is None:
                raise ValueError("Open-world Troika requires the upstream feasibility vector")
            f = torch.load(feasibility, map_location="cpu", weights_only=True)["feasibility"]
            if f.shape != cache.seen.shape:
                raise ValueError("Feasibility and candidate axes differ")

            def masked(t):
                return scores * ((f >= t).float() + cache.seen.float())

            if threshold is None:
                if cache.meta["split"] != "val":
                    raise ValueError("Use the threshold selected on open-world validation")
                grid = np.linspace(
                    float((f + cache.seen * 10).min()), float((f - cache.seen * 10).max()), trials
                )
                best, threshold = 0.0, -10.0
                for t in grid:
                    auc = sweep(masked(float(t)), truth)["AUC"]
                    if auc > best:
                        best, threshold = auc, float(t)
            scores = masked(threshold)
        m = sweep(scores, truth)
        return dict(
            AUC=100 * m["AUC"],
            HM=100 * m["best_hm"],
            Seen=100 * m["best_seen"],
            Unseen=100 * m["best_unseen"],
            threshold=threshold,
        )
    ss, si, us, ui, gt = [torch.cat(column).numpy() for column in zip(*stats)]
    seen_truth = cache.seen[truth].numpy()
    if cache.meta["backbone"] == "clip-cpf":
        return calibrated_metrics(ss - us, si == truth.numpy(), ui == truth.numpy(), seen_truth)
    return native_curve(ss, si, us, ui, gt, truth.numpy(), seen_truth)
