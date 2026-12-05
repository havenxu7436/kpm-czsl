"""Calibrated top-1 evaluation with the native Troika tie convention."""

import numpy as np
import torch
from scipy.stats import hmean


class BiasSweep:
    def __init__(self, seen, closed):
        self.seen, self.closed = seen, closed
        self.groups = [torch.where(seen)[0], torch.where(~seen & closed)[0]]

    def __call__(self, scores, truth):
        truth = truth.to(scores.device)
        n = len(truth)
        ix = torch.arange(n, device=scores.device)
        true_scores = scores[ix, truth]
        truth_seen = self.seen[truth]
        # Within each group a constant bias preserves ordering, up to float32 ties.
        tops = torch.empty(n, 2, 2, device=scores.device)
        for start in range(0, n, 128):
            block = scores[start : start + 128]
            for j, columns in enumerate(self.groups):
                tops[start : start + len(block), j] = (
                    block.index_select(1, columns).topk(2, dim=1).values
                )

        def correct_at(bias):
            first_s, second_s = tops[:, 0].unbind(1)
            first_u, second_u = (tops[:, 1] + bias).unbind(1)
            highest = torch.maximum(first_s, first_u)
            hit = torch.where(truth_seen, true_scores, true_scores + bias) == highest
            ambiguous = hit & (
                (first_s == first_u)
                | ((first_s == highest) & (first_s == second_s))
                | ((first_u == highest) & (first_u == second_u))
            )
            for rows in torch.where(ambiguous)[0].split(32):
                if not len(rows):
                    continue
                full = scores[rows].cpu()
                full[:, ~self.seen.cpu()] += float(bias)
                full[:, ~self.closed.cpu()] = -1e10
                hit[rows] = full.topk(1, dim=1).indices[:, 0].to(truth.device) == truth[rows]
            return hit.cpu()

        seen = truth_seen.cpu()
        last = correct_at(1000.0)
        margins = (tops[:, 0, 0] - true_scores).cpu()[~seen][last[~seen]] - 1e-4
        ordered = torch.sort(margins).values
        biases = ordered[:: max(len(ordered) // 20, 1)]
        acc = []
        for b in biases.tolist():
            hit = correct_at(b)
            acc.append([float(hit[seen].float().mean()), float(hit[~seen].float().mean())])
        acc.append([float(last[seen].float().mean()), float(last[~seen].float().mean())])
        s, u = np.asarray(acc).T
        return dict(
            best_seen=float(s.max()),
            best_unseen=float(u.max()),
            best_hm=float(np.max(hmean([s, u], axis=0))),
            AUC=float(np.sum(np.diff(u) * (s[1:] + s[:-1]) * 0.5)),
        )
