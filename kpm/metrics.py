"""Top-1 seen/unseen calibration curves for the CPF backbones."""

import numpy as np


def summarize(seen, unseen):
    total = seen + unseen
    hm = np.divide(2 * seen * unseen, total, out=np.zeros_like(total), where=total > 0)
    area = np.sum(np.diff(unseen) * (seen[1:] + seen[:-1]) * 0.5)
    return dict(
        AUC=float(100 * area),
        HM=float(100 * hm.max()),
        Seen=float(100 * seen.max()),
        Unseen=float(100 * unseen.max()),
    )


def calibrated_metrics(gap, seen_correct, unseen_correct, truth_seen):
    """CLIP-based CPF sweeps every distinct seen-versus-unseen margin."""
    gap = np.asarray(gap, dtype=np.float64)
    if truth_seen.all() or not truth_seen.any() or not np.isfinite(gap).all():
        raise ValueError("Evaluation requires both seen and unseen examples and finite scores")
    seen = seen_correct & truth_seen
    unseen = unseen_correct & ~truth_seen
    order = np.argsort(gap, kind="stable")
    cuts = np.r_[np.flatnonzero(np.diff(gap[order]) != 0), len(gap) - 1]
    s = (seen.sum() - np.r_[0, seen[order].cumsum()[cuts]]) / truth_seen.sum()
    u = np.r_[0, unseen[order].cumsum()[cuts]] / (~truth_seen).sum()
    return summarize(s, u)


def native_curve(ss, si, us, ui, gt_score, truth, seen):
    """CPF samples bias values from correctly classifiable unseen images."""
    if seen.all() or not seen.any():
        raise ValueError("AUC requires seen and unseen images")
    matched = (np.where(us + np.float32(1000) > ss, ui, si) == truth) & ~seen
    margins = np.sort(ss[matched] - gt_score[matched] - np.float32(1e-4))
    biases = np.r_[margins[:: max(len(margins) // 20, 1)], np.float32(1000)]
    curve = []
    for bias in biases:
        correct = np.where(us + bias > ss, ui, si) == truth
        curve.append((correct[seen].mean(), correct[~seen].mean()))
    return summarize(*np.asarray(curve).T)
