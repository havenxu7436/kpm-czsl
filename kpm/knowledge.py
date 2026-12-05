"""Read the frozen knowledge slots in the class order used by a backbone."""

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] / "knowledge"


def load_bank(dataset, attrs, objs, *, include_glove=False):
    with np.load(ROOT / f"{dataset}.npz", allow_pickle=False) as table:
        bank = {}
        for key, names in (("attribute", attrs), ("object", objs)):
            original = table[key + "_names"].tolist()
            index = {name: i for i, name in enumerate(original)}
            if len(set(names)) != len(names) or set(index) != set(names):
                raise ValueError(f"{key} vocabulary differs from the knowledge bank")
            order = [index[name] for name in names]
            if include_glove:
                bank[key + "_glove"] = torch.from_numpy(table[key + "_glove"][order])
            bank[key + "_knowledge"] = torch.from_numpy(
                table[key + "_knowledge"][order]
            )
            bank[key + "_mass"] = torch.from_numpy(table[key + "_mass"])
        return bank
