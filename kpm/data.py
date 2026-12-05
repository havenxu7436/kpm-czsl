"""Natural compositional splits for the three benchmarks."""

from itertools import product
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class Images(Dataset):
    def __init__(self, root, split, world, backbone, *, augment=False):
        root = Path(root)
        folder = root / "compositional-split-natural"
        groups = {
            s: [
                tuple(line.split())
                for line in (folder / f"{s}_pairs.txt").read_text().splitlines()
                if line.strip()
            ]
            for s in ("train", "val", "test")
        }
        all_pairs = set().union(*groups.values())
        self.attrs = sorted({a for a, _ in all_pairs})
        self.objs = sorted({o for _, o in all_pairs})
        ai = {a: i for i, a in enumerate(self.attrs)}
        oi = {o: i for i, o in enumerate(self.objs)}
        self.train_pairs = groups["train"]
        seen = set(self.train_pairs)
        names = (
            self.train_pairs if split == "train" else sorted(seen.union(groups[split]))
        )
        if backbone == "troika" and split != "train":
            names = sorted(all_pairs)
        if world == "ow":
            names = list(product(self.attrs, self.objs))
        self.pairs = torch.tensor([(ai[a], oi[o]) for a, o in names])
        self.seen = torch.tensor([pair in seen for pair in names])
        closed = seen | set(groups[split])
        self.allowed = torch.tensor([world == "ow" or pair in closed for pair in names])
        indices = {pair: i for i, pair in enumerate(names)}
        metadata = torch.load(
            root / "metadata_compositional-split-natural.t7", weights_only=True
        )
        self.rows = [
            (root / "images" / r["image"], indices[(r["attr"], r["obj"])])
            for r in metadata
            if r["set"] == split and (r["attr"], r["obj"]) in indices
        ]
        clip = backbone == "clip-cpf"
        mean = [0.48145466, 0.4578275, 0.40821073] if clip else [0.485, 0.456, 0.406]
        std = [0.26862954, 0.26130258, 0.27577711] if clip else [0.229, 0.224, 0.225]
        spatial = (
            [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
            if augment
            else [transforms.Resize(224 if clip else 256), transforms.CenterCrop(224)]
        )
        self.transform = transforms.Compose(
            [
                *spatial,
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, label = self.rows[index]
        with Image.open(image) as img:
            return self.transform(img.convert("RGB")), label


class TroikaImages(Images):
    """Return the four upstream batch fields with the native candidate order."""

    def __getitem__(self, index):
        image, label = super().__getitem__(index)
        attr, obj = self.pairs[label].tolist()
        return image, attr, obj, label
