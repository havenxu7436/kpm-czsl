"""Cache the visual branches and native scores of one frozen recognition backbone."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from kpm.data import Images
from kpm.knowledge import load_bank


@torch.inference_mode()
def extract(args):
    train = args.split == "train"
    if train and args.world != "cw":
        raise ValueError("Training uses seen pairs. Select --world cw.")
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if args.backbone == "clip-cpf":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.backbone == "troika":
        if device.type != "cuda" or not all([args.troika_code, args.config, args.clip_weights]):
            raise ValueError("Troika requires CUDA, --troika-code, --config and --clip-weights")
        from kpm.backbones.troika import Troika

        backend = Troika(args)
        data, pairs, seen, allowed = backend.data, backend.pairs, backend.seen, backend.allowed
    else:
        data = Images(args.data, args.split, args.world, args.backbone)
        pairs, seen = data.pairs, data.seen
        allowed = torch.ones_like(seen)
        state = torch.load(args.checkpoint, weights_only=True, map_location="cpu", mmap=True)
        if args.backbone == "cpf":
            from kpm.backbones.cpf import CPF

            model = CPF(data.attrs, data.objs, state.get("model", state))
        else:
            from kpm.backbones.clip_cpf import ClipCPF

            model = ClipCPF(data.attrs, data.objs, state)
        del state
        model = model.eval().requires_grad_(False).to(device)
        dpairs = pairs.to(device)
        prototypes = torch.cat([model.concepts(block).float() for block in dpairs.split(2048)])
    load_bank(args.dataset, data.attrs, data.objs)
    if args.out.exists():
        raise FileExistsError(f"Choose a new cache directory: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        stage = Path(work) / "cache"
        stage.mkdir()
        loader = DataLoader(
            data, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
        )
        offset = 0
        for batch in loader:
            if args.backbone == "troika":
                features, scores, labels = backend.batch(batch, train)
            else:
                images, labels = batch
                with torch.autocast(
                    device.type, dtype=torch.bfloat16, enabled=args.backbone == "clip-cpf"
                ):
                    features, visual, attr, obj = model(images.to(device))
                scores = visual.float() @ prototypes.T
                if train:
                    scores = scores / 0.05
                else:
                    scores += attr.float()[:, dpairs[:, 0]] + obj.float()[:, dpairs[:, 1]]
            if offset == 0:
                arrays = [
                    np.lib.format.open_memmap(
                        stage / (name + ".npy"),
                        mode="w+",
                        dtype=dtype,
                        shape=(len(data), *value.shape[1:]),
                    )
                    for name, dtype, value in [
                        ("features", "float32", features),
                        ("scores", "float32", scores),
                        ("labels", "int64", labels),
                    ]
                ]
            stop = offset + len(labels)
            for dest, value in zip(arrays, (features, scores, labels)):
                dest[offset:stop] = value.detach().cpu().numpy()
            offset = stop
        if not offset or offset != len(data):
            raise ValueError("Empty or incomplete split")
        for dest in arrays:
            dest.flush()
        del dest, arrays
        np.savez(
            stage / "candidates.npz",
            pairs=pairs.numpy(),
            seen=seen.numpy(),
            allowed=allowed.numpy(),
        )
        metadata = dict(
            dataset=args.dataset,
            backbone=args.backbone,
            split=args.split,
            world=args.world,
            attrs=data.attrs,
            objs=data.objs,
            checkpoint_sha256=args.checkpoint_digest,
        )
        (stage / "metadata.json").write_text(json.dumps(metadata))
        stage.rename(args.out)


if __name__ == "__main__":
    import hashlib

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", required=True, choices=["cpf", "clip-cpf", "troika"])
    p.add_argument("--dataset", required=True, choices=["mit-states", "ut-zappos", "cgqa"])
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--world", choices=["cw", "ow"], default="cw")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--troika-code", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--clip-weights", type=Path)
    args = p.parse_args()
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    args.checkpoint_digest = digest.hexdigest()
    extract(args)
