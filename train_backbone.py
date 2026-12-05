"""Train a CPF-family backbone from public pretraining and select it on validation."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from kpm.data import Images
from kpm.metrics import calibrated_metrics, native_curve


def fit_cpf_batch(model, data, pairs, micro):
    images, labels = data
    concepts = model.concepts(pairs)
    leaf = concepts.detach().requires_grad_(True)
    for image, target in zip(images.split(micro), labels.split(micro)):
        target = target.cuda()
        _, visual, attr, obj = model(image.cuda())
        loss = (
            F.cross_entropy((visual @ leaf.T) / 0.05, target, reduction="sum")
            + 0.6 * F.cross_entropy(attr / 0.05, pairs[target, 0], reduction="sum")
            + 0.4 * F.cross_entropy(obj / 0.05, pairs[target, 1], reduction="sum")
        ) / len(labels)
        loss.backward()
    concepts.backward(leaf.grad)


@torch.inference_mode()
def validation_auc(model, loader, backbone, compare_rules):
    model.eval()
    data = loader.dataset
    pairs, seen = data.pairs.cuda(), data.seen.cuda()
    concepts = torch.cat([model.concepts(p).float() for p in pairs.split(2048)])
    curves = {"cosine": []}
    if compare_rules:
        curves["probability"] = []
    for images, labels in loader:
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=backbone == "clip-cpf"
        ):
            _, vis, attr, obj = model(images.cuda())
        comp = vis.float() @ concepts.T
        attr, obj = attr.float(), obj.float()
        for name, rows in curves.items():
            c, a, o = comp, attr, obj
            if name == "probability":
                c, a, o = [(x / 0.05).softmax(1) for x in (comp, attr, obj)]
            score = c + a[:, pairs[:, 0]] + o[:, pairs[:, 1]]
            ss, si = score.masked_fill(~seen, -torch.inf).max(1)
            us, ui = score.masked_fill(seen, -torch.inf).max(1)
            gt = score.gather(1, labels.cuda()[:, None]).flatten()
            rows.append(tuple(t.cpu() for t in (ss, si, us, ui, gt, labels)))
    aucs = []
    for rows in curves.values():
        ss, si, us, ui, gt, labels = [torch.cat(col).numpy() for col in zip(*rows)]
        mask = data.seen.numpy()[labels]
        if backbone == "cpf":
            metrics = native_curve(ss, si, us, ui, gt, labels, mask)
        else:
            metrics = calibrated_metrics(ss - us, si == labels, ui == labels, mask)
        aucs.append(metrics["AUC"])
    return max(aucs)


def train(args):
    if not torch.cuda.is_available():
        raise ValueError("Backbone training requires CUDA")
    is_clip = args.backbone == "clip-cpf"
    if is_clip and not torch.cuda.is_bf16_supported():
        raise ValueError("CLIP-based CPF training requires CUDA bfloat16 support")
    if args.checkpoint.exists():
        raise FileExistsError(args.checkpoint)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = is_clip
    torch.backends.cudnn.allow_tf32 = is_clip
    torch.backends.cudnn.deterministic = not is_clip
    data = Images(args.data, "train", "cw", args.backbone, augment=True)
    val = Images(args.data, "val", args.selection_world, args.backbone)
    batch = 32 if args.dataset == "mit-states" else 64
    micro = args.micro_batch or (8 if is_clip else batch)
    if is_clip:
        from kpm.backbones.clip_cpf import ClipCPF, train_step

        alternate = args.selection_world == "ow"
        wide = args.dataset == "cgqa" and not alternate
        model = ClipCPF(
            data.attrs,
            data.objs,
            pretrained=args.pretrained,
            wide=wide,
            pair_anchor=not (alternate and args.dataset == "ut-zappos"),
        ).cuda()
        prompts = [model.words, *model.context.parameters()]
        visual = list(model.base.visual.parameters())
        excluded = {id(p) for p in prompts + visual}
        heads = [
            p for p in model.parameters() if p.requires_grad and id(p) not in excluded
        ]
        head_lr = 3.15e-6 if alternate and args.dataset == "cgqa" else 1e-4
        groups = [
            dict(params=prompts, lr=3.15e-6),
            dict(params=heads, lr=head_lr),
            dict(params=visual, lr=3.15e-6),
        ]
    else:
        from kpm.backbones.cpf import CPF
        from kpm.knowledge import load_bank

        bank = load_bank(args.dataset, data.attrs, data.objs, include_glove=True)
        model = CPF(
            data.attrs,
            data.objs,
            pretrained=args.pretrained,
            embeddings=(bank["attribute_glove"], bank["object_glove"]),
        ).cuda()
        head = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and not n.startswith("feat_extractor.")
        ]
        groups = [
            dict(params=model.feat_extractor.parameters(), lr=1e-5),
            dict(params=head, lr=1e-4),
        ]
    optim = torch.optim.Adam(groups, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optim, milestones=[7] if is_clip else [23, 30], gamma=1e-5 if is_clip else 0.1
    )
    rng = torch.Generator() if is_clip else None
    loader = DataLoader(
        data, batch_size=batch, shuffle=True, num_workers=args.workers, generator=rng
    )
    val_loader = DataLoader(
        val,
        batch_size=32,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed) if is_clip else None,
    )
    pairs = data.pairs.cuda()
    best = -float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        if is_clip:
            rng.manual_seed(args.seed + epoch)
        model.train()
        for images, labels in loader:
            optim.zero_grad(set_to_none=True)
            if is_clip:
                targets = data.pairs[labels]
                train_step(
                    model, (images, targets[:, 0], targets[:, 1], labels), pairs, micro
                )
            else:
                fit_cpf_batch(model, (images, labels), pairs, micro)
            optim.step()
        auc = validation_auc(
            model, val_loader, args.backbone, is_clip and args.dataset == "cgqa"
        )
        print(
            f"Epoch {epoch}: validation {args.selection_world.upper()} AUC {auc:.3f}",
            flush=True,
        )
        if auc > best:
            best = auc
            temp = args.checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(args.checkpoint)
        scheduler.step()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("backbone", choices=["cpf", "clip-cpf"])
    p.add_argument("dataset", choices=["mit-states", "ut-zappos", "cgqa"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--pretrained", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3351)
    p.add_argument("--selection-world", choices=["cw", "ow"], default="cw")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--micro-batch", type=int)
    args = p.parse_args()
    if (
        args.epochs < 1
        or args.workers < 0
        or (args.micro_batch is not None and args.micro_batch < 1)
    ):
        p.error(
            "Expected positive epochs and micro-batch size, and nonnegative workers"
        )
    train(args)
