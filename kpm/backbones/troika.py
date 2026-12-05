"""Image-conditioned scoring through the frozen upstream Troika model."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F


class Troika:
    def __init__(self, args):
        code = Path(args.troika_code).resolve()
        sys.path.insert(0, str(code))
        from dataset import CompositionDataset, transform_image
        from model.model_factory import get_model
        from parameters import parser
        from utils import load_args

        cfg = parser.parse_args([])
        load_args(str(args.config), cfg)
        cfg.clip_arch = str(args.clip_weights)
        cfg.dataset_path = str(args.data)
        cfg.open_world = args.world == "ow"
        data = CompositionDataset(str(args.data), args.split, open_world=cfg.open_world)
        data.transform = transform_image("val")
        self.data = data
        names = data.train_pairs if args.split == "train" else data.pairs
        self.pairs = torch.tensor([(data.attr2idx[a], data.obj2idx[o]) for a, o in names])
        seen = set(data.train_pairs)
        closed = seen | set(data.val_pairs if args.split == "val" else data.test_pairs)
        self.seen = torch.tensor([pair in seen for pair in names])
        self.allowed = torch.tensor([cfg.open_world or pair in closed for pair in names])

        def normalize(names):
            return [name.replace(".", " ").lower() for name in names]

        self.model = (
            get_model(
                cfg,
                attributes=normalize(data.attrs),
                classes=normalize(data.objs),
                offset=len(data.attrs),
            )
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        self.model.load_state_dict(
            torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        )
        self.cfg = cfg
        self.bounded = cfg.open_world and len(names) >= 20000
        branches = [[], [], []]
        for group in self.pairs.cuda().split(cfg.text_encoder_batch_size):
            for blocks, features in zip(branches, self.model.encode_text_for_open(group)):
                blocks.append(features)
        self.repeats = len(branches[0])
        self.text = [
            blocks[0] if self.bounded and i else torch.cat(blocks)
            for i, blocks in enumerate(branches)
        ]
        self.visual = {}

        def capture(branch):
            def collect(module, args, output):
                self.visual[branch] = (output / output.norm(dim=-1, keepdim=True)).float()

            return collect

        self.model.obj_disentangler.register_forward_hook(capture("object"))
        self.model.attr_disentangler.register_forward_hook(capture("attribute"))

    def batch(self, batch, train):
        pairs = self.pairs.cuda()
        if self.bounded:
            scores = score_candidates(self.model, batch, self.text, pairs, self.repeats, 1024)[0]
        else:
            predictions = self.model.forward_for_open(batch, self.text)
            comp, attr, obj = predictions
            scores = comp
            if not train:
                aw, ow = self.cfg.attr_inference_weight, self.cfg.obj_inference_weight
                ap = attr.softmax(-1)[:, pairs[:, 0]] * aw if aw else 1
                op = obj.softmax(-1)[:, pairs[:, 1]] * ow if ow else 1
                scores = comp * self.cfg.pair_inference_weight + ap * op
        features = torch.cat([self.visual["object"], self.visual["attribute"]], dim=-1)
        return features, scores.float(), batch[3]


def score_candidates(model, batch, text_banks, pairs, text_chunks, query_block):
    image, patches = model.encode_image(batch[0].cuda().type(model.clip.dtype))
    views = [image, model.attr_disentangler(image), model.obj_disentangler(image)]
    logits = []
    for branch, (features, tokens) in enumerate(zip(views, text_banks)):
        # The published forward applies patch_norm again on entry to each branch.
        patches = model.patch_norm(patches)
        features = features / features.norm(dim=-1, keepdim=True)
        blocks = []
        for queries in tokens.split(query_block):
            refined = queries.unsqueeze(0).expand(image.shape[0], -1, -1)
            for layer in model.cmt:
                refined = layer(refined, patches)
            refined = queries.unsqueeze(0) + model.lamda * refined
            refined = refined / refined.norm(dim=-1, keepdim=True)
            blocks.append(
                torch.einsum("bd,bkd->bk", features, refined * model.clip.logit_scale.exp())
            )
        scored = torch.cat(blocks, dim=-1)
        if branch and text_chunks > 1:
            # The native path concatenates a full copy of each primitive bank per text chunk.
            scored = scored.repeat(1, text_chunks)
        logits.append(scored)
    comp, attr, obj = logits
    aw = model.config.attr_inference_weight
    ow = model.config.obj_inference_weight
    ap = F.softmax(attr, dim=-1)[:, pairs[:, 0]] * aw if aw else 1
    op = F.softmax(obj, dim=-1)[:, pairs[:, 1]] * ow if ow else 1
    logits[0] = comp * model.config.pair_inference_weight + ap * op
    return logits
