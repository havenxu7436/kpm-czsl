"""Frozen ViT-B/16 CPF with the checkpoint layout used for KPM."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Composer(nn.Module):
    def __init__(self, width, dropout=0.2):
        super().__init__()
        layers = [nn.Dropout(dropout)] if dropout else []
        layers.extend([nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, width)])
        self.mod = nn.Sequential(*layers)

    def forward(self, x):
        return self.mod(x)


def pool(query, keys, values):
    weights = torch.einsum(
        "bd,bnd->bn", F.normalize(query, dim=-1), F.normalize(keys, dim=-1)
    )
    return torch.einsum(
        "bn,bnd->bd", (weights / math.sqrt(query.size(-1))).softmax(1), values
    )


class CPF(nn.Module):
    def __init__(self, attrs, objs, state=None, *, pretrained=None, embeddings=None):
        super().__init__()
        from pytorch_pretrained_vit import ViT

        self.feat_extractor = ViT("B_16", pretrained=False)
        self.feat_extractor.fc = nn.Identity()
        self.attr_embedder = nn.Embedding(len(attrs), 300)
        self.obj_embedder = nn.Embedding(len(objs), 300)
        self.objc_embedder = nn.Sequential(nn.Linear(768, 300))
        self.attrc_embedder = nn.Sequential(nn.Linear(900, 300))
        self.projection_1 = Composer(
            300,
            dropout=0.2 if state is None or "projection_1.mod.1.weight" in state else 0,
        )
        self.compose = nn.Sequential(
            nn.Linear(600, 900),
            nn.BatchNorm1d(900),
            nn.ReLU(),
            nn.Linear(900, 600),
            nn.BatchNorm1d(600),
            nn.ReLU(),
            nn.Linear(600, 300),
        )
        if state is None:
            vit = torch.load(pretrained, map_location="cpu", weights_only=True)
            self.feat_extractor.load_state_dict(
                {k: vit[k] for k in self.feat_extractor.state_dict()}
            )
            with torch.no_grad():
                self.attr_embedder.weight.copy_(embeddings[0])
                self.obj_embedder.weight.copy_(embeddings[1])
        else:
            # Native CPF training checkpoints can contain auxiliary classifiers.
            self.load_state_dict({key: state[key] for key in self.state_dict()})
        self.attr_embedder.requires_grad_(False)
        self.obj_embedder.requires_grad_(False)

    def concepts(self, pairs):
        features = torch.cat(
            [self.obj_embedder(pairs[:, 1]), self.attr_embedder(pairs[:, 0])], dim=1
        )
        return F.normalize(self.compose(features), dim=-1)

    def forward(self, images):
        vit = self.feat_extractor
        patches = vit.patch_embedding(images).flatten(2).transpose(1, 2)
        x = vit.positional_embedding(
            torch.cat([vit.class_token.expand(len(images), -1, -1), patches], 1)
        )
        layers = []
        for depth, block in enumerate(vit.transformer.blocks, start=1):
            x = block(x, None)
            if depth in (2, 5, 8, 12):
                layers.append(vit.norm(x[:, 1:]))
        cls = self.objc_embedder(vit.norm(x[:, 0]))
        objects = self.obj_embedder.weight
        scores = F.normalize(cls, dim=-1) @ F.normalize(objects, dim=-1).T
        guide = (scores / math.sqrt(300)).softmax(-1) @ objects
        obj = cls + self.objc_embedder(
            pool(guide, self.objc_embedder(layers[-1]), layers[-1])
        )
        parts = [
            self.objc_embedder(pool(obj, self.objc_embedder(layer), layer))
            for layer in layers[2::-1]
        ]
        attr = self.attrc_embedder(torch.cat(parts, dim=-1))
        features = torch.cat((obj, attr), dim=-1)
        return (
            features,
            F.normalize(self.projection_1(features), dim=-1),
            F.normalize(attr, dim=-1)
            @ F.normalize(self.attr_embedder.weight, dim=-1).T,
            F.normalize(obj, dim=-1) @ F.normalize(objects, dim=-1).T,
        )
