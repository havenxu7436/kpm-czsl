"""CLIP variant using the ViT-L/14 with learned primitive and pair prompts."""

import math

import clip
import torch
from torch import nn
from torch.nn import functional as F
from clip.model import build_model
from .cpf import Composer


def attend(query, keys, values):
    logits = (query.unsqueeze(1) * keys).sum(-1) / math.sqrt(query.size(-1))
    return torch.bmm(logits.softmax(-1).unsqueeze(1), values).squeeze(1)


class ClipCPF(nn.Module):
    def __init__(self, attrs, objs, state):
        super().__init__()
        pair_anchor = "context.pair" in state
        wide = "visual_basis" in state
        clip_weights = {k[5:]: v for k, v in state.items() if k.startswith("base.")}
        base = build_model(clip_weights).float()
        self.base = base.eval().requires_grad_(False)
        self.pair_anchor = pair_anchor
        self.na, self.no = len(attrs), len(objs)
        self.words = nn.Parameter(torch.empty_like(state["words"]))
        self.context = nn.ParameterDict()
        forms = dict(attr="a photo of x object", obj="a photo of x", pair="a photo of x x")
        for name, form in forms.items():
            ids = clip.tokenize(form, context_length=8)
            prefix = base.token_embedding(ids)[0].detach()
            self.context[name] = nn.Parameter(prefix[1:4].clone())
            self.register_buffer(name + "_template", prefix)
            setattr(self, name + "_end", int(ids.argmax()))
        w, d = base.visual.conv1.out_channels, base.text_projection.size(1)
        self.wide = wide
        if wide:
            self.register_buffer("visual_basis", torch.empty_like(state["visual_basis"]))
            self.text_lift = nn.Linear(d, w, bias=False)
            d = w
        self.obj_proj = nn.Linear(w, d)
        self.attr_proj = nn.Linear(w, d)
        self.fuse = nn.Linear(3 * w, w)
        self.visual_comp = Composer(d)
        self.primitive_cache = None
        if not pair_anchor:
            del self.context["pair"]
            self.text_comp = Composer(d, dropout=0)

        self.load_state_dict(state)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        self.base.visual.train(mode)
        self.primitive_cache = None
        return self

    def encode(self, kind, indices, words):
        base = self.base
        eos = getattr(self, kind + "_end")
        tmpl = getattr(self, kind + "_template")
        tokens = tmpl.expand(len(indices), -1, -1).clone()
        tokens[:, 1:4] = self.context[kind]
        if kind == "pair":
            tokens[:, eos - 2] = words[indices[:, 0]]
            tokens[:, eos - 1] = words[indices[:, 1] + self.na]
        elif kind == "attr":
            tokens[:, eos - 2] = words[indices]
        else:
            tokens[:, eos - 1] = words[indices + self.na]
        with torch.autocast(words.device.type, dtype=torch.bfloat16):
            x = (tokens + base.positional_embedding).to(torch.bfloat16).transpose(0, 1)
            x = base.transformer.resblocks(x).transpose(0, 1)
            text = base.ln_final(x[:, eos]) @ base.text_projection
        return self.text_lift(text.float()).float() if self.wide else text.float()

    def table(self, kind, indices, words):
        return torch.cat([self.encode(kind, idx, words) for idx in indices.split(96)])

    def concepts(self, pairs):
        if not self.pair_anchor:
            a, o = self.eval_primitives()
            return F.normalize(self.compose_primitive_text(pairs, a, o), dim=-1)
        return F.normalize(self.table("pair", pairs, self.words), dim=-1)

    def compose_primitive_text(self, pairs, a, o):
        attr = F.normalize(a[pairs[:, 0]], dim=-1)
        obj = F.normalize(o[pairs[:, 1]], dim=-1)
        return (attr + obj) * 0.5 + self.text_comp(torch.cat([obj, attr], -1))

    def eval_primitives(self):
        if self.primitive_cache is None:
            ai, oi = self.primitive_indices()
            self.primitive_cache = (
                self.table("attr", ai, self.words),
                self.table("obj", oi, self.words),
            )
        return self.primitive_cache

    def primitive_indices(self):
        return (
            torch.arange(self.na, device=self.words.device),
            torch.arange(self.no, device=self.words.device),
        )

    def forward(self, images, primitive=None):
        if primitive is None:
            if self.training:
                raise RuntimeError("Training requires current primitive tables")
            primitive = self.eval_primitives()
        attrs, objs = primitive
        v = self.base.visual
        x = v.conv1(images).flatten(2).transpose(1, 2)
        cls = v.class_embedding.expand(x.size(0), 1, -1)
        x = (
            v.ln_pre(torch.cat([cls, x], 1) + v.positional_embedding)
            .transpose(0, 1)
            .to(torch.bfloat16)
        )
        layers = []
        for i, block in enumerate(v.transformer.resblocks, 1):
            x = block(x)
            if i in (6, 12, 18):
                layers.append(x[1:].transpose(0, 1))
        deep = x[1:].transpose(0, 1)
        cls = v.ln_post(x[0])
        layers = [v.ln_post(layer) for layer in layers]
        deep = v.ln_post(deep)
        query = self.obj_proj(cls)
        guide = ((query @ objs.T) / math.sqrt(objs.size(-1))).softmax(1) @ objs
        obj = cls + attend(guide, self.obj_proj(deep), deep)
        low = self.fuse(torch.cat(layers, -1))
        attr = self.attr_proj(attend(obj, low, low))
        obj = self.obj_proj(obj)
        obj, attr = F.normalize(obj, dim=-1), F.normalize(attr, dim=-1)
        if self.pair_anchor:
            image = cls @ v.proj
            if self.wide:
                image = image @ self.visual_basis.T
            anchor = F.normalize(image, dim=-1)
        else:
            anchor = (obj + attr) * 0.5
        composed = anchor + self.visual_comp(torch.cat([obj, attr], -1))
        vis = F.normalize(composed, dim=-1)
        return (
            torch.cat([obj, attr], dim=1),
            vis,
            F.normalize(attr, dim=-1) @ F.normalize(attrs, dim=-1).T,
            F.normalize(obj, dim=-1) @ F.normalize(objs, dim=-1).T,
        )
