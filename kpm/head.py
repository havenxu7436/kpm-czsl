"""Image-conditioned log evidence over twenty primitive knowledge pairs."""

import math
import torch
from torch import nn
from torch.nn import functional as F


class KnowledgePairHead(nn.Module):
    def __init__(self, visual_width, bank, config):
        super().__init__()
        rank = config["rank"]
        self.temperature = config["temperature"]
        self.scale = config["gain"] * math.sqrt(rank) / config["temperature"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.get("init_seed", 700000 + config["seed"]))
            self.visual = nn.Linear(2 * visual_width, rank, bias=False)
            self.object = nn.Linear(300, rank, bias=False)
            self.attribute = nn.Linear(300, rank, bias=False)
            for projection in (self.visual, self.object, self.attribute):
                nn.init.xavier_uniform_(projection.weight)
        objects, attrs = bank["object_knowledge"], bank["attribute_knowledge"]
        if objects.shape[1:] != (5, 300) or attrs.shape[1:] != (4, 300):
            raise ValueError(
                "Expected five object slots and four attribute slots of width 300"
            )
        po = bank["object_mass"].float()
        pa = bank["attribute_mass"].float()
        self.register_buffer("objects", objects.float().detach())
        self.register_buffer("attrs", attrs.float().detach())
        self.register_buffer(
            "log_prior", (po[:, None] * pa[None, :]).flatten().log().log_softmax(0)
        )

    def query(self, features):
        return F.normalize(self.visual(features), dim=-1)

    def dictionary(self, pairs):
        objects = F.normalize(self.object(self.objects), dim=-1)[pairs[:, 1]]
        attrs = F.normalize(self.attribute(self.attrs), dim=-1)[pairs[:, 0]]
        return (objects[:, :, None, :] * attrs[:, None, :, :]).flatten(1, 2)

    def log_weights(self, query, dictionary):
        batch = query.shape[0]
        h = (query @ dictionary.flatten(0, 1).T).reshape(batch, -1, 20)
        return self.log_prior + self.scale * (h - h[:, :, :1])

    def evidence(self, query, dictionary):
        return self.log_weights(query, dictionary).logsumexp(dim=-1)

    def fuse(
        self, base, features, pairs, *, backbone, training_logits=False, chunk_size=512
    ):
        """Add KPM evidence to native training logits or fused inference scores."""
        if backbone not in ("cpf", "clip-cpf", "troika"):
            raise ValueError(f"Unknown backbone: {backbone}")
        if base.shape != (features.shape[0], pairs.shape[0]):
            raise ValueError("Expected one native score per image and candidate")
        scale = 1.0 if training_logits or backbone == "troika" else self.temperature
        query = self.query(features)
        blocks = []
        for scores, candidates in zip(
            base.split(chunk_size, 1), pairs.split(chunk_size)
        ):
            evidence = self.evidence(query, self.dictionary(candidates))
            blocks.append(scores + scale * evidence)
        return torch.cat(blocks, dim=1)

    def posterior(self, features, pairs):
        """Return explanation probabilities [image, candidate, object slot, attribute slot]."""
        query, dictionary = self.query(features), self.dictionary(pairs)
        return self.log_weights(query, dictionary).softmax(dim=-1).unflatten(-1, (5, 4))

    def forward(self, features, pairs):
        return self.evidence(self.query(features), self.dictionary(pairs))
