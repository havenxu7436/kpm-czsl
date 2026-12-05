<h1 align="center">KPM</h1>

<p align="center"><strong>Knowledge Pair Marginalization for Compositional Zero-Shot Learning</strong></p>

<p align="center">
  <a href="docs/usage.md">🔁 Reproduce</a> &nbsp;·&nbsp;
  <a href="docs/datasets.md">📦 Datasets</a> &nbsp;·&nbsp;
  <a href="#backbones">🧩 Backbones</a> &nbsp;·&nbsp;
  <a href="#method">📐 Method</a>
</p>

<p align="center"><kbd>Python 3.11</kbd> &nbsp; <kbd>PyTorch</kbd> &nbsp; <kbd>CUDA</kbd></p>

![Figure 1. The CPF baseline and its extension with knowledge-pair marginalization.](assets/figure-1-overview.png)

## Backbones

| Backbone | Reproduce from public pretraining | KPM adapter |
| --- | --- | --- |
| CPF · ViT-B/16 | [Train CPF → fit KPM](docs/usage.md#cpf) | [CPF features and scores](kpm/backbones/cpf.py) |
| CLIP-based CPF · ViT-L/14 | [Train CLIP-based CPF → fit KPM](docs/usage.md#clip-based-cpf) | [CLIP features and prompts](kpm/backbones/clip_cpf.py) |
| Troika · ViT-L/14 | [Train Troika → fit KPM](docs/usage.md#troika) | [Troika branches and fusion](kpm/backbones/troika.py) |

## Method

![Figure 2. Visual encoding, fixed primitive knowledge and knowledge-pair marginalization.](assets/figure-2-architecture.png)

[Knowledge head and score fusion](kpm/head.py) · [CPF](https://github.com/Pieux0/CPF) · [LOGICZSL](https://github.com/Pieux0/LOGICZSL) · [Troika](https://github.com/bighuang624/Troika)
