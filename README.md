<h1 align="center">KPM</h1>

<p align="center"><strong>Knowledge Pair Marginalization for Compositional Zero-Shot Learning</strong></p>

<p align="center">
  <a href="docs/datasets.md">📦 Datasets</a> &nbsp;·&nbsp;
  <a href="#quick-start">⚡ Quick start</a> &nbsp;·&nbsp;
  <a href="#backbones">🧩 Backbones</a> &nbsp;·&nbsp;
  <a href="#method">📐 Method</a>
</p>

<p align="center">
  <kbd>Python 3.11</kbd> &nbsp; <kbd>PyTorch ≥ 2.3</kbd> &nbsp; <kbd>CUDA</kbd>
</p>

KPM scores pairs of object and attribute descriptions against an image, then combines their evidence with a frozen backbone’s composition score.

![Figure 1. CPF predicts from visual features. KPM adds an evidence path through object and attribute knowledge pairs.](assets/figure-1-overview.png)

## Quick start

With a [trained CPF checkpoint](docs/usage.md#checkpoints), run KPM on UT-Zappos50K.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_data.py ut-zappos
bash scripts/run.sh cpf ut-zappos datasets/ut-zappos weights/cpf.pt runs/cpf-ut
```

[Downloads for all three datasets](docs/datasets.md) · [Training and evaluation guide](docs/usage.md)

## Backbones

| KPM integration | Visual encoder | Upstream |
| --- | --- | --- |
| [CPF](kpm/backbones/cpf.py) | ViT-B/16 | [CPF](https://github.com/Pieux0/CPF) |
| [CLIP-based CPF](kpm/backbones/clip_cpf.py) | CLIP ViT-L/14 | [CPF](https://github.com/Pieux0/CPF) · [CLIP](https://github.com/openai/CLIP) |
| [Troika](kpm/backbones/troika.py) | CLIP ViT-L/14 | [Troika](https://github.com/bighuang624/Troika) |

## Method

![Figure 2. Visual encoding, fixed primitive knowledge, and knowledge-pair marginalization for a slipper image.](assets/figure-2-architecture.png)

[Knowledge head](kpm/head.py) · [Primitive knowledge source (LOGICZSL)](https://github.com/Pieux0/LOGICZSL)

---

**Contributor** · [Haven Xu (@havenxu7436)](https://github.com/havenxu7436)
