<h1 align="center">KPM</h1>

<p align="center"><strong>Knowledge Pair Marginalization for Compositional Zero-Shot Learning</strong></p>

<p align="center">
  <a href="#overview">🧭 Overview</a> &nbsp;·&nbsp;
  <a href="#main-results">📊 Main results</a> &nbsp;·&nbsp;
  <a href="docs/usage.md">🔁 Reproduce</a> &nbsp;·&nbsp;
  <a href="docs/datasets.md">📦 Datasets</a> &nbsp;·&nbsp;
  <a href="#backbones">🧩 Backbones</a> &nbsp;·&nbsp;
  <a href="#method">📐 Method</a>
</p>

<p align="center"><kbd>Python 3.11</kbd> &nbsp; <kbd>PyTorch</kbd> &nbsp; <kbd>CUDA</kbd></p>

## Overview

KPM is the **journal extension of our ICCV 2025 paper CPF**. CPF recognizes attributes in the visual context of an object. KPM adds image-specific evidence from pairs of object and attribute descriptions, using the structured knowledge taxonomy introduced in our separate CVPR 2025 work, LOGICZSL. [CPF](https://github.com/Pieux0/CPF) · [LOGICZSL](https://github.com/Pieux0/LOGICZSL)

![Figure 1. How KPM extends CPF with object and attribute knowledge.](docs/figures/figure-1-overview.png)

## Main results

[![Table 1. Closed- and open-world results on MIT-States, UT-Zappos50K and C-GQA, including KPM on CPF, CLIP-based CPF and Troika.](docs/figures/table-1-main-results.png)](docs/figures/table-1-main-results.png)

## Reproduce

[Set up the environment](docs/usage.md#environment) · [Download the datasets](docs/datasets.md)

### Backbones

Each recipe starts from public pretrained weights, trains the backbone, fits KPM on its frozen features and evaluates both closed- and open-world recognition.

| Backbone | Training and evaluation | KPM adapter |
| --- | --- | --- |
| CPF · ViT-B/16 | [CPF recipe](docs/usage.md#cpf) | [CPF features and scores](kpm/backbones/cpf.py) |
| CLIP-based CPF · ViT-L/14 | [CLIP-based CPF recipe](docs/usage.md#clip-based-cpf) | [CLIP features and prompts](kpm/backbones/clip_cpf.py) |
| Troika · ViT-L/14 | [Troika recipe](docs/usage.md#troika) | [Troika branches and fusion](kpm/backbones/troika.py) |

## Method

For each candidate composition, KPM scores object–attribute knowledge pairs against the image relative to the pair of concept names. It marginalizes over these explanations under a fixed prior and uses the resulting log evidence to refine the backbone score. [Knowledge head and score fusion](kpm/head.py)

![Figure 2. Visual encoding, primitive knowledge and knowledge-pair marginalization.](docs/figures/figure-2-architecture.png)
