# Run KPM

Clone the repository and install the dependencies in a Python 3.11 environment with CUDA-enabled PyTorch. Run the commands from the repository root.

```bash
git clone https://github.com/havenxu7436/kpm-czsl.git
cd kpm-czsl
python -m pip install -r requirements.txt
```

## Checkpoints

| Backbone | Supply |
| --- | --- |
| `cpf` | Trained ViT-B/16 CPF state dictionary, optionally nested under `model`. The native layout includes `feat_extractor`, `objc_embedder`, `attrc_embedder` and `projection_1`. |
| `clip-cpf` | Trained CLIP-based CPF state dictionary with `base`, primitive prompts and composition branches. The loader infers the projection width and pair prompt from the weights. |
| `troika` | Trained Troika `val_best.pt`, OpenAI ViT-L/14 weights and the upstream checkout below. |

Use the vocabulary and natural split matching your checkpoint. The three frozen knowledge banks are included. [Dataset downloads](datasets.md)

## Train and evaluate

```bash
bash scripts/run.sh cpf ut-zappos datasets/ut-zappos weights/cpf.pt runs/cpf-ut
bash scripts/run.sh clip-cpf ut-zappos datasets/ut-zappos weights/clip-cpf.pt runs/clip-cpf-ut
```

For Troika, prepare the pinned upstream source alongside KPM. Set `TROIKA_CODE` to its `code/` directory if installed elsewhere.

```bash
git clone https://github.com/bighuang624/Troika.git ../Troika
git -C ../Troika checkout --detach 1f3c546d2ba653e4e2918f0a0437496cd6dbb588
bash scripts/run.sh troika ut-zappos datasets/ut-zappos weights/val_best.pt runs/troika-ut weights/ViT-L-14.pt
```

The runner caches frozen features, trains the knowledge head, selects the earliest epoch with maximum closed-world validation AUC and evaluates both worlds. Troika selects its open-world feasibility threshold on validation data. Choose a fresh output directory with space for the open-world score cache (four bytes per image–candidate pair).

| Setting | Value |
| --- | --- |
| Head | Three bias-free rank-32 projections, gain 0.1, temperature 0.05 |
| Optimizer | Adam, learning rate 0.0001, weight decay 0.00005, 10 epochs |
| Batch size | 32 for MIT-States, 64 for UT-Zappos50K and C-GQA |
| Head seed | Override with `SEED`. Default 3351 for CPF variants, 0 for Troika. Use matching CPF checkpoints for seeds 3351, 3352 and 3353. |

## Individual stages

[Extract frozen features](../extract.py) → [Train the head](../train.py) → [Evaluate](../evaluate.py). Each command accepts `--help`.

For explanation probabilities, use `head.posterior(features, pairs)`. Features concatenate the object and attribute branches. Candidate indices are ordered as `[attribute, object]`; the posterior axes are image, candidate, object slot and attribute slot.
