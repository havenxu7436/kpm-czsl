# Reproduce KPM

Run the commands from the repository root. Each run trains the backbone, freezes it, fits KPM and evaluates closed-world (CW) and open-world (OW) candidates.

## Environment

Use Python 3.11, Git and a CUDA GPU. CLIP-based CPF uses bfloat16. Install a CUDA build of PyTorch and torchvision for your GPU, then install the remaining dependencies. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
git clone https://github.com/havenxu7436/kpm-czsl.git
cd kpm-czsl
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The runner downloads missing datasets to `datasets/` and verifies the public encoder weights in `weights/` (`B_16.pth` or `ViT-L-14.pt`). Fixed knowledge banks and GloVe name vectors are included. Use `--data /path/to/benchmark` or `--weights-dir /path/to/weights` for existing downloads. [Dataset sources](datasets.md) · [GloVe](https://nlp.stanford.edu/projects/glove/)

## CPF

Train the ViT-B/16 encoder and CPF heads from ImageNet pretraining with fixed GloVe primitive embeddings. Select the backbone on CW validation, then fit a separate KPM head for each dataset and seed.

```bash
for dataset in mit-states ut-zappos cgqa; do
  for seed in 3351 3352 3353; do
    python reproduce.py cpf "$dataset" --seed "$seed"
  done
done
```

## CLIP-based CPF

Fine-tune the ViT-L/14 visual encoder, primitive prompts and composition branches from OpenAI CLIP. The CW profile uses a learned pair prompt, with a 1024-wide projection on C-GQA and 768 elsewhere.

```bash
for dataset in mit-states ut-zappos cgqa; do
  python reproduce.py clip-cpf "$dataset" --clip-selection cw
done
for dataset in ut-zappos cgqa; do
  python reproduce.py clip-cpf "$dataset" --clip-selection ow
done
```

The OW profiles train their own 768-wide backbones. UT-Zappos50K composes primitive text embeddings, while C-GQA uses the pair prompt with a lower head learning rate. MIT-States uses the shared profile. Each run evaluates the same fitted head in both worlds. The default seed is 3351. [OpenAI CLIP](https://github.com/openai/CLIP)

## Troika

Train the three branches from OpenAI ViT-L/14 using the pinned Troika dataset configuration. The runner checks out the upstream source alongside KPM. For an existing checkout, pass `--troika-code /path/to/Troika/code`. [Pinned upstream source](https://github.com/bighuang624/Troika/tree/1f3c546d2ba653e4e2918f0a0437496cd6dbb588/code)

```bash
for dataset in mit-states ut-zappos cgqa; do
  python reproduce.py troika "$dataset" --seed 0
done
```

MIT-States selects the backbone by validation loss. UT-Zappos50K and C-GQA use validation AUC. KPM fits on seen-pair composition logits, adds evidence to Troika’s fused inference scores and selects its OW feasibility threshold on validation before testing.

## KPM training and outputs

| Stage | Implementation | What it does |
| --- | --- | --- |
| Freeze and extract | [extract.py](../extract.py) | Cache native scores and concatenated object–attribute features in candidate order. |
| Fit KPM | [train.py](../train.py) | Optimize three rank-32 projections on seen pairs for ten epochs. Keep the first maximum CW validation AUC. |
| Fuse and evaluate | [head.py](../kpm/head.py) · [evaluate.py](../evaluate.py) | Add evidence in the backbone’s native score units and evaluate the selected head on CW and OW test splits. |

Find each run under `runs/<backbone>/<dataset>/`, for example `seed-0/` for Troika or `seed-3351-cw/` for CLIP-based CPF. Each directory contains the trained `backbone.pt`, selected `head.pt`, feature caches and `test-cw.json` / `test-ow.json`. Troika also writes `calibration.json`.

Use `--out` to select a fresh directory. Each score cache needs four bytes per image–candidate pair. Reduce `--extract-batch` for limited GPU memory. CPF-family trainers also accept `--micro-batch`. The runner uses `--workers 0` on Windows. To fit a new head on your own completed backbone, pass `--from-backbone /path/to/backbone.pt`. [Runner options](../reproduce.py)

## Use the head in your code

To load a trained head and score an image from its feature cache:

```python
from pathlib import Path
import torch
from kpm.engine import Cache

run = Path("runs/troika/ut-zappos/seed-0")
cache = Cache(run / "test-cw")
head = cache.load_head(run / "head.pt")
with torch.inference_mode():
    features = cache.features[:1]
    scores = head.fuse(cache.scores[:1], features, cache.pairs, backbone=cache.meta["backbone"])
    posterior = head.posterior(features, cache.pairs[:1])  # one candidate, 5 × 4 slots
```

For new images, concatenate object features first, then attribute features. Each candidate is `[attribute_id, object_id]`. Pass the three-branch native inference score before calibration. When fitting the head, set `training_logits=True` and pass seen-pair composition logits (CPF cosine divided by 0.05, or raw Troika logits).
