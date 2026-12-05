# Dataset downloads

From the repository root, choose a benchmark. The command downloads the pinned image and split archive and prepares the layout used by all three backbones.

```bash
python scripts/prepare_data.py mit-states
python scripts/prepare_data.py ut-zappos
python scripts/prepare_data.py cgqa
```

| Benchmark | Dataset source | Prepared archive |
| --- | --- | --- |
| MIT-States | [MIT CSAIL](https://web.mit.edu/phillipi/Public/states_and_transformations/index.html) | [MIT + UT ZIP](https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos/resolve/d3f1d1b05431a92aed318c5dd9f660866fcfa2a6/dataset.zip) |
| UT-Zappos50K | [UT Austin](https://vision.cs.utexas.edu/projects/finegrained/utzap50k/) | [MIT + UT ZIP](https://huggingface.co/datasets/AaronWu901225/MIT_states_UT_zappos/resolve/d3f1d1b05431a92aed318c5dd9f660866fcfa2a6/dataset.zip) |
| C-GQA | [CGE dataset release](https://github.com/ExplainableML/czsl#setup) | [C-GQA ZIP](https://huggingface.co/datasets/nihalnayak/cgqa/resolve/44a49dcc7277e15bdfd631bf0de5707da47e13d6/cgqa.zip) |

MIT-States and UT-Zappos50K share one download. Each command extracts only the selected benchmark. To use a local copy or another destination:

```bash
python scripts/prepare_data.py ut-zappos --archive /path/to/dataset.zip --root /path/to/datasets
```

```text
datasets/ut-zappos/
├── images/
├── metadata_compositional-split-natural.t7
└── compositional-split-natural/
    ├── train_pairs.txt
    ├── val_pairs.txt
    └── test_pairs.txt
```

[Train and evaluate](usage.md)
