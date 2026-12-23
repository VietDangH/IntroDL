# Positional embeddings and sequence length extrapolation

Introduction to Deep Learning (IT3320E) · Topic 57 · Models and Research · Class 176077 · Group 12

| Student ID | Name |
|---|---|
| 202416663 | Nguyễn Lê Anh |
| 202416765 | Đặng Hoàng Việt |
| 202416767 | Phạm Quang Vũ |
| 202416768 | Bùi Nguyên Vũ |

How well does a Transformer trained on 256 tokens predict the next token when it receives twice as much history? We implemented [RoFormer’s rotary position embedding](https://arxiv.org/abs/2104.09864) in a six-layer causal Transformer with exact softmax attention and compared it with sinusoidal and learned absolute positions on [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext).

## Final configuration

All nine primary models (three methods × seeds 17, 29 and 43) share one recipe, defined in [code/reproduction/config.py](code/reproduction/config.py):

| Setting | Value |
|---|---|
| Model | 6 pre-LN layers, width 384, 6 heads of 64, GELU FFN 1,536, untied output, 8,192-token byte-level BPE |
| Training length | 256 positions, 4,096 updates × 8,192 valid targets (33,554,432 targets) |
| Optimizer | AdamW β = (0.9, 0.99), ε = 1e-8, weight decay 0.1 on projection matrices only |
| Schedule | 128 linear warm-up updates to 3e-4, cosine decay to 3e-5 |
| Regularization | Dropout 0.1 (input, attention output, FFN activation), gradient-norm cap 1 |
| Precision | FP16 training with loss scaling, FP32 evaluation |

The configuration was selected on validation data only. The report's Appendix B summarizes the sensitivity checks (learning rate, horizon, dropout, AdamW β₂ and positional amplitude).

## Results

Each model predicted the same 1,626 held-out targets from 60 articles. We averaged negative log-likelihood over the three paired seeds before computing perplexity.

| Policy | 256 tokens | 512 tokens | Change |
|---|---:|---:|---:|
| Sinusoidal | 116.65 | 220.91 | +89.38% |
| Learned absolute | 133.04 | Unsupported | — |
| Learned absolute, fixed 512-row interpolation | 141.68 | 148.77 | +5.00% |
| RoPE | 93.24 | 121.43 | +30.23% |
| RoPE + Position Interpolation (inference only) | 117.62 | 118.32 | +0.59% |
| RoPE + static NTK scaling | 93.28 | 99.41 | +6.58% |

Each change compares one policy with itself. The primary contrast, RoPE's change minus the sinusoidal change, is −0.374 nats (paired article 95% CI −0.464 to −0.289). If native RoPE is used at 256 and the extension only at 512, the increase is 26.90% with PI and 6.61% with static NTK.

On validation, shifting a fixed 256-token suffix to positions 256–511 raised sinusoidal loss by 0.757 nats and left RoPE unchanged. Adding the authentic prefix still raised RoPE loss by 0.301 nats, and an unrelated prefix by 0.449. Position robustness therefore did not ensure a benefit from earlier text.

## Project materials

- [Report](docs/report.pdf) and [slides](docs/slides.pdf), built from [docs/tex/](docs/tex/) (see [BUILD.md](docs/tex/BUILD.md)).
- [Per-seed metrics](docs/metrics.csv) and the compact [measurement snapshot](docs/measurements.json) behind every generated table and figure.
- [Model](code/reproduction/model.py), [training](code/reproduction/train.py), [study driver](code/study.py), [evaluation](code/final_eval.py), [offline verifier](code/verify_results.py) and [publication script](code/publish.py).
- [Reproduction guide](code/REPRODUCE.md).

## Using Colab

[Open the notebook in Google Colab](https://colab.research.google.com/github/VietDangH/IntroDL/blob/main/code/colab_final.ipynb)

Run the first two code cells on CPU to inspect the published results. For a new study, select a GPU runtime, run the data cell and choose the stages in order: **check**, **train**, **validation**, **freeze**, **test**, **verify** and **publish**. The **published** stage instead rescores the nine published checkpoints from Google Drive. Details and the current verification status are in [code/REPRODUCE.md](code/REPRODUCE.md).

NoPE, ALiBi, earlier recipes and screening runs are historical analyses. They are not part of the final comparison.
