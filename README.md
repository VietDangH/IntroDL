# Positional embeddings and sequence length extrapolation

Introduction to Deep Learning · Topic 57 · Models and Research

How well does a Transformer trained on 256 tokens predict the next word when it receives twice as much history? We implemented [RoFormer’s rotary position embedding](https://arxiv.org/abs/2104.09864) in a six-layer causal Transformer with dense attention and compared it with sinusoidal and learned absolute positions on [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext).

## Results

Each model predicted the same 1,626 held-out tokens from 60 articles. We averaged negative log likelihood across three paired seeds (17, 29 and 43) before computing perplexity. Lower values indicate better predictions.

| Method | 256 tokens | 512 tokens | Change |
|---|---:|---:|---:|
| Sinusoidal | 275.45 | 410.00 | +48.85% |
| Learned absolute | 362.74 | Unsupported | — |
| Learned absolute with interpolation | 346.83 | 375.40 | +8.24% |
| RoPE | 211.81 | 217.19 | +2.54% |
| RoPE with position interpolation | 235.43 | 236.31 | +0.37% |
| RoPE with static NTK scaling | 212.09 | 215.33 | +1.53% |

The learned table ends at index 255. Its interpolation policy remaps positions at both lengths. In validation, shifting the same recent text to new positions increased sinusoidal loss by 0.420 nats and left RoPE nearly unchanged. RoPE still predicted slightly worse on average when given older text.

## Project materials

- [Report](docs/report.pdf) and [slides](docs/slides.pdf) explain the mathematics, experimental design, ablations and limitations.
- [LaTeX sources](docs/tex/) include the figures, bibliography and [build instructions](docs/tex/BUILD.md).
- [Per-seed metrics](docs/metrics.csv) include matched predictions and whole-article block scores.
- [Model](code/reproduction/model.py), [training](code/study.py) and [evaluation](code/final_eval.py) contain the main implementation.

## Using Colab

[Open the notebook in Google Colab](https://colab.research.google.com/github/VietDangH/IntroDL/blob/main/code/colab_final.ipynb)

Run the first two code cells to explore the published results on CPU. For a new study, select a GPU runtime, run the setup cells and use the stage selector in order.

1. **Check** runs the software tests.
2. **Train** fits nine models and saves checkpoints to `MyDrive/IntroDL/topic57-public/`.
3. **Validation** measures performance and tests position and prefix changes.
4. **Freeze** records the held-out protocol. **Test** scores the locked conditions.
5. **Verify** checks the results and writes `final-topic57/metrics.csv` in the study directory.

After a runtime reset, rerun setup and select the interrupted stage with the same code and environment. The original runs used a Tesla T4. The notebook downloads the raw data from Salesforce and trains the 8,192-entry tokenizer on the training split.
