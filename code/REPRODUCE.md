# Reproducing the WikiText-2 comparison

The [Colab notebook](colab_final.ipynb) supports three workflows. The first reads the published scores. The second trains nine new models and evaluates them under the study protocol. The third rescores the published checkpoints. The repository does not include the original checkpoints, raw per-target losses or Google Drive locks (see [Verification status](#verification-status)).

## Canonical configuration

[reproduction/config.py](reproduction/config.py) is the single source of the final recipe. The model, optimizer, schedule, study driver, evaluator and publication script all import it. No runtime patching is needed.

| Setting | Value |
|---|---|
| Seeds | 17, 29, 43 (shared backbone initialization and target order within a seed) |
| Updates | 4,096 accepted updates of exactly 8,192 valid targets, microbatch 8 |
| Learning rate | linear warm-up over 128 updates to 3e-4, cosine decay to 3e-5 |
| AdamW | β = (0.9, 0.99), ε = 1e-8, decay 0.1 on 2-D projection weights, none on embeddings, the learned table, biases or norms |
| Regularization | dropout 0.1, global gradient-norm cap 1.0 |
| Precision | FP16 autocast with gradient scaling for training, FP32 for scoring |
| Inference policies | learned grid at 255p/511, PI at p/2, static NTK base 10,000 · 2^(64/62), all fixed at every length |

The saved checkpoint fields (`model_config`, `training`, optimizer groups) match these values. `study.verify` and `check_selected.py` assert them when a checkpoint is loaded.

## Inspect the published measurements

Run the first two code cells in [Google Colab](https://colab.research.google.com/github/VietDangH/IntroDL/blob/main/code/colab_final.ipynb) on CPU. The notebook clones the repository, prints its commit and reads [metrics.csv](../docs/metrics.csv). It averages NLL across seeds and then exponentiates. A missing native learned score above 256 means the context is unsupported.

The CSV holds 132 matched rows (validation and test) and 21 held-out block rows. `python publish.py` regenerates `docs/metrics.csv`, the generated tables in `docs/tex/tables/` and the figures `matched.pdf` and `training.pdf` from [measurements.json](../docs/measurements.json). The case table `cases.tex` is maintained by hand from the validation summary. Recomputing article bootstrap intervals requires the per-target losses of an evaluation run.

## Run the study in Colab

1. Choose a CUDA GPU runtime. Record the printed Git commit and use the same revision for every stage.
2. Run the setup and data cells. They install [requirements.txt](requirements.txt), fetch the pinned raw WikiText-2 splits and fit an 8,192-entry byte-level BPE vocabulary on the training articles. The prepared file is `code/artifacts/wikitext2.pt` with SHA-256 `c6b95a8609d5d16e6ca4da732ec21f92ef4d67c06c58fe892b6d0ba0163fb95a`. If verification fails, check the tokenizer, PyTorch version and source data.
3. In the final cell select one stage at a time, in order. The default study root is `MyDrive/IntroDL/topic57-final/`. Use a fresh root for a new experiment and a single writer per root.

| Stage | Action |
|---|---|
| `check` | Run the unit tests on CPU. |
| `train` | Train sinusoidal, learned absolute and RoPE models for seeds 17, 29 and 43. Each run records a digest of the targets used at every update, and the driver checks that all methods share initialization and order. |
| `validation` | Score matched validation targets, inference policies and the shift and prefix interventions (conditions B and D). |
| `freeze` | Lock the test protocol, checkpoints and source hashes. |
| `test` | Score the locked matched and block conditions on the held-out split. |
| `verify` | Recheck every stored row and summary offline and export `final-topic57/metrics.csv`. |
| `publish` | Rebuild metrics, tables and figures into `final-topic57/publication/`. |
| `published` | Instead of the stages above: check the published checkpoints in `MyDrive/IntroDL/topic57-beta999-final-v1/` with `check_selected.py` and `spot_check.py`. |

On a Tesla T4 each training run takes about 11–13 minutes including monitoring. Hardware, driver and library versions can change results slightly, so record the actual runtime.

## Equivalent commands

Run these commands from `code/` after preparing the corpus. Keep Python assertions enabled.

```bash
set -e
ROOT=/content/drive/MyDrive/IntroDL/topic57-final
python -m unittest discover -s tests -v
python -u study.py fresh "$ROOT"
python -u final_eval.py validation "$ROOT"
python -u final_eval.py freeze "$ROOT"
python -u final_eval.py test "$ROOT"
python -u verify_results.py "$ROOT/final-topic57"
python -u publish.py --run "$ROOT/final-topic57"
```

`check_selected.py DIR` is a read-only check for copies of the nine published checkpoints, named `SEED-METHOD.pt`. It verifies their hashes against `docs/measurements.json` and the recipe, then rescores the 1,785-target validation monitor (about 40 minutes on a laptop CPU). `spot_check.py DIR HELDOUT` rescores held-out targets with the canonical scorer and compares them with the saved rows; on a GPU, `--every 1 --blocks all` covers every row. The notebook's `published` stage runs both.

## Recovery and verification

After an interruption, restore the same code, environment and corpus, remount Drive and rerun the interrupted stage with the same root. Training resumes from the last saved checkpoint and refuses checkpoints whose AdamW settings differ. Evaluation checks cached rows against the lock and their checksums. If a lock differs, investigate before continuing.

Under `final-topic57/`, each split has a `summary.json` and a `complete.json`. The primary statistic is the paired difference between the 512-minus-256 NLL changes of RoPE and sinusoidal embeddings. The published estimate is −0.374 nats per target.

## Verification status

The nine published checkpoints (`SEED-METHOD.pt`, about 204 MB each) and the held-out per-target rows are kept on Google Drive in `IntroDL/topic57-beta999-final-v1/` (`selected/`, `heldout/`). They are not in the repository.

**Reproduced by running the canonical code on the published checkpoints**

- `check_selected.py` (17 December 2026, Windows CPU, PyTorch 2.12): all nine SHA-256 hashes match `docs/measurements.json`; every checkpoint carries the canonical model, training and AdamW settings; the stored per-update target digests are identical across the three methods of each seed; and rescoring the 1,785-target monitor reproduces all nine monitoring NLLs within 1e-5 nats. The stored learned-table root-mean-square change is about 0.058 per entry in every seed.
- `spot_check.py` (same machine, `--every 34 --blocks 17/rope/256`): 48 of the 1,626 test targets (one in 34, from 48 articles), rescored with the canonical scorer under all 66 matched seed/policy/length conditions, differ from the saved per-target losses by at most 1.4e-5 nats, consistent with CPU versus T4 floating-point differences. The full block evaluation of RoPE seed 17 at 256 tokens (327,794 targets) reproduces the saved mean NLL, 4.55039494, to eight decimals. The remaining held-out rows were not rescored locally; on a GPU, `--every 1 --blocks all` rescores all of them.
- Codex earlier ran the canonical checkpoint loader and monitor rescoring on a Colab T4, where the initialization hash is also checked.

**Verified against saved experimental artifacts**

- The held-out rows on Drive were produced by the archived evaluation script, whose lock format differs from `final_eval.py`. Their checksums pass, their target manifest equals `final_eval.panel_for`, and summarizing them with `final_eval.summarize` reproduces every published test perplexity, block score and interval, including D = −0.374 nats (95% CI −0.464 to −0.289), with no mismatch.
- The validation intervention files (conditions B and D) reproduce the published B−A, C−B, D−B and C−D effects, and the monitoring and validation summaries match the snapshot.
- `publish.py` regenerates `docs/metrics.csv`, both figures and every generated table byte for byte from `docs/measurements.json`.

**Covered only by tests and smoke runs**

- A complete `study.py fresh` run with the canonical code has not been executed, so full training reproducibility is not demonstrated. The published checkpoints were trained by the screening scripts archived outside the repository, which set β₂ and dropout at run time; the canonical code sets the same values directly. The 21 unit tests and a three-update CPU run on the real corpus cover the training loop, target accounting, pairing and resume.
- `final_eval.py validation|freeze|test` needs CUDA and has not been run end to end. The CPU spot check exercises its panel, policies and scoring functions.

**Platform notes.** PyTorch's CPU normal sampler rounds differently on Windows, so the recorded `shared_init_sha256` can only be recomputed on Linux x86 (as on Colab); `check_selected.py` then checks the stored pairing instead. The stored learning rates are compared with a relative tolerance of 1e-12 because the cosine in some C libraries differs in the last bit.

## Known sampler property

The training shuffle seeds Python's `Random` with `seed + epoch`. With about 12.4 passes, seed 17's thirteenth pass therefore repeats the first-pass order of seed 29 (2.90% of a run). The canonical code keeps this behaviour so that the published checkpoints remain reproducible. A future study should derive the shuffle seed from a hash of seed and epoch, for example `Random(f"{seed}:{epoch}")`, and use a new study root.
