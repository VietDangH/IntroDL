# Web demo: positional embeddings and length extrapolation

An interactive companion to the Topic 57 report. It runs the nine published
checkpoints (seeds 17, 29 and 43 × sinusoidal, learned absolute and RoPE) through
the study's own inference code. It never trains or changes a model.

## Run it

From the repository root:

```
pip install -r code/requirements.txt
python web/server.py --open
```

Then open http://127.0.0.1:8057 if no browser opened. Loading the checkpoints
takes up to half a minute on CPU. The page works during loading and switches to live
scores when the models are ready. Scoring one target with all three seeds takes
96 forward passes, about 10–12 s on a laptop CPU; a single seed takes about 4 s.

Live inference needs two files that are not in git:

| File | Default location | Option to change it |
|---|---|---|
| Prepared corpus, SHA-256 `c6b95a86…` | `code/artifacts/wikitext2.pt` | `--corpus PATH` |
| Nine checkpoints `{17,29,43}-{sinusoidal,learned_absolute,rope}.pt` | `archived/drive-selected/` | `--checkpoints DIR` |

The server checks the corpus and each checkpoint against `docs/measurements.json`
and refuses any file that does not match. To build the corpus, follow
[code/REPRODUCE.md](../code/REPRODUCE.md).

Other options: `--port 8057`, `--host 127.0.0.1`, `--device cuda`, and `--no-preload`
(load each checkpoint the first time it is used).

**Without the server**, open `web/static/index.html` directly. The page then shows
saved real outputs for the report's nine case targets and all study results.
Custom text, other targets and seed choice need the server.

For a step-by-step presentation script of the two main features, see [DEMO.md](DEMO.md).

## What is on the page

1. **Length extrapolation explorer.** Pick a WikiText-2 validation or test article
   and target token, or type your own text. Choose 128, 256, 384 or 512 tokens of
   context. The page compares sinusoidal, learned absolute, learned grid, RoPE,
   RoPE + PI and RoPE + NTK, showing for each:
   - the top predicted tokens;
   - the probability of the correct token;
   - NLL and the change from the 256-token baseline.

   A chart and a method × length grid show the differences. The grid can show
   this token or the study average. Click any token in the context to make it the
   target.
2. **Position shift and context intervention lab.** Conditions A–D from the
   report, applied to the same 256-token suffix:

   | Condition | Input | Positions of the suffix |
   |---|---|---|
   | A | suffix only | 0–255 |
   | B | suffix only | 256–511 |
   | C | authentic prefix + suffix | 256–511 |
   | D | unrelated prefix + suffix | 256–511 |

   The prefix for D comes from `perturb_prefix`, as in the study. The page shows
   the actual tokens with their position indices, the NLL under each condition,
   and four contrasts:
   - B−A: position shift;
   - C−B: authentic prefix;
   - D−B: unrelated prefix;
   - C−D: prefix content.

   Each contrast is shown for this token and for the study average with its
   confidence interval, with a written explanation. As the report notes, a prefix
   also adds 256 extra keys for attention. The study does not separate that
   effect from the prefix's content.
3. **How each method encodes position.** These are illustrations computed from
   the formulas, not model outputs:
   - the RoPE rotation dial, showing that a shared offset cancels;
   - RoPE frequency coverage under PI and NTK;
   - sinusoidal waves;
   - the learned table's 256 rows.
4. **Study results.** These use the saved measurements:
   - the matched comparison and length extensions;
   - the block breakdown and case studies;
   - training curves and the β2, historical and recipe tables.

Every panel carries a label saying where its numbers come from:

| Label | Meaning |
|---|---|
| Live inference | computed now by the server from the checkpoints |
| Precomputed · saved outputs | real model outputs saved in `static/data/snapshot.js` |
| Precomputed · study | the study's saved results (`docs/measurements.json`, `docs/metrics.csv`) |
| Illustration | drawn from the formulas; no trained model involved |

## Files

| Path | Role |
|---|---|
| `server.py` | Standard-library HTTP server: static files, `/docs/*`, JSON API |
| `engine.py` | Loads and verifies checkpoints, builds samples and conditions, scores with an LRU cache |
| `build_data.py` | Writes `static/data/study.js` from the saved results and checks it against the report's tables |
| `static/` | The page: plain HTML, CSS and JavaScript with no build step |
| `test_web.py` | Tests for data, engine and API |

API (JSON):

- `GET /api/status`
- `GET /api/articles?split=validation|test`
- `POST /api/sample` with `{"sample": {...}}`
- `POST /api/score` with `{"sample": {...}, "family": "sinusoidal"|"learned_absolute"|"rope", "seed": "all"|17|29|43, "conditions": ["128","256","384","512","B","D"], "k": 10}`

A sample is either `{"kind": "wikitext", "split": "validation", "article": 13, "target": 2304}`
or `{"kind": "custom", "text": "...", "target": null}`, where `null` means the last token.

## Regenerate the data and test

```
python web/build_data.py          # static/data/study.js; fails if a report table disagrees
python web/server.py --snapshot   # static/data/snapshot.js; fails if a case differs from the report by > 5e-4 nats
python -m unittest web/test_web.py -v
```

The engine tests skip themselves when the corpus or checkpoints are missing. The
saved outputs reproduce the report's case table to within 0.0005 nats. Scores are
computed in FP32 on CPU, so they can differ from the T4 study runs by about 1e-5.
