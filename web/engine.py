"""Inference engine behind the web demo.

The engine only runs the nine published checkpoints; it never trains or edits
a model. It reuses the study's own code wherever it can:

* checkpoints load through ``reproduction.evaluate.checkpoint_model`` after
  their SHA-256 is compared with ``docs/measurements.json``;
* the inference policies (learned grid, RoPE + PI, RoPE + static NTK) are
  ``final_eval.POLICIES`` and the matched target panel is ``final_eval.panel_for``;
* condition B feeds the shared suffix with ``offset=256`` and condition D
  replaces the prefix exactly as ``reproduction.diagnostics.perturb_prefix``
  does in ``final_eval.intervention``.

Scores are computed in FP32 on CPU (or CUDA when requested), so they can differ
from the T4 study rows by about 1e-5 nats.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from final_eval import NAMES, OWNER, POLICIES, panel_for  # noqa: E402
from reproduction.config import CFG, CONTEXT, DIGEST, LENGTHS, SEEDS  # noqa: E402
from reproduction.data import load_corpus, sha256_file  # noqa: E402
from reproduction.diagnostics import perturb_prefix  # noqa: E402
from reproduction.evaluate import checkpoint_model  # noqa: E402
from reproduction.model import METHODS, PositionPolicy  # noqa: E402

CORPUS = CODE / "artifacts" / "wikitext2.pt"
CHECKPOINTS = ROOT / "archived" / "drive-selected"
MEASUREMENTS = ROOT / "docs" / "measurements.json"

SUFFIX = CONTEXT                  # the 256 most recent tokens (shared suffix S)
PREFIX = LENGTHS[-1] - CONTEXT    # the 256 earlier tokens (prefix P or P')
MATCHED = tuple(str(c) for c in LENGTHS)          # "128", "256", "384", "512"
CONDITIONS = (*MATCHED, "B", "D")                  # A = "256" and C = "512"
FAMILIES = {arm: tuple(n for n in NAMES if OWNER[n] == arm) for arm in METHODS}
SPLITS = ("validation", "test")
MAX_TEXT = 20_000
MAX_TOKENS = 8_192


class SampleError(ValueError):
    """The request names a sample that does not exist or cannot be scored."""


class MissingCheckpoint(RuntimeError):
    """A checkpoint file is absent or failed verification."""


@dataclass(frozen=True)
class Sample:
    key: str
    kind: str                  # "wikitext" or "custom"
    split: str                 # "validation", "test" or "custom"
    article: int | None
    target: int                # index of the target token within ``tokens``
    tokens: torch.Tensor       # whole article, or the tokenized custom text
    donor: tuple[int, int]     # (validation/test article, start) of the unrelated prefix P'
    donor_split: str

    @property
    def history(self):
        return self.tokens[:self.target]

    @property
    def target_id(self):
        return int(self.tokens[self.target])


def policy_for(name):
    return POLICIES.get(name, PositionPolicy())


def study_donor(docs, article, target):
    """Return (donor article, start) chosen by ``perturb_prefix`` for one target.

    ``perturb_prefix`` reseeds its generator from the article and target index,
    so the donor of one target does not depend on the rest of its batch. This
    replays the same calls; ``Engine.condition_input`` checks the result
    against ``perturb_prefix`` itself whenever the full 512-token window exists.
    """
    rng = Random(57)
    positions = list(range(0, PREFIX, 32))
    rng.seed(f"{article}:{target}:old-prefix")
    rng.shuffle(positions)
    donors = [a for a, doc in enumerate(docs) if a != article and len(doc) >= PREFIX]
    index = rng.choice(donors)
    return index, rng.randrange(len(docs[index]) - PREFIX + 1)


def custom_donor(docs, digest):
    rng = Random(f"custom:{digest}:old-prefix")
    donors = [a for a, doc in enumerate(docs) if len(doc) >= PREFIX]
    index = rng.choice(donors)
    return index, rng.randrange(len(docs[index]) - PREFIX + 1)


class Engine:
    def __init__(self, corpus=CORPUS, checkpoints=CHECKPOINTS, device="cpu", measurements=MEASUREMENTS):
        corpus = Path(corpus)
        if not corpus.exists():
            raise FileNotFoundError(f"Prepared corpus not found: {corpus}")
        if sha256_file(corpus) != DIGEST:
            raise ValueError(f"{corpus} does not match the study corpus {DIGEST[:12]}")
        data = load_corpus(corpus)
        self.docs = data["splits"]
        self.tokenizer = Tokenizer.from_str(data["tokenizer"])
        self.vocab = [self.tokenizer.decode([i]) for i in range(self.tokenizer.get_vocab_size())]
        self.device = torch.device(device)
        self.checkpoint_dir = Path(checkpoints)
        self.expected = json.loads(Path(measurements).read_text(encoding="utf8"))["checkpoints"]
        self.titles = {s: [self._title(doc) for doc in self.docs[s]] for s in SPLITS}
        self.panels = {s: panel_for(self.docs[s], s)[0] for s in SPLITS}
        self.panel_sets = {s: set(p) for s, p in self.panels.items()}
        self._models = {}
        self._state = {f"{s}/{m}": "available" if self._path(s, m).exists() else "missing"
                       for s in SEEDS for m in METHODS}
        self._errors = {}
        self._load_locks = {key: threading.Lock() for key in self._state}
        self._infer = threading.Lock()
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()

    # ----------------------------------------------------------------- models
    def _path(self, seed, method):
        return self.checkpoint_dir / f"{seed}-{method}.pt"

    def status(self):
        return {
            "live": True,
            "device": str(self.device),
            "torch": torch.__version__,
            "checkpoint_dir": str(self.checkpoint_dir),
            "checkpoints": dict(self._state),
            "errors": dict(self._errors),
            "ready": sum(v == "ready" for v in self._state.values()),
            "total": len(self._state),
        }

    def model(self, seed, method):
        key = f"{seed}/{method}"
        if key not in self._state:
            raise SampleError(f"Unknown checkpoint {key}")
        with self._load_locks[key]:
            if key in self._models:
                return self._models[key]
            path = self._path(seed, method)
            if not path.exists():
                self._state[key] = "missing"
                raise MissingCheckpoint(f"{path.name} is not in {self.checkpoint_dir}")
            try:
                self._state[key] = "verifying"
                digest = sha256_file(path)
                if digest != self.expected[key]:
                    raise MissingCheckpoint(f"{path.name} has SHA-256 {digest[:12]}, expected "
                                            f"{self.expected[key][:12]} from docs/measurements.json")
                self._state[key] = "loading"
                model, checkpoint = checkpoint_model(path, DIGEST, self.device)
                if (checkpoint["seed"], checkpoint["step"], model.config.method) != (seed, CFG.updates, method):
                    raise MissingCheckpoint(f"{path.name} does not hold the final {method} model of seed {seed}")
                del checkpoint
            except Exception as error:
                self._state[key] = "failed"
                self._errors[key] = str(error)
                raise
            self._models[key] = model
            self._state[key] = "ready"
            return model

    def preload(self):
        for seed in SEEDS:
            for method in ("rope", "sinusoidal", "learned_absolute"):
                try:
                    self.model(seed, method)
                except Exception:  # recorded in status(); requests report it too
                    pass

    # ---------------------------------------------------------------- samples
    def _title(self, doc):
        head = self.tokenizer.decode(doc[:48].tolist()).split("\n", 1)[0]
        return head.strip().strip("=").strip() or "Untitled"

    def articles(self, split):
        if split not in SPLITS:
            raise SampleError("Split must be validation or test")
        by_article = {}
        for article, target in self.panels[split]:
            by_article.setdefault(article, []).append(target)
        return [{"id": a, "title": self.titles[split][a], "tokens": len(doc), "panel": by_article.get(a, [])}
                for a, doc in enumerate(self.docs[split])]

    def sample(self, spec):
        if not isinstance(spec, dict):
            raise SampleError("Sample must be an object")
        kind = spec.get("kind", "wikitext")
        if kind == "wikitext":
            split = spec.get("split")
            if split not in SPLITS:
                raise SampleError("Split must be validation or test")
            docs = self.docs[split]
            article, target = spec.get("article"), spec.get("target")
            if not isinstance(article, int) or not 0 <= article < len(docs):
                raise SampleError(f"Article must be an integer from 0 to {len(docs) - 1}")
            tokens = docs[article]
            if not isinstance(target, int) or not 1 <= target < len(tokens):
                raise SampleError(f"Target must be an integer from 1 to {len(tokens) - 1}")
            return Sample(f"{split}:{article}:{target}", kind, split, article, target, tokens,
                          study_donor(docs, article, target), split)
        if kind == "custom":
            text = spec.get("text")
            if not isinstance(text, str) or not text.strip():
                raise SampleError("Enter some text first")
            if len(text) > MAX_TEXT:
                raise SampleError(f"Text is limited to {MAX_TEXT:,} characters")
            ids = self.tokenizer.encode(text.rstrip(), add_special_tokens=False).ids
            if len(ids) < 2:
                raise SampleError("The text needs at least two tokens")
            if len(ids) > MAX_TOKENS:
                raise SampleError(f"The text has {len(ids):,} tokens; the limit is {MAX_TOKENS:,}")
            target = spec.get("target")
            target = len(ids) - 1 if target is None else target
            if not isinstance(target, int) or not 1 <= target < len(ids):
                raise SampleError(f"Target must be a token index from 1 to {len(ids) - 1}")
            digest = hashlib.sha256(text.rstrip().encode("utf8")).hexdigest()[:16]
            return Sample(f"custom:{digest}:{target}", kind, "custom", None, target,
                          torch.tensor(ids, dtype=torch.int32), custom_donor(self.docs["validation"], digest),
                          "validation")
        raise SampleError("Sample kind must be wikitext or custom")

    def _pieces(self, ids):
        return [[int(i), self.vocab[int(i)]] for i in ids]

    def describe(self, sample):
        history = sample.history
        window = history[-LENGTHS[-1]:]
        donor_article, start = sample.donor
        donor_doc = self.docs[sample.donor_split][donor_article]
        info = {
            "key": sample.key, "kind": sample.kind, "split": sample.split, "article": sample.article,
            "target": sample.target, "history": len(history), "length": len(sample.tokens),
            "target_token": [sample.target_id, self.vocab[sample.target_id]],
            "window": self._pieces(window), "window_start": sample.target - len(window),
            "donor": {"split": sample.donor_split, "article": donor_article,
                      "title": self.titles[sample.donor_split][donor_article], "start": start,
                      "tokens": self._pieces(donor_doc[start:start + PREFIX])},
        }
        if sample.kind == "wikitext":
            info["title"] = self.titles[sample.split][sample.article]
            info["in_panel"] = (sample.article, sample.target) in self.panel_sets[sample.split]
        else:
            info["title"] = "Your text"
            info["in_panel"] = False
            info["tokens"] = self._pieces(sample.tokens)
        return info

    # ------------------------------------------------------------ conditions
    def condition_input(self, sample, condition):
        """Return (tokens, offset) for one condition, or a reason it is unavailable."""
        history = sample.history
        have = len(history)
        if condition in MATCHED:
            need = int(condition)
            return (history[-need:], 0) if have >= need else self._short(need, have)
        if have < SUFFIX:
            return self._short(SUFFIX, have)
        suffix = history[-SUFFIX:]
        if condition == "B":
            return suffix, PREFIX
        if condition != "D":
            raise SampleError(f"Unknown condition {condition}")
        article, start = sample.donor
        prefix = self.docs[sample.donor_split][article][start:start + PREFIX]
        tokens = torch.cat((prefix.to(suffix.dtype), suffix))
        if sample.kind == "wikitext" and have >= LENGTHS[-1]:
            window = history[-LENGTHS[-1]:].long()[None]
            _, replaced = perturb_prefix(window, self.docs[sample.split], [(sample.article, sample.target)], PREFIX)
            if not torch.equal(replaced[0], tokens.long()):
                raise RuntimeError("Condition D differs from final_eval's unrelated prefix")
        return tokens, 0

    @staticmethod
    def _short(need, have):
        return {"status": "unavailable", "reason": f"needs {need} tokens of history; this sample has {have}"}

    # --------------------------------------------------------------- scoring
    @torch.inference_mode()
    def _log_probs(self, model, tokens, policy, offset):
        x = tokens.to(self.device, torch.long)[None]
        logits = model(x, policy=policy, offset=offset, final_only=True)
        return logits.float().log_softmax(-1)[0].cpu()

    def _cell(self, rows, target, seeds, k):
        stack = torch.stack(rows).double()
        mean = stack.mean(0)
        nll = -float(mean[target])
        top = torch.topk(mean, k)
        cell = {"status": "ok", "nll": nll, "p": math.exp(-nll),
                "rank": int((mean > mean[target]).sum()) + 1,
                "top": [[int(i), self.vocab[int(i)], math.exp(float(v))]
                        for v, i in zip(top.values, top.indices)]}
        if len(seeds) > 1:
            cell["seeds"] = {str(s): -float(row[target]) for s, row in zip(seeds, stack)}
        return cell

    def score(self, sample, family, seed="all", conditions=CONDITIONS, k=10):
        """Score one sample with every policy of one trained model family.

        ``seed="all"`` averages the target NLL over the three paired seeds, as the
        report does, and ranks candidate tokens by their mean log-probability
        (a geometric mean over seeds, like the report's p_256 and p_512).
        """
        if family not in FAMILIES:
            raise SampleError(f"Model family must be one of {', '.join(FAMILIES)}")
        if seed != "all" and seed not in SEEDS:
            raise SampleError("Seed must be 17, 29, 43 or all")
        conditions = tuple(conditions)
        if not conditions or len(set(conditions)) != len(conditions) or not set(conditions) <= set(CONDITIONS):
            raise SampleError(f"Conditions must be distinct values from {', '.join(CONDITIONS)}")
        if not 1 <= k <= 50:
            raise SampleError("Top-k must be between 1 and 50")
        cache_key = (sample.key, family, seed, conditions, k)
        with self._cache_lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return {**self._cache[cache_key], "cached": True}
        seeds = SEEDS if seed == "all" else (seed,)
        started = time.perf_counter()
        inputs = {c: self.condition_input(sample, c) for c in conditions}
        rows = {name: {c: [] for c in conditions} for name in FAMILIES[family]}
        result = {name: {} for name in FAMILIES[family]}
        passes = 0
        for s in seeds:
            model = self.model(s, family)
            for name in FAMILIES[family]:
                policy = policy_for(name)
                for condition, value in inputs.items():
                    if isinstance(value, dict):
                        result[name][condition] = value
                        continue
                    tokens, offset = value
                    if not model.supports(len(tokens), policy, offset):
                        result[name][condition] = {
                            "status": "unsupported",
                            "reason": f"positions {offset}–{offset + len(tokens) - 1} exceed the learned "
                                      f"table, which has rows only for 0–{CONTEXT - 1}"}
                        continue
                    with self._infer:
                        rows[name][condition].append(self._log_probs(model, tokens, policy, offset))
                    passes += 1
        for name, by_condition in rows.items():
            for condition, values in by_condition.items():
                if values:
                    result[name][condition] = self._cell(values, sample.target_id, seeds, k)
        response = {"sample": sample.key, "family": family, "seed": seed, "seeds": list(seeds),
                    "conditions": list(conditions), "target": sample.target_id, "policies": result,
                    "passes": passes,
                    "elapsed_ms": round(1000 * (time.perf_counter() - started)), "device": str(self.device)}
        with self._cache_lock:
            self._cache[cache_key] = response
            while len(self._cache) > 96:
                self._cache.popitem(last=False)
        return response
