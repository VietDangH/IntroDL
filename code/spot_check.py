"""Rescore a subset of the frozen test panel with the canonical scorer and compare it with saved rows.

Usage: python spot_check.py CHECKPOINTS HELDOUT [--every 34] [--blocks all | SEED/NAME/CONTEXT ...]

CHECKPOINTS holds the selected {seed}-{arm}.pt files and HELDOUT the saved
{seed}-{name}-{kind}-{context}.json.gz rows of the published held-out evaluation.
--every 34 scores 48 of the 1,626 targets, which takes minutes on CPU. On a GPU,
--every 1 --blocks all rescores every published held-out row.
"""
import argparse
import gzip
import json
import math
from pathlib import Path

import torch

from final_eval import OWNER, POLICIES, expected, fingerprint, panel_for
from reproduction.data import load_corpus, sha256_file
from reproduction.evaluate import checkpoint_model, score_matched, score_windows
from reproduction.model import PositionPolicy
from study import CORPUS, DIGEST, SEEDS

torch.set_grad_enabled(False)


def saved(folder, key):
    with gzip.open(folder / ("%s-%s-%s-%s.json.gz" % key), "rt", encoding="utf8") as f:
        row = json.load(f)
    assert row["key"] == list(key) and row["checksum"] == fingerprint(row["value"]), key
    return row["value"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", type=Path)
    p.add_argument("heldout", type=Path)
    p.add_argument("--every", type=int, default=34)
    p.add_argument("--blocks", nargs="*", default=[])
    a = p.parse_args()
    assert sha256_file(CORPUS) == DIGEST
    corpus = load_corpus(CORPUS)
    docs = corpus["splits"]["test"]
    panel, _ = panel_for(docs, "test")
    pick = list(range(0, len(panel), a.every))
    subset = [panel[i] for i in pick]
    print(f"{len(subset)} of {len(panel)} test targets from {len({x for x, _ in subset})} articles", flush=True)
    keys = sorted(expected("test"))
    if a.blocks == ["all"]:
        a.blocks = ["%s/%s/%s" % (s, n, c) for s, n, k, c in keys if k == "blocks"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    worst = 0.0
    for seed in SEEDS:
        for arm in ("sinusoidal", "learned_absolute", "rope"):
            model, ck = checkpoint_model(a.checkpoints / f"{seed}-{arm}.pt", DIGEST, device)
            for key in keys:
                s, name, kind, c = key
                if s != seed or OWNER[name] != arm or kind != "matched":
                    continue
                new = score_matched(model, docs, subset, c, 8, POLICIES.get(name, PositionPolicy()))
                old = [saved(a.heldout, key)[i] for i in pick]
                diff = max(abs(x - y) for x, y in zip(new, old, strict=True))
                worst = max(worst, diff)
                print(f"{seed} {name:16s} {c:3d} max |dNLL| {diff:.2e}", flush=True)
            for spec in a.blocks:
                s, name, c = spec.split("/")
                if int(s) != seed or OWNER[name] != arm:
                    continue
                key = (seed, name, "blocks", int(c))
                new = score_windows(model, docs, int(c), 8, corpus["metadata"]["pad_id"], "blocks",
                                    POLICIES.get(name, PositionPolicy()))
                old = saved(a.heldout, key)
                assert new["targets"] == old["targets"]
                print(f"{spec} blocks mean NLL {new['mean_nll']:.8f} saved {old['mean_nll']:.8f}", flush=True)
                worst = max(worst, abs(new["mean_nll"] - old["mean_nll"]))
    print(f"largest absolute difference {worst:.2e} nats", flush=True)
    assert worst < 1e-3 and math.isfinite(worst)


if __name__ == "__main__":
    main()
