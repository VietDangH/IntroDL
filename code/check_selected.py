"""Read-only compatibility check for the nine archived final checkpoint copies."""
import platform
import sys
from pathlib import Path
from statistics import fmean

import torch

from study import read, verify, CORPUS, DIGEST, SEEDS, METHODS, recipe, sha256_file
from reproduction.model import Decoder
from reproduction.data import load_corpus, target_panel
from reproduction.evaluate import checkpoint_model, score_matched
from reproduction.config import CFG, CONTEXT


def check(folder, published):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert sha256_file(CORPUS) == DIGEST
    snapshot = read(published)
    assert all(snapshot[k] == v for k, v in recipe().items() if k != "source")
    docs = load_corpus(CORPUS)["splits"]["validation"]
    panel = target_panel(docs, "validation", CONTEXT)
    assert len(panel) == 1785
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # The initialization hash depends on the platform's CPU normal_ kernel.
    exact_init = platform.system() == "Linux"
    if not exact_init:
        print("Initialization hashes are only comparable on Linux; checking stored pairing only", flush=True)
    for seed in SEEDS:
        pairing = None
        for arm in METHODS:
            key = f"{seed}/{arm}"
            path = folder / f"{seed}-{arm}.pt"
            info = verify(path, arm, seed, snapshot["checkpoints"][key], check_init=exact_init)
            model, ck = checkpoint_model(path, DIGEST, device)
            if arm == "learned_absolute":
                initial = Decoder(model.config, seed).absolute.detach().double()
                delta = ck["model"]["absolute"].double() - initial
                print("Position RMS, change RMS", initial.square().mean().sqrt().item(),
                      delta.square().mean().sqrt().item())
            trace = [r["digest"] for r in ck["sensitivity_order"]["steps"]]
            assert len(trace) == CFG.updates
            current = (info["init"], info["sampler"], trace)
            if pairing is None:
                pairing = current
            assert current == pairing
            score = fmean(score_matched(model, docs, panel, CONTEXT, CFG.microbatch))
            assert abs(score - snapshot["history"][key]["validation"][-1]) < 1e-5
            print(key, "validation NLL", score, flush=True)
            del model, ck


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "docs/measurements.json")
