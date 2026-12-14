import hashlib
import math
import random
from dataclasses import asdict

import torch
from torch.nn import functional as F

from .data import save_json, save_torch
from .evaluate import chunks, policies_for
from .model import Decoder, ModelConfig, PositionPolicy
from .train import TrainConfig, initial_hash, learning_rate, make_optimizer


KEYS = range(8)
VALUES = range(8, 72)
FILLERS = range(72, 88)
QUERY = 88
VOCAB = 89
TRAIN_MAX = 128
PARTITIONS = {"train": range(8), "validation": range(8, 9), "test": range(9, 10)}


def mapping_partition(mapping):
    return int.from_bytes(hashlib.sha256(bytes(mapping)).digest()[:4], "big") % 10


def draw_mapping(rng, split, seen):
    while True:
        mapping = tuple(rng.sample(VALUES, len(KEYS)))
        if mapping_partition(mapping) in PARTITIONS[split] and mapping not in seen:
            seen.add(mapping)
            return mapping


def episode(mapping, query, length, lag, rng):
    """Construct one query at the final slot with its associated value lag slots back."""
    start = length - lag - 2
    if length < 18 or not 2 <= lag <= length - 2:
        raise ValueError("No room for the requested key/value pair")
    tokens = rng.choices(FILLERS, k=length)
    tokens[-2:] = [QUERY, query]
    # Tile disjoint pair slots to either side, preserving the chosen location.
    slots = list(range(rng.randrange(2), start - 1, 2))
    slots += list(range(start + 2 + rng.randrange(2), length - 3, 2))
    others = [key for key in KEYS if key != query]
    for slot, key in zip(rng.sample(slots, len(others)), others):
        tokens[slot:slot + 2] = [key, mapping[key]]
    tokens[start:start + 2] = [query, mapping[query]]
    return tokens


def oracle(tokens):
    query = tokens[-1]
    return next(tokens[i + 1] for i, token in enumerate(tokens[:-2]) if token == query)


def evaluation_rows(split, episodes, length, lag):
    rng = random.Random(f"synthetic-v1:{split}")
    seen = set()
    base = next(n for n in (128, 256, 512) if n >= lag + 2)
    for index in range(episodes):
        mapping = draw_mapping(rng, split, seen)
        query = index % len(KEYS)
        rng_layout = random.Random(f"{split}:{index}:{lag}")
        tokens = episode(mapping, query, base, lag, rng_layout)
        tokens = rng_layout.choices(FILLERS, k=length - base) + tokens
        original = mapping[query]
        swapped = mapping[(query + 1) % len(KEYS)]
        counterfactual = [swapped if t == original else original if t == swapped else t for t in tokens]
        if oracle(tokens) != original or oracle(counterfactual) != swapped:
            raise AssertionError("Synthetic oracle disagrees with generated labels")
        yield tokens, original, counterfactual, swapped


def wilson(successes, count):
    rate = successes / count
    denom = 1 + 1.96 ** 2 / count
    center = (rate + 1.96 ** 2 / (2 * count)) / denom
    radius = 1.96 * math.sqrt(rate * (1 - rate) / count + 1.96 ** 2 / (4 * count ** 2)) / denom
    return [max(0, center - radius), min(1, center + radius)]


@torch.inference_mode()
def recall_scores(model, policy, rows, batch_size):
    device = model.embedding.weight.device
    correct = paired = total = 0
    logodds = 0.0
    for batch in chunks(rows, batch_size):
        tokens, answers, swaps, changed = zip(*batch)
        answers = torch.tensor(answers, device=device)
        changed = torch.tensor(changed, device=device)
        original = value_logits(model(torch.tensor(tokens, device=device), policy=policy, final_only=True))
        counter = value_logits(model(torch.tensor(swaps, device=device), policy=policy, final_only=True))
        answers, changed = answers - VALUES.start, changed - VALUES.start
        hits = original.argmax(-1).eq(answers)
        both = hits & counter.argmax(-1).eq(changed)
        correct += int(hits.sum())
        paired += int(both.sum())
        row = torch.arange(len(batch), device=device)
        logodds += float((counter[row, changed] - counter[row, answers] -
                         original[row, changed] + original[row, answers]).sum())
        total += len(batch)
    return {"episodes": total, "accuracy": correct / total, "accuracy_wilson95": wilson(correct, total),
            "swap_pair_accuracy": paired / total, "swap_pair_wilson95": wilson(paired, total),
            "mean_swap_logodds_change": logodds / total, "oracle_accuracy": 1.0}


def value_logits(logits):
    return logits[:, VALUES.start:VALUES.stop]


def run_recall(output, methods, seeds, *, steps, batch_size, examples, device, ntk, gate,
               evaluate_below_gate=False, yarn=False, model_options=None):
    if not 0 <= gate <= 1:
        raise ValueError("Recall gate must be in [0, 1]")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} already contains files")
    results = []
    for seed in seeds:
        for method in methods:
            config = ModelConfig(method, vocab_size=VOCAB, train_context=TRAIN_MAX,
                                 layers=2, width=128, heads=4, **(model_options or {}))
            model = Decoder(config, seed).to(device)
            shared = initial_hash(model)
            opts = TrainConfig(updates=steps, warmup=min(32, steps // 8), peak_lr=1e-3)
            optimizer = make_optimizer(model, opts.peak_lr)
            rng = random.Random(f"synthetic-v1:train:{seed}")
            torch.manual_seed(seed)
            seen = set()
            consumed = 0
            for step in range(1, steps + 1):
                length = rng.randint(64, TRAIN_MAX)
                tokens, answers = [], []
                for _ in range(batch_size):
                    mapping = draw_mapping(rng, "train", seen)
                    query = rng.choice(KEYS)
                    tokens.append(episode(mapping, query, length, rng.randint(2, length - 2), rng))
                    answers.append(mapping[query])
                model.train()
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(step, opts)
                logits = model(torch.tensor(tokens, device=device), final_only=True)
                loss = F.cross_entropy(value_logits(logits), torch.tensor(answers, device=device) - VALUES.start)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                consumed += length * batch_size
            model.eval()
            run = {"method": method, "seed": seed, "steps": steps, "train_episodes": steps * batch_size,
                   "input_tokens": consumed, "shared_init_sha256": shared, "model_config": asdict(config),
                   "validation": [], "grid": []}
            for lag in (8, 32, 64, 96):
                row = recall_scores(model, PositionPolicy(), evaluation_rows("validation", examples, 128, lag),
                                    batch_size)
                run["validation"].append({"context": 128, "lag": lag, **row})
            mean = sum(row["accuracy"] for row in run["validation"]) / len(run["validation"])
            run["gate_accuracy"] = mean
            run["gate_passed"] = mean >= gate
            run["grid_below_gate"] = evaluate_below_gate and not run["gate_passed"]
            policies = policies_for(model, 512, 1, seed, rope_factors=(2.0, 4.0), ntk=ntk, yarn=yarn)
            for policy, options in policies if run["gate_passed"] or evaluate_below_gate else ():
                for context in (128, 256, 512):
                    lags = (8, 32, 64, 96, 160, 224, 384, 448)
                    for lag in (d for d in lags if d <= context - 2):
                        row = {"policy": policy.name, "policy_settings": options,
                               "context": context, "lag": lag}
                        if model.supports(context, policy):
                            row.update(status="ok", **recall_scores(
                                model, policy, evaluation_rows("test", examples, context, lag), batch_size
                            ))
                        else:
                            row["status"] = "unsupported"
                        run["grid"].append(row)
            save_torch(output / f"{method}-seed{seed}.pt", {
                "model": model.state_dict(), "model_config": asdict(config), "run": run,
            })
            results.append(run)
            print(f"{method} seed={seed} recall validation accuracy={mean:.3%} gate={mean >= gate}", flush=True)
    report = {"device": str(device), "evaluation_episodes_per_cell": examples,
              "train_batch_size": batch_size, "gate": gate, "full_vocab_size": VOCAB,
              "answer_candidates": len(VALUES),
              "value_only_chance": 1 / len(VALUES), "observed_value_chance": 1 / len(KEYS),
              "results": results}
    save_json(output / "recall.json", report)
    return report
