import hashlib
import math
from dataclasses import asdict
from itertools import islice

import torch
from torch.nn import functional as F

from .data import IGNORE_INDEX, batch_blocks, block_indices, load_corpus, sha256_file, target_panel
from .model import Decoder, ModelConfig, PositionPolicy, frozen_tail


def chunks(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def metrics(losses):
    if not losses:
        raise ValueError("Cannot report perplexity for zero targets")
    nll = math.fsum(losses) / len(losses)
    return {"targets": len(losses), "mean_nll": nll, "perplexity": math.exp(nll)}


@torch.inference_mode()
def score_matched(model, docs, panel, context, batch_size, policy=PositionPolicy()):
    device = model.embedding.weight.device
    scores = []
    for batch in chunks(panel, batch_size):
        inputs = torch.stack([docs[a][t - context:t] for a, t in batch]).to(device, torch.long)
        targets = torch.tensor([int(docs[a][t]) for a, t in batch], device=device)
        logits = model(inputs, policy=policy, final_only=True)
        scores.extend(F.cross_entropy(logits.float(), targets, reduction="none").cpu().tolist())
    return scores


def evaluation_windows(docs, context, protocol, stride=64):
    if protocol == "blocks":
        for article, start, end in block_indices(docs, context):
            yield article, start, end, start + 1
    elif protocol == "sliding":
        for article, doc in enumerate(docs):
            last = len(doc) - 1
            first = 1
            end = min(context, last)
            while first <= last:
                yield article, max(0, end - context), end, first
                first, end = end + 1, min(last, end + min(stride, context))
    else:
        raise ValueError(f"Unknown window protocol: {protocol}")


@torch.inference_mode()
def score_windows(model, docs, context, batch_size, pad_id, protocol, policy):
    device = model.embedding.weight.device
    sums = torch.zeros(context, dtype=torch.float64)
    counts = torch.zeros(context, dtype=torch.long)
    for batch in chunks(evaluation_windows(docs, context, protocol), batch_size):
        inputs, labels = batch_blocks(docs, [ref[:3] for ref in batch], pad_id)
        for row, (_, start, _, first) in enumerate(batch):
            labels[row, :first - start - 1] = IGNORE_INDEX
        logits = model(inputs.to(device), policy=policy)
        losses = F.cross_entropy(logits.float().transpose(1, 2), labels.to(device), reduction="none")
        width = inputs.shape[1]
        sums[:width] += losses.double().sum(dim=0).cpu()
        counts[:width] += labels.ne(IGNORE_INDEX).sum(dim=0)
    expected = sum(max(0, len(doc) - 1) for doc in docs)
    if int(counts.sum()) != expected or expected == 0:
        raise ValueError(f"Expected {expected} targets, got {int(counts.sum())}")
    nll = float(sums.sum() / expected)
    result = {"targets": expected, "mean_nll": nll, "perplexity": math.exp(nll)}
    if protocol == "blocks":
        result["query_positions"] = [
            {"query_index": index, "targets": int(count), "mean_nll": float(total / count)}
            for index, (total, count) in enumerate(zip(sums, counts)) if count
        ]
        boundary = model.config.train_context
        groups = {}
        for name, start, end in (("within_training_ids", 0, boundary),
                                 ("beyond_training_ids", boundary, context)):
            n = int(counts[start:end].sum())
            if n:
                loss = float(sums[start:end].sum() / n)
                groups[name] = {"targets": n, "mean_nll": loss, "perplexity": math.exp(loss)}
        result["training_boundary_groups"] = groups
    return result


def checkpoint_model(path, corpus_digest, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["corpus_sha256"] != corpus_digest:
        raise ValueError("Checkpoint and tokenized corpus have different hashes")
    config = ModelConfig.from_checkpoint(checkpoint["model_config"])
    model = Decoder(config, checkpoint["seed"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


def policies_for(model, extent, tail_draws, seed, *, rope_factors=(2.0,), ntk=False, yarn=False):
    yield PositionPolicy(), {}
    if model.config.method == "learned_absolute":
        yield PositionPolicy("learned_interpolation", extent=extent), {"extent": extent}
        tail_extent = max(2048, extent)
        for draw in range(tail_draws):
            tail_seed = seed + 2_000_003 + draw
            tail = frozen_tail(model.config, tail_seed, tail_extent)
            digest = hashlib.sha256(tail.numpy().tobytes()).hexdigest()
            yield PositionPolicy("learned_frozen_tail", tail=tail.to(model.embedding.weight.device)), {
                "extent": tail_extent, "tail_seed": tail_seed, "tail_sha256": digest,
            }
    elif model.config.method == "rope":
        for factor in rope_factors:
            yield PositionPolicy("rope_pi", factor=factor), {"factor": factor}
            if ntk:
                yield PositionPolicy("rope_ntk", factor=factor), {"factor": factor}
            if yarn and model.config.rotary_fraction == 1:
                yield PositionPolicy("rope_yarn", factor=factor), {"factor": factor}


def evaluate(corpus_path, checkpoints, *, split, contexts, protocol, batch_size, device,
             tail_draws, limit, allow_ablations=False, rope_factors=(), ntk=False, yarn=False,
             article_limit=None, native_only=False):
    if tail_draws < 0 or len(contexts) != len(set(contexts)):
        raise ValueError("Require nonnegative tail draws and distinct evaluation lengths")
    if protocol != "matched" and limit is not None:
        raise ValueError("A target limit is only supported for matched panels")
    corpus = load_corpus(corpus_path)
    corpus_digest = sha256_file(corpus_path)
    docs = corpus["splits"][split]
    if article_limit is not None and protocol == "matched":
        raise ValueError("An article limit is only supported for block and sliding evaluation")
    article_ids = list(range(len(docs)))
    if article_limit is not None:
        article_ids.sort(key=lambda a: hashlib.sha256(f"{split}:window-articles:{a}:57".encode()).digest())
        article_ids = sorted(article_ids[:article_limit])
        docs = [docs[a] for a in article_ids]
    extent = max(contexts)
    panel = target_panel(docs, split, extent, limit=limit) if protocol == "matched" else None
    results = []
    reference = None
    reference_context = None
    seeds = {}
    for path in checkpoints:
        model, checkpoint = checkpoint_model(path, corpus_digest, device)
        config = asdict(model.config)
        fields = {"method"}
        training = {"position_gap": 0, "order_context": None, **checkpoint["training"]}
        if allow_ablations:
            fields.update(("base", "rotary_fraction", "rotary_grid", "train_context"))
        backbone = {name: value for name, value in config.items() if name not in fields}
        paired_training = {key: value for key, value in training.items()
                           if not (allow_ablations and key == "position_gap")}
        comparison = (backbone, checkpoint["step"], paired_training)
        if reference is None:
            reference = comparison
            reference_context = model.config.train_context
        elif comparison != reference:
            raise ValueError("Compare checkpoints with identical backbones, training settings and steps")
        if reference_context != model.config.train_context and not training["order_context"]:
            raise ValueError("Different training lengths require a shared explicit --order-context")
        seed = checkpoint["seed"]
        if seeds.setdefault(seed, checkpoint["shared_init_sha256"]) != checkpoint["shared_init_sha256"]:
            raise ValueError(f"Shared initialization differs within seed {seed}")
        train_context = model.config.train_context
        policies = ((PositionPolicy(), {}),) if native_only else policies_for(
            model, max(extent, train_context), tail_draws, checkpoint["seed"],
            rope_factors=rope_factors, ntk=ntk, yarn=yarn,
        )
        native_cache = {}
        for policy, options in policies:
            primary_nll = None
            policy_rows = []
            for context in contexts:
                row = {"checkpoint": str(path), "seed": checkpoint["seed"], "step": checkpoint["step"],
                       "method": model.config.method, "policy": policy.name, "policy_settings": options,
                       "context": context, "train_context": train_context,
                       "context_ratio": context / train_context, "model_config": config,
                       "position_gap": training["position_gap"],
                       "training_targets": checkpoint["step"] * training["targets_per_update"]}
                if not model.supports(context, policy):
                    row.update(status="unsupported", reason="position index outside native learned table",
                               mean_nll=None, perplexity=None, targets=0)
                else:
                    identical = (
                        policy.name == "learned_frozen_tail" and context <= train_context
                    ) or (policy.name == "learned_interpolation" and policy.extent == train_context)
                    if identical:
                        scores = native_cache[context]
                    elif panel is not None:
                        losses = score_matched(model, docs, panel, context, batch_size, policy)
                        scores = {**metrics(losses), "target_nll": losses}
                    else:
                        scores = score_windows(
                            model, docs, context, batch_size, corpus["metadata"]["pad_id"], protocol, policy
                        )
                    if policy.name == "native":
                        native_cache[context] = scores
                    row.update(status="ok", **scores)
                if context == train_context:
                    primary_nll = row["mean_nll"]
                policy_rows.append(row)
            for row in policy_rows:
                if panel is not None and primary_nll is not None and row["mean_nll"] is not None:
                    row["delta_nll_vs_train_context"] = row["mean_nll"] - primary_nll
                    row["percent_ppl_change"] = 100 * math.expm1(row["delta_nll_vs_train_context"])
            results.extend(policy_rows)
    return {
        "protocol": protocol, "split": split, "contexts": contexts,
        "corpus_sha256": corpus_digest, "device": str(device), "eval_dtype": "float32",
        "article_count": len({a for a, _ in panel}) if panel is not None else len(docs),
        "window_article_ids": article_ids if panel is None else None,
        "target_panel": None if panel is None else [
            {"article": a, "target_index": t, "target_id": int(docs[a][t])} for a, t in panel
        ],
        "results": results,
    }
