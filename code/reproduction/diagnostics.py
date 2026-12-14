import math
import statistics
from dataclasses import asdict
from random import Random
from time import perf_counter

import torch

from .analysis import paired_interval
from .data import load_corpus, sha256_file, target_panel
from .evaluate import checkpoint_model, chunks, policies_for, score_matched


def inputs_for(docs, panel, context, device):
    tokens = torch.stack([docs[a][t - context:t] for a, t in panel])
    labels = torch.tensor([int(docs[a][t]) for a, t in panel], device=device)
    return tokens.to(device, torch.long), labels


def logit_changes(reference, changed, labels):
    old, new = reference.double().log_softmax(-1), changed.double().log_softmax(-1)
    index = labels[:, None]
    return {
        "max_logit_drift": float((reference - changed).abs().max()),
        "kl": ((old.exp() * (old - new)).sum(-1).clamp_min(0)).cpu().tolist(),
        "delta_nll": (old.gather(-1, index) - new.gather(-1, index)).flatten().cpu().tolist(),
        "top1_agreement": reference.argmax(-1).eq(changed.argmax(-1)).cpu().tolist(),
    }


def collect_changes(reference, changed, labels, output):
    batch = logit_changes(reference, changed, labels)
    output["max_logit_drift"] = max(output["max_logit_drift"], batch["max_logit_drift"])
    for field in ("kl", "delta_nll", "top1_agreement"):
        output[field].extend(batch[field])


def empty_changes():
    return {"max_logit_drift": 0.0, "kl": [], "delta_nll": [], "top1_agreement": []}


def finish_changes(output):
    for field in ("kl", "delta_nll", "top1_agreement"):
        output[f"mean_{field}"] = statistics.fmean(output[field])
    return output


def attention_summary(total, entropy, windows):
    length = total.size(-1)
    distances = torch.arange(length - 1, -1, -1, dtype=torch.float64)
    edges = (0, 1, 8, 32, 128, 256, length)
    rows = []
    weights = total / windows
    for layer, heads in enumerate(weights):
        for head, weights in enumerate(heads):
            bins = []
            for low, high in zip(edges, edges[1:]):
                if low >= length:
                    break
                high = min(high, length)
                mass = float(weights[(distances >= low) & (distances < high)].sum())
                bins.append({"min_distance": low, "max_distance": high - 1,
                             "eligible_keys": high - low, "mass": mass,
                             "mean_weight_per_key": mass / (high - low),
                             "uniform_mass": (high - low) / length})
            h = float(entropy[layer, head] / windows)
            rows.append({"layer": layer, "head": head, "entropy": h,
                         "normalized_entropy": h / math.log(length) if length > 1 else None,
                         "mean_distance": float((weights * distances).sum()), "bins": bins})
    return rows


def perturb_prefix(tokens, docs, batch, prefix_length, chunk_width=32):
    rng = Random(57)
    shuffled, replaced = tokens.clone(), tokens.clone()
    for row, (article, target) in enumerate(batch):
        positions = list(range(0, prefix_length, chunk_width))
        rng.seed(f"{article}:{target}:old-prefix")
        rng.shuffle(positions)
        if positions == list(range(0, prefix_length, chunk_width)) and len(positions) > 1:
            positions = positions[1:] + positions[:1]
        shuffled[row, :prefix_length] = torch.cat(
            [tokens[row, start:min(start + chunk_width, prefix_length)] for start in positions]
        )
        donors = [a for a, doc in enumerate(docs) if a != article and len(doc) >= prefix_length]
        if not donors:
            raise ValueError("The unrelated-prefix control needs two sufficiently long articles")
        donor = docs[rng.choice(donors)]
        start = rng.randrange(len(donor) - prefix_length + 1)
        replaced[row, :prefix_length] = donor[start:start + prefix_length].to(tokens.device)
    return shuffled, replaced


@torch.inference_mode()
def diagnose_model(model, docs, panel, long, batch_size, policy):
    training = model.config.train_context
    short = training
    offset_length = max(1, training // 2)
    edge_origin = training - offset_length
    offsets = sorted({0, training // 4, training // 2, training, 2 * training,
                      edge_origin, edge_origin + 1})
    shifts = {offset: empty_changes() for offset in offsets
              if model.supports(offset_length, policy, offset)}
    supported = model.supports(long, policy)
    aligned = {name: empty_changes() for name in (
        "shifted_minus_unshifted_suffix", "full_minus_aligned_suffix",
        "intact_minus_shuffled", "intact_minus_unrelated"
    )} if supported else None
    attention = {}
    score_components = {}
    parity = 0.0
    device = model.embedding.weight.device
    for batch in chunks(panel, batch_size):
        inputs, labels = inputs_for(docs, batch, long, device)
        cropped = inputs[:, -offset_length:]
        base = model(cropped, policy=policy, final_only=True)
        for offset, row in shifts.items():
            shifted = model(cropped, policy=policy, offset=offset, final_only=True)
            collect_changes(base, shifted, labels, row)
        if supported:
            suffix = inputs[:, -short:]
            origin = model(suffix, policy=policy, final_only=True)
            shifted = model(suffix, offset=long - short, policy=policy, final_only=True)
            intact = model(inputs, policy=policy, final_only=True)
            collect_changes(origin, shifted, labels, aligned["shifted_minus_unshifted_suffix"])
            collect_changes(shifted, intact, labels, aligned["full_minus_aligned_suffix"])
            shuffled, unrelated = perturb_prefix(inputs, docs, batch, long - short)
            collect_changes(model(shuffled, policy=policy, final_only=True), intact, labels,
                            aligned["intact_minus_shuffled"])
            collect_changes(model(unrelated, policy=policy, final_only=True), intact, labels,
                            aligned["intact_minus_unrelated"])
        for context in (short, long):
            if model.supports(context, policy):
                maps, components = [], []
                observed = model(inputs[:, -context:], policy=policy, final_only=True,
                                 attention=maps, components=components)
                ordinary = model(inputs[:, -context:], policy=policy, final_only=True)
                parity = max(parity, float((observed - ordinary).abs().max()))
                weights = torch.stack(maps).double()
                totals = weights.sum(dim=1).cpu()
                entropy = -(weights * weights.clamp_min(1e-30).log()).sum(dim=(1, 3)).cpu()
                old_total, old_entropy = attention.get(context, (0, 0))
                attention[context] = (totals + old_total, entropy + old_entropy)
                if components:
                    score_components[context] = score_components.get(context, 0) + torch.stack(components).cpu()
    boundary = {}
    for length in sorted({max(1, training - 16), training, training + 1, training + 16, training + 32}):
        if length <= long and model.supports(length, policy):
            boundary[length - 1] = score_matched(model, docs, panel, length, batch_size, policy)
    article_ids = [a for a, _ in panel]
    boundary_effect = None
    if training in boundary and training - 1 in boundary:
        values = [a - b for a, b in zip(boundary[training], boundary[training - 1], strict=True)]
        boundary_effect = paired_interval(values, article_ids)
    shift_effect = None
    if edge_origin in shifts and edge_origin + 1 in shifts:
        values = [a - b for a, b in zip(shifts[edge_origin + 1]["delta_nll"],
                                      shifts[edge_origin]["delta_nll"], strict=True)]
        shift_effect = paired_interval(values, article_ids)
    return {
        "offset_context": offset_length, "unsupported_offsets": sorted(set(offsets) - shifts.keys()),
        "offsets": {offset: finish_changes(row) for offset, row in shifts.items()},
        "paired_prefix_changes": None if aligned is None else {
            name: finish_changes(row) for name, row in aligned.items()
        },
        "matched_query_position_nll": boundary,
        "first_unseen_query_nll_change": boundary_effect,
        "first_unseen_id_only_nll_change": shift_effect,
        "attention_capture_max_logit_drift": parity,
        "attention_heads": {context: attention_summary(*values, len(panel))
                            for context, values in attention.items()},
        "score_component_rms": {context: {
            "rotated": (values[:, 0] / (len(panel) * context)).sqrt().tolist(),
            "unrotated": (values[:, 1] / (len(panel) * context)).sqrt().tolist(),
        } for context, values in score_components.items()},
    }


@torch.inference_mode()
def profile_model(model, docs, panel, contexts, repeats=20):
    device = model.embedding.weight.device
    sample = []
    for length in contexts:
        if not model.supports(length):
            continue
        inputs, _ = inputs_for(docs, panel[:1], length, device)
        for _ in range(5):
            model(inputs, final_only=True)
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(repeats):
            start = perf_counter()
            model(inputs, final_only=True)
            if cuda:
                torch.cuda.synchronize(device)
            durations.append((perf_counter() - start) * 1000)
        sample.append({"context": length, "batch": 1, "repeats": repeats,
                       "median_ms": statistics.median(durations),
                       "p95_ms": sorted(durations)[math.ceil(0.95 * repeats) - 1],
                       "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                       "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None})
    return sample


def diagnose(corpus_path, checkpoints, *, split, context, limit, batch_size, device, profile):
    corpus = load_corpus(corpus_path)
    digest = sha256_file(corpus_path)
    docs = corpus["splits"][split]
    panel = target_panel(docs, split, context, limit=limit)
    rows = []
    for path in checkpoints:
        model, checkpoint = checkpoint_model(path, digest, device)
        if context <= model.config.train_context:
            raise ValueError("The diagnostic context must exceed the model's training context")
        native_index = len(rows)
        for policy, config in policies_for(model, context, 1, checkpoint["seed"], rope_factors=()):
            result = diagnose_model(model, docs, panel, context, batch_size, policy)
            rows.append({"checkpoint": str(path), "seed": checkpoint["seed"], "step": checkpoint["step"],
                         "model_config": asdict(model.config),
                         "train_context": model.config.train_context,
                         "position_gap": checkpoint["training"].get("position_gap", 0),
                         "method": model.config.method, "policy": policy.name, "policy_settings": config,
                         **result})
        if profile:
            rows[native_index]["native_latency"] = profile_model(
                model, docs, panel, (model.config.train_context, context))
    return {"split": split, "context": context, "device": str(device), "dtype": "float32",
            "corpus_sha256": digest,
            "targets": [{"article": a, "target_index": t, "target_id": int(docs[a][t])} for a, t in panel],
            "results": rows}
