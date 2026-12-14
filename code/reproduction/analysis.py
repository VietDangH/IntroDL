import json
import math
import random
import statistics
from collections import defaultdict

from .data import load_corpus, sha256_file


def paired_interval(values, articles, samples=2_000):
    grouped = defaultdict(list)
    for article, value in zip(articles, values, strict=True):
        grouped[article].append(value)
    totals = [(sum(group), len(group)) for group in grouped.values()]
    mean = statistics.fmean(values)
    if len(totals) < 2:
        return {"mean": mean, "article_ci95": None, "articles": len(totals)}
    rng = random.Random(57)
    bootstrap = []
    for _ in range(samples):
        sample = rng.choices(totals, k=len(totals))
        bootstrap.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    bootstrap.sort()
    return {"mean": mean, "articles": len(totals), "article_ci95": [
        bootstrap[int((samples - 1) * 0.025)], bootstrap[int((samples - 1) * 0.975)],
    ]}


def variant(row):
    config = row.get("model_config", {})
    return (row["method"], row.get("train_context", 256), config.get("base", 10_000),
            config.get("rotary_fraction", 1), config.get("rotary_grid", "redistributed"),
            row.get("position_gap", 0))


def label_variant(key):
    method, train_context, base, fraction, grid, gap = key
    label = f"{method} T={train_context}"
    if method == "rope":
        label += f" b={base:g} r={fraction:g}"
        if grid == "fixed":
            label += " fixed-grid"
        if gap:
            label += f" gap={gap}"
    return label


def series_rows(data):
    series = defaultdict(lambda: defaultdict(list))
    for row in data["results"]:
        if row["status"] != "ok":
            continue
        options = tuple(sorted((k, v) for k, v in row["policy_settings"].items()
                               if k not in ("tail_seed", "tail_sha256")))
        series[variant(row), row["policy"], options][row["context"]].append(row)
    return series


def losses_by_seed(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["seed"]].append(row)
    if len({len(repeats) for repeats in grouped.values()}) > 1:
        raise ValueError("Different numbers of policy draws across training seeds")
    for seed, repeats in grouped.items():
        draws = [r["policy_settings"].get("tail_seed") for r in repeats]
        if len(draws) != len(set(draws)):
            raise ValueError(f"Duplicate checkpoint or frozen-tail draw under seed {seed}")
    return {seed: [statistics.fmean(values) for values in zip(
        *(row["target_nll"] for row in reports), strict=True
    )] for seed, reports in grouped.items()}


def paired_contrast(new, old, articles, samples):
    if not new or new.keys() != old.keys():
        raise ValueError("Paired comparison requires identical nonempty training seed sets")
    seeds = sorted(new)
    differences = {seed: [a - b for a, b in zip(new[seed], old[seed], strict=True)] for seed in seeds}
    seed_means = {seed: statistics.fmean(values) for seed, values in differences.items()}
    per_target = [statistics.fmean(values) for values in zip(*differences.values(), strict=True)]
    return {
        **paired_interval(per_target, articles, samples),
        "seed_means": seed_means, "percent_ppl_change": 100 * math.expm1(statistics.fmean(per_target)),
        "seed_sd": statistics.stdev(seed_means.values()) if len(seeds) > 1 else None,
    }


def qualitative_cases(data, series, corpus):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(corpus["tokenizer"])
    docs = corpus["splits"][data["split"]]
    cases = []
    for (key, policy, options), rows in series.items():
        if policy != "native" or key[1] not in rows or 2 * key[1] not in rows:
            continue
        short, long = losses_by_seed(rows[key[1]]), losses_by_seed(rows[2 * key[1]])
        if not short or short.keys() != long.keys():
            raise ValueError("Incomplete seed pairing in qualitative analysis")
        seeds = sorted(short)
        diffs = [statistics.fmean(long[seed][i] - short[seed][i] for seed in seeds)
                 for i in range(len(data["target_panel"]))]
        ranked = sorted(range(len(diffs)), key=diffs.__getitem__)
        for name, i in (("lowest_delta", ranked[0]), ("median_delta", ranked[len(ranked) // 2]),
                        ("highest_delta", ranked[-1])):
            target = data["target_panel"][i]
            article, t = target["article"], target["target_index"]
            cases.append({"variant": label_variant(key), "selection": name, **target,
                          "delta_nll": diffs[i], "target_text": tokenizer.decode([target["target_id"]]),
                          "recent_prefix": tokenizer.decode(docs[article][t - 48:t].tolist()),
                          "old_prefix_excerpt": tokenizer.decode(
                              docs[article][t - key[1] - 48:t - key[1]].tolist())})
    return cases


def summarize(data, samples, corpus_path=None):
    if data["protocol"] != "matched" or not data["target_panel"]:
        raise ValueError("Paired summaries require matched-target results")
    article_ids = [target["article"] for target in data["target_panel"]]
    if len({(t["article"], t["target_index"]) for t in data["target_panel"]}) != len(article_ids):
        raise ValueError("Repeated target in panel")
    series = series_rows(data)
    for contexts in series.values():
        identities = None
        for rows in contexts.values():
            current = {(r["seed"], r["policy_settings"].get("tail_seed")) for r in rows}
            if identities is not None and current != identities:
                raise ValueError("Unpaired seeds or extension draws across lengths")
            identities = current
            if any(len(r["target_nll"]) != len(article_ids) for r in rows):
                raise ValueError("Loss count differs from target manifest")
    normalized = {key: {c: losses_by_seed(rows) for c, rows in contexts.items()}
                  for key, contexts in series.items()}
    output = []
    for (key, policy, options), contexts in normalized.items():
        label = label_variant(key)
        for context, losses in contexts.items():
            avg_nll = statistics.fmean(statistics.fmean(values) for values in losses.values())
            own = normalized.get((key, "native", ()), {})
            sinusoid = ("sinusoidal", key[1], 10_000, 1, "redistributed", 0)
            sin_ref = normalized.get((sinusoid, "native", ()), {})
            standard_rope = ("rope", 256, 10_000, 1, "redistributed", 0)
            rope_ref = normalized.get((standard_rope, "native", ()), {})
            contrasts = {}
            for name, reference in (("vs_training_context", contexts.get(key[1])),
                                    ("vs_own_native", own.get(context) if policy != "native" else None),
                                    ("vs_sinusoidal", sin_ref.get(context) if key[0] != "sinusoidal" else None),
                                    ("vs_native_rope_trained_at_256", rope_ref.get(context) if key != standard_rope else None)):
                if reference is not None:
                    effect = paired_contrast(losses, reference, article_ids, samples)
                    if effect is not None:
                        contrasts[name] = effect
            output.append({"variant": label, "policy": policy, "policy_settings": dict(options),
                           "context": context, "ratio": context / key[1], "seeds": sorted(losses),
                           "mean_nll": avg_nll, "geometric_mean_perplexity": math.exp(avg_nll),
                           "contrasts": contrasts})
    result = {"split": data["split"], "targets": len(article_ids), "articles": len(set(article_ids)),
              "article_bootstrap_replicates": samples, "results": output}
    if corpus_path is not None:
        import torch

        if sha256_file(corpus_path) != data["corpus_sha256"]:
            raise ValueError("Reference metrics require the same tokenized corpus")
        corpus = load_corpus(corpus_path)
        train = torch.cat(corpus["splits"]["train"]).long()
        counts = torch.bincount(train, minlength=corpus["metadata"]["vocab_size"]).double() + 1
        targets = [row["target_id"] for row in data["target_panel"]]
        nll = float((counts.sum().log() - counts[targets].log()).mean())
        result["train_unigram_add_one"] = {"mean_nll": nll, "perplexity": math.exp(nll)}
        if data["split"] == "validation":
            result["validation_cases"] = qualitative_cases(data, series, corpus)
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_figures(out, matched, diagnostics=None, blocks=None, recall=None, histories=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=170)
        plt.close(fig)

    series = series_rows(matched)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (key, policy, options), contexts in series.items():
        if policy == "native":
            values = sorted((c, statistics.fmean(r["mean_nll"] for r in rs))
                            for c, rs in contexts.items())
            xs, ys = zip(*values)
            axes[0].plot(xs, [math.exp(y) for y in ys], "o-", label=label_variant(key))
            if key[1] in xs:
                base = ys[xs.index(key[1])]
                axes[1].plot([x / key[1] for x in xs], [y - base for y in ys], "o-")
    axes[0].set(xlabel="Input context (tokens)", ylabel="Perplexity")
    axes[1].set(xlabel="Input / training context", ylabel="NLL change (nats)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Matched {matched['split']} targets · {len(matched['target_panel']):,} tokens")
    save(fig, "native-perplexity")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (key, policy, options), contexts in series.items():
        if key[0] not in ("rope", "learned_absolute") or key[1] != 256 or key[3] != 1 or key[5]:
            continue
        values = sorted((c, math.exp(statistics.fmean(r["mean_nll"] for r in rs)))
                        for c, rs in contexts.items())
        xs, ys = zip(*values)
        settings = dict(options)
        name = f"{label_variant(key)} · {policy}"
        if "factor" in settings:
            name += f" ×{settings['factor']:g}"
        if "extent" in settings:
            name += f" extent={settings['extent']}"
        ax.plot(xs, ys, "o-", label=name)
    if ax.lines:
        ax.legend(fontsize=7, ncol=2)
        ax.set(xlabel="Input context (tokens)", ylabel="Perplexity")
        save(fig, "position-extension-policies")
    else:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for (key, policy, options), contexts in series.items():
        if policy not in ("rope_pi", "rope_ntk", "rope_yarn") or dict(options)["factor"] == 1:
            continue
        native = series.get((key, "native", ()), {})
        lengths = (key[1], 2 * key[1])
        if all(c in contexts and c in native for c in lengths):
            effects = []
            for c in lengths:
                scaled, raw = losses_by_seed(contexts[c]), losses_by_seed(native[c])
                seeds = scaled.keys() & raw.keys()
                if seeds:
                    effects.append(statistics.fmean(statistics.fmean(scaled[seed]) -
                                                    statistics.fmean(raw[seed]) for seed in seeds))
            if len(effects) == 2:
                ax.scatter(*effects, label=f"{label_variant(key)} {policy} ×{dict(options)['factor']:g}")
    if ax.collections:
        ax.axhline(0, color="0.7", linewidth=0.8)
        ax.axvline(0, color="0.7", linewidth=0.8)
        ax.set(xlabel="NLL change at training length", ylabel="NLL change at twice training length")
        ax.legend(fontsize=7)
        save(fig, "scaling-tradeoff")
    else:
        plt.close(fig)

    if blocks:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for row in blocks["results"]:
            if row["policy"] not in ("native", "learned_interpolation") or row["status"] != "ok" or (
                    row["context"] != max(blocks["contexts"])):
                continue
            by_bin = defaultdict(list)
            for item in row["query_positions"]:
                by_bin[item["query_index"] // 32].append(item)
            xx = [32 * index + 15.5 for index in by_bin]
            yy = [sum(x["targets"] * x["mean_nll"] for x in group) / sum(x["targets"] for x in group)
                  for group in by_bin.values()]
            ax.plot(xx, yy, "o-", label=f"{label_variant(variant(row))} {row['policy']} s={row['seed']}")
        ax.set(xlabel="Query position (32-position bins)", ylabel="NLL (nats)")
        ax.legend(fontsize=7)
        save(fig, "block-position-loss")

    if diagnostics:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for row in diagnostics["results"]:
            name = f"{label_variant(variant(row))} {row['policy']}"
            axes[0].plot([int(k) for k in row["offsets"]],
                         [v["mean_delta_nll"] for v in row["offsets"].values()], "o-", label=name)
            long = str(diagnostics["context"])
            heads = row["attention_heads"].get(long)
            if heads:
                masses = [statistics.fmean(h["bins"][i]["mass"] for h in heads)
                          for i in range(len(heads[0]["bins"]))]
                axes[1].plot(range(len(masses)), masses, "o-", label=name)
        axes[0].set(xlabel="Origin offset (tokens)", ylabel="NLL change (nats)")
        axes[1].set(xlabel="Lag bin (increasing distance)", ylabel="Mean attention mass")
        for ax in axes:
            ax.legend(fontsize=7)
        save(fig, "offset-and-attention")

        fig, ax = plt.subplots(figsize=(8, 4.2))
        for row in diagnostics["results"]:
            data = row["matched_query_position_nll"]
            if not data:
                continue
            name = f"{label_variant(variant(row))} {row['policy']}"
            ax.plot([int(pos) for pos in data], [statistics.fmean(v) for v in data.values()],
                    "o-", label=name)
        ax.set(xlabel="Query position (zero-based)", ylabel="Same-target NLL (nats)")
        ax.legend(fontsize=7)
        save(fig, "matched-query-boundary")

    if recall:
        fig, ax = plt.subplots(figsize=(8, 4.2))
        for row in recall["results"]:
            grid = [cell for cell in row["grid"] if cell["policy"] == "native" and cell["status"] == "ok"]
            for context in sorted({cell["context"] for cell in grid}):
                cells = [cell for cell in grid if cell["context"] == context]
                ax.plot([v["lag"] for v in cells], [v["accuracy"] for v in cells], "o-",
                        label=f"{row['method']} C={context} s={row['seed']}")
        ax.axhline(recall["gate"], color="black", linestyle=":", label="In-range validation gate")
        ax.set(xlabel="Evidence lag (tokens)", ylabel="Associative-recall accuracy", ylim=(0, 1))
        ax.legend(fontsize=7, ncol=2)
        save(fig, "synthetic-recall")

    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for path in histories:
            history = read_json(path)
            axes[0].plot([row["supervised_targets"] for row in history],
                         [row["train_nll"] for row in history], label=path.parent.name)
            checked = [row for row in history if "validation" in row]
            axes[1].plot([row["supervised_targets"] for row in checked],
                         [row["validation"]["mean_nll"] for row in checked], "o-")
        axes[0].set(xlabel="Supervised training targets", ylabel="Training NLL (nats)")
        axes[1].set(xlabel="Supervised training targets", ylabel="Validation NLL (nats)")
        axes[0].legend(fontsize=7)
        save(fig, "training-convergence")
