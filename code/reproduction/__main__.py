import argparse
from . import config as recipe
import json
from pathlib import Path

import torch

from .data import prepare, save_json
from .diagnostics import diagnose
from .evaluate import evaluate
from .model import LEGACY_DENSE, METHODS, PERFORMER_DENSE, POSITION_METHODS
from .train import TrainConfig, train


PRESETS = {"small": (2, 128, 4), "standard": (recipe.LAYERS, recipe.WIDTH, recipe.HEADS), "large": (8, 512, 8)}
CORPUS = Path("artifacts/wikitext2.pt")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def runtime(parser):
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=positive, help="number of PyTorch CPU threads")


def parse_args():
    main = argparse.ArgumentParser(description="RoFormer operator reproduction on WikiText-2")
    commands = main.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare", help="reconstruct articles and fit the tokenizer on train")
    data.add_argument("--out", type=Path, default=CORPUS)
    data.add_argument("--raw-dir", type=Path, default=Path("artifacts/raw"))
    data.add_argument("--local", action="store_true", help="read the three existing Parquet files")
    data.add_argument("--vocab-size", type=positive, default=recipe.VOCAB)

    fit = commands.add_parser("train", help="train one or all positional methods")
    fit.add_argument("--corpus", type=Path, default=CORPUS)
    fit.add_argument("--out", type=Path, default=Path("runs"))
    fit.add_argument("--method", choices=("all", *POSITION_METHODS), default="all")
    fit.add_argument("--preset", choices=PRESETS, default="standard")
    fit.add_argument("--backbone", choices=(PERFORMER_DENSE, LEGACY_DENSE), default=PERFORMER_DENSE,
                     help="use legacy_dense only to reproduce or resume a pre-revision checkpoint")
    fit.add_argument("--seed", type=int, nargs="+", default=list(recipe.SEEDS))
    fit.add_argument("--train-context", type=positive, default=recipe.CONTEXT)
    fit.add_argument("--order-context", type=positive, help="shuffle shared spans before tiling them")
    fit.add_argument("--rope-base", type=float, default=recipe.BASE)
    fit.add_argument("--rotary-fraction", type=float, choices=(0.25, 0.5, 0.75, 1.0), default=1.0)
    fit.add_argument("--rotary-grid", choices=("redistributed", "fixed"), default="redistributed")
    fit.add_argument("--position-gap", type=positive, help="train RoPE with an occasional ID gap up to this size")
    defaults = TrainConfig()
    fit.add_argument("--updates", type=positive, default=defaults.updates)
    fit.add_argument("--targets-per-update", type=positive, default=defaults.targets_per_update)
    fit.add_argument("--microbatch", type=positive, default=defaults.microbatch)
    fit.add_argument("--peak-lr", type=float, default=defaults.peak_lr)
    fit.add_argument("--warmup", type=int, help="defaults to min(128, updates - 1)")
    fit.add_argument("--validate-every", type=positive, default=defaults.validate_every)
    fit.add_argument("--validation-limit", type=positive)
    fit.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    fit.add_argument("--resume", action="store_true", help="resume existing checkpoints and start new runs")
    runtime(fit)

    score = commands.add_parser("evaluate", help="score native and extended-position policies")
    score.add_argument("--corpus", type=Path, default=CORPUS)
    score.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    score.add_argument("--out", type=Path, default=Path("results/matched.json"))
    score.add_argument("--split", choices=("validation", "test"), default="validation")
    score.add_argument("--contexts", type=positive, nargs="+", default=[128, 256, 384, 512])
    score.add_argument("--batch-size", type=positive, default=8)
    score.add_argument("--protocol", choices=("matched", "blocks", "sliding"), default="matched")
    score.add_argument("--tail-draws", type=int, default=0, help="frozen learned-table draws, opt in")
    score.add_argument("--limit", type=positive, help="limit matched targets for a smoke run")
    score.add_argument("--article-limit", type=positive, help="limit articles for a block/sliding pilot")
    score.add_argument("--allow-ablations", action="store_true", help="allow intentional position and length variants")
    score.add_argument("--rope-factors", type=float, nargs="+", default=[])
    score.add_argument("--ntk", action="store_true", help="add frozen static NTK-aware RoPE scaling")
    score.add_argument("--yarn", action="store_true", help="add frozen static YaRN for full RoPE")
    score.add_argument("--native-only", action="store_true", help="score native position handling only")
    runtime(score)
    diagnostic = commands.add_parser("diagnose", help="score position offsets, boundaries and prefix interventions")
    diagnostic.add_argument("--corpus", type=Path, default=CORPUS)
    diagnostic.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    diagnostic.add_argument("--out", type=Path, default=Path("results/diagnostics.json"))
    diagnostic.add_argument("--split", choices=("validation", "test"), default="validation")
    diagnostic.add_argument("--context", type=positive, default=512)
    diagnostic.add_argument("--limit", type=positive, default=32)
    diagnostic.add_argument("--batch-size", type=positive, default=4)
    diagnostic.add_argument("--profile", action="store_true")
    runtime(diagnostic)

    synthetic = commands.add_parser("recall", help="train and evaluate an independent associative-recall probe")
    synthetic.add_argument("--method", choices=("all", *POSITION_METHODS), default="all")
    synthetic.add_argument("--seed", type=int, nargs="+", default=list(recipe.SEEDS))
    synthetic.add_argument("--steps", type=positive, default=512)
    synthetic.add_argument("--batch-size", type=positive, default=32)
    synthetic.add_argument("--examples", type=positive, default=128)
    synthetic.add_argument("--gate", type=float, default=0.90)
    synthetic.add_argument("--ntk", action="store_true")
    synthetic.add_argument("--yarn", action="store_true")
    synthetic.add_argument("--rope-base", type=float, default=recipe.BASE)
    synthetic.add_argument("--rotary-fraction", type=float, choices=(0.25, 0.5, 0.75, 1.0), default=1)
    synthetic.add_argument("--rotary-grid", choices=("redistributed", "fixed"), default="redistributed")
    synthetic.add_argument("--evaluate-below-gate", action="store_true",
                           help="exercise the test grid even for undertrained smoke runs")
    synthetic.add_argument("--out", type=Path, default=Path("results/recall"))
    runtime(synthetic)

    report = commands.add_parser("summarize", help="compute paired article bootstrap intervals and plots")
    report.add_argument("--matched", type=Path, required=True)
    report.add_argument("--diagnostics", type=Path)
    report.add_argument("--blocks", type=Path)
    report.add_argument("--recall", type=Path)
    report.add_argument("--corpus", type=Path, help="include decoded validation cases")
    report.add_argument("--bootstrap", type=positive, default=2000)
    report.add_argument("--out", type=Path, default=Path("results/summary.json"))
    report.add_argument("--figures", type=Path)
    report.add_argument("--history", type=Path, nargs="+", default=[])
    return main.parse_args()


def resolve_device(args):
    mode = args.device
    if mode == "auto":
        mode = "cuda" if torch.cuda.is_available() else "cpu"
    if mode == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch runtime")
    if args.threads:
        torch.set_num_threads(args.threads)
    return torch.device(mode)


def run_training(args, device):
    layers, width, heads = PRESETS[args.preset]
    precision = args.precision
    if precision == "auto":
        precision = "fp32"
        if device.type == "cuda":
            precision = recipe.CFG.precision
    config = TrainConfig(
        updates=args.updates, targets_per_update=args.targets_per_update, microbatch=args.microbatch,
        peak_lr=args.peak_lr,
        warmup=min(TrainConfig().warmup, args.updates - 1) if args.warmup is None else args.warmup,
        validate_every=args.validate_every, validation_limit=args.validation_limit, precision=precision,
        order_context=args.order_context, position_gap=args.position_gap or 0,
    )
    methods = METHODS if args.method == "all" else (args.method,)
    if args.method != "rope" and (args.position_gap or args.rope_base != 10_000
                                  or args.rotary_fraction != 1 or args.rotary_grid != "redistributed"):
        raise ValueError("Use --method rope with rotary overrides")
    for seed in dict.fromkeys(args.seed):
        for method in methods:
            model = dict(method=method, train_context=args.train_context, layers=layers,
                         width=width, heads=heads, base=args.rope_base,
                         rotary_fraction=args.rotary_fraction, rotary_grid=args.rotary_grid,
                         backbone=args.backbone)
            if args.backbone == LEGACY_DENSE:
                model["dropout"] = 0.1
            run_dir = args.out / f"{method}-seed{seed}"
            resume = args.resume and (run_dir / "last.pt").is_file()
            print(train(args.corpus, run_dir, model, config, seed, device, resume=resume))


def main():
    args = parse_args()
    if args.command == "prepare":
        if args.out.exists():
            raise FileExistsError(f"{args.out} already exists. Choose a new output to reprepare it")
        print(json.dumps(prepare(args.out, args.raw_dir, fetch=not args.local,
                                 vocab_size=args.vocab_size), indent=2))
    elif args.command == "summarize":
        from .analysis import read_json, save_figures, summarize

        matched = read_json(args.matched)
        save_json(args.out, summarize(matched, args.bootstrap, args.corpus))
        if args.figures:
            save_figures(args.figures, matched, read_json(args.diagnostics) if args.diagnostics else None,
                         read_json(args.blocks) if args.blocks else None,
                         read_json(args.recall) if args.recall else None, args.history)
        print(args.out)
    else:
        device = resolve_device(args)
        if args.command == "train":
            run_training(args, device)
        elif args.command == "diagnose":
            result = diagnose(args.corpus, args.checkpoints, split=args.split, context=args.context,
                              limit=args.limit, batch_size=args.batch_size, device=device, profile=args.profile)
            save_json(args.out, result)
            print(args.out)
        elif args.command == "recall":
            from .synthetic import run_recall

            methods = METHODS if args.method == "all" else (args.method,)
            if args.method != "rope" and (args.rope_base != 10_000 or args.rotary_fraction != 1
                                          or args.rotary_grid != "redistributed"):
                raise ValueError("Use --method rope with rotary overrides")
            run_recall(args.out, methods, tuple(dict.fromkeys(args.seed)), steps=args.steps,
                       batch_size=args.batch_size, examples=args.examples, device=device,
                       ntk=args.ntk, gate=args.gate, evaluate_below_gate=args.evaluate_below_gate,
                       yarn=args.yarn, model_options={"base": args.rope_base,
                                                    "rotary_fraction": args.rotary_fraction,
                                                    "rotary_grid": args.rotary_grid})
        else:
            if (args.ntk or args.yarn) and not args.rope_factors:
                raise ValueError("Specify --rope-factors for scaling policies")
            result = evaluate(
                args.corpus, args.checkpoints, split=args.split, contexts=sorted(set(args.contexts)),
                protocol=args.protocol, batch_size=args.batch_size, device=device,
                tail_draws=args.tail_draws, limit=args.limit,
                allow_ablations=args.allow_ablations, rope_factors=tuple(dict.fromkeys(args.rope_factors)),
                ntk=args.ntk, yarn=args.yarn, article_limit=args.article_limit, native_only=args.native_only,
            )
            save_json(args.out, result)
            for row in result["results"]:
                value = "unsupported" if row["status"] != "ok" else f"{row['perplexity']:.4f}"
                print(f"{row['method']} seed={row['seed']} {row['policy']} C={row['context']} PPL={value}")
            print(args.out)


if __name__ == "__main__":
    main()
