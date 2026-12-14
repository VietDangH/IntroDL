"""Prepare and optionally profile the fixed Phase 1 recipe on a CUDA runtime."""

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .data import TrainingBlocks, load_corpus, save_json, save_torch, sha256_file
from .model import METHODS, PERFORMER_DENSE, Decoder, ModelConfig, PositionPolicy
from .train import TrainConfig, initial_hash, learning_rate, make_optimizer, update


CORPUS_SHA256 = "c6b95a8609d5d16e6ca4da732ec21f92ef4d67c06c58fe892b6d0ba0163fb95a"
SEED = 17
UPDATES = 2048
TARGETS_PER_UPDATE = 8192
WARMUP = 128
VALIDATE_EVERY = 256
PEAK_LR = 1e-4
CONTEXT = 256
PROFILE_UPDATES = 4


def training_args(corpus, out, config):
    return [
        "-m", "reproduction", "train", "--device", "cuda",
        "--backbone", PERFORMER_DENSE, "--preset", "standard", "--method", "all",
        "--seed", str(SEED), "--train-context", str(CONTEXT),
        "--updates", str(config.updates), "--targets-per-update", str(config.targets_per_update),
        "--microbatch", str(config.microbatch), "--peak-lr", str(config.peak_lr),
        "--warmup", str(config.warmup), "--validate-every", str(config.validate_every),
        "--precision", config.precision, "--corpus", str(corpus), "--out", str(out / "runs"),
        "--resume",
    ]


def source_sha256():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(f"{path.name}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def test_persistence(out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="phase1-io-", dir=out) as directory:
        checkpoint = Path(directory) / "probe.pt"
        save_torch(checkpoint, {"tensor": torch.zeros(8)})
        save_torch(checkpoint, {"tensor": torch.arange(8)})
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not torch.equal(state["tensor"], torch.arange(8)):
            raise RuntimeError("Checkpoint storage round trip failed")


def check_forward(model, docs, device, amp_dtype):
    source = next(article for article in docs if len(article) > 512)
    tokens = source[:512].long().unsqueeze(0).to(device)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            short = model(tokens[:, :CONTEXT], final_only=True)
        policy = (PositionPolicy("learned_interpolation", extent=512)
                  if model.config.method == "learned_absolute" else PositionPolicy())
        long = model(tokens, policy=policy, final_only=True)
        for logits in (short, long):
            if logits.shape != (1, 8192) or not torch.isfinite(logits).all():
                raise RuntimeError(f"{model.config.method}: invalid CUDA logits")
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                model(tokens[:, :CONTEXT], final_only=True)
            torch.cuda.synchronize(device)
    return sorted({event.key for event in trace.key_averages() if "scaled_dot_product" in event.key})


def profile_updates(model, corpus, config, device):
    # All optimizer state is disposable. No checkpoint or baseline samples are consumed.
    stream = TrainingBlocks(corpus["splits"]["train"], CONTEXT, config.microbatch,
                            corpus["metadata"]["pad_id"], SEED)
    optimizer = make_optimizer(model, config.peak_lr)
    scaler = torch.amp.GradScaler("cuda", enabled=config.precision == "fp16")
    torch.cuda.manual_seed_all(SEED)
    model.train()
    timings = []
    for step in range(1, PROFILE_UPDATES + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, config)
        torch.cuda.synchronize(device)
        if step == 2:
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        nll, norm, _ = update(model, optimizer, scaler, stream, device, config)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if not (math.isfinite(nll) and math.isfinite(norm)):
            raise RuntimeError(f"{model.config.method}: nonfinite GPU profile update")
        if step > 1:
            timings.append(elapsed)
    rate = config.targets_per_update / statistics.median(timings)
    return {"warmup_updates": 1, "timed_updates": len(timings), "update_seconds": timings,
            "median_supervised_targets_per_second": rate,
            "training_only_hours": config.updates * config.targets_per_update / (rate * 3600),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="persistent Phase 1 directory")
    parser.add_argument("--microbatch", type=int, help="physical sequences per batch; first-use default is 8")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--profile", action="store_true", help="four disposable updates per method")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(2, "CUDA is unavailable. Select a Colab GPU runtime and check the PyTorch CUDA build.\n")
    corpus_path, out = args.corpus.resolve(), args.out.resolve()
    if sha256_file(corpus_path) != CORPUS_SHA256:
        parser.exit(2, "The prepared corpus hash does not match the audited WikiText-2 artifact.\n")
    lock_path = out / "phase1_launch.json"
    previous = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else None
    supports_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    precision = args.precision
    if precision == "auto":
        precision = previous["training"]["precision"] if previous else "fp16"
    if precision == "bf16" and not supports_bf16:
        parser.exit(2, "This run requires native BF16. Reconnect with a compatible GPU to resume.\n")
    microbatch = args.microbatch
    if microbatch is None:
        microbatch = previous["training"]["microbatch"] if previous else 8
    config = TrainConfig(updates=UPDATES, targets_per_update=TARGETS_PER_UPDATE, microbatch=microbatch,
                         peak_lr=PEAK_LR, warmup=WARMUP, validate_every=VALIDATE_EVERY, precision=precision)
    record = {"argv": training_args(corpus_path, out, config), "training": asdict(config),
              "seed": SEED, "corpus_sha256": CORPUS_SHA256, "source_sha256": source_sha256()}
    if previous and previous != record and any((out / "runs").glob("*/last.pt")):
        parser.exit(2, "This directory already has a different Phase 1 recipe. "
                       "Restore its source and settings or choose a new output directory.\n")

    test_persistence(out)
    corpus = load_corpus(corpus_path)
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    props = torch.cuda.get_device_properties(device)
    report = {"runtime": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                          "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                          "gpu": props.name, "capability": [props.major, props.minor],
                          "gpu_memory_mib": props.total_memory / 2**20,
                          "native_bf16": supports_bf16},
              "launch": record, "methods": {}}
    init_hashes = set()
    for method in METHODS:
        model = Decoder(ModelConfig(method, backbone=PERFORMER_DENSE), SEED)
        init_hashes.add(initial_hash(model))
        model.to(device)
        row = {"model": asdict(model.config), "parameters": sum(p.numel() for p in model.parameters()),
               "mixed_precision_attention_ops": check_forward(
                   model, corpus["splits"]["validation"], device, amp_dtype
               )}
        if args.profile:
            row["profile"] = profile_updates(model, corpus, config, device)
        report["methods"][method] = row
        del model
        torch.cuda.empty_cache()
    if len(init_hashes) != 1:
        raise RuntimeError("Baseline models did not share identical initialized weights")
    report["shared_init_sha256"] = init_hashes.pop()
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save_json(out / f"preflight-{now}.json", report)
    if previous != record:
        save_json(lock_path, record)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
