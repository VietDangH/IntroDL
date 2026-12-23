import hashlib
import math
import time
from dataclasses import asdict
from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from .data import TrainingBlocks, load_corpus, save_json, save_torch, sha256_file, target_panel
from .evaluate import metrics, score_matched
from .model import Decoder, ModelConfig


from .config import TrainConfig, FLOOR_RATIO, BETAS, EPS, WEIGHT_DECAY, CLIP

class AuditedBlocks(TrainingBlocks):
    active = False

    def start(self):
        self.identifiers = hashlib.sha256()
        self.targets = 0
        self.retries = 0
        self.active = True

    def take(self, remaining):
        cursor, order = self.cursor, self.order
        inputs, rows, labels, count = super().take(remaining)
        if self.active:
            offsets = rows.numpy()
            width = inputs.shape[1]
            refs = order[cursor:cursor + inputs.shape[0]]
            starts = torch.tensor([(a, start + 1) for a,start,_ in refs]).numpy()
            identifiers = starts[offsets // width].copy()
            identifiers[:,1] += offsets % width
            self.identifiers.update(identifiers.tobytes())
            self.targets += count
        return inputs, rows, labels, count

    def load_state_dict(self, state):
        if self.active:
            self.identifiers = hashlib.sha256()
            self.targets = 0
            self.retries += 1
        super().load_state_dict(state)



def gap_positions(inputs, valid_labels, max_gap, seed, *, count_distances):
    rng = Random(seed)
    positions = torch.arange(inputs.shape[1]).expand_as(inputs).clone()
    histogram = Counter()
    for row, length in enumerate(valid_labels):
        split, gap = length, 0
        if length > 1 and rng.random() < 0.5:
            split, gap = rng.randrange(1, length), rng.randint(1, max_gap)
            positions[row, split:] += gap
        if count_distances:
            for distance in range(length):
                cross = max(0, min(split, length - distance) - max(0, split - distance))
                histogram[distance] += length - distance - cross
                if cross:
                    histogram[distance + gap] += cross
    return positions, histogram


def learning_rate(step, config):
    if step <= config.warmup:
        return config.peak_lr * step / config.warmup
    segments = config.updates - config.warmup - 1
    progress = (step - config.warmup - 1) / segments if segments else 0
    return config.peak_lr * (FLOOR_RATIO + (1 - FLOOR_RATIO) * (1 + math.cos(math.pi * progress)) / 2)


def make_optimizer(model, lr):
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        group = decay if param.ndim == 2 and name not in ("absolute", "embedding.weight") else no_decay
        group.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=BETAS, eps=EPS,
    )


def initial_hash(model):
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        if name != "absolute":
            digest.update(name.encode())
            digest.update(param.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def rng_state(device):
    return {"cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def update(model, optimizer, scaler, stream, device, config):
    fp16 = config.precision == "fp16"
    if fp16:
        sampler_state = stream.state_dict()
        random_state = rng_state(device)
    dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        remaining = config.targets_per_update
        total = torch.zeros((), device=device)
        histogram = Counter()
        while remaining:
            epoch, cursor, used = stream.epoch, stream.cursor, stream.used
            if config.position_gap:
                lengths = [end - start for _, start, end in
                           stream.order[cursor:cursor + stream.microbatch]]
            inputs, rows, labels, count = stream.take(remaining)
            positions = None
            if config.position_gap:
                positions, counts = gap_positions(
                    inputs, lengths, config.position_gap, f"{stream.seed}:{epoch}:{cursor}",
                    count_distances=used == 0,
                )
                positions = positions.to(device)
                histogram.update(counts)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=config.precision != "fp32"):
                logits = model(inputs.to(device), position_ids=positions).flatten(0, 1)[rows.to(device)]
                loss = F.cross_entropy(logits.float(), labels.to(device), reduction="sum")
            scaler.scale(loss / config.targets_per_update).backward()
            total += loss.detach()
            remaining -= count
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=not fp16)
        old_scale = scaler.get_scale() if fp16 else None
        scaler.step(optimizer)
        scaler.update()
        if not fp16 or scaler.get_scale() >= old_scale:
            return float(total / config.targets_per_update), float(grad_norm), histogram
        # GradScaler skipped this update. Reuse the same examples and RNG state.
        stream.load_state_dict(sampler_state)
        restore_rng(random_state, device)
    raise FloatingPointError("FP16 gradients overflowed on eight attempts at the same update")


def train(corpus_path, run_dir, model_options, config, seed, device, *, resume=False):
    if device.type != "cuda" and config.precision != "fp32":
        raise ValueError("Run the CPU reference path with FP32")
    corpus_sha = sha256_file(corpus_path)
    corpus = load_corpus(corpus_path)
    metadata = corpus["metadata"]
    model_config = ModelConfig(vocab_size=metadata["vocab_size"], **model_options)
    if config.position_gap and model_config.method != "rope":
        raise ValueError("Position-gap training requires RoPE")
    if config.order_context and config.order_context % model_config.train_context:
        raise ValueError("The common ordering context must be a multiple of the training context")
    model = Decoder(model_config, seed)
    record = {"model_config": asdict(model_config), "training": asdict(config),
              "corpus_sha256": corpus_sha, "seed": seed, "shared_init_sha256": initial_hash(model)}
    last_path = run_dir / "last.pt"
    if resume and not last_path.is_file():
        raise FileNotFoundError(f"No resumable checkpoint at {last_path}")
    if not resume and run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"{run_dir} already contains files. Use --resume or a different run directory")
    model.to(device)
    optimizer = make_optimizer(model, config.peak_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=config.precision == "fp16")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    stream = AuditedBlocks(corpus["splits"]["train"], model_config.train_context,
                            config.microbatch, metadata["pad_id"], seed, config.order_context)
    panel = target_panel(corpus["splits"]["validation"], "validation",
                         model_config.train_context, limit=config.validation_limit)
    step, history, best_nll, elapsed = 0, [], None, 0.0
    distances = Counter()
    if resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        previous_model = ModelConfig.from_checkpoint(checkpoint["model_config"])
        if previous_model.backbone != model_config.backbone:
            raise ValueError(
                f"Cannot resume {previous_model.backbone} weights as {model_config.backbone}. "
                "Use the saved recipe for this checkpoint or start a new run directory."
            )
        previous_config = asdict(previous_model)
        previous_training = asdict(TrainConfig(**checkpoint["training"]))
        previous = {**checkpoint, "model_config": previous_config, "training": previous_training}
        if any(previous[key] != value for key, value in record.items()):
            raise ValueError("Resume requires the same corpus, seed and resolved configuration")
        if checkpoint["device_type"] != device.type:
            raise ValueError("Resume requires the same device type")
        model.load_state_dict(checkpoint["model"])
        groups = checkpoint["optimizer"]["param_groups"]
        if (any(g["betas"] != BETAS or g["eps"] != EPS for g in groups)
                or [g["weight_decay"] for g in groups] != [WEIGHT_DECAY, 0.0]):
            raise ValueError("Different AdamW settings in checkpoint")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        stream.load_state_dict(checkpoint["sampler"])
        restore_rng(checkpoint["rng"], device)
        step, history, best_nll, elapsed = (
            checkpoint[key] for key in ("step", "history", "best_nll", "elapsed")
        )
        distances.update(checkpoint.get("position_distances", {}))

    def save_last(step, elapsed):
        save_torch(last_path, {
            **record, "step": step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "sampler": stream.state_dict(), "rng": rng_state(device),
            "best_nll": best_nll, "elapsed": elapsed, "history": history, "device_type": device.type,
            "position_distances": dict(distances),
        })

    if not resume:
        save_last(step, elapsed)
    save_json(run_dir / "config.json", {**record, "device": str(device), "torch": str(torch.__version__)})
    started = time.perf_counter()
    for step in range(step + 1, config.updates + 1):
        model.train()
        lr = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr
        stream.start()
        nll, norm, histogram = update(model, optimizer, scaler, stream, device, config)
        stream.active = False
        if stream.targets != config.targets_per_update:
            raise RuntimeError("Target count mismatch")
        distances.update(histogram)
        entry = {"step": step, "order_sha256": stream.identifiers.hexdigest(), "retries": stream.retries, "supervised_targets": step * config.targets_per_update,
                 "train_nll": nll, "gradient_norm": norm, "learning_rate": lr}
        validate = step % config.validate_every == 0 or step == config.updates
        if validate:
            model.eval()
            scores = score_matched(model, corpus["splits"]["validation"], panel,
                                   model_config.train_context, config.microbatch)
            entry["validation"] = metrics(scores)
        entry["elapsed_seconds"] = elapsed + time.perf_counter() - started
        history.append(entry)
        if validate:
            snapshot = {**record, "step": step, "model": model.state_dict()}
            val_nll = entry["validation"]["mean_nll"]
            if best_nll is None or val_nll < best_nll:
                best_nll = val_nll
                save_torch(run_dir / "best.pt", snapshot)
            save_last(step, entry["elapsed_seconds"])
            save_json(run_dir / "history.json", history)
            print(f"{model_config.method} seed={seed} step={step} targets={entry['supervised_targets']} "
                  f"train_nll={nll:.4f} val_nll={val_nll:.4f}", flush=True)
    # A previous process may have exited after committing the checkpoint.
    save_json(run_dir / "history.json", history)
    if config.position_gap:
        save_json(run_dir / "position_distances.json", dict(sorted(distances.items())))
    return last_path
