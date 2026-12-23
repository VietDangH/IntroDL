"""Resolved Topic 57 recipe. Keep the training fields compatible with saved checkpoints."""
import math
from dataclasses import dataclass

SEEDS = (17, 29, 43)
DROPOUT = 0.1
BETAS = (0.9, 0.99)
EPS = 1e-8
WEIGHT_DECAY = 0.1
CLIP = 1.0
FLOOR_RATIO = 0.1
CONTEXT = 256
VOCAB = 8192
LAYERS, WIDTH, HEADS = 6, 384, 6
BASE = 10_000.0
LENGTHS = (128, CONTEXT, 384, 512)
FACTOR = LENGTHS[-1] / CONTEXT
DIGEST="c6b95a8609d5d16e6ca4da732ec21f92ef4d67c06c58fe892b6d0ba0163fb95a"

@dataclass(frozen=True)
class TrainConfig:
    updates: int = 4096
    targets_per_update: int = 8_192
    microbatch: int = 8
    peak_lr: float = 3e-4
    warmup: int = 128
    validate_every: int = 256
    validation_limit: int | None = None
    precision: str = "fp16"
    order_context: int | None = None
    position_gap: int = 0

    def __post_init__(self):
        if min(self.updates, self.targets_per_update, self.microbatch, self.validate_every) < 1:
            raise ValueError("Training budgets and validation interval must be positive")
        if not 0 <= self.warmup < self.updates:
            raise ValueError("Warmup must be between zero and updates minus one")
        if not math.isfinite(self.peak_lr) or self.peak_lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if self.validation_limit is not None and self.validation_limit < 1:
            raise ValueError("Validation target limit must be positive")
        if self.precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("Unknown training precision")
        if (self.order_context is not None and self.order_context < 1) or self.position_gap < 0:
            raise ValueError("Invalid ordering context or maximum position gap")


CFG = TrainConfig()
MIN_LR = CFG.peak_lr * FLOOR_RATIO
