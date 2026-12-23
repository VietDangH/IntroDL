import math
from . import config as recipe
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


METHODS = ("sinusoidal", "learned_absolute", "rope")
POSITION_METHODS = (*METHODS, "nope", "alibi")
PERFORMER_DENSE = "performer_dense"
LEGACY_DENSE = "legacy_dense"


@dataclass(frozen=True)
class ModelConfig:
    method: str
    vocab_size: int = recipe.VOCAB
    train_context: int = recipe.CONTEXT
    layers: int = recipe.LAYERS
    width: int = recipe.WIDTH
    heads: int = recipe.HEADS
    dropout: float = recipe.DROPOUT
    base: float = recipe.BASE
    rotary_fraction: float = 1.0
    rotary_grid: str = "redistributed"
    backbone: str = PERFORMER_DENSE

    def __post_init__(self):
        if self.method not in POSITION_METHODS:
            raise ValueError(f"Unknown positional method {self.method}")
        if self.backbone not in (PERFORMER_DENSE, LEGACY_DENSE):
            raise ValueError(f"Unknown decoder backbone {self.backbone}")
        if min(self.vocab_size, self.train_context, self.layers, self.width, self.heads) < 1:
            raise ValueError("Model dimensions must be positive")
        if self.width % (2 * self.heads):
            raise ValueError("Each attention head must have an even integer width")
        if not 0 <= self.dropout < 1 or not math.isfinite(self.base) or self.base <= 1:
            raise ValueError("Invalid dropout or positional frequency base")
        if self.rotary_fraction not in (0.25, 0.5, 0.75, 1.0) or (
                self.rotary_grid not in ("redistributed", "fixed")):
            raise ValueError("Invalid rotary fraction or frequency grid")
        if self.method != "rope" and (self.rotary_fraction != 1 or self.rotary_grid != "redistributed"):
            raise ValueError("Rotary options require RoPE")
        if self.method == "rope" and self.head_width * self.rotary_fraction % 2:
            raise ValueError("The rotated subspace must contain complete pairs")

    @property
    def head_width(self):
        return self.width // self.heads

    @property
    def rotary_width(self):
        return int(self.head_width * self.rotary_fraction)

    @classmethod
    def from_checkpoint(cls, values):
        # Checkpoints saved before the Performer revision have no backbone tag.
        if "backbone" not in values:
            values = {"backbone": LEGACY_DENSE, "dropout": 0.1, **values}
        return cls(**values)

    @property
    def embedding_std(self):
        return (2 * self.width) ** -0.5 if self.backbone == LEGACY_DENSE else 1.0


@dataclass(frozen=True)
class PositionPolicy:
    name: str = "native"
    extent: int | None = None
    factor: float = 1.0
    tail: torch.Tensor | None = None


def phases(positions, width, base, *, full_width=None):
    """Compute angles in FP32 (or FP64 for reference calculations)."""
    dtype = torch.float64 if positions.dtype == torch.float64 else torch.float32
    if full_width is not None and full_width != width:
        pairs = torch.linspace(0, full_width // 2 - 1, width // 2, device=positions.device,
                               dtype=dtype).round()
        exponents = 2 * pairs / full_width
    else:
        exponents = torch.arange(0, width, 2, device=positions.device, dtype=dtype) / width
    angles = positions.to(dtype).unsqueeze(-1) * base ** (-exponents)
    return angles.cos(), angles.sin()


def rotate_pairs(x, cos, sin):
    """Apply RoFormer Eq. 34 with adjacent coordinate pairs."""
    even, odd = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def rotate_prefix(x, cos, sin):
    width = 2 * cos.shape[-1]
    if width == x.shape[-1]:
        return rotate_pairs(x, cos, sin)
    return torch.cat((rotate_pairs(x[..., :width], cos, sin), x[..., width:]), dim=-1)


def alibi_slopes(heads):
    # The authors use power-of-two slopes and interleave the extras.
    lower = 2 ** int(math.log2(heads))
    result = [2 ** (-8 * (i + 1) / lower) for i in range(lower)]
    result.extend(2 ** (-4 * (2 * i + 1) / lower) for i in range(heads - lower))
    return result


def yarn_phases(positions, width, base, context, factor):
    """Static YaRN with the 32/1 rotation thresholds and default attention scaling."""
    def correction(rotations):
        return width * math.log(context / (2 * math.pi * rotations)) / (2 * math.log(base))

    low = max(0, math.floor(correction(32)))
    high = max(low, min(width - 1, math.ceil(correction(1))))
    pairs = torch.arange(width // 2, device=positions.device, dtype=torch.float32)
    ramp = ((pairs - low) / (high - low + (0.001 if low == high else 0))).clamp(0, 1)
    frequency = base ** (-2 * pairs / width) * (1 - ramp + ramp / factor)
    angles = positions.float().unsqueeze(-1) * frequency
    scale = 1 + 0.1 * math.log(factor)
    return scale * angles.cos(), scale * angles.sin()


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.width
        self.heads = config.heads
        self.head_width = width // self.heads
        self.legacy = config.backbone == LEGACY_DENSE
        self.attention_norm = nn.LayerNorm(width)
        if self.legacy:
            self.qkv = nn.Linear(width, 3 * width, bias=False)
        else:
            self.to_q = nn.Linear(width, width, bias=False)
            self.to_k = nn.Linear(width, width, bias=False)
            self.to_v = nn.Linear(width, width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp_in = nn.Linear(width, 4 * width, bias=not self.legacy)
        self.mlp_out = nn.Linear(4 * width, width, bias=not self.legacy)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, rotary, bias=None, attention=None, components=None):
        batch, length, width = hidden.shape
        normalized = self.attention_norm(hidden)
        if self.legacy:
            qkv = self.qkv(normalized)
            q, k, v = qkv.reshape(batch, length, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        else:
            q, k, v = (
                proj(normalized).reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
                for proj in (self.to_q, self.to_k, self.to_v)
            )
        if rotary is not None:
            q = rotate_prefix(q, *rotary)
            k = rotate_prefix(k, *rotary)
        if attention is not None:
            scale = math.sqrt(self.head_width)
            products = q[:, :, -1:].float() * k.float()
            scores = products.sum(-1) / scale
            if bias is not None:
                scores = scores + bias[:, -1, :]
            attention.append(scores.softmax(-1))
            if components is not None and rotary is not None:
                rotated_width = 2 * rotary[0].shape[-1]
                value = torch.stack((products[..., :rotated_width].sum(-1),
                                     products[..., rotated_width:].sum(-1)))
                components.append((value / scale).square().sum(dim=(1, 3)))
        # Real tokens always precede right padding, so padding cannot be a
        # visible key for a supervised query. Label masks ignore padded queries.
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else bias.to(q.dtype), is_causal=bias is None
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + self.dropout(self.attention_out(attended))
        activation = F.gelu(self.mlp_in(self.mlp_norm(hidden)))
        if self.legacy:
            return hidden + self.dropout(self.mlp_out(activation))
        return hidden + self.mlp_out(self.dropout(activation))


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig, seed: int):
        super().__init__()
        self.config = config
        self.legacy = config.backbone == LEGACY_DENSE
        self.embedding_scale = math.sqrt(config.width) if self.legacy else 1.0
        # Use the PerformerLM constructors and their PyTorch initialization.
        # Isolate construction from the global training RNG and the position arm.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.embedding = nn.Embedding(config.vocab_size, config.width)
            self.input_dropout = nn.Dropout(config.dropout)
            self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.layers))
            self.final_norm = nn.LayerNorm(config.width)
            self.output = None if self.legacy else nn.Linear(config.width, config.vocab_size)
        if config.method == "alibi":
            self.register_buffer("slopes", torch.tensor(alibi_slopes(config.heads)), persistent=False)
        self.register_parameter("absolute", None)
        if self.legacy:
            self._init_legacy_backbone(seed)
        if config.method == "learned_absolute":
            table_rng = torch.Generator().manual_seed(seed + 1_000_003)
            self.absolute = nn.Parameter(torch.empty(config.train_context, config.width))
            nn.init.normal_(self.absolute, std=config.embedding_std, generator=table_rng)

    def _init_legacy_backbone(self, seed):
        shared = torch.Generator().manual_seed(seed)
        nn.init.normal_(self.embedding.weight, std=self.config.embedding_std, generator=shared)
        output_std = 0.02 / math.sqrt(2 * self.config.layers)
        for block in self.blocks:
            for layer in (block.qkv, block.mlp_in):
                nn.init.normal_(layer.weight, std=0.02, generator=shared)
            for layer in (block.attention_out, block.mlp_out):
                nn.init.normal_(layer.weight, std=output_std, generator=shared)

    def supports(self, length, policy=PositionPolicy(), offset=0):
        if length < 1 or offset < 0:
            raise ValueError("Input length must be positive and offset nonnegative")
        if policy.name == "native":
            return self.absolute is None or length + offset <= self.config.train_context
        if policy.name in ("rope_pi", "rope_ntk", "rope_yarn") and self.config.method == "rope":
            if not math.isfinite(policy.factor) or policy.factor < 1:
                raise ValueError("RoPE scaling requires a finite factor >= 1")
            if policy.name == "rope_ntk" and self.config.rotary_width <= 2:
                raise ValueError("NTK-aware scaling requires at least two rotary pairs")
            if policy.name == "rope_yarn" and self.config.rotary_fraction != 1:
                raise ValueError("This YaRN configuration requires full rotation")
            return True
        if self.absolute is not None and policy.name == "learned_interpolation":
            if policy.extent is None or policy.extent < self.config.train_context:
                raise ValueError("Learned interpolation requires an extent >= training context")
            return length + offset <= policy.extent
        if self.absolute is not None and policy.name == "learned_frozen_tail":
            if policy.tail is None or policy.tail.ndim != 2 or policy.tail.shape[1] != self.config.width:
                raise ValueError("The frozen extension must contain rows of model width")
            return length + offset <= self.config.train_context + policy.tail.shape[0]
        raise ValueError(f"{policy.name} is incompatible with {self.config.method}")

    def _learned_positions(self, positions, policy, last_id):
        if policy.name == "learned_interpolation" and policy.extent != self.config.train_context:
            grid = positions.float() * ((self.config.train_context - 1) / (policy.extent - 1))
            grid = grid.clamp(max=self.config.train_context - 1)
            lower = grid.floor().long()
            upper = (lower + 1).clamp(max=self.config.train_context - 1)
            return torch.lerp(self.absolute[lower], self.absolute[upper], (grid - lower).unsqueeze(-1))
        if policy.name == "learned_frozen_tail" and last_id >= self.config.train_context:
            table = torch.cat((self.absolute, policy.tail.detach().to(self.absolute)))
            return table[positions]
        return self.absolute[positions]

    def forward(self, tokens, *, policy=PositionPolicy(), offset=0, final_only=False,
                position_ids=None, attention=None, components=None):
        length = tokens.shape[1]
        if not self.supports(length, policy, offset):
            raise ValueError(f"Unsupported position index {offset + length - 1} for {policy.name}")
        positions = torch.arange(offset, offset + length, device=tokens.device)
        if position_ids is not None:
            if self.config.method != "rope" or offset or position_ids.shape != tokens.shape:
                raise ValueError("Explicit positions require RoPE, zero offset and one ID per input token")
            positions = position_ids
        hidden = self.embedding(tokens) * self.embedding_scale
        rotary = bias = None
        if self.config.method == "sinusoidal":
            cos, sin = phases(positions, self.config.width, self.config.base)
            positional = (torch.stack((sin, cos), dim=-1).flatten(-2)
                          if self.legacy else torch.cat((sin, cos), dim=-1))
            hidden = hidden + positional.to(hidden.dtype)
        elif self.absolute is not None:
            hidden = hidden + self._learned_positions(positions, policy, offset + length - 1) * self.embedding_scale
        elif self.config.method == "rope":
            width = self.config.rotary_width
            full = self.config.head_width if self.config.rotary_grid == "fixed" else width
            base = self.config.base
            if policy.name == "rope_ntk":
                base *= policy.factor ** (full / (full - 2))
            divisor = policy.factor if policy.name == "rope_pi" else 1
            if policy.name == "rope_yarn" and policy.factor != 1:
                rotary = yarn_phases(positions, width, base, self.config.train_context, policy.factor)
            else:
                rotary = phases(positions / divisor, width, base, full_width=full)
            if position_ids is not None:
                rotary = tuple(term.unsqueeze(1) for term in rotary)
        elif self.config.method == "alibi":
            distances = positions[:, None] - positions[None, :]
            bias = (-self.slopes[:, None, None] * distances).masked_fill(distances < 0, -torch.inf)
        hidden = self.input_dropout(hidden)
        for block in self.blocks:
            hidden = block(hidden, rotary, bias, attention, components)
        if final_only:
            hidden = hidden[:, -1]
        hidden = self.final_norm(hidden)
        return F.linear(hidden, self.embedding.weight) if self.legacy else self.output(hidden)


def frozen_tail(config, seed, extent):
    if extent < config.train_context:
        raise ValueError("Frozen extension extent is below the trained table size")
    rng = torch.Generator().manual_seed(seed)
    return config.embedding_std * torch.randn(
        extent - config.train_context, config.width, generator=rng
    )
