"""Modular CTC draft heads and fast GPU greedy CTC collapse for Cohere Transcribe 2.0."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DraftHeadConfig:
    arch: str = "linear"  # "linear" | "conv" | "conformer"
    input_dim: int = 1280
    vocab_size: int = 16384
    upsample: int = 1  # 1 or 2
    hidden_dim: int = 512
    num_conv_blocks: int = 2
    num_heads: int = 8
    kernel_size: int = 5
    dropout: float = 0.1
    blank_bias_init: float = 2.0
    # Optional multi-layer mixing (e.g., [24, 36, 47]); empty/single uses final normalized encoder output.
    layers: tuple[int, ...] = (47,)

    @property
    def blank_id(self) -> int:
        return self.vocab_size

    @property
    def num_classes(self) -> int:
        return self.vocab_size + 1

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DraftHeadConfig":
        d = dict(d)
        if "layers" in d:
            d["layers"] = tuple(d["layers"])
        return cls(**d)


class TemporalConvBlock(nn.Module):
    """Depthwise-separable temporal Conv1d + pointwise SwiGLU/GELU FFN with residual & frame masking."""

    def __init__(self, dim: int, kernel_size: int = 5, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.norm1 = nn.RMSNorm(dim)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, T, D), mask: (B, T) bool/0-1
        h = self.norm1(x)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        # Depthwise temporal conv along T
        h = self.dwconv(h.transpose(1, 2)).transpose(1, 2)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        # Gated linear unit (SiLU gate)
        a, b = self.pw1(h).chunk(2, dim=-1)
        h = self.pw2(self.drop(F.silu(a) * b))
        return x + self.drop(h)


class CompactConformerBlock(nn.Module):
    """Lightweight Conformer block: MHSA (SDPA) + depthwise temporal conv + SwiGLU FFN."""

    def __init__(self, dim: int, num_heads: int = 8, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm_attn = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.conv_ffn = TemporalConvBlock(dim, kernel_size=kernel_size, dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm_attn(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = mask[:, None, None, :].bool() if mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0
        )
        out = out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.drop(self.proj(out))
        return self.conv_ffn(x, mask)


class CTCDraftHead(nn.Module):
    """CTC draft head projecting frozen Conformer encoder outputs to decoder vocab + blank."""

    def __init__(self, cfg: DraftHeadConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.upsample not in (1, 2):
            raise ValueError(f"upsample must be 1 or 2, got {cfg.upsample}")

        # Optional learned weighted sum across multiple encoder layers
        if len(cfg.layers) > 1:
            self.layer_norms = nn.ModuleList([nn.RMSNorm(cfg.input_dim) for _ in cfg.layers])
            self.layer_weights = nn.Parameter(torch.zeros(len(cfg.layers)))
        else:
            self.layer_norms = None
            self.layer_weights = None

        if cfg.arch == "linear":
            if cfg.upsample == 2:
                self.up = nn.Linear(cfg.input_dim, 2 * cfg.input_dim)
            else:
                self.up = None
            self.in_proj = None
            self.blocks = nn.ModuleList()
            self.out_norm = nn.Identity()
            self.classifier = nn.Linear(cfg.input_dim, cfg.num_classes)
        elif cfg.arch in ("conv", "conformer"):
            d = cfg.hidden_dim
            self.in_proj = nn.Linear(cfg.input_dim, d)
            def make_block(use_conformer: bool):
                if use_conformer:
                    return CompactConformerBlock(d, cfg.num_heads, cfg.kernel_size, cfg.dropout)
                return TemporalConvBlock(d, cfg.kernel_size, cfg.dropout)

            if cfg.upsample == 2:
                # Run attention/conv context blocks at 1x resolution, upsample 2x, then refine with conv at 2x
                n_pre = max(1, cfg.num_conv_blocks - 1) if cfg.arch == "conformer" else max(1, cfg.num_conv_blocks // 2)
                n_post = max(1, cfg.num_conv_blocks - n_pre)
                self.pre_blocks = nn.ModuleList(
                    [make_block(cfg.arch == "conformer") for _ in range(n_pre)]
                )
                self.up = nn.Linear(d, 2 * d)
                self.blocks = nn.ModuleList(
                    [TemporalConvBlock(d, cfg.kernel_size, cfg.dropout) for _ in range(n_post)]
                )
            else:
                self.pre_blocks = nn.ModuleList()
                self.up = None
                self.blocks = nn.ModuleList(
                    [make_block(cfg.arch == "conformer") for _ in range(cfg.num_conv_blocks)]
                )
            self.out_norm = nn.RMSNorm(d)
            self.classifier = nn.Linear(d, cfg.num_classes)
        else:
            raise ValueError(f"Unknown arch: {cfg.arch}")

        # Bias blank slightly higher at init so CTC locks onto alignment rapidly.
        if cfg.blank_bias_init != 0.0 and self.classifier.bias is not None:
            with torch.no_grad():
                self.classifier.bias[cfg.blank_id] += cfg.blank_bias_init

    def mix_layers(self, h: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
        if self.layer_weights is None:
            return h[-1] if isinstance(h, (list, tuple)) else h
        assert isinstance(h, (list, tuple)) and len(h) == len(self.layer_norms)
        w = torch.softmax(self.layer_weights.float(), dim=0).to(h[0].dtype)
        out = sum(wi * norm(hi) for wi, norm, hi in zip(w, self.layer_norms, h))
        return out

    def forward(
        self,
        encoder_hidden: torch.Tensor | list[torch.Tensor],
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Returns (logits [B, scale*T, V+1], out_mask [B, scale*T] or None)."""
        x = self.mix_layers(encoder_hidden)
        mask = frame_mask.bool() if frame_mask is not None else None

        if self.cfg.arch == "linear":
            if self.up is not None:
                x = self.up(x).reshape(x.shape[0], -1, x.shape[-1])
                if mask is not None:
                    mask = mask.repeat_interleave(2, dim=1)
            logits = self.classifier(x)
            return logits, mask

        x = self.in_proj(x)
        for blk in self.pre_blocks:
            x = blk(x, mask)
        if self.up is not None:
            x = self.up(x).reshape(x.shape[0], -1, x.shape[-1])
            if mask is not None:
                mask = mask.repeat_interleave(2, dim=1)
        for blk in self.blocks:
            x = blk(x, mask)
        logits = self.classifier(self.out_norm(x))
        return logits, mask

    @torch.inference_mode()
    def draft_greedy(
        self,
        encoder_hidden: torch.Tensor | list[torch.Tensor],
        frame_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast GPU greedy CTC decode -> (packed_ids [B, max_T], lengths [B])."""
        logits, out_mask = self.forward(encoder_hidden, frame_mask)
        return ctc_greedy_collapse(logits, blank_id=self.cfg.blank_id, frame_mask=out_mask)


def ctc_greedy_collapse(
    logits: torch.Tensor,
    blank_id: int,
    frame_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Greedy argmax + CTC repeat/blank removal + GPU compaction.

    Returns:
        packed: (B, T) int64 tensor with valid tokens packed at the front of each row.
        lengths: (B,) int64 tensor with valid token count per row.
    """
    ids = logits.argmax(dim=-1)
    if frame_mask is not None:
        ids = ids.masked_fill(~frame_mask.bool(), blank_id)
    keep = ids.ne(blank_id)
    keep[:, 1:] &= ids[:, 1:].ne(ids[:, :-1])
    index = keep.long().cumsum(dim=-1)
    packed = torch.zeros_like(ids)
    packed.scatter_add_(1, (index - 1).clamp_min(0), ids * keep)
    lengths = index[:, -1]
    return packed, lengths


def min_ctc_frames(tokens: list[int]) -> int:
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


def save_draft_head(path: str, head: CTCDraftHead, extra: dict | None = None) -> None:
    payload = {
        "config": head.cfg.to_dict(),
        "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_draft_head(path: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> tuple[CTCDraftHead, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = DraftHeadConfig.from_dict(ckpt["config"])
    head = CTCDraftHead(cfg)
    head.load_state_dict(ckpt["state_dict"])
    head = head.to(device=device, dtype=dtype).eval()
    return head, ckpt.get("extra", {})
