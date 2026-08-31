"""Rotary Position Embeddings (RoPE), as used in GPT-NeoX / LLaMA.

Encodes absolute position by rotating pairs of dimensions of q/k by an angle proportional to
position * frequency, so that the dot product q_m . k_n ends up depending only on the relative
offset (m - n), not the absolute positions m, n.
"""

from __future__ import annotations

import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., seq_len, head_dim]; cos/sin: [seq_len, head_dim], broadcast over leading dims."""
    return x * cos + _rotate_half(x) * sin


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin for every position up to `max_seq_len` and caches them as buffers."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even head_dim")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)           # [max_seq_len, head_dim / 2]
        emb = torch.cat((freqs, freqs), dim=-1)     # [max_seq_len, head_dim]
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, offset: int = 0, device=None, dtype=None):
        """Returns cos/sin slices for absolute positions [offset, offset + seq_len)."""
        max_len = self.cos_cached.size(0)
        if offset + seq_len > max_len:
            raise ValueError(
                f"RoPE cache only covers positions [0, {max_len}), but positions "
                f"[{offset}, {offset + seq_len}) were requested. Construct the model with a "
                f"larger max_seq_len (e.g. prompt_len + max_new_tokens for generation) — "
                f"silently slicing past the end of the cache would corrupt attention with an "
                f"empty tensor instead of failing loudly."
            )
        cos = self.cos_cached[offset : offset + seq_len]
        sin = self.sin_cached[offset : offset + seq_len]
        if device is not None:
            cos, sin = cos.to(device), sin.to(device)
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin
