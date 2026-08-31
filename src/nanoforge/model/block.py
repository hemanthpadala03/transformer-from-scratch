"""A single pre-norm transformer decoder block: attn + residual, then MLP + residual."""

from __future__ import annotations

import torch
from torch import nn

from nanoforge.model.attention import CausalSelfAttention
from nanoforge.model.kv_cache import LayerKVCache
from nanoforge.model.mlp import MLP


class Block(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        max_seq_len: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd, bias=bias)
        self.attn = CausalSelfAttention(n_embd, n_head, max_seq_len, dropout, bias, rope_theta)
        self.ln_2 = nn.LayerNorm(n_embd, bias=bias)
        self.mlp = MLP(n_embd, dropout, bias)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        cache_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), kv_cache=kv_cache, cache_pos=cache_pos)
        x = x + self.mlp(self.ln_2(x))
        return x
