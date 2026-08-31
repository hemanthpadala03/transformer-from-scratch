"""Causal multi-head self-attention with RoPE and an optional preallocated KV cache.

Two backends are provided:
  - "sdpa" (default): `F.scaled_dot_product_attention`, PyTorch's fused, hardware-optimized
    attention kernel. This is what the real training/inference paths use.
  - "naive": the textbook `softmax(QK^T / sqrt(d)) V` written out by hand, with an explicit
    causal mask. This exists for tests, teaching, and as the thing `kernels/benchmark.py`
    compares the from-scratch Triton softmax kernel against — it's deliberately kept free of
    any CUDA/Triton dependency so the main model path never requires a GPU.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nanoforge.model.kv_cache import LayerKVCache
from nanoforge.model.rope import RotaryEmbedding, apply_rotary_pos_emb


def naive_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dropout_p: float = 0.0
) -> torch.Tensor:
    """q: [B, nh, Tq, hd], k/v: [B, nh, Tk, hd] with Tk >= Tq (Tk > Tq when decoding with a
    KV cache — the extra Tk - Tq keys are past, already-attended-to context)."""
    B, nh, Tq, hd = q.shape
    Tk = k.size(2)

    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd))  # [B, nh, Tq, Tk]

    past_len = Tk - Tq
    causal_mask = torch.triu(
        torch.ones(Tq, Tk, device=q.device, dtype=torch.bool), diagonal=past_len + 1
    )
    att = att.masked_fill(causal_mask, float("-inf"))

    att = F.softmax(att, dim=-1)
    if dropout_p > 0.0:
        att = F.dropout(att, p=dropout_p)
    return att @ v


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        n_embd: int,
        n_head: int,
        max_seq_len: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope_theta: float = 10000.0,
        backend: str = "sdpa",
    ) -> None:
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        if backend not in ("sdpa", "naive"):
            raise ValueError(f"unknown attention backend: {backend!r}")

        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.backend = backend

        self.qkv_proj = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=bias)
        self.attn_dropout = dropout
        self.resid_dropout = nn.Dropout(dropout)

        self.rope = RotaryEmbedding(self.head_dim, max_seq_len, theta=rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: LayerKVCache | None = None,
        cache_pos: int = 0,
    ) -> torch.Tensor:
        B, T, C = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # [B, nh, T, hd]
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(T, offset=cache_pos, device=x.device, dtype=q.dtype)
        q = apply_rotary_pos_emb(q, cos, sin)
        k = apply_rotary_pos_emb(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k, v, cache_pos)

        dropout_p = self.attn_dropout if self.training else 0.0
        Tk = k.size(2)
        if self.backend == "sdpa":
            if Tk == T:
                # no cached past tokens: q and k cover the same positions, so the built-in
                # is_causal shortcut (standard upper-triangular mask) is exactly right.
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
            else:
                # k includes Tk - T cached past tokens ahead of q. PyTorch's `is_causal=True`
                # does NOT reliably handle this Tq != Tk case (verified empirically — it does
                # not match a full non-cached forward pass), so build the mask explicitly:
                # query row i (absolute position (Tk - T) + i) may attend to key column j iff
                # j <= i + (Tk - T).
                causal_mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(
                    diagonal=Tk - T
                )
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=causal_mask, dropout_p=dropout_p
                )
        else:
            out = naive_attention(q, k, v, dropout_p=dropout_p)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(out))
