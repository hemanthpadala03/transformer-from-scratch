"""GPT-style decoder-only transformer: token embedding -> N pre-norm blocks -> final norm ->
weight-tied LM head."""

from __future__ import annotations

import math

import torch
from torch import nn

from nanoforge.model.block import Block
from nanoforge.model.kv_cache import KVCache
from nanoforge.model.loss import label_smoothed_cross_entropy


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_layer: int,
        n_head: int,
        n_embd: int,
        max_seq_len: int,
        dropout: float = 0.0,
        bias: bool = False,
        rope_theta: float = 10000.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.label_smoothing = label_smoothing

        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, max_seq_len, dropout, bias, rope_theta) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd, bias=bias)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight  # weight tying (Press & Wolf, 2017)

        self.apply(self._init_weights)
        # scaled init for residual-stream projections, as in GPT-2, so residual variance
        # doesn't grow with depth
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.token_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
    ):
        cache_pos = kv_cache.length if kv_cache is not None else 0

        x = self.drop(self.token_emb(idx))
        for i, block in enumerate(self.blocks):
            layer_cache = kv_cache.layers[i] if kv_cache is not None else None
            x = block(x, kv_cache=layer_cache, cache_pos=cache_pos)
        x = self.ln_f(x)

        if kv_cache is not None:
            kv_cache.length += idx.size(1)

        if targets is not None:
            logits = self.lm_head(x)
            loss = label_smoothed_cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                smoothing=self.label_smoothing,
                ignore_index=-1,
            )
            return logits, loss

        # inference: only the last position's logits are ever needed, so skip computing
        # (and materializing) logits for the rest of the sequence.
        logits = self.lm_head(x[:, [-1], :])
        return logits, None
