"""Batched autoregressive text generation using the preallocated KV cache, with
temperature / top-k / top-p sampling implemented by hand (no `model.generate()`)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nanoforge.model.gpt import GPT
from nanoforge.model.kv_cache import KVCache


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """logits: [B, vocab_size] — logits for the next token only. Returns [B, 1] token ids."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, k, dim=-1).values[:, -1, None]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = probs.cumsum(dim=-1)
        # drop tokens once the cumulative probability *before* them exceeds top_p, always
        # keeping at least the single highest-probability token
        sorted_mask = cumulative - probs > top_p
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate(
    model: GPT,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """idx: [B, T] prompt token ids (same length across the batch).
    Returns [B, T + max_new_tokens]."""
    model.eval()
    device = idx.device
    B, T = idx.shape

    cache = KVCache.from_model(
        model, batch_size=B, max_seq_len=T + max_new_tokens,
        device=device, dtype=next(model.parameters()).dtype,
    )

    # prefill: run the full prompt through once, populating the cache for every layer
    logits, _ = model(idx, kv_cache=cache)
    next_token = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
    generated = [next_token]

    # decode: one token at a time, reusing the cache instead of recomputing the whole sequence
    cur_token = next_token
    for _ in range(max_new_tokens - 1):
        logits, _ = model(cur_token, kv_cache=cache)
        next_token = _sample_next_token(logits[:, -1, :], temperature, top_k, top_p)
        generated.append(next_token)
        cur_token = next_token

    return torch.cat([idx, *generated], dim=1)
