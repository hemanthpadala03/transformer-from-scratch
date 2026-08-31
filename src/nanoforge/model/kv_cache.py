"""Preallocated key/value cache for autoregressive decoding.

Without a cache, generating token T+1 requires re-running the full forward pass over all T
previous tokens — O(T^2) total work to generate T tokens. With a cache, each new token only
computes attention against previously-cached K/V tensors, making per-token generation O(1) in
the number of past tokens instead of O(T).
"""

from __future__ import annotations

import torch


class LayerKVCache:
    """K/V cache for a single transformer layer, preallocated to `max_seq_len`."""

    def __init__(
        self,
        batch_size: int,
        n_head: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        shape = (batch_size, n_head, max_seq_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_seq_len = max_seq_len

    def update(
        self, k: torch.Tensor, v: torch.Tensor, pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Writes k/v for the new tokens at `pos` and returns the full cached k/v up to
        `pos + new_len`."""
        new_len = k.size(2)
        end = pos + new_len
        if end > self.max_seq_len:
            raise ValueError(
                f"KV cache overflow: tried to write up to position {end}, but the cache was "
                f"preallocated for max_seq_len={self.max_seq_len}"
            )
        self.k[:, :, pos:end, :] = k
        self.v[:, :, pos:end, :] = v
        return self.k[:, :, :end, :], self.v[:, :, :end, :]


class KVCache:
    """One `LayerKVCache` per transformer layer, plus the shared decode position."""

    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        n_head: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.layers = [
            LayerKVCache(batch_size, n_head, max_seq_len, head_dim, device, dtype)
            for _ in range(n_layer)
        ]
        self.length = 0  # number of tokens already written into every layer's cache

    @classmethod
    def from_model(cls, model, batch_size: int, max_seq_len: int, device, dtype) -> KVCache:
        n_layer = len(model.blocks)
        n_head = model.blocks[0].attn.n_head
        head_dim = model.blocks[0].attn.head_dim
        return cls(n_layer, batch_size, n_head, max_seq_len, head_dim, device, dtype)
