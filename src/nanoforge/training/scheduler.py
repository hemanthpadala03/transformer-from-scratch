"""Hand-rolled linear-warmup + cosine-decay learning rate schedule — a single pure function
called once per optimizer step, deliberately not `torch.optim.lr_scheduler`."""

from __future__ import annotations

import math


def get_lr(
    it: int,
    warmup_iters: int,
    lr_decay_iters: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1 -> 0
    return min_lr + coeff * (max_lr - min_lr)
