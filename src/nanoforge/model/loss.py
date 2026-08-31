"""Label-smoothed cross-entropy, implemented by hand — no `nn.CrossEntropyLoss`.

log-softmax is computed manually with the standard max-subtraction trick for numerical
stability; label smoothing mixes the true-label NLL with a uniform-target NLL term, as in
"Rethinking the Inception Architecture" (Szegedy et al., 2016) and the original "Attention Is
All You Need" training recipe.
"""

from __future__ import annotations

import torch


def _log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """log(softmax(x)) = x - max(x) - log(sum(exp(x - max(x)))), computed manually."""
    max_logits = logits.max(dim=dim, keepdim=True).values
    shifted = logits - max_logits
    log_sum_exp = shifted.exp().sum(dim=dim, keepdim=True).log()
    return shifted - log_sum_exp


def label_smoothed_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.0,
    ignore_index: int = -1,
) -> torch.Tensor:
    """
    logits:  [N, vocab_size]
    targets: [N] integer class indices; entries equal to `ignore_index` are excluded (padding).

    loss_i = (1 - smoothing) * nll_i + smoothing * mean_over_classes(-log_prob_i)

    Equivalent to cross-entropy against the soft target distribution
        (1 - smoothing) * one_hot(target) + smoothing / vocab_size
    but computed directly against the true class plus a uniform term, without ever
    materializing a [N, vocab_size] one-hot tensor.
    """
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("smoothing must be in [0, 1)")

    mask = targets != ignore_index
    if not mask.any():
        return logits.sum() * 0.0  # no valid targets in this batch; keep the autograd graph alive

    logits = logits[mask]
    targets = targets[mask]

    log_probs = _log_softmax(logits, dim=-1)                                     # [N_valid, V]
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)      # [N_valid]
    smooth = -log_probs.mean(dim=-1)                                              # [N_valid]

    loss = (1.0 - smoothing) * nll + smoothing * smooth
    return loss.mean()
