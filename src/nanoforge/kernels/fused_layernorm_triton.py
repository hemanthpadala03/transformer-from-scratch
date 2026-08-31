"""A hand-written Triton LayerNorm: forward AND backward kernels, wired into a custom
`torch.autograd.Function` so it's a drop-in, trainable replacement for `nn.LayerNorm`.

This is deliberately the deeper of the two kernels in this repo (`fused_softmax_triton.py` is
forward-only): a fused *and differentiable* kernel is what's actually required to use a custom
op inside a real training loop, not just an inference-time optimization.

Forward: one program per row computes mean/var in a single pass, normalizes, applies the affine
transform, and caches `mean`/`rstd` for the backward pass (avoiding recomputation).

Backward: recomputes `xhat = (x - mean) * rstd` and applies the standard LayerNorm backward
formula (dx depends on the row's mean of `xhat * (weight * dy)` and mean of `weight * dy`); the
per-row contributions to dweight/dbias are accumulated across rows with `tl.atomic_add`. The
official Triton tutorial buckets rows into groups to reduce atomic contention under high batch
sizes — this is the simpler, still-correct single-accumulator version.
"""

from __future__ import annotations

import torch
from torch import nn

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only on machines without triton / a GPU
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _layer_norm_fwd_kernel(
        x_ptr, y_ptr, w_ptr, b_ptr, mean_ptr, rstd_ptr,
        stride_row,
        n_cols, eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_ptr += row * stride_row
        y_ptr += row * stride_row

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=0) / n_cols
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)

        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, rstd)

        w = tl.load(w_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        xhat = (x - mean) * rstd
        y = xhat * w + b
        tl.store(y_ptr + cols, y, mask=mask)

    @triton.jit
    def _layer_norm_bwd_kernel(
        dx_ptr, dy_ptr, x_ptr, w_ptr, mean_ptr, rstd_ptr,
        dw_ptr, db_ptr,
        stride_row,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        x_ptr += row * stride_row
        dy_ptr += row * stride_row
        dx_ptr += row * stride_row

        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols

        x = tl.load(x_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + row)
        rstd = tl.load(rstd_ptr + row)

        xhat = (x - mean) * rstd
        wdy = w * dy

        c1 = tl.sum(tl.where(mask, xhat * wdy, 0.0), axis=0) / n_cols
        c2 = tl.sum(tl.where(mask, wdy, 0.0), axis=0) / n_cols
        dx = (wdy - (xhat * c1 + c2)) * rstd
        tl.store(dx_ptr + cols, dx, mask=mask)

        tl.atomic_add(dw_ptr + cols, dy * xhat, mask=mask)
        tl.atomic_add(db_ptr + cols, dy, mask=mask)


class _TritonLayerNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1]).contiguous()
        n_rows, n_cols = x2d.shape

        y = torch.empty_like(x2d)
        mean = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(n_cols)
        _layer_norm_fwd_kernel[(n_rows,)](
            x2d, y, weight, bias, mean, rstd,
            x2d.stride(0), n_cols, eps,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        ctx.save_for_backward(x2d, weight, mean, rstd)
        ctx.orig_shape = orig_shape
        ctx.block_size = BLOCK_SIZE
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        x2d, weight, mean, rstd = ctx.saved_tensors
        n_rows, n_cols = x2d.shape
        dy2d = dy.reshape(-1, n_cols).contiguous()

        dx = torch.empty_like(x2d)
        dw = torch.zeros(n_cols, dtype=torch.float32, device=x2d.device)
        db = torch.zeros(n_cols, dtype=torch.float32, device=x2d.device)

        _layer_norm_bwd_kernel[(n_rows,)](
            dx, dy2d, x2d, weight, mean, rstd,
            dw, db,
            x2d.stride(0), n_cols,
            BLOCK_SIZE=ctx.block_size,
        )

        dx = dx.view(ctx.orig_shape)
        return dx, dw.to(weight.dtype), db.to(weight.dtype), None


def triton_layer_norm(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not installed — `pip install -e '.[gpu]'` on a CUDA machine")
    return _TritonLayerNormFn.apply(x, weight, bias, eps)


class TritonLayerNorm(nn.Module):
    """Drop-in replacement for `nn.LayerNorm` (always with an affine bias), backed by the
    fused Triton kernel above."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_layer_norm(x, self.weight, self.bias, self.eps)
