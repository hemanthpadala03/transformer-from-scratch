"""A hand-written Triton kernel for row-wise softmax, fused into a single kernel launch.

`torch.softmax` is already a fused CUDA kernel in modern PyTorch, so this is deliberately
benchmarked head-to-head rather than assumed to win by default — see `kernels/benchmark.py`
and `benchmarks/RESULTS.md` for the actual numbers on the target GPU. The point of this file is
the kernel itself: one program per row, a numerically-stable softmax computed entirely in
on-chip SRAM (no intermediate writes to global memory), with the block size picked per-call to
cover the row in a single tile.

This kernel is forward-only (no custom backward) — it's used for inference-time paths and for
the benchmark, not spliced into the trainable model (see `fused_layernorm_triton.py` for a
kernel with a full autograd-compatible backward pass).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only on machines without triton / a GPU
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _softmax_kernel(
        out_ptr,
        in_ptr,
        in_row_stride,
        out_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        row_start_ptr = in_ptr + row_idx * in_row_stride

        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols
        row = tl.load(input_ptrs, mask=mask, other=-float("inf"))

        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_out = numerator / denominator

        out_row_start_ptr = out_ptr + row_idx * out_row_stride
        output_ptrs = out_row_start_ptr + col_offsets
        tl.store(output_ptrs, softmax_out, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Row-wise softmax over the last dimension of a 2D tensor, in a single Triton kernel
    launch (one program per row)."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("triton is not installed — `pip install -e '.[gpu]'` on a CUDA machine")
    if x.ndim != 2:
        raise ValueError("triton_softmax expects a 2D tensor; reshape leading dims first")
    if not x.is_cuda:
        raise ValueError("triton_softmax requires a CUDA tensor")

    x = x.contiguous()
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    _softmax_kernel[(n_rows,)](
        out,
        x,
        x.stride(0),
        out.stride(0),
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return out


def softmax_lastdim(x: torch.Tensor) -> torch.Tensor:
    """Applies `triton_softmax` over the last dim of an arbitrary-rank tensor by flattening the
    leading dims — the shape attention actually needs (softmax over the key dimension of a
    [B, n_head, T, T] score tensor)."""
    orig_shape = x.shape
    out = triton_softmax(x.reshape(-1, orig_shape[-1]))
    return out.view(orig_shape)
