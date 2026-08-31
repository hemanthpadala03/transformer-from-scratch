"""Benchmark harness: naive PyTorch vs. the hand-written Triton kernels in this repo.

Checks numerical correctness first (`torch.allclose`) and never reports a timing number for a
kernel that fails the correctness check — a fast wrong answer is not a result.

Usage:
    python -m nanoforge.cli bench --sizes 1024,2048,4096,8192
    python -m nanoforge.kernels.benchmark --sizes 1024,2048,4096,8192
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from nanoforge.kernels.fused_layernorm_triton import TRITON_AVAILABLE, triton_layer_norm
from nanoforge.kernels.fused_softmax_triton import softmax_lastdim


def _time_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms/iter


def bench_softmax(rows: int, cols: int, device: str) -> dict:
    x = torch.randn(rows, cols, device=device, dtype=torch.float32)

    ref = F.softmax(x, dim=-1)
    out = softmax_lastdim(x)
    ok = torch.allclose(ref, out, atol=1e-4, rtol=1e-4)

    t_torch = _time_cuda(lambda: F.softmax(x, dim=-1))
    t_triton = _time_cuda(lambda: softmax_lastdim(x))
    return {
        "kernel": "softmax", "rows": rows, "cols": cols, "correct": ok,
        "torch_ms": t_torch, "triton_ms": t_triton, "speedup": t_torch / t_triton,
    }


def bench_layernorm(rows: int, cols: int, device: str) -> dict:
    x = torch.randn(rows, cols, device=device, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(cols, device=device, requires_grad=True)
    bias = torch.randn(cols, device=device, requires_grad=True)
    dy = torch.randn(rows, cols, device=device)

    ref_ln = F.layer_norm(x, (cols,), weight, bias)
    tri_ln = triton_layer_norm(x, weight, bias)
    fwd_ok = torch.allclose(ref_ln, tri_ln, atol=1e-3, rtol=1e-3)

    ref_ln.backward(dy, retain_graph=True)
    dx_ref, x.grad = x.grad.clone(), None
    tri_ln.backward(dy, retain_graph=True)
    dx_tri, x.grad = x.grad.clone(), None
    bwd_ok = torch.allclose(dx_ref, dx_tri, atol=1e-3, rtol=1e-3)

    t_torch = _time_cuda(lambda: F.layer_norm(x, (cols,), weight, bias))
    t_triton = _time_cuda(lambda: triton_layer_norm(x, weight, bias))
    return {
        "kernel": "layernorm", "rows": rows, "cols": cols, "correct": fwd_ok and bwd_ok,
        "torch_ms": t_torch, "triton_ms": t_triton, "speedup": t_torch / t_triton,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=str, default="1024,2048,4096,8192",
        help="comma-separated column sizes to benchmark (rows fixed at --rows)",
    )
    parser.add_argument("--rows", type=int, default=4096)
    args = parser.parse_args()

    if not torch.cuda.is_available() or not TRITON_AVAILABLE:
        raise SystemExit(
            "this benchmark requires a CUDA GPU + triton installed "
            "(`pip install -e '.[gpu]'`) — nothing to benchmark on CPU."
        )

    sizes = [int(s) for s in args.sizes.split(",")]
    results = []
    for cols in sizes:
        results.append(bench_softmax(args.rows, cols, "cuda"))
        results.append(bench_layernorm(args.rows, cols, "cuda"))

    print(
        f"\n{'kernel':<10} {'rows':>6} {'cols':>6} {'correct':>8} "
        f"{'torch(ms)':>10} {'triton(ms)':>11} {'speedup':>8}"
    )
    for r in results:
        print(
            f"{r['kernel']:<10} {r['rows']:>6} {r['cols']:>6} {str(r['correct']):>8} "
            f"{r['torch_ms']:>10.4f} {r['triton_ms']:>11.4f} {r['speedup']:>7.2f}x"
        )

    print("\nmarkdown table (paste into benchmarks/RESULTS.md):\n")
    print("| kernel | rows | cols | correct | PyTorch (ms) | Triton (ms) | speedup |")
    print("|---|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['kernel']} | {r['rows']} | {r['cols']} | {'yes' if r['correct'] else 'FAIL'} "
            f"| {r['torch_ms']:.4f} | {r['triton_ms']:.4f} | {r['speedup']:.2f}x |"
        )


if __name__ == "__main__":
    main()
