# transformer-from-scratch

A GPT-style decoder-only transformer built block-by-block from first principles, plus a
hand-written Triton kernel that replaces PyTorch's default LayerNorm/softmax with a fused,
benchmarked alternative.

This is not another `nanoGPT` clone with a different README. The point of this repo is the
parts that don't come for free with `AutoModel.from_pretrained`:

- **A real byte-level BPE tokenizer**, trained from scratch (no `tiktoken`, no `sentencepiece`).
- **RoPE, causal self-attention, and a KV cache**, all implemented and unit-tested for
  numerical correctness (e.g. "generation with cache == generation without cache").
- **Label-smoothed cross-entropy implemented by hand** (manual log-softmax, manual NLL,
  manual smoothing term) instead of `nn.CrossEntropyLoss(label_smoothing=...)`.
- **Two hand-written Triton kernels** — a fused softmax and a fused LayerNorm with a custom
  forward *and* backward pass wired into `torch.autograd.Function` — each benchmarked against
  the naive PyTorch equivalent. See [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).
- **A real training loop**: mixed precision (`autocast` + `GradScaler`), gradient
  accumulation, linear warmup + cosine decay LR schedule (hand-rolled, not
  `torch.optim.lr_scheduler`), gradient clipping, checkpointing.
- **Batched autoregressive generation** with a preallocated KV cache and temperature /
  top-k / top-p sampling implemented by hand.

## Why this over another nanoGPT reimplementation

The transformer architecture itself is a solved, well-worn exercise at this point. The
differentiator here is everything *around* it: a kernel-level optimization with a rigorous
before/after benchmark table, and an inference path (KV cache, batched generation) that
actually matters in production LLM serving. That's the skill set this repo is meant to
demonstrate.

## Project layout

```
transformer-from-scratch/
├── configs/                   # YAML training configs
├── src/nanoforge/
│   ├── tokenizer/              # from-scratch byte-level BPE
│   ├── model/                  # attention, RoPE, blocks, GPT model, loss, KV cache
│   ├── data/                   # Dataset/DataLoader + corpus download
│   ├── kernels/                # Triton fused softmax + fused LayerNorm, + benchmark harness
│   ├── training/                # scheduler, trainer, config dataclass
│   ├── generate.py             # batched KV-cache generation
│   └── cli.py                  # `python -m nanoforge.cli {train,generate,tokenize,bench}`
├── scripts/                    # thin shell wrappers around the CLI
├── tests/                      # pytest — correctness checks, not just "it runs"
├── benchmarks/RESULTS.md        # naive-vs-Triton benchmark table
└── .github/workflows/ci.yml     # lint + CPU-only test suite
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e ".[dev]"

# 1. get a corpus (TinyShakespeare by default)
python -m nanoforge.cli download --dataset tinyshakespeare --out data/tinyshakespeare.txt

# 2. train a BPE tokenizer on it
python -m nanoforge.cli tokenize --input data/tinyshakespeare.txt --vocab-size 4096 \
    --out data/tokenizer

# 3. tokenize the corpus into binary train/val files (paths match configs/tiny_shakespeare.yaml)
python -m nanoforge.cli prepare --input data/tinyshakespeare.txt --tokenizer-dir data/tokenizer \
    --out data/tinyshakespeare_train.bin --val-out data/tinyshakespeare_val.bin

# 4. train the model
python -m nanoforge.cli train --config configs/tiny_shakespeare.yaml

# 5. generate
python -m nanoforge.cli generate --checkpoint checkpoints/ckpt.pt --prompt "ROMEO:" \
    --max-new-tokens 200 --top-k 40

# 6. benchmark the Triton kernels against naive PyTorch (requires a CUDA GPU)
python -m nanoforge.cli bench --sizes 1024,2048,4096,8192
```

## Correctness, not vibes

Every non-trivial component has a test that checks a *property*, not just that it runs:

| Component | What's actually verified |
|---|---|
| BPE tokenizer | `decode(encode(x)) == x` round-trip on held-out text |
| RoPE | rotation preserves vector norm (it's an orthogonal transform) |
| Causal attention | changing a future token does not change past logits |
| Label-smoothed loss | reduces exactly to `F.cross_entropy` when `smoothing=0` |
| KV cache | logits from cached step-by-step decoding match a full forward pass, to `1e-4` |
| Triton softmax / LayerNorm | forward output and backward gradients match the PyTorch reference within tolerance |

Run everything with `pytest`. GPU-only kernel tests auto-skip on CPU-only machines (including
CI) via a `requires_cuda` marker.

## Hardware target

Developed and benchmarked against a single RTX 3050 (8GB). The Triton kernels and training
loop are deliberately sized so the whole pipeline — tokenizer training through generation —
runs end-to-end on that card; `configs/tiny_shakespeare.yaml` reflects that budget.

## Status / roadmap

- [x] Tokenizer, model, loss, KV cache, training loop, generation
- [x] Fused Triton softmax kernel + benchmark
- [x] Fused Triton LayerNorm kernel (forward + backward) + benchmark
- [ ] Fill in `benchmarks/RESULTS.md` with real numbers from the target GPU
- [ ] FlashAttention-style fused attention kernel (softmax + QK^T + PV in one kernel)
- [ ] Speculative decoding on top of the existing KV cache path

## License

MIT — see [LICENSE](LICENSE).
