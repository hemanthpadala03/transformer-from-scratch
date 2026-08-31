"""Command-line entry point:

`python -m nanoforge.cli {download,tokenize,prepare,train,generate,bench}`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# byte-level BPE tokens (e.g. "Ġ" for a leading space) and generated text can contain
# characters outside the default Windows console codepage (cp1252); force utf-8 so printing
# them never crashes the CLI.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _cmd_download(args: argparse.Namespace) -> None:
    from nanoforge.data.download import download_tinyshakespeare

    download_tinyshakespeare(args.out)


def _cmd_tokenize(args: argparse.Namespace) -> None:
    from nanoforge.tokenizer.bpe import ByteLevelBPETokenizer

    text = args.input.read_text(encoding="utf-8")
    tok = ByteLevelBPETokenizer()
    tok.train(text, vocab_size=args.vocab_size, verbose=True)
    tok.save(args.out)
    print(f"saved tokenizer ({tok.vocab_size} tokens) -> {args.out}")


def _cmd_prepare(args: argparse.Namespace) -> None:
    from nanoforge.data.dataset import prepare_bin_file

    prepare_bin_file(
        args.input, args.tokenizer_dir, args.out,
        val_bin_path=args.val_out, val_fraction=args.val_fraction,
    )


def _cmd_train(args: argparse.Namespace) -> None:
    from nanoforge.training.config import Config
    from nanoforge.training.trainer import train

    cfg = Config.from_yaml(args.config)
    train(cfg)


def _cmd_generate(args: argparse.Namespace) -> None:
    from nanoforge.generate import generate
    from nanoforge.model.gpt import GPT
    from nanoforge.tokenizer.bpe import ByteLevelBPETokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # weights_only=False: this checkpoint pickles our own Config dataclass, not just tensors.
    # Only ever load checkpoints you trained yourself.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    tokenizer = ByteLevelBPETokenizer.load(cfg.data.tokenizer_dir)
    prompt_ids = tokenizer.encode(args.prompt)

    # RoPE's cos/sin cache is preallocated to max_seq_len at construction time, so it must
    # cover every position generation will touch — not just the training block_size, which
    # would silently truncate generation once prompt_len + step exceeds it.
    max_seq_len = max(cfg.data.block_size, len(prompt_ids) + args.max_new_tokens)
    model = GPT(
        vocab_size=cfg.model.vocab_size, n_layer=cfg.model.n_layer, n_head=cfg.model.n_head,
        n_embd=cfg.model.n_embd, max_seq_len=max_seq_len, dropout=0.0,
        bias=cfg.model.bias, rope_theta=cfg.model.rope_theta,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ids = torch.tensor([prompt_ids], device=device)
    out = generate(
        model, ids, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
    )
    print(tokenizer.decode(out[0].tolist()))


def _cmd_bench(args: argparse.Namespace) -> None:
    import sys

    sys.argv = ["bench", "--sizes", args.sizes, "--rows", str(args.rows)]
    from nanoforge.kernels.benchmark import main as bench_main

    bench_main()


def main() -> None:
    parser = argparse.ArgumentParser(prog="nanoforge")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download a text corpus")
    p.add_argument("--dataset", choices=["tinyshakespeare"], default="tinyshakespeare")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("tokenize", help="train the BPE tokenizer on a corpus")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--vocab-size", type=int, default=4096)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=_cmd_tokenize)

    p = sub.add_parser("prepare", help="tokenize a corpus into binary train/val files")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="output path for the train split")
    p.add_argument("--val-out", type=Path, default=None, help="output path for the val split")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.set_defaults(func=_cmd_prepare)

    p = sub.add_parser("train", help="train the model")
    p.add_argument("--config", type=str, required=True)
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("generate", help="generate text from a checkpoint")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default="")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("bench", help="benchmark the Triton kernels vs. naive PyTorch")
    p.add_argument("--sizes", type=str, default="1024,2048,4096,8192")
    p.add_argument("--rows", type=int, default=4096)
    p.set_defaults(func=_cmd_bench)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
