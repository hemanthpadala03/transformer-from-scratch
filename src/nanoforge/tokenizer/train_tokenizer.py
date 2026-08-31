"""CLI entry point: train a ByteLevelBPETokenizer on a text corpus and save it to disk.

Usage:
    python -m nanoforge.tokenizer.train_tokenizer \
        --input data/tinyshakespeare.txt --vocab-size 4096 --out data/tokenizer
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nanoforge.tokenizer.bpe import ByteLevelBPETokenizer

# byte-level BPE tokens (e.g. "Ġ" for a leading space) can fall outside the default Windows
# console codepage (cp1252); force utf-8 so verbose training output never crashes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="path to a UTF-8 text corpus")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    text = args.input.read_text(encoding="utf-8")
    print(f"training BPE on {len(text):,} characters -> target vocab {args.vocab_size}")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(text, vocab_size=args.vocab_size, verbose=args.verbose)
    tokenizer.save(args.out)
    print(
        f"saved tokenizer ({tokenizer.vocab_size} tokens, {len(tokenizer.merges)} merges) "
        f"-> {args.out}"
    )

    # smoke test: round-trip a sample of the corpus
    sample = text[:500]
    ids = tokenizer.encode(sample)
    assert tokenizer.decode(ids) == sample, "encode/decode round trip failed on training sample"
    print(f"round-trip check OK ({len(sample)} chars -> {len(ids)} tokens)")


if __name__ == "__main__":
    main()
