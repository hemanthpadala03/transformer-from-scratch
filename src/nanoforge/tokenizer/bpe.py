"""
Byte-level BPE tokenizer, implemented from scratch (no tiktoken / sentencepiece / HF tokenizers).

Follows the same high-level recipe as GPT-2's tokenizer:
  1. Map raw bytes (0-255) to a bijective set of printable unicode characters, so BPE always
     operates on a clean string alphabet regardless of input encoding.
  2. Pre-tokenize with a regex that keeps words, numbers, contractions and whitespace runs
     from merging into each other, since merging "dog." and " the" is rarely what you want.
  3. Learn merges greedily: repeatedly merge the most frequent adjacent symbol pair until the
     target vocab size is reached.
  4. Encoding replays the learned merges in the order they were learned; decoding is the
     literal inverse of steps 1-2.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import regex as re

# GPT-2's pre-tokenization pattern: keeps contractions, words, numbers, punctuation runs and
# whitespace from merging into each other before BPE ever sees them.
_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def _bytes_to_unicode() -> dict[int, str]:
    """Bijective byte(0-255) -> printable-unicode-char map, so BPE never has to deal with
    unprintable / control bytes directly. Same trick GPT-2 uses."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_BYTE_TO_UNICODE = _bytes_to_unicode()
_UNICODE_TO_BYTE = {v: k for k, v in _BYTE_TO_UNICODE.items()}


def _get_pair_counts(word_freqs: dict[tuple[str, ...], int]) -> Counter:
    pairs: Counter = Counter()
    for word, freq in word_freqs.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    return pairs


def _merge_word(word: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    merged = "".join(pair)
    out: list[str] = []
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
            out.append(merged)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class ByteLevelBPETokenizer:
    """A byte-level BPE tokenizer, trained and run with only the standard library + `regex`."""

    def __init__(self) -> None:
        # symbol -> id, seeded with the 256 raw bytes so any input is always encodable.
        self.token_to_id: dict[str, int] = {
            _BYTE_TO_UNICODE[b]: i for i, b in enumerate(range(256))
        }
        self.id_to_token: dict[int, str] = {i: t for t, i in self.token_to_id.items()}
        # merges in the order they were learned — encode() replays them in this order.
        self.merges: list[tuple[str, str]] = []
        self._merge_rank: dict[tuple[str, str], int] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    # ------------------------------------------------------------------ training

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the raw byte alphabet)")

        word_freqs: Counter = Counter()
        for chunk in _SPLIT_PATTERN.findall(text):
            byte_symbols = tuple(_BYTE_TO_UNICODE[b] for b in chunk.encode("utf-8"))
            word_freqs[byte_symbols] += 1

        num_merges = vocab_size - self.vocab_size
        for i in range(num_merges):
            pair_counts = _get_pair_counts(word_freqs)
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]

            new_token = "".join(best_pair)
            new_id = len(self.token_to_id)
            self.token_to_id[new_token] = new_id
            self.id_to_token[new_id] = new_token
            self.merges.append(best_pair)
            self._merge_rank[best_pair] = len(self.merges) - 1

            word_freqs = Counter(
                {_merge_word(word, best_pair): freq for word, freq in word_freqs.items()}
            )
            if verbose and (i % 100 == 0 or i == num_merges - 1):
                print(
                    f"merge {i + 1}/{num_merges}: {best_pair} -> {new_token!r} "
                    f"(count={best_count}, vocab_size={self.vocab_size})"
                )

    # ------------------------------------------------------------------ encode / decode

    def _apply_merges(self, word: tuple[str, ...]) -> tuple[str, ...]:
        symbols = list(word)
        while len(symbols) > 1:
            pairs = list(zip(symbols, symbols[1:]))
            ranked = [(self._merge_rank[p], p) for p in pairs if p in self._merge_rank]
            if not ranked:
                break
            _, best_pair = min(ranked)
            symbols = list(_merge_word(tuple(symbols), best_pair))
        return tuple(symbols)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in _SPLIT_PATTERN.findall(text):
            byte_symbols = tuple(_BYTE_TO_UNICODE[b] for b in chunk.encode("utf-8"))
            for symbol in self._apply_merges(byte_symbols):
                ids.append(self.token_to_id[symbol])
        return ids

    def decode(self, ids: list[int]) -> str:
        symbols = "".join(self.id_to_token[i] for i in ids)
        raw_bytes = bytes(_UNICODE_TO_BYTE[ch] for ch in symbols)
        return raw_bytes.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ persistence

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "vocab.json").write_text(
            json.dumps(self.token_to_id, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out_dir / "merges.txt").write_text(
            "\n".join(f"{a} {b}" for a, b in self.merges), encoding="utf-8"
        )

    @classmethod
    def load(cls, in_dir: str | Path) -> ByteLevelBPETokenizer:
        in_dir = Path(in_dir)
        tok = cls()
        tok.token_to_id = json.loads((in_dir / "vocab.json").read_text(encoding="utf-8"))
        tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
        merges_text = (in_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
        tok.merges = [tuple(line.split(" ", 1)) for line in merges_text if line.strip()]
        tok._merge_rank = {pair: rank for rank, pair in enumerate(tok.merges)}
        return tok
