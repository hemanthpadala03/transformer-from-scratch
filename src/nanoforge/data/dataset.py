"""A custom `Dataset` over a pre-tokenized, memory-mapped binary corpus, plus the prep function
that turns raw text into that binary format using the from-scratch BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from nanoforge.tokenizer.bpe import ByteLevelBPETokenizer


class TokenizedTextDataset(Dataset):
    """Random fixed-length (x, y) chunks of a memory-mapped uint16 token array, where y is x
    shifted one token to the right (the standard next-token-prediction training pair)."""

    def __init__(self, bin_path: str | Path, block_size: int) -> None:
        self.bin_path = Path(bin_path)
        self.block_size = block_size
        self._data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")

    def __len__(self) -> int:
        return max(0, len(self._data) - self.block_size - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self._data[idx : idx + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


def make_dataloader(
    bin_path: str | Path,
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = TokenizedTextDataset(bin_path, block_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def prepare_bin_file(
    text_path: str | Path,
    tokenizer_dir: str | Path,
    out_bin_path: str | Path,
    val_bin_path: str | Path | None = None,
    val_fraction: float = 0.1,
) -> None:
    """Tokenizes `text_path` with the trained tokenizer at `tokenizer_dir` and writes the
    resulting token ids to `out_bin_path` as a flat uint16 array. If `val_bin_path` is given,
    holds out the last `val_fraction` of tokens as a validation split instead."""
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_dir)
    if tokenizer.vocab_size > 65536:
        raise ValueError("vocab_size > 65536 doesn't fit in uint16 — widen the dtype below")

    text = Path(text_path).read_text(encoding="utf-8")
    ids = np.array(tokenizer.encode(text), dtype=np.uint16)

    if val_bin_path is None:
        ids.tofile(out_bin_path)
        print(f"wrote {len(ids):,} tokens -> {out_bin_path}")
        return

    split = int(len(ids) * (1.0 - val_fraction))
    train_ids, val_ids = ids[:split], ids[split:]
    train_ids.tofile(out_bin_path)
    val_ids.tofile(val_bin_path)
    print(f"wrote {len(train_ids):,} train tokens -> {out_bin_path}")
    print(f"wrote {len(val_ids):,} val tokens -> {val_bin_path}")
