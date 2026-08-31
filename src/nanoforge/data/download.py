"""Downloads the TinyShakespeare corpus (Karpathy's char-rnn dataset) for local training."""

from __future__ import annotations

from pathlib import Path

import requests

_TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_tinyshakespeare(out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        print(f"{out_path} already exists, skipping download")
        return out_path

    print(f"downloading TinyShakespeare -> {out_path}")
    resp = requests.get(_TINYSHAKESPEARE_URL, timeout=30)
    resp.raise_for_status()
    out_path.write_text(resp.text, encoding="utf-8")
    print(f"saved {len(resp.text):,} characters")
    return out_path
