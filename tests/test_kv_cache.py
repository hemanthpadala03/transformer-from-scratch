import torch

from nanoforge.model.gpt import GPT
from nanoforge.model.kv_cache import KVCache


def _build_tiny_model() -> GPT:
    torch.manual_seed(0)
    model = GPT(
        vocab_size=64, n_layer=2, n_head=2, n_embd=32, max_seq_len=32,
        dropout=0.0, bias=False, rope_theta=10000.0,
    )
    model.eval()
    return model


def test_cached_generation_matches_full_forward():
    model = _build_tiny_model()
    torch.manual_seed(1)
    idx = torch.randint(0, 64, (2, 10))

    with torch.no_grad():
        full_logits, _ = model(idx)  # logits for the LAST position, from a full forward pass

    cache = KVCache.from_model(
        model, batch_size=2, max_seq_len=10, device=idx.device, dtype=torch.float32
    )
    with torch.no_grad():
        for t in range(10):
            step_logits, _ = model(idx[:, t : t + 1], kv_cache=cache)

    # feeding the whole sequence one token at a time through the cache should land on the same
    # logits as a single full forward pass over the whole sequence
    assert torch.allclose(full_logits, step_logits, atol=1e-4)


def test_cache_overflow_raises():
    model = _build_tiny_model()
    idx = torch.randint(0, 64, (1, 5))
    cache = KVCache.from_model(
        model, batch_size=1, max_seq_len=5, device=idx.device, dtype=torch.float32
    )

    with torch.no_grad():
        model(idx, kv_cache=cache)  # fills the cache exactly to capacity
        try:
            model(idx[:, :1], kv_cache=cache)  # one more token should overflow
        except ValueError:
            pass
        else:
            raise AssertionError("expected KV cache overflow to raise ValueError")
