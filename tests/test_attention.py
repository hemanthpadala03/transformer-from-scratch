import torch

from nanoforge.model.attention import CausalSelfAttention


def test_causal_mask_blocks_future_tokens():
    torch.manual_seed(0)
    attn = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16)
    attn.eval()

    x = torch.randn(1, 8, 32)
    out_full = attn(x)

    x_perturbed = x.clone()
    x_perturbed[:, -1, :] += 10.0  # perturb only the LAST token
    out_perturbed = attn(x_perturbed)

    # every position except the last should be unaffected by a change to a future (last) token
    assert torch.allclose(out_full[:, :-1, :], out_perturbed[:, :-1, :], atol=1e-5)
    assert not torch.allclose(out_full[:, -1, :], out_perturbed[:, -1, :])


def test_output_shape():
    attn = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16)
    x = torch.randn(3, 10, 32)
    out = attn(x)
    assert out.shape == (3, 10, 32)


def test_naive_backend_matches_sdpa_backend():
    torch.manual_seed(0)
    attn_sdpa = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16, backend="sdpa")
    attn_sdpa.eval()

    attn_naive = CausalSelfAttention(n_embd=32, n_head=4, max_seq_len=16, backend="naive")
    attn_naive.eval()
    attn_naive.load_state_dict(attn_sdpa.state_dict())

    x = torch.randn(2, 6, 32)
    out_sdpa = attn_sdpa(x)
    out_naive = attn_naive(x)
    assert torch.allclose(out_sdpa, out_naive, atol=1e-4)
