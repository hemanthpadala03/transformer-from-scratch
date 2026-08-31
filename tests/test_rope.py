import torch

from nanoforge.model.rope import RotaryEmbedding, apply_rotary_pos_emb


def test_rope_preserves_norm():
    head_dim = 16
    seq_len = 10
    rope = RotaryEmbedding(head_dim, max_seq_len=seq_len)
    x = torch.randn(2, 4, seq_len, head_dim)  # [B, n_head, T, head_dim]
    cos, sin = rope(seq_len)
    x_rot = apply_rotary_pos_emb(x, cos, sin)
    assert torch.allclose(x.norm(dim=-1), x_rot.norm(dim=-1), atol=1e-4)


def test_rope_relative_position_invariance():
    """q_m . k_n after RoPE should depend only on the offset (m - n), not the absolute positions."""
    head_dim = 16
    rope = RotaryEmbedding(head_dim, max_seq_len=50)
    torch.manual_seed(0)
    q_vec = torch.randn(1, 1, 1, head_dim)
    k_vec = torch.randn(1, 1, 1, head_dim)

    def dot_at(m: int, n: int) -> float:
        cos_m, sin_m = rope(1, offset=m)
        cos_n, sin_n = rope(1, offset=n)
        q_rot = apply_rotary_pos_emb(q_vec, cos_m, sin_m)
        k_rot = apply_rotary_pos_emb(k_vec, cos_n, sin_n)
        return (q_rot * k_rot).sum().item()

    a = dot_at(5, 2)    # offset 3
    b = dot_at(20, 17)  # offset 3
    assert abs(a - b) < 1e-3
