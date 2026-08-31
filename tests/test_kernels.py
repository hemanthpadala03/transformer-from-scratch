import pytest
import torch

from nanoforge.kernels.fused_layernorm_triton import TRITON_AVAILABLE, triton_layer_norm
from nanoforge.kernels.fused_softmax_triton import softmax_lastdim

requires_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_AVAILABLE),
    reason="requires a CUDA GPU with triton installed",
)


@requires_cuda
@pytest.mark.requires_cuda
def test_triton_softmax_matches_torch():
    x = torch.randn(64, 512, device="cuda")
    ref = torch.softmax(x, dim=-1)
    out = softmax_lastdim(x)
    assert torch.allclose(ref, out, atol=1e-4, rtol=1e-4)


@requires_cuda
@pytest.mark.requires_cuda
def test_triton_layernorm_forward_and_backward():
    torch.manual_seed(0)
    x = torch.randn(64, 256, device="cuda", requires_grad=True)
    w = torch.randn(256, device="cuda", requires_grad=True)
    b = torch.randn(256, device="cuda", requires_grad=True)
    dy = torch.randn(64, 256, device="cuda")

    ref = torch.nn.functional.layer_norm(x, (256,), w, b)
    out = triton_layer_norm(x, w, b)
    assert torch.allclose(ref, out, atol=1e-3, rtol=1e-3)

    ref.backward(dy, retain_graph=True)
    dx_ref = x.grad.clone()
    x.grad = None

    out.backward(dy)
    dx_out = x.grad.clone()
    assert torch.allclose(dx_ref, dx_out, atol=1e-3, rtol=1e-3)
