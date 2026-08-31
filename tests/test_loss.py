import torch
import torch.nn.functional as F

from nanoforge.model.loss import label_smoothed_cross_entropy


def test_matches_cross_entropy_when_smoothing_zero():
    torch.manual_seed(0)
    logits = torch.randn(20, 50)
    targets = torch.randint(0, 50, (20,))

    ours = label_smoothed_cross_entropy(logits, targets, smoothing=0.0)
    ref = F.cross_entropy(logits, targets)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_ignore_index_excludes_padding():
    torch.manual_seed(0)
    logits = torch.randn(10, 50)
    targets = torch.randint(0, 50, (10,))
    targets[5:] = -1  # pad half the batch

    ours = label_smoothed_cross_entropy(logits, targets, smoothing=0.0, ignore_index=-1)
    ref = F.cross_entropy(logits, targets, ignore_index=-1)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_smoothing_increases_loss_for_confident_correct_predictions():
    targets = torch.tensor([0, 1, 2])
    logits = torch.eye(3) * 20.0  # very confident, correct logits

    loss_no_smoothing = label_smoothed_cross_entropy(logits, targets, smoothing=0.0)
    loss_with_smoothing = label_smoothed_cross_entropy(logits, targets, smoothing=0.1)
    assert loss_with_smoothing > loss_no_smoothing


def test_all_ignored_returns_zero_without_crashing():
    logits = torch.randn(4, 10, requires_grad=True)
    targets = torch.full((4,), -1, dtype=torch.long)
    loss = label_smoothed_cross_entropy(logits, targets, smoothing=0.1, ignore_index=-1)
    assert loss.item() == 0.0
    loss.backward()  # must not raise — autograd graph has to stay connected to `logits`
