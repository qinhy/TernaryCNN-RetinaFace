from __future__ import annotations

import torch

from ternarycnn_retinaface import MultiBoxLoss


def test_multibox_loss_is_finite_and_differentiable() -> None:
    predictions = (
        torch.randn(2, 8, 4, requires_grad=True),
        torch.randn(2, 8, 2, requires_grad=True),
        torch.randn(2, 8, 10, requires_grad=True),
    )
    box_targets = torch.zeros(2, 8, 4)
    class_targets = torch.tensor([[1, 0, 0, 0, -1, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 0]])
    landmark_targets = torch.zeros(2, 8, 10)
    landmark_targets[1, 1] = -1
    losses = MultiBoxLoss()(
        predictions, (box_targets, class_targets, landmark_targets)
    )
    assert len(losses) == 3
    assert all(torch.isfinite(loss) for loss in losses)
    sum(losses).backward()
    assert all(prediction.grad is not None for prediction in predictions)


def test_multibox_loss_handles_an_empty_image() -> None:
    predictions = (torch.zeros(1, 4, 4), torch.zeros(1, 4, 2), torch.zeros(1, 4, 10))
    targets = (
        torch.zeros(1, 4, 4),
        torch.zeros(1, 4, dtype=torch.long),
        torch.full((1, 4, 10), -1.0),
    )
    losses = MultiBoxLoss()(predictions, targets)
    assert [float(loss) for loss in losses] == [0.0, 0.0, 0.0]
