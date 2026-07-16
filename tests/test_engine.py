from __future__ import annotations

import torch

from ternarycnn_retinaface.engine import average_precision


def test_average_precision_is_one_for_a_perfect_detection() -> None:
    predictions = [
        {
            "boxes": torch.tensor([[0.1, 0.1, 0.5, 0.5]]),
            "scores": torch.tensor([0.9]),
            "landmarks": torch.empty(1, 10),
        }
    ]
    ground_truths = [torch.tensor([[0.1, 0.1, 0.5, 0.5]])]
    assert average_precision(predictions, ground_truths) == 1.0


def test_average_precision_penalizes_a_high_scoring_false_positive() -> None:
    predictions = [
        {
            "boxes": torch.tensor(
                [[0.6, 0.6, 0.9, 0.9], [0.1, 0.1, 0.5, 0.5]]
            ),
            "scores": torch.tensor([0.9, 0.8]),
            "landmarks": torch.empty(2, 10),
        }
    ]
    ground_truths = [torch.tensor([[0.1, 0.1, 0.5, 0.5]])]
    assert average_precision(predictions, ground_truths) == 0.5
