"""RetinaFace MultiBox loss with per-image hard-negative mining."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class MultiBoxLoss(nn.Module):
    def __init__(
        self,
        *,
        num_classes: int = 2,
        negative_positive_ratio: int = 7,
        box_weight: float = 2.0,
        landmark_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must include background and face")
        if negative_positive_ratio <= 0:
            raise ValueError("negative_positive_ratio must be positive")
        self.num_classes = num_classes
        self.negative_positive_ratio = negative_positive_ratio
        self.box_weight = box_weight
        self.landmark_weight = landmark_weight

    def forward(
        self,
        predictions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        targets: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        box_predictions, class_predictions, landmark_predictions = predictions
        box_targets, class_targets, landmark_targets = targets
        if box_predictions.shape != box_targets.shape:
            raise ValueError("box prediction and target shapes differ")
        if landmark_predictions.shape != landmark_targets.shape:
            raise ValueError("landmark prediction and target shapes differ")

        positive = class_targets > 0
        negative = class_targets == 0
        class_loss_all = F.cross_entropy(
            class_predictions.transpose(1, 2), class_targets.clamp_min(0), reduction="none"
        )
        class_loss_all = class_loss_all.masked_fill(class_targets < 0, 0)

        hard_negative = torch.zeros_like(negative)
        for batch_index in range(class_targets.shape[0]):
            positive_count = int(positive[batch_index].sum())
            negative_count = min(
                self.negative_positive_ratio * positive_count,
                int(negative[batch_index].sum()),
            )
            if negative_count:
                losses = class_loss_all[batch_index].masked_fill(~negative[batch_index], -1)
                indices = losses.topk(negative_count).indices
                hard_negative[batch_index, indices] = True

        selected = positive | hard_negative
        if selected.any():
            classification_loss = F.cross_entropy(
                class_predictions[selected], class_targets[selected], reduction="sum"
            )
        else:
            classification_loss = class_predictions.sum() * 0

        if positive.any():
            box_loss = F.smooth_l1_loss(
                box_predictions[positive], box_targets[positive], reduction="sum"
            )
            positive_landmark_targets = landmark_targets[positive]
            valid_landmarks = (
                torch.isfinite(positive_landmark_targets).all(dim=1)
                & (positive_landmark_targets != -1).all(dim=1)
            )
            if valid_landmarks.any():
                landmark_loss = F.smooth_l1_loss(
                    landmark_predictions[positive][valid_landmarks],
                    positive_landmark_targets[valid_landmarks],
                    reduction="sum",
                )
            else:
                landmark_loss = landmark_predictions.sum() * 0
        else:
            box_loss = box_predictions.sum() * 0
            landmark_loss = landmark_predictions.sum() * 0

        normalizer = positive.sum().clamp_min(1)
        return (
            classification_loss / normalizer,
            self.box_weight * box_loss / normalizer,
            self.landmark_weight * landmark_loss / normalizer,
        )
