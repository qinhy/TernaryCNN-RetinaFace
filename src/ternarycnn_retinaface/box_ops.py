"""Box/landmark coding, target matching, NMS, and detection post-processing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import torch
from torchvision.ops import box_iou, nms


class Detection(TypedDict):
    boxes: torch.Tensor
    scores: torch.Tensor
    landmarks: torch.Tensor


def center_to_corners(boxes: torch.Tensor) -> torch.Tensor:
    return torch.cat((boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2), 1)


def encode_boxes(
    anchors: torch.Tensor, boxes: torch.Tensor, variance: Sequence[float]
) -> torch.Tensor:
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = (boxes[:, 2:] - boxes[:, :2]).clamp_min(torch.finfo(boxes.dtype).eps)
    return torch.cat(
        (
            (centers - anchors[:, :2]) / (variance[0] * anchors[:, 2:]),
            torch.log(sizes / anchors[:, 2:]) / variance[1],
        ),
        dim=1,
    )


def decode_boxes(
    anchors: torch.Tensor, deltas: torch.Tensor, variance: Sequence[float]
) -> torch.Tensor:
    centers = anchors[:, :2] + deltas[:, :2] * variance[0] * anchors[:, 2:]
    sizes = anchors[:, 2:] * torch.exp(deltas[:, 2:] * variance[1])
    return torch.cat((centers - sizes / 2, centers + sizes / 2), dim=1)


def encode_landmarks(
    anchors: torch.Tensor, landmarks: torch.Tensor, variance: Sequence[float]
) -> torch.Tensor:
    points = landmarks.view(-1, 5, 2)
    encoded = (points - anchors[:, None, :2]) / (variance[0] * anchors[:, None, 2:])
    result = encoded.reshape(-1, 10)
    invalid = ~torch.isfinite(landmarks).all(dim=1) | (landmarks < 0).any(dim=1)
    result[invalid] = -1
    return result


def decode_landmarks(
    anchors: torch.Tensor, deltas: torch.Tensor, variance: Sequence[float]
) -> torch.Tensor:
    points = anchors[:, None, :2] + (
        deltas.view(-1, 5, 2) * variance[0] * anchors[:, None, 2:]
    )
    return points.reshape(-1, 10)


def match_anchors(
    anchors: torch.Tensor,
    boxes: torch.Tensor,
    landmarks: torch.Tensor,
    *,
    iou_threshold: float = 0.35,
    variance: Sequence[float] = (0.1, 0.2),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Match normalized ground truth to anchors and return encoded training targets."""
    anchor_count = anchors.shape[0]
    if boxes.numel() == 0:
        return (
            anchors.new_zeros((anchor_count, 4)),
            torch.zeros(anchor_count, dtype=torch.long, device=anchors.device),
            anchors.new_full((anchor_count, 10), -1),
        )
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape [objects, 4]")
    if landmarks.shape != (boxes.shape[0], 10):
        raise ValueError("landmarks must have shape [objects, 10]")

    overlaps = box_iou(boxes, center_to_corners(anchors))
    _, best_anchor_index = overlaps.max(dim=1)
    best_truth_overlap, best_truth_index = overlaps.max(dim=0)
    best_truth_overlap.index_fill_(0, best_anchor_index, 2)
    for truth_index, anchor_index in enumerate(best_anchor_index):
        best_truth_index[anchor_index] = truth_index

    matched_boxes = boxes[best_truth_index]
    matched_landmarks = landmarks[best_truth_index]
    classes = (best_truth_overlap >= iou_threshold).long()
    return (
        encode_boxes(anchors, matched_boxes, variance),
        classes,
        encode_landmarks(anchors, matched_landmarks, variance),
    )


def detect_one_image(
    anchors: torch.Tensor,
    box_deltas: torch.Tensor,
    class_logits: torch.Tensor,
    landmark_deltas: torch.Tensor,
    *,
    variance: Sequence[float] = (0.1, 0.2),
    score_threshold: float = 0.02,
    nms_iou: float = 0.4,
    top_k: int = 5000,
    keep_top_k: int = 750,
) -> Detection:
    if anchors.shape[0] != box_deltas.shape[0]:
        raise ValueError("anchor and prediction counts differ")
    scores = class_logits.softmax(dim=-1)[:, 1]
    keep = scores > score_threshold
    boxes = decode_boxes(anchors, box_deltas, variance).clamp(0, 1)[keep]
    landmarks = decode_landmarks(anchors, landmark_deltas, variance).clamp(0, 1)[keep]
    scores = scores[keep]
    if scores.numel() == 0:
        return {"boxes": boxes, "scores": scores, "landmarks": landmarks}

    order = scores.argsort(descending=True)[:top_k]
    boxes, scores, landmarks = boxes[order], scores[order], landmarks[order]
    keep_indices = nms(boxes, scores, nms_iou)[:keep_top_k]
    return {
        "boxes": boxes[keep_indices],
        "scores": scores[keep_indices],
        "landmarks": landmarks[keep_indices],
    }


def detect_batch(
    anchors: torch.Tensor,
    predictions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    **kwargs: object,
) -> list[Detection]:
    boxes, classes, landmarks = predictions
    return [
        detect_one_image(anchors, box, classification, points, **kwargs)
        for box, classification, points in zip(boxes, classes, landmarks, strict=True)
    ]
