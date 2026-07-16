from __future__ import annotations

import torch

from ternarycnn_retinaface import (
    RetinaFaceAnchors,
    decode_boxes,
    decode_landmarks,
    encode_boxes,
    encode_landmarks,
    match_anchors,
)


def test_anchor_order_and_count() -> None:
    anchors = RetinaFaceAnchors(((16, 32), (64, 128), (256, 512)), (8, 16, 32))((64, 80))
    expected = (8 * 10 + 4 * 5 + 2 * 3) * 2
    assert anchors.shape == (expected, 4)
    torch.testing.assert_close(anchors[0], torch.tensor([0.05, 0.0625, 0.2, 0.25]))
    torch.testing.assert_close(anchors[1], torch.tensor([0.05, 0.0625, 0.4, 0.5]))


def test_box_and_landmark_codes_round_trip() -> None:
    anchors = torch.tensor([[0.5, 0.5, 0.4, 0.5], [0.25, 0.3, 0.2, 0.2]])
    boxes = torch.tensor([[0.25, 0.20, 0.75, 0.80], [0.15, 0.22, 0.38, 0.43]])
    landmarks = torch.tensor(
        [
            [0.35, 0.35, 0.65, 0.35, 0.50, 0.50, 0.38, 0.65, 0.62, 0.65],
            [0.19, 0.27, 0.30, 0.27, 0.25, 0.32, 0.20, 0.38, 0.31, 0.38],
        ]
    )
    variance = (0.1, 0.2)
    encoded_boxes = encode_boxes(anchors, boxes, variance)
    torch.testing.assert_close(decode_boxes(anchors, encoded_boxes, variance), boxes)
    torch.testing.assert_close(
        decode_landmarks(anchors, encode_landmarks(anchors, landmarks, variance), variance),
        landmarks,
    )


def test_matching_forces_each_truth_to_a_positive_anchor() -> None:
    anchors = torch.tensor([[0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]])
    boxes = torch.tensor([[0.14, 0.14, 0.36, 0.36], [0.64, 0.64, 0.86, 0.86]])
    landmarks = torch.full((2, 10), -1.0)
    _, classes, encoded_landmarks = match_anchors(anchors, boxes, landmarks)
    assert classes.tolist() == [1, 1]
    assert torch.all(encoded_landmarks == -1)


def test_empty_ground_truth_produces_background_targets() -> None:
    anchors = torch.rand(5, 4)
    boxes, classes, landmarks = match_anchors(anchors, torch.empty(0, 4), torch.empty(0, 10))
    assert boxes.shape == (5, 4)
    assert classes.tolist() == [0] * 5
    assert torch.all(landmarks == -1)
