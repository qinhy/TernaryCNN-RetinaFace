from __future__ import annotations

import pytest
import torch

from ternarycnn_retinaface import BitRetinaFace, RetinaFaceAnchors


@pytest.mark.parametrize("backbone", ["r18", "r50"])
def test_model_outputs_match_anchor_count(backbone: str) -> None:
    model = BitRetinaFace(backbone, fpn_channels=16).eval()
    anchors = RetinaFaceAnchors(((16, 32), (64, 128), (256, 512)), (8, 16, 32))((64, 64))
    with torch.inference_mode():
        boxes, classes, landmarks = model(torch.randn(1, 3, 64, 64))
    assert boxes.shape == (1, len(anchors), 4)
    assert classes.shape == (1, len(anchors), 2)
    assert landmarks.shape == (1, len(anchors), 10)


def test_model_clone_has_same_outputs() -> None:
    torch.manual_seed(7)
    model = BitRetinaFace("r18", fpn_channels=16).eval()
    clone = model.clone().eval()
    image = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        for actual, expected in zip(clone(image), model(image), strict=True):
            torch.testing.assert_close(actual, expected)


def test_model_rejects_bad_fpn_width() -> None:
    with pytest.raises(ValueError, match="divisible by four"):
        BitRetinaFace("r18", fpn_channels=15)
