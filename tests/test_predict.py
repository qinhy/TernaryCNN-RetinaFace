from __future__ import annotations

import torch
from PIL import Image

from ternarycnn_retinaface.predict import draw_detections


def test_draw_detections_preserves_size_and_adds_pixels() -> None:
    image = Image.new("RGB", (100, 80), "white")
    detection = {
        "boxes": torch.tensor([[0.1, 0.2, 0.8, 0.9]]),
        "scores": torch.tensor([0.95]),
        "landmarks": torch.tensor(
            [[0.3, 0.4, 0.6, 0.4, 0.45, 0.55, 0.35, 0.7, 0.6, 0.7]]
        ),
    }
    result = draw_detections(image, detection)
    assert result.size == image.size
    assert result.getpixel((10, 16)) != (255, 255, 255)
    assert image.getpixel((10, 16)) == (255, 255, 255)
