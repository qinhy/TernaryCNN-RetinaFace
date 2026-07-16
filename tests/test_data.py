from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from ternarycnn_retinaface.data import WiderFaceDataset, parse_wider_annotations


def make_sample(tmp_path: Path) -> tuple[Path, Path]:
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (100, 80), "white").save(image_root / "face.jpg")
    annotations = tmp_path / "label.txt"
    annotations.write_text(
        "# face.jpg\n"
        "10 8 40 32 20 16 0 40 16 0 30 24 0 22 32 0 38 32 0 0.9\n",
        encoding="utf-8",
    )
    return image_root, annotations


def test_parse_and_load_wider_sample(tmp_path: Path) -> None:
    image_root, annotations = make_sample(tmp_path)
    assert parse_wider_annotations(annotations)[0][0] == "face.jpg"
    dataset = WiderFaceDataset(
        image_root,
        annotations,
        image_size=64,
        training=False,
    )
    image, target = dataset[0]
    assert image.shape == (3, 64, 64)
    torch.testing.assert_close(target["boxes"], torch.tensor([[0.1, 0.1, 0.5, 0.5]]))
    torch.testing.assert_close(
        target["landmarks"],
        torch.tensor([[0.2, 0.2, 0.4, 0.2, 0.3, 0.3, 0.22, 0.4, 0.38, 0.4]]),
    )
    assert dataset.preview_image_paths(1) == [image_root / "face.jpg"]


def test_missing_triplet_landmarks_are_ignored(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.new("RGB", (100, 80), "white").save(image_root / "face.jpg")
    annotations = tmp_path / "label.txt"
    annotations.write_text(
        "# face.jpg\n10 8 40 32 " + "-1 -1 -1 " * 5 + "0.5\n",
        encoding="utf-8",
    )
    dataset = WiderFaceDataset(image_root, annotations, training=False)
    _, target = dataset[0]
    assert torch.all(target["landmarks"] == -1)
