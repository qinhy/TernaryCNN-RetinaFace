"""WIDER FACE label parsing, image transforms, and data loaders."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FaceTarget(TypedDict):
    boxes: torch.Tensor
    landmarks: torch.Tensor
    image_path: str


def parse_wider_annotations(annotation_file: Path) -> list[tuple[str, list[list[float]]]]:
    """Parse RetinaFace-style WIDER FACE ``label.txt`` annotations."""
    records: list[tuple[str, list[list[float]]]] = []
    image_name: str | None = None
    faces: list[list[float]] = []
    with annotation_file.open(encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if image_name is not None:
                    records.append((image_name, faces))
                image_name = line[1:].strip()
                faces = []
                continue
            if image_name is None:
                raise ValueError(f"annotation before an image header on line {line_number}")
            try:
                values = [float(value) for value in line.split()]
            except ValueError as error:
                raise ValueError(f"invalid number on annotation line {line_number}") from error
            if len(values) < 4:
                raise ValueError(f"expected at least four values on annotation line {line_number}")
            faces.append(values)
    if image_name is not None:
        records.append((image_name, faces))
    return records


class WiderFaceDataset(Dataset):
    """WIDER FACE dataset using normalized xyxy boxes and five normalized landmarks."""

    def __init__(
        self,
        image_root: Path,
        annotation_file: Path,
        *,
        image_size: int = 640,
        training: bool = True,
        horizontal_flip_probability: float = 0.5,
    ) -> None:
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        self.image_root = image_root
        self.records = parse_wider_annotations(annotation_file)
        self.image_size = image_size
        self.training = training
        self.horizontal_flip_probability = horizontal_flip_probability

    def __len__(self) -> int:
        return len(self.records)

    def preview_image_paths(self, count: int) -> list[Path]:
        """Return a fixed deterministic set of original images for epoch previews."""
        if count <= 0:
            return []
        if count >= len(self.records):
            indices = range(len(self.records))
        else:
            indices = (
                [
                    round(index * (len(self.records) - 1) / (count - 1))
                    for index in range(count)
                ]
                if count > 1
                else [0]
            )
        return [self.image_root / self.records[index][0] for index in indices]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, FaceTarget]:
        relative_path, annotations = self.records[index]
        image_path = self.image_root / relative_path
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size
        boxes = []
        landmarks = []
        for values in annotations:
            x, y, box_width, box_height = values[:4]
            if box_width <= 0 or box_height <= 0:
                continue
            boxes.append(
                (x / width, y / height, (x + box_width) / width, (y + box_height) / height)
            )
            if len(values) >= 19:
                # RetinaFace WIDER labels store five (x, y, visibility) triplets.
                points = [
                    coordinate
                    for landmark_index in range(5)
                    for coordinate in values[
                        4 + landmark_index * 3 : 6 + landmark_index * 3
                    ]
                ]
                visibility = values[6:19:3]
                if any(value < 0 for value in points) or any(value < 0 for value in visibility):
                    landmarks.append([-1.0] * 10)
                else:
                    landmarks.append(
                        [
                            coordinate / (width if point_index % 2 == 0 else height)
                            for point_index, coordinate in enumerate(points)
                        ]
                    )
            else:
                landmarks.append([-1.0] * 10)

        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        landmark_tensor = torch.tensor(landmarks, dtype=torch.float32).reshape(-1, 10)
        if self.training and random.random() < self.horizontal_flip_probability:
            image = TF.hflip(image)
            if box_tensor.numel():
                old_left = box_tensor[:, 0].clone()
                box_tensor[:, 0] = 1 - box_tensor[:, 2]
                box_tensor[:, 2] = 1 - old_left
                valid = (landmark_tensor >= 0).all(dim=1)
                points = landmark_tensor[valid].view(-1, 5, 2)
                points[..., 0] = 1 - points[..., 0]
                points = points[:, [1, 0, 2, 4, 3]]
                landmark_tensor[valid] = points.reshape(-1, 10)

        image = TF.resize(image, [self.image_size, self.image_size], antialias=True)
        image_tensor = TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)
        target: FaceTarget = {
            "boxes": box_tensor.clamp(0, 1),
            "landmarks": landmark_tensor,
            "image_path": str(image_path),
        }
        return image_tensor, target


class SyntheticFaceDataset(Dataset):
    """Small deterministic generated dataset for end-to-end smoke tests."""

    def __init__(self, size: int = 8, image_size: int = 128) -> None:
        self.size = size
        self.image_size = image_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, FaceTarget]:
        generator = torch.Generator().manual_seed(index)
        image = torch.randn(3, self.image_size, self.image_size, generator=generator)
        boxes = torch.tensor([[0.25, 0.2, 0.75, 0.8]], dtype=torch.float32)
        landmarks = torch.tensor(
            [[0.38, 0.40, 0.62, 0.40, 0.50, 0.52, 0.41, 0.66, 0.59, 0.66]],
            dtype=torch.float32,
        )
        return image, {"boxes": boxes, "landmarks": landmarks, "image_path": f"fake-{index}"}


def detection_collate(
    batch: Sequence[tuple[torch.Tensor, FaceTarget]],
) -> tuple[torch.Tensor, list[FaceTarget]]:
    images, targets = zip(*batch, strict=True)
    return torch.stack(images), list(targets)


def create_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        shuffle=shuffle,
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
