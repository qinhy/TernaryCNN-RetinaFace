"""Shared checkpoint loading, prediction, and visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch import nn
from torchvision.transforms import functional as TF

from .anchors import RetinaFaceAnchors
from .box_ops import Detection, detect_one_image
from .checkpoints import freeze_ternary_weights, is_ternary_checkpoint
from .config import DEFAULT_CONFIG, RetinaFaceConfig
from .data import IMAGENET_MEAN, IMAGENET_STD
from .model import BitRetinaFace


@dataclass(frozen=True)
class LoadedDetector:
    model: nn.Module
    config: RetinaFaceConfig
    image_size: int
    checkpoint_format: str


def load_detector(
    checkpoint: Path,
    device: torch.device,
    *,
    image_size: int | None = None,
) -> LoadedDetector:
    """Load a trainable, best-QAT, or frozen ternary detector checkpoint."""
    payload: dict[str, Any] = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" not in payload or "model_config" not in payload:
        raise ValueError(f"{checkpoint} is not a supported RetinaFace checkpoint")
    model: nn.Module = BitRetinaFace(**payload["model_config"])
    if is_ternary_checkpoint(payload):
        model = freeze_ternary_weights(model)
    model.load_state_dict(payload["state_dict"])
    model = model.to(device).eval()
    config = RetinaFaceConfig(**payload.get("detector_config", DEFAULT_CONFIG.__dict__))
    saved_image_size = payload.get("training_config", {}).get("image_size", 640)
    resolved_image_size = image_size or int(saved_image_size)
    if resolved_image_size <= 0:
        raise ValueError("image_size must be positive")
    return LoadedDetector(
        model=model,
        config=config,
        image_size=resolved_image_size,
        checkpoint_format=str(payload.get("format", "legacy")),
    )


@torch.inference_mode()
def predict_image(
    model: nn.Module,
    image: Image.Image,
    *,
    image_size: int,
    config: RetinaFaceConfig,
    device: torch.device,
    score_threshold: float = 0.5,
    nms_iou: float = 0.4,
) -> Detection:
    """Predict normalized boxes and landmarks for one PIL image."""
    model_input = TF.resize(image.convert("RGB"), [image_size, image_size], antialias=True)
    model_input = TF.normalize(TF.to_tensor(model_input), IMAGENET_MEAN, IMAGENET_STD)
    anchors = RetinaFaceAnchors(config.min_sizes, config.steps, clip=config.clip_anchors)(
        (image_size, image_size), device=device
    )
    was_training = model.training
    model.eval()
    try:
        boxes, classes, landmarks = model(model_input.unsqueeze(0).to(device))
        detection = detect_one_image(
            anchors,
            boxes[0],
            classes[0],
            landmarks[0],
            variance=config.variance,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
        )
    finally:
        if was_training:
            model.train()
    return {
        "boxes": detection["boxes"].cpu(),
        "scores": detection["scores"].cpu(),
        "landmarks": detection["landmarks"].cpu(),
    }


def draw_detections(image: Image.Image, detection: Detection) -> Image.Image:
    """Return an RGB copy annotated with face boxes, scores, and landmarks."""
    result = image.convert("RGB").copy()
    width, height = result.size
    draw = ImageDraw.Draw(result)
    line_width = max(2, round(min(width, height) / 300))
    point_radius = max(2, line_width)
    for box, score, points in zip(
        detection["boxes"], detection["scores"], detection["landmarks"], strict=True
    ):
        x1, y1, x2, y2 = box.tolist()
        pixel_box = (x1 * width, y1 * height, x2 * width, y2 * height)
        draw.rectangle(pixel_box, outline="red", width=line_width)
        draw.text((pixel_box[0], pixel_box[1]), f"{float(score):.2f}", fill="red")
        for x, y in points.view(5, 2).tolist():
            center_x, center_y = x * width, y * height
            draw.ellipse(
                (
                    center_x - point_radius,
                    center_y - point_radius,
                    center_x + point_radius,
                    center_y + point_radius,
                ),
                fill="lime",
            )
    return result


def predict_and_draw(
    model: nn.Module,
    image: Image.Image,
    *,
    image_size: int,
    config: RetinaFaceConfig,
    device: torch.device,
    score_threshold: float = 0.5,
    nms_iou: float = 0.4,
) -> tuple[Image.Image, Detection]:
    detection = predict_image(
        model,
        image,
        image_size=image_size,
        config=config,
        device=device,
        score_threshold=score_threshold,
        nms_iou=nms_iou,
    )
    return draw_detections(image, detection), detection


def save_epoch_previews(
    model: nn.Module,
    image_paths: list[Path],
    output_dir: Path,
    *,
    image_size: int,
    config: RetinaFaceConfig,
    device: torch.device,
    score_threshold: float,
    nms_iou: float,
) -> list[Path]:
    """Save annotated fixed-image previews for one completed epoch."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for index, image_path in enumerate(image_paths, start=1):
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        annotated, _ = predict_and_draw(
            model,
            image,
            image_size=image_size,
            config=config,
            device=device,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
        )
        destination = output_dir / f"{index:02d}-{image_path.stem}.jpg"
        annotated.save(destination, quality=92)
        saved.append(destination)
    return saved
