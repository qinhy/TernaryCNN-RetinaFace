"""Run RetinaFace inference and save an annotated image."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as TF

from .anchors import RetinaFaceAnchors
from .box_ops import detect_one_image
from .config import DEFAULT_CONFIG, RetinaFaceConfig
from .data import IMAGENET_MEAN, IMAGENET_STD
from .engine import select_device
from .model import BitRetinaFace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("prediction.jpg"))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = BitRetinaFace(**payload["model_config"]).to(device)
    model.load_state_dict(payload["state_dict"])
    config = RetinaFaceConfig(**payload.get("detector_config", DEFAULT_CONFIG.__dict__))
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    width, height = image.size
    model_input = TF.resize(image, [args.image_size, args.image_size], antialias=True)
    model_input = TF.normalize(TF.to_tensor(model_input), IMAGENET_MEAN, IMAGENET_STD)
    anchors = RetinaFaceAnchors(config.min_sizes, config.steps, clip=config.clip_anchors)(
        (args.image_size, args.image_size), device=device
    )
    model.eval()
    with torch.inference_mode():
        boxes, classes, landmarks = model(model_input.unsqueeze(0).to(device))
        detection = detect_one_image(
            anchors,
            boxes[0],
            classes[0],
            landmarks[0],
            variance=config.variance,
            score_threshold=args.score_threshold,
            nms_iou=args.nms_iou,
        )
    draw = ImageDraw.Draw(image)
    for box, score, points in zip(
        detection["boxes"].cpu(),
        detection["scores"].cpu(),
        detection["landmarks"].cpu(),
        strict=True,
    ):
        x1, y1, x2, y2 = box.tolist()
        draw.rectangle((x1 * width, y1 * height, x2 * width, y2 * height), outline="red", width=2)
        draw.text((x1 * width, y1 * height), f"{float(score):.2f}", fill="red")
        for x, y in points.view(5, 2).tolist():
            radius = 2
            draw.ellipse(
                (x * width - radius, y * height - radius, x * width + radius, y * height + radius),
                fill="lime",
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"faces={len(detection['scores'])} saved={args.output}")


if __name__ == "__main__":
    main()
