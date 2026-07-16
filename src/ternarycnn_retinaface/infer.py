"""Run RetinaFace inference and save an annotated image."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .engine import select_device
from .predict import load_detector, predict_and_draw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("prediction.jpg"))
    parser.add_argument("--image-size", type=int, help="Override checkpoint training size")
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    detector = load_detector(args.checkpoint, device, image_size=args.image_size)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    annotated, detection = predict_and_draw(
        detector.model,
        image,
        image_size=detector.image_size,
        config=detector.config,
        device=device,
        score_threshold=args.score_threshold,
        nms_iou=args.nms_iou,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(args.output)
    print(
        f"format={detector.checkpoint_format} image_size={detector.image_size} "
        f"faces={len(detection['scores'])} saved={args.output}"
    )


if __name__ == "__main__":
    main()
