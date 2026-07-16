"""Train a ternary RetinaFace model on RetinaFace-style WIDER FACE labels."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import torch

from .anchors import RetinaFaceAnchors
from .config import DEFAULT_CONFIG
from .data import SyntheticFaceDataset, WiderFaceDataset, create_loader
from .engine import select_device, train_one_epoch
from .loss import MultiBoxLoss
from .model import BitRetinaFace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Directory containing WIDER FACE images")
    parser.add_argument("--annotations", type=Path, help="RetinaFace label.txt file")
    parser.add_argument("--backbone", choices=("r18", "r50"), default="r50")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--scale-op", choices=("mean", "median"), default="median")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path, default=Path("checkpoints/retinaface.pt"))
    parser.add_argument("--smoke-test", action="store_true", help="Train one tiny generated batch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    if args.smoke_test:
        args.backbone = "r18"
        args.image_size = 64
        args.fpn_channels = 16
        args.batch_size = 2
        args.epochs = 1
        args.workers = 0
        dataset = SyntheticFaceDataset(size=2, image_size=args.image_size)
    else:
        if args.images is None or args.annotations is None:
            raise ValueError("--images and --annotations are required unless --smoke-test is used")
        dataset = WiderFaceDataset(args.images, args.annotations, image_size=args.image_size)

    loader = create_loader(
        dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=True,
        device=device,
    )
    model = BitRetinaFace(
        args.backbone,
        fpn_channels=args.fpn_channels,
        priors_per_level=DEFAULT_CONFIG.priors_per_level,
        scale_op=args.scale_op,
    ).to(device)
    anchors = RetinaFaceAnchors(
        DEFAULT_CONFIG.min_sizes, DEFAULT_CONFIG.steps, clip=DEFAULT_CONFIG.clip_anchors
    )((args.image_size, args.image_size), device=device)
    criterion = MultiBoxLoss(
        negative_positive_ratio=DEFAULT_CONFIG.negative_positive_ratio,
        box_weight=DEFAULT_CONFIG.box_loss_weight,
        landmark_weight=DEFAULT_CONFIG.landmark_loss_weight,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    print(f"device={device} backbone={args.backbone} images={len(dataset)} anchors={len(anchors)}")
    for epoch in range(1, args.epochs + 1):
        metrics = train_one_epoch(
            model,
            loader,
            optimizer,
            criterion,
            anchors,
            device,
            iou_threshold=DEFAULT_CONFIG.match_iou,
            variance=DEFAULT_CONFIG.variance,
        )
        scheduler.step()
        print(
            f"epoch={epoch:03d}/{args.epochs:03d} loss={metrics['loss']:.4f} "
            f"cls={metrics['classification']:.4f} box={metrics['box']:.4f} "
            f"landmark={metrics['landmark']:.4f}"
        )
    args.save.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_config": model.init_config,
            "detector_config": DEFAULT_CONFIG.__dict__,
        },
        args.save,
    )
    print(f"saved {args.save}")


if __name__ == "__main__":
    main()
