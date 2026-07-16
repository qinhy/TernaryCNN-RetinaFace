"""Train a ternary RetinaFace model on RetinaFace-style WIDER FACE labels."""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import torch

from .anchors import RetinaFaceAnchors
from .checkpoints import (
    freeze_ternary_weights,
    load_checkpoint,
    restore_checkpoint,
    save_best_checkpoint,
    save_ternary_checkpoint,
    save_training_checkpoint,
)
from .config import DEFAULT_CONFIG
from .data import SyntheticFaceDataset, WiderFaceDataset, create_loader
from .engine import evaluate_detector, select_device, train_one_epoch
from .loss import MultiBoxLoss
from .model import BitRetinaFace
from .predict import save_epoch_previews


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, help="Directory containing WIDER FACE images")
    parser.add_argument("--annotations", type=Path, help="RetinaFace label.txt file")
    parser.add_argument(
        "--val-images",
        type=Path,
        default=Path("data/widerface/WIDER_val/images"),
        help="Directory containing WIDER validation images",
    )
    parser.add_argument(
        "--val-annotations",
        type=Path,
        default=Path("data/widerface/val/label.txt"),
        help="RetinaFace validation label.txt file",
    )
    parser.add_argument("--backbone", choices=("r18", "r50"), default="r50")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--fpn-channels", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, help="Defaults to --batch-size")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--scale-op", choices=("mean", "median"), default="median")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--save", type=Path, default=Path("checkpoints/retinaface.pt"))
    parser.add_argument(
        "--save-best",
        type=Path,
        help="Best QAT weights path (default: <save stem>-best.pt)",
    )
    parser.add_argument(
        "--save-best-ternary",
        type=Path,
        help="Best frozen ternary path (default: <save stem>-best-ternary.pt)",
    )
    parser.add_argument("--resume", type=Path, help="Resume from a training checkpoint")
    parser.add_argument(
        "--start-epoch",
        type=int,
        help="Completed epoch count for a legacy weights-only checkpoint",
    )
    parser.add_argument(
        "--save-every", type=int, default=1, help="Save resumable state every N epochs"
    )
    parser.add_argument(
        "--log-interval", type=int, default=50, help="Print progress every N batches"
    )
    parser.add_argument(
        "--preview-count", type=int, default=4, help="Fixed images to predict after each epoch"
    )
    parser.add_argument(
        "--preview-dir", type=Path, help="Preview root (default: <save stem>-previews)"
    )
    parser.add_argument("--preview-score-threshold", type=float, default=0.5)
    parser.add_argument("--preview-nms-iou", type=float, default=0.4)
    parser.add_argument(
        "--validate-every", type=int, default=1, help="Validate every N epochs; zero disables"
    )
    parser.add_argument("--val-log-interval", type=int, default=100)
    parser.add_argument("--val-score-threshold", type=float, default=0.02)
    parser.add_argument("--val-nms-iou", type=float, default=0.4)
    parser.add_argument("--smoke-test", action="store_true", help="Train one tiny generated batch")
    return parser.parse_args()


def _training_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "validate_every": args.validate_every,
    }


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _derived_checkpoint_path(path: Path, label: str) -> Path:
    suffix = path.suffix or ".pt"
    stem = path.stem if path.suffix else path.name
    return path.with_name(f"{stem}-{label}{suffix}")


def main() -> None:
    args = parse_args()
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.save_every <= 0:
        raise ValueError("save-every must be positive")
    if args.log_interval <= 0:
        raise ValueError("log-interval must be positive")
    if args.preview_count < 0:
        raise ValueError("preview-count cannot be negative")
    if not 0 <= args.preview_score_threshold <= 1 or not 0 <= args.preview_nms_iou <= 1:
        raise ValueError("preview thresholds must be between zero and one")
    if args.validate_every < 0:
        raise ValueError("validate-every cannot be negative")
    if args.val_log_interval <= 0:
        raise ValueError("val-log-interval must be positive")
    if args.val_batch_size is not None and args.val_batch_size <= 0:
        raise ValueError("val-batch-size must be positive")
    if not 0 <= args.val_score_threshold <= 1 or not 0 <= args.val_nms_iou <= 1:
        raise ValueError("validation thresholds must be between zero and one")
    if args.start_epoch is not None and args.resume is None:
        raise ValueError("--start-epoch requires --resume")
    best_path = args.save_best or _derived_checkpoint_path(args.save, "best")
    best_ternary_path = args.save_best_ternary or _derived_checkpoint_path(
        args.save, "best-ternary"
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    resume_payload = load_checkpoint(args.resume, device) if args.resume else None
    if args.smoke_test:
        args.backbone = "r18"
        args.image_size = 64
        args.fpn_channels = 16
        args.batch_size = 2
        args.epochs = 1
        args.workers = 0
        dataset = SyntheticFaceDataset(size=2, image_size=args.image_size)
        preview_paths: list[Path] = []
        val_dataset = None
    else:
        if args.images is None or args.annotations is None:
            raise ValueError("--images and --annotations are required unless --smoke-test is used")
        dataset = WiderFaceDataset(args.images, args.annotations, image_size=args.image_size)
        preview_paths = dataset.preview_image_paths(args.preview_count)
        if args.validate_every:
            if not args.val_images.is_dir() or not args.val_annotations.is_file():
                raise ValueError(
                    "validation paths do not exist; provide --val-images and "
                    "--val-annotations, or use --validate-every 0"
                )
            val_dataset = WiderFaceDataset(
                args.val_images,
                args.val_annotations,
                image_size=args.image_size,
                training=False,
            )
        else:
            val_dataset = None

    preview_dir = args.preview_dir or args.save.parent / f"{args.save.stem}-previews"

    loader = create_loader(
        dataset,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=True,
        device=device,
    )
    val_loader = (
        create_loader(
            val_dataset,
            batch_size=args.val_batch_size or args.batch_size,
            workers=args.workers,
            shuffle=False,
            device=device,
        )
        if val_dataset is not None
        else None
    )
    requested_model_config = {
        "backbone": args.backbone,
        "fpn_channels": args.fpn_channels,
        "priors_per_level": DEFAULT_CONFIG.priors_per_level,
        "scale_op": args.scale_op,
    }
    model_config = (
        resume_payload.get("model_config", requested_model_config)
        if resume_payload is not None
        else requested_model_config
    )
    model = BitRetinaFace(**model_config).to(device)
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
    start_epoch = 0
    best_loss = float("inf")
    best_qat_ap50 = float("-inf")
    best_ternary_ap50 = float("-inf")
    last_metrics: dict[str, float] = {}
    if resume_payload is not None:
        resume_state = restore_checkpoint(resume_payload, model, optimizer, scheduler, device)
        start_epoch = resume_state.epoch
        best_loss = resume_state.best_loss
        best_qat_ap50 = resume_state.best_qat_ap50
        best_ternary_ap50 = resume_state.best_ternary_ap50
        last_metrics = resume_state.metrics
        if not resume_state.full_training_state:
            start_epoch = args.start_epoch or 0
            print(
                f"loaded legacy weights from {args.resume}; optimizer and scheduler start fresh "
                f"at epoch={start_epoch}",
                flush=True,
            )
        else:
            previous_epochs = resume_payload.get("training_config", {}).get("epochs")
            if previous_epochs is not None and previous_epochs != args.epochs:
                scheduler.T_max = args.epochs
                print(
                    f"adjusted cosine schedule from {previous_epochs} to "
                    f"{args.epochs} total epochs",
                    flush=True,
                )
            print(
                f"resumed {args.resume} after epoch={start_epoch} "
                f"loss={last_metrics.get('loss', float('nan')):.4f}",
                flush=True,
            )

    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print(
        f"device={device} backbone={model.init_config['backbone']} "
        f"images={len(dataset)} batches={len(loader)} anchors={len(anchors)} "
        f"parameters={parameters:,} trainable={trainable_parameters:,}",
        flush=True,
    )
    if val_loader is not None:
        print(
            f"validation images={len(val_dataset)} batches={len(val_loader)} "
            f"every={args.validate_every} epoch(s) selection_metric=AP@0.5",
            flush=True,
        )
    if preview_paths:
        print(
            f"epoch_previews count={len(preview_paths)} directory={preview_dir} "
            f"score_threshold={args.preview_score_threshold:.2f}",
            flush=True,
        )
    print(
        f"checkpoints last={args.save} best={best_path} best_ternary={best_ternary_path} "
        f"selection_metric={'val_ap50' if val_loader is not None else 'train_loss'}",
        flush=True,
    )
    if start_epoch >= args.epochs:
        print(
            f"checkpoint already reached epoch={start_epoch}; choose --epochs greater than "
            f"{start_epoch} to continue",
            flush=True,
        )
        return

    training_started = time.perf_counter()
    last_completed_epoch = start_epoch
    try:
        for epoch in range(start_epoch + 1, args.epochs + 1):
            learning_rate = optimizer.param_groups[0]["lr"]
            print(
                f"starting epoch={epoch:03d}/{args.epochs:03d} lr={learning_rate:.6g}",
                flush=True,
            )
            train_metrics = train_one_epoch(
                model,
                loader,
                optimizer,
                criterion,
                anchors,
                device,
                epoch=epoch,
                total_epochs=args.epochs,
                log_interval=args.log_interval,
                iou_threshold=DEFAULT_CONFIG.match_iou,
                variance=DEFAULT_CONFIG.variance,
            )
            scheduler.step()
            last_completed_epoch = epoch
            last_metrics = train_metrics
            best_loss = min(best_loss, train_metrics["loss"])
            remaining = train_metrics["duration_seconds"] * (args.epochs - epoch)
            print(
                f"completed epoch={epoch:03d}/{args.epochs:03d} "
                f"loss={train_metrics['loss']:.4f} "
                f"cls={train_metrics['classification']:.4f} "
                f"box={train_metrics['box']:.4f} "
                f"landmark={train_metrics['landmark']:.4f} "
                f"lr_next={optimizer.param_groups[0]['lr']:.6g} "
                f"time={_duration(train_metrics['duration_seconds'])} "
                f"overall_eta={_duration(remaining)} best_loss={best_loss:.4f}",
                flush=True,
            )
            checkpoint_metrics = dict(train_metrics)
            validation_due = val_loader is not None and (
                epoch % args.validate_every == 0 or epoch == args.epochs
            )
            if validation_due:
                qat_metrics = evaluate_detector(
                    model,
                    val_loader,
                    criterion,
                    anchors,
                    device,
                    label="qat",
                    epoch=epoch,
                    total_epochs=args.epochs,
                    log_interval=args.val_log_interval,
                    iou_threshold=DEFAULT_CONFIG.match_iou,
                    variance=DEFAULT_CONFIG.variance,
                    score_threshold=args.val_score_threshold,
                    nms_iou=args.val_nms_iou,
                )
                checkpoint_metrics.update(
                    {f"val_qat_{name}": value for name, value in qat_metrics.items()}
                )
                print(
                    f"validated QAT epoch={epoch} loss={qat_metrics['loss']:.4f} "
                    f"cls={qat_metrics['classification']:.4f} "
                    f"box={qat_metrics['box']:.4f} "
                    f"landmark={qat_metrics['landmark']:.4f} "
                    f"AP@0.5={qat_metrics['ap50']:.4f} "
                    f"time={_duration(qat_metrics['duration_seconds'])}",
                    flush=True,
                )

                conversion_started = time.perf_counter()
                ternary_model = freeze_ternary_weights(model).to(device)
                print(
                    f"converted frozen ternary model in "
                    f"{_duration(time.perf_counter() - conversion_started)}",
                    flush=True,
                )
                ternary_metrics = evaluate_detector(
                    ternary_model,
                    val_loader,
                    criterion,
                    anchors,
                    device,
                    label="ternary",
                    epoch=epoch,
                    total_epochs=args.epochs,
                    log_interval=args.val_log_interval,
                    iou_threshold=DEFAULT_CONFIG.match_iou,
                    variance=DEFAULT_CONFIG.variance,
                    score_threshold=args.val_score_threshold,
                    nms_iou=args.val_nms_iou,
                )
                checkpoint_metrics.update(
                    {f"val_ternary_{name}": value for name, value in ternary_metrics.items()}
                )
                print(
                    f"validated ternary epoch={epoch} loss={ternary_metrics['loss']:.4f} "
                    f"cls={ternary_metrics['classification']:.4f} "
                    f"box={ternary_metrics['box']:.4f} "
                    f"landmark={ternary_metrics['landmark']:.4f} "
                    f"AP@0.5={ternary_metrics['ap50']:.4f} "
                    f"time={_duration(ternary_metrics['duration_seconds'])}",
                    flush=True,
                )

                if qat_metrics["ap50"] > best_qat_ap50:
                    best_qat_ap50 = qat_metrics["ap50"]
                    save_best_checkpoint(
                        best_path,
                        model=model,
                        epoch=epoch,
                        metrics=checkpoint_metrics,
                        detector_config=DEFAULT_CONFIG.__dict__,
                        training_config=_training_config(args),
                        selection_metric="val_ap50",
                        metric_value=best_qat_ap50,
                    )
                    print(
                        f"saved new best QAT val_AP@0.5={best_qat_ap50:.4f} "
                        f"epoch={epoch} path={best_path}",
                        flush=True,
                    )
                if ternary_metrics["ap50"] > best_ternary_ap50:
                    best_ternary_ap50 = ternary_metrics["ap50"]
                    save_ternary_checkpoint(
                        best_ternary_path,
                        model=model,
                        frozen_model=ternary_model,
                        epoch=epoch,
                        metrics=checkpoint_metrics,
                        detector_config=DEFAULT_CONFIG.__dict__,
                        training_config=_training_config(args),
                        selection_metric="val_ap50",
                        metric_value=best_ternary_ap50,
                    )
                    print(
                        f"saved new best ternary val_AP@0.5={best_ternary_ap50:.4f} "
                        f"epoch={epoch} path={best_ternary_path}",
                        flush=True,
                    )
                del ternary_model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if preview_paths:
                preview_started = time.perf_counter()
                epoch_preview_dir = preview_dir / f"epoch-{epoch:03d}"
                try:
                    preview_files = save_epoch_previews(
                        model,
                        preview_paths,
                        epoch_preview_dir,
                        image_size=args.image_size,
                        config=DEFAULT_CONFIG,
                        device=device,
                        score_threshold=args.preview_score_threshold,
                        nms_iou=args.preview_nms_iou,
                    )
                    print(
                        f"saved epoch previews count={len(preview_files)} "
                        f"directory={epoch_preview_dir} "
                        f"time={_duration(time.perf_counter() - preview_started)}",
                        flush=True,
                    )
                except Exception as error:
                    print(f"warning: epoch previews failed: {error}", flush=True)
            if val_loader is None and train_metrics["loss"] <= best_loss:
                best_save_started = time.perf_counter()
                save_best_checkpoint(
                    best_path,
                    model=model,
                    epoch=epoch,
                    metrics=checkpoint_metrics,
                    detector_config=DEFAULT_CONFIG.__dict__,
                    training_config=_training_config(args),
                    selection_metric="train_loss",
                    metric_value=train_metrics["loss"],
                )
                save_ternary_checkpoint(
                    best_ternary_path,
                    model=model,
                    epoch=epoch,
                    metrics=checkpoint_metrics,
                    detector_config=DEFAULT_CONFIG.__dict__,
                    training_config=_training_config(args),
                    selection_metric="train_loss",
                    metric_value=train_metrics["loss"],
                )
                print(
                    f"saved new best train_loss={best_loss:.4f} epoch={epoch} "
                    f"qat={best_path} ternary={best_ternary_path} "
                    f"time={_duration(time.perf_counter() - best_save_started)}",
                    flush=True,
                )
            last_metrics = checkpoint_metrics
            if epoch % args.save_every == 0 or epoch == args.epochs:
                save_training_checkpoint(
                    args.save,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=checkpoint_metrics,
                    best_loss=best_loss,
                    best_qat_ap50=best_qat_ap50,
                    best_ternary_ap50=best_ternary_ap50,
                    detector_config=DEFAULT_CONFIG.__dict__,
                    training_config=_training_config(args),
                )
                print(f"saved resumable checkpoint {args.save} after epoch={epoch}", flush=True)
    except KeyboardInterrupt:
        save_training_checkpoint(
            args.save,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=last_completed_epoch,
            metrics=last_metrics,
            best_loss=best_loss,
            best_qat_ap50=best_qat_ap50,
            best_ternary_ap50=best_ternary_ap50,
            detector_config=DEFAULT_CONFIG.__dict__,
            training_config=_training_config(args),
        )
        print(
            f"\ninterrupted; saved {args.save} after completed epoch={last_completed_epoch}",
            flush=True,
        )
        return
    print(
        f"training complete epochs={args.epochs} total_time="
        f"{_duration(time.perf_counter() - training_started)} checkpoint={args.save}",
        flush=True,
    )


if __name__ == "__main__":
    main()
