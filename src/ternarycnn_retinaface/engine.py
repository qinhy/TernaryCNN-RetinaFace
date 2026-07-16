"""Target construction and reusable detector training/evaluation loops."""

from __future__ import annotations

import time
from collections.abc import Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import box_iou

from .box_ops import Detection, detect_batch, match_anchors
from .data import FaceTarget


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_batch_targets(
    anchors: torch.Tensor,
    targets: Sequence[FaceTarget],
    *,
    iou_threshold: float,
    variance: Sequence[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    encoded = [
        match_anchors(
            anchors,
            target["boxes"].to(anchors.device),
            target["landmarks"].to(anchors.device),
            iou_threshold=iou_threshold,
            variance=variance,
        )
        for target in targets
    ]
    boxes, classes, landmarks = zip(*encoded, strict=True)
    return torch.stack(boxes), torch.stack(classes), torch.stack(landmarks)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    anchors: torch.Tensor,
    device: torch.device,
    *,
    epoch: int,
    total_epochs: int,
    log_interval: int,
    iou_threshold: float,
    variance: Sequence[float],
) -> dict[str, float]:
    model.train()
    if log_interval <= 0:
        raise ValueError("log_interval must be positive")
    totals = {"loss": 0.0, "classification": 0.0, "box": 0.0, "landmark": 0.0}
    seen = 0
    batch_count = len(loader)
    epoch_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch_index, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        target_tensors = build_batch_targets(
            anchors, targets, iou_threshold=iou_threshold, variance=variance
        )
        optimizer.zero_grad(set_to_none=True)
        losses = criterion(model(images), target_tensors)
        loss = sum(losses)
        loss.backward()
        optimizer.step()
        batch_size = images.shape[0]
        totals["loss"] += loss.item() * batch_size
        for name, value in zip(("classification", "box", "landmark"), losses, strict=True):
            totals[name] += value.item() * batch_size
        seen += batch_size
        should_log = (
            batch_index == 1
            or batch_index % log_interval == 0
            or batch_index == batch_count
        )
        if should_log:
            elapsed = time.perf_counter() - epoch_started
            batches_per_second = batch_index / max(elapsed, 1e-12)
            remaining_batches = batch_count - batch_index
            epoch_eta = remaining_batches / max(batches_per_second, 1e-12)
            averages = {name: value / max(seen, 1) for name, value in totals.items()}
            memory = ""
            if device.type == "cuda":
                peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
                memory = f" gpu_mem={peak_gib:.2f}GiB"
            print(
                f"epoch={epoch:03d}/{total_epochs:03d} "
                f"batch={batch_index:04d}/{batch_count:04d} "
                f"images={seen:05d}/{len(loader.dataset):05d} "
                f"loss={averages['loss']:.4f} cls={averages['classification']:.4f} "
                f"box={averages['box']:.4f} landmark={averages['landmark']:.4f} "
                f"speed={seen / max(elapsed, 1e-12):.1f}img/s "
                f"eta={_format_duration(epoch_eta)}{memory}",
                flush=True,
            )
    duration = time.perf_counter() - epoch_started
    metrics = {name: value / max(seen, 1) for name, value in totals.items()}
    metrics["duration_seconds"] = duration
    metrics["images_per_second"] = seen / max(duration, 1e-12)
    return metrics


def _format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"


def average_precision(
    predictions: Sequence[Detection],
    ground_truths: Sequence[torch.Tensor],
    iou_threshold: float = 0.5,
) -> float:
    """Compute integral AP for one face class over a dataset."""
    total_truths = sum(target.shape[0] for target in ground_truths)
    if total_truths == 0:
        return 0.0
    candidates = [
        (float(score), image_index, box)
        for image_index, prediction in enumerate(predictions)
        for score, box in zip(prediction["scores"], prediction["boxes"], strict=True)
    ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return 0.0
    matched = [torch.zeros(len(boxes), dtype=torch.bool) for boxes in ground_truths]
    true_positive = torch.zeros(len(candidates))
    false_positive = torch.zeros(len(candidates))
    for index, (_, image_index, box) in enumerate(candidates):
        truths = ground_truths[image_index].cpu()
        if truths.numel() == 0:
            false_positive[index] = 1
            continue
        overlaps = box_iou(box[None].cpu(), truths).squeeze(0)
        best_overlap, best_index = overlaps.max(dim=0)
        if best_overlap >= iou_threshold and not matched[image_index][best_index]:
            true_positive[index] = 1
            matched[image_index][best_index] = True
        else:
            false_positive[index] = 1
    recall = true_positive.cumsum(0) / total_truths
    precision = true_positive.cumsum(0) / (
        true_positive.cumsum(0) + false_positive.cumsum(0)
    ).clamp_min(1e-12)
    recall = torch.cat((torch.tensor([0.0]), recall, torch.tensor([1.0])))
    precision = torch.cat((torch.tensor([0.0]), precision, torch.tensor([0.0])))
    precision = torch.flip(torch.cummax(torch.flip(precision, dims=(0,)), dim=0).values, dims=(0,))
    changes = torch.where(recall[1:] != recall[:-1])[0]
    return float(((recall[changes + 1] - recall[changes]) * precision[changes + 1]).sum())


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    anchors: torch.Tensor,
    device: torch.device,
    *,
    variance: Sequence[float],
    score_threshold: float = 0.02,
    nms_iou: float = 0.4,
) -> float:
    model.eval()
    predictions: list[Detection] = []
    truths: list[torch.Tensor] = []
    for images, targets in loader:
        batch_predictions = detect_batch(
            anchors,
            model(images.to(device, non_blocking=True)),
            variance=variance,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
        )
        predictions.extend(
            {
                "boxes": prediction["boxes"].cpu(),
                "scores": prediction["scores"].cpu(),
                "landmarks": prediction["landmarks"].cpu(),
            }
            for prediction in batch_predictions
        )
        truths.extend(target["boxes"] for target in targets)
    return average_precision(predictions, truths)
