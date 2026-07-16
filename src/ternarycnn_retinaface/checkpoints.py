"""Atomic training checkpoint save and restore helpers."""

from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from ternarylayers import Bit
from torch import nn

TRAINING_CHECKPOINT_FORMAT = "ternarycnn-retinaface-training-v1"
BEST_CHECKPOINT_FORMAT = "ternarycnn-retinaface-best-v1"
TERNARY_CHECKPOINT_FORMAT = "ternarycnn-retinaface-ternary-v1"
_TRAINING_LAYER_TYPES = (Bit.Conv2d, Bit.ConvTranspose2d, Bit.Linear)


@dataclass(frozen=True)
class ResumeState:
    """State recovered from a checkpoint."""

    epoch: int
    best_loss: float
    best_qat_ap50: float
    best_ternary_ap50: float
    metrics: dict[str, float]
    full_training_state: bool


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    """Load a trusted project checkpoint without constructing the model."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"{path} is not a supported RetinaFace checkpoint")
    return payload


def is_ternary_checkpoint(payload: Any) -> bool:
    return isinstance(payload, dict) and payload.get("format") == TERNARY_CHECKPOINT_FORMAT


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


@torch.no_grad()
def freeze_ternary_weights(model: nn.Module) -> nn.Module:
    """Clone a model and replace train-time Bit layers with frozen int8 layers."""
    clone = getattr(model, "clone", None)
    # BitRetinaFace.clone constructs directly on CPU, avoiding a temporary full
    # CUDA copy that could otherwise exhaust memory at an epoch boundary.
    frozen = clone() if callable(clone) else deepcopy(model)
    frozen = frozen.cpu().eval()

    def convert_children(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, _TRAINING_LAYER_TYPES):
                setattr(module, name, child.to_ternary())
            else:
                convert_children(child)

    convert_children(frozen)
    return frozen


def save_best_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    epoch: int,
    metrics: dict[str, float],
    detector_config: dict[str, Any],
    training_config: dict[str, Any],
    selection_metric: str,
    metric_value: float,
) -> None:
    """Save lightweight trainable-QAT weights and selection metadata."""
    _atomic_save(
        {
            "format": BEST_CHECKPOINT_FORMAT,
            "epoch": epoch,
            "selection_metric": selection_metric,
            "metric_value": metric_value,
            "state_dict": model.state_dict(),
            "model_config": model.init_config,
            "detector_config": detector_config,
            "training_config": training_config,
            "metrics": metrics,
        },
        path,
    )


def save_ternary_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    epoch: int,
    metrics: dict[str, float],
    detector_config: dict[str, Any],
    training_config: dict[str, Any],
    selection_metric: str,
    metric_value: float,
    frozen_model: nn.Module | None = None,
) -> None:
    """Save frozen int8 ternary weights, scales, and selection metadata."""
    frozen = frozen_model if frozen_model is not None else freeze_ternary_weights(model)
    _atomic_save(
        {
            "format": TERNARY_CHECKPOINT_FORMAT,
            "epoch": epoch,
            "selection_metric": selection_metric,
            "metric_value": metric_value,
            "state_dict": frozen.state_dict(),
            "model_config": model.init_config,
            "detector_config": detector_config,
            "training_config": training_config,
            "metrics": metrics,
        },
        path,
    )


def _optimizer_to_device(
    optimizer: torch.optim.Optimizer, device: torch.device
) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)


def restore_checkpoint(
    payload: dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> ResumeState:
    """Restore weights and, when available, complete training state."""
    if is_ternary_checkpoint(payload):
        raise ValueError("frozen ternary checkpoints are inference-only and cannot be resumed")
    model.load_state_dict(payload["state_dict"])
    full_state = (
        payload.get("format") == TRAINING_CHECKPOINT_FORMAT
        and "optimizer_state_dict" in payload
        and "scheduler_state_dict" in payload
    )
    if not full_state:
        return ResumeState(
            epoch=0,
            best_loss=float("inf"),
            best_qat_ap50=float("-inf"),
            best_ternary_ap50=float("-inf"),
            metrics={},
            full_training_state=False,
        )

    optimizer.load_state_dict(payload["optimizer_state_dict"])
    _optimizer_to_device(optimizer, device)
    scheduler.load_state_dict(payload["scheduler_state_dict"])
    if "python_rng_state" in payload:
        random.setstate(payload["python_rng_state"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"].cpu())
    if device.type == "cuda" and "cuda_rng_state" in payload:
        # torch.load(map_location=cuda) also moves RNG byte tensors to CUDA,
        # while PyTorch's RNG restore API explicitly requires CPU ByteTensors.
        cuda_rng_state = [state.detach().cpu() for state in payload["cuda_rng_state"]]
        torch.cuda.set_rng_state_all(cuda_rng_state)
    return ResumeState(
        epoch=int(payload["epoch"]),
        best_loss=float(payload.get("best_loss", float("inf"))),
        best_qat_ap50=float(payload.get("best_qat_ap50", float("-inf"))),
        best_ternary_ap50=float(payload.get("best_ternary_ap50", float("-inf"))),
        metrics={key: float(value) for key, value in payload.get("metrics", {}).items()},
        full_training_state=True,
    )


def save_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    metrics: dict[str, float],
    best_loss: float,
    best_qat_ap50: float,
    best_ternary_ap50: float,
    detector_config: dict[str, Any],
    training_config: dict[str, Any],
) -> None:
    """Atomically save everything required to continue at the next epoch."""
    payload = {
        "format": TRAINING_CHECKPOINT_FORMAT,
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "model_config": model.init_config,
        "detector_config": detector_config,
        "training_config": training_config,
        "metrics": metrics,
        "best_loss": best_loss,
        "best_qat_ap50": best_qat_ap50,
        "best_ternary_ap50": best_ternary_ap50,
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    _atomic_save(payload, path)
