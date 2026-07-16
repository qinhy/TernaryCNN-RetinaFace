from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch
from ternarylayers import Bit
from torch import nn

from ternarycnn_retinaface.checkpoints import (
    BEST_CHECKPOINT_FORMAT,
    TERNARY_CHECKPOINT_FORMAT,
    TRAINING_CHECKPOINT_FORMAT,
    freeze_ternary_weights,
    load_checkpoint,
    restore_checkpoint,
    save_best_checkpoint,
    save_ternary_checkpoint,
    save_training_checkpoint,
)


class TinyModel(nn.Linear):
    def __init__(self) -> None:
        super().__init__(2, 1)
        self.init_config = {"backbone": "tiny"}


class TinyTernaryModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = Bit.Linear(2, 1)
        self.init_config = {"backbone": "tiny-ternary"}

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layer(inputs)


def test_training_checkpoint_restores_epoch_optimizer_and_scheduler(tmp_path: Path) -> None:
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / "training.pt"
    save_training_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        metrics={"loss": 2.5},
        best_loss=2.5,
        best_qat_ap50=0.42,
        best_ternary_ap50=0.40,
        detector_config={"steps": (8, 16, 32)},
        training_config={"epochs": 5},
    )

    payload = load_checkpoint(path, torch.device("cpu"))
    restored_model = TinyModel()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=0.01)
    restored_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        restored_optimizer, T_max=5
    )
    state = restore_checkpoint(
        payload,
        restored_model,
        restored_optimizer,
        restored_scheduler,
        torch.device("cpu"),
    )

    assert payload["format"] == TRAINING_CHECKPOINT_FORMAT
    assert state.epoch == 1
    assert state.best_loss == 2.5
    assert state.best_qat_ap50 == 0.42
    assert state.best_ternary_ap50 == 0.40
    assert state.full_training_state
    assert restored_scheduler.last_epoch == scheduler.last_epoch
    assert restored_optimizer.state_dict()["state"]
    for actual, expected in zip(restored_model.parameters(), model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected)
    assert not path.with_suffix(".pt.tmp").exists()


def test_legacy_checkpoint_loads_weights_only(tmp_path: Path) -> None:
    model = TinyModel()
    path = tmp_path / "legacy.pt"
    torch.save({"state_dict": model.state_dict(), "model_config": model.init_config}, path)
    payload = load_checkpoint(path, torch.device("cpu"))
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    state = restore_checkpoint(payload, model, optimizer, scheduler, torch.device("cpu"))
    assert not state.full_training_state
    assert state.epoch == 0


def test_cuda_rng_state_is_moved_to_cpu_before_restore() -> None:
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    payload = {
        "format": TRAINING_CHECKPOINT_FORMAT,
        "epoch": 1,
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "cuda_rng_state": [torch.arange(8, dtype=torch.uint8)],
    }
    with patch("torch.cuda.set_rng_state_all") as set_rng_state_all:
        restore_checkpoint(
            payload,
            model,
            optimizer,
            scheduler,
            torch.device("cuda"),
        )
    restored_states = set_rng_state_all.call_args.args[0]
    assert all(state.device.type == "cpu" for state in restored_states)
    assert all(state.dtype == torch.uint8 for state in restored_states)


def test_best_checkpoint_is_lightweight_and_records_selection_metric(tmp_path: Path) -> None:
    model = TinyModel()
    path = tmp_path / "best.pt"
    save_best_checkpoint(
        path,
        model=model,
        epoch=3,
        metrics={"loss": 1.25},
        detector_config={"steps": (8, 16, 32)},
        training_config={"image_size": 320},
        selection_metric="val_ap50",
        metric_value=0.55,
    )
    payload = load_checkpoint(path, torch.device("cpu"))
    assert payload["format"] == BEST_CHECKPOINT_FORMAT
    assert payload["epoch"] == 3
    assert payload["selection_metric"] == "val_ap50"
    assert payload["metric_value"] == 0.55
    assert "optimizer_state_dict" not in payload


def test_ternary_checkpoint_contains_frozen_int8_weights(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = TinyTernaryModel().eval()
    sample = torch.randn(2, 2)
    frozen = freeze_ternary_weights(model)
    assert isinstance(frozen.layer, Bit.LinearInfer)
    with torch.inference_mode():
        torch.testing.assert_close(frozen(sample), model(sample), rtol=1e-5, atol=1e-6)

    path = tmp_path / "best-ternary.pt"
    save_ternary_checkpoint(
        path,
        model=model,
        epoch=4,
        metrics={"loss": 0.75},
        detector_config={"steps": (8, 16, 32)},
        training_config={"image_size": 320},
        selection_metric="val_ap50",
        metric_value=0.53,
    )
    payload = load_checkpoint(path, torch.device("cpu"))
    assert payload["format"] == TERNARY_CHECKPOINT_FORMAT
    ternary_weight = payload["state_dict"]["layer.weight"]
    assert ternary_weight.dtype == torch.int8
    assert torch.all((ternary_weight >= -1) & (ternary_weight <= 1))
