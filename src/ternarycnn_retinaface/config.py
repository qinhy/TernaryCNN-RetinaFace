"""Configuration shared by model, target assignment, and inference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetinaFaceConfig:
    """Default RetinaFace geometry and loss settings."""

    min_sizes: tuple[tuple[int, ...], ...] = ((16, 32), (64, 128), (256, 512))
    steps: tuple[int, ...] = (8, 16, 32)
    variance: tuple[float, float] = (0.1, 0.2)
    clip_anchors: bool = False
    match_iou: float = 0.35
    negative_positive_ratio: int = 7
    box_loss_weight: float = 2.0
    landmark_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        if len(self.min_sizes) != len(self.steps):
            raise ValueError("min_sizes and steps must have the same number of levels")
        if any(len(sizes) == 0 for sizes in self.min_sizes):
            raise ValueError("each feature level needs at least one anchor size")
        if any(step <= 0 for step in self.steps):
            raise ValueError("anchor steps must be positive")
        if len(self.variance) != 2 or any(value <= 0 for value in self.variance):
            raise ValueError("variance must contain two positive values")

    @property
    def priors_per_level(self) -> tuple[int, ...]:
        return tuple(len(sizes) for sizes in self.min_sizes)


DEFAULT_CONFIG = RetinaFaceConfig()
