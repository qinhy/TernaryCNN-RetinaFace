"""RetinaFace prior generation."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


class RetinaFaceAnchors:
    """Generate normalized center-size priors in ``[cx, cy, w, h]`` format."""

    def __init__(
        self,
        min_sizes: Sequence[Sequence[int]],
        steps: Sequence[int],
        *,
        clip: bool = False,
    ) -> None:
        if len(min_sizes) != len(steps):
            raise ValueError("min_sizes and steps must have the same number of levels")
        self.min_sizes = tuple(tuple(sizes) for sizes in min_sizes)
        self.steps = tuple(steps)
        self.clip = clip

    def __call__(
        self,
        image_size: tuple[int, int],
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        image_height, image_width = image_size
        if image_height <= 0 or image_width <= 0:
            raise ValueError("image dimensions must be positive")

        levels = []
        for step, sizes in zip(self.steps, self.min_sizes, strict=True):
            feature_height = math.ceil(image_height / step)
            feature_width = math.ceil(image_width / step)
            shifts_x = torch.arange(feature_width, device=device, dtype=dtype) * step
            shifts_y = torch.arange(feature_height, device=device, dtype=dtype) * step
            yy, xx = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
            centers_x = (xx + step / 2) / image_width
            centers_y = (yy + step / 2) / image_height

            sizes_tensor = torch.as_tensor(sizes, device=device, dtype=dtype)
            anchor_count = sizes_tensor.numel()
            centers_x = centers_x[..., None].expand(-1, -1, anchor_count)
            centers_y = centers_y[..., None].expand(-1, -1, anchor_count)
            widths = (sizes_tensor / image_width).view(1, 1, -1).expand_as(centers_x)
            heights = (sizes_tensor / image_height).view(1, 1, -1).expand_as(centers_y)
            levels.append(
                torch.stack((centers_x, centers_y, widths, heights), dim=-1).reshape(-1, 4)
            )

        anchors = torch.cat(levels, dim=0)
        return anchors.clamp_(0, 1) if self.clip else anchors
