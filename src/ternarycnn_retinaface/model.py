"""Ternary RetinaFace backbone, neck, context modules, and prediction heads."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch
from ternarylayers import ActModels, Conv2dModels, NormModels, ResNetModels
from torch import nn
from torch.nn import functional as F

BackboneName = Literal["r18", "r50"]


def _conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    padding: int,
    scale_op: str,
    *,
    act: Any = True,
    norm: Any = True,
    bias: bool = False,
) -> nn.Module:
    """Build one ternary convolution with optional normalization and SiLU."""
    activation = ActModels.SiLU(inplace=True) if act is True else act
    normalization = NormModels.BatchNorm2d(num_features=-1) if norm is True else norm
    common = {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "kernel_size": kernel_size,
        "stride": stride,
        "padding": padding,
        "bias": bias,
        "bit": True,
        "scale_op": scale_op,
        "dim": 0, # conv_qunt_dim
    }
    if activation is not None and activation is not False:
        common["act"] = activation
    if normalization is not None and normalization is not False:
        common["norm"] = normalization
    if "act" in common and "norm" in common:
        return Conv2dModels.Conv2dNormAct(**common).build()
    if "norm" in common:
        return Conv2dModels.Conv2dNorm(**common).build()
    if "act" in common:
        return Conv2dModels.Conv2dAct(**common).build()
    return Conv2dModels.Conv2d(**common).build()


class BitResNetBackbone(nn.Module):
    """Expose C3, C4, and C5 from a TernaryCNN ResNet."""

    def __init__(
        self,
        model_name: BackboneName = "r50",
        *,
        scale_op: str = "median",
        in_channels: int = 3,
        small_stem: bool = False,
    ) -> None:
        super().__init__()
        builders:dict[str,tuple[ResNetModels.BasicModel,int]] = {"r18": (ResNetModels.R18, 1), "r50": (ResNetModels.R50, 4)}
        if model_name not in builders:
            raise ValueError("backbone must be 'r18' or 'r50'")
        builder, expansion = builders[model_name]
        body = builder(
            num_classes=1000,
            in_ch=in_channels,
            inplanes=64,
            small_stem=small_stem,
            scale_op=scale_op,

            conv_qunt_dim=0,
            linear_qunt_dim=0,
            
        ).build()
        del body.head
        del body.head_pool
        self.body = body
        self.feature_channels = (128 * expansion, 256 * expansion, 512 * expansion)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, c3, c4, c5 = self.body.forward_features(images)
        return c3, c4, c5


class FPN(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int],
        out_channels: int = 256,
        scale_op: str = "median",
    ) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            _conv_block(channels, out_channels, 1, 1, 0, scale_op, act=False)
            for channels in in_channels
        )
        self.output = nn.ModuleList(
            _conv_block(out_channels, out_channels, 3, 1, 1, scale_op, act=False)
            for _ in in_channels
        )

    def forward(self, features: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        results: list[torch.Tensor] = []
        previous = None
        for index in range(len(features) - 1, -1, -1):
            lateral = self.lateral[index](features[index])
            if previous is not None:
                lateral = lateral + F.interpolate(previous, size=lateral.shape[-2:], mode="nearest")
            previous = lateral
            results.append(self.output[index](lateral))
        return list(reversed(results))


class SSH(nn.Module):
    """Single Stage Headless context module from RetinaFace."""

    def __init__(self, in_channels: int, out_channels: int, scale_op: str = "median") -> None:
        super().__init__()
        if out_channels % 4:
            raise ValueError("SSH out_channels must be divisible by four")
        half, quarter = out_channels // 2, out_channels // 4
        self.branch3 = _conv_block(in_channels, half, 3, 1, 1, scale_op, act=False)
        self.stem5 = _conv_block(in_channels, quarter, 3, 1, 1, scale_op)
        self.branch5 = _conv_block(quarter, quarter, 3, 1, 1, scale_op, act=False)
        self.branch7 = nn.Sequential(
            _conv_block(quarter, quarter, 3, 1, 1, scale_op),
            _conv_block(quarter, quarter, 3, 1, 1, scale_op, act=False),
        )
        self.activation = ActModels.SiLU(inplace=True).build()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        branch5_stem = self.stem5(features)
        return self.activation(
            torch.cat(
                (self.branch3(features), self.branch5(branch5_stem), self.branch7(branch5_stem)),
                dim=1,
            )
        )


class PredictionHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_per_anchor: int,
        priors_per_level: Sequence[int],
        scale_op: str = "median",
    ) -> None:
        super().__init__()
        self.out_per_anchor = out_per_anchor
        self.heads = nn.ModuleList(
            nn.Sequential(
                _conv_block(in_channels, in_channels, 3, 1, 1, scale_op),
                _conv_block(
                    in_channels,
                    priors * out_per_anchor,
                    1,
                    1,
                    0,
                    scale_op,
                    act=False,
                    norm=False,
                    bias=True,
                ),
            )
            for priors in priors_per_level
        )

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(features) != len(self.heads):
            raise ValueError("feature and prediction-head level counts differ")
        predictions = []
        for feature, head in zip(features, self.heads, strict=True):
            prediction = head(feature).permute(0, 2, 3, 1).contiguous()
            predictions.append(prediction.view(prediction.shape[0], -1, self.out_per_anchor))
        return torch.cat(predictions, dim=1)


class BitRetinaFace(nn.Module):
    """RetinaFace returning box deltas, class logits, and five landmark deltas."""

    def __init__(
        self,
        backbone: BackboneName = "r50",
        *,
        fpn_channels: int = 256,
        num_classes: int = 2,
        priors_per_level: Sequence[int] = (2, 2, 2),
        scale_op: str = "median",
        in_channels: int = 3,
        small_stem: bool = False,
    ) -> None:
        super().__init__()
        if len(priors_per_level) != 3:
            raise ValueError("RetinaFace expects exactly three feature levels")
        if fpn_channels <= 0 or fpn_channels % 4:
            raise ValueError("fpn_channels must be positive and divisible by four")
        self.init_config = {
            "backbone": backbone,
            "fpn_channels": fpn_channels,
            "num_classes": num_classes,
            "priors_per_level": tuple(priors_per_level),
            "scale_op": scale_op,
            "in_channels": in_channels,
            "small_stem": small_stem,
        }
        self.backbone = BitResNetBackbone(
            backbone,
            scale_op=scale_op,
            in_channels=in_channels,
            small_stem=small_stem,
        )
        self.fpn = FPN(self.backbone.feature_channels, fpn_channels, scale_op)
        self.ssh = nn.ModuleList(SSH(fpn_channels, fpn_channels, scale_op) for _ in range(3))
        head_args = (fpn_channels, tuple(priors_per_level), scale_op)
        self.box_head = PredictionHead(head_args[0], 4, head_args[1], head_args[2])
        self.class_head = PredictionHead(head_args[0], num_classes, head_args[1], head_args[2])
        self.landmark_head = PredictionHead(head_args[0], 10, head_args[1], head_args[2])

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.fpn(self.backbone(images))
        features = [context(feature) for context, feature in zip(self.ssh, features, strict=True)]
        return (
            self.box_head(features),
            self.class_head(features),
            self.landmark_head(features),
        )

    def clone(self) -> BitRetinaFace:
        result = type(self)(**self.init_config)
        result.load_state_dict(self.state_dict())
        return result
