from __future__ import annotations
import math
from collections.abc import Sequence
import torch
from torch import nn
import torch.nn.functional as F


def _conv(spatial_dims: int) -> type[nn.Conv2d] | type[nn.Conv3d]:
    if spatial_dims == 2:
        return nn.Conv2d
    if spatial_dims == 3:
        return nn.Conv3d
    raise ValueError(f"Only 2D/3D convolutions are supported, got spatial_dims={spatial_dims}.")


def _batch_norm(spatial_dims: int) -> type[nn.BatchNorm2d] | type[nn.BatchNorm3d]:
    if spatial_dims == 2:
        return nn.BatchNorm2d
    if spatial_dims == 3:
        return nn.BatchNorm3d
    raise ValueError(f"Only 2D/3D batch norm is supported, got spatial_dims={spatial_dims}.")


def _adaptive_avg_pool(
    spatial_dims: int,
) -> type[nn.AdaptiveAvgPool2d] | type[nn.AdaptiveAvgPool3d]:
    if spatial_dims == 2:
        return nn.AdaptiveAvgPool2d
    if spatial_dims == 3:
        return nn.AdaptiveAvgPool3d
    raise ValueError(f"Only 2D/3D adaptive pooling is supported, got spatial_dims={spatial_dims}.")


def _interpolate_mode(spatial_dims: int) -> str:
    return "bilinear" if spatial_dims == 2 else "trilinear"


def _as_tuple(value: int | Sequence[int], spatial_dims: int) -> tuple[int, ...]:
    if isinstance(value, int):
        return (value,) * spatial_dims
    value = tuple(value)
    if len(value) != spatial_dims:
        raise ValueError(f"Expected {spatial_dims} values, got {value}.")
    return value


class CBR(nn.Module):
    """Convolution + BatchNorm + ReLU block."""

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: int | Sequence[int] = 3,
        padding: int | Sequence[int] | None = None,
        groups: int = 1,
        dilation: int | Sequence[int] = 1,
    ) -> None:
        super().__init__()
        conv = _conv(spatial_dims)
        bn = _batch_norm(spatial_dims)
        kernel_size = _as_tuple(kernel_size, spatial_dims)
        dilation = _as_tuple(dilation, spatial_dims)
        if padding is None:
            padding = tuple(((k - 1) // 2 * d for k, d in zip(kernel_size, dilation)))
        else:
            padding = _as_tuple(padding, spatial_dims)
        self.block = nn.Sequential(
            conv(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=False,
            ),
            bn(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VASRBlock(nn.Module):
    """Historical spatial-only ablation; parameter names retained for checkpoint compatibility."""

    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        spatial_dims: int = 3,
        reduction: int = 4,
        use_spatial_gate: bool = True,
        use_channel_gate: bool = True,
        hard_prior_spatial_gate: bool = False,
    ) -> None:
        super().__init__()
        if skip_channels <= 0 or decoder_channels <= 0:
            raise ValueError("skip_channels and decoder_channels must be positive.")
        hidden = max(skip_channels // reduction, 1)
        conv = _conv(spatial_dims)
        pool = _adaptive_avg_pool(spatial_dims)
        self.spatial_dims = spatial_dims
        self.skip_channels = skip_channels
        self.use_spatial_gate = bool(True)
        self.use_channel_gate = bool(False)
        self.hard_prior_spatial_gate = bool(False)
        self.d_project = conv(decoder_channels, skip_channels, kernel_size=1, bias=False)
        self.q_project = conv(decoder_channels, skip_channels, kernel_size=1, bias=False)
        self.k_project = conv(skip_channels, skip_channels, kernel_size=1, bias=False)
        self.guide_proj = None
        self.channel_gate = None
        self.out = CBR(spatial_dims, skip_channels, skip_channels, kernel_size=3)

    def _resize_like(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] == ref.shape[2:]:
            return x
        return F.interpolate(
            x, size=ref.shape[2:], mode=_interpolate_mode(self.spatial_dims), align_corners=False
        )

    def forward(
        self, encoder_skip: torch.Tensor, decoder_feature: torch.Tensor, prior: torch.Tensor | None
    ) -> torch.Tensor:
        if encoder_skip.ndim != decoder_feature.ndim:
            raise ValueError(
                f"encoder_skip and decoder_feature must have the same tensor rank: {encoder_skip.ndim}, {decoder_feature.ndim}."
            )
        if prior is not None and prior.ndim != encoder_skip.ndim:
            raise ValueError(
                f"encoder_skip and prior must have the same tensor rank: {encoder_skip.ndim}, {prior.ndim}."
            )
        if prior is not None and prior.shape[1] != 1:
            raise ValueError(f"VASR prior must have one channel, got {prior.shape[1]}.")
        if prior is not None:
            raise ValueError("Spatial-only VASR does not accept a weak-prior tensor.")
        decoder_up = self._resize_like(decoder_feature, encoder_skip)
        prior_up = self._resize_like(prior, encoder_skip) if prior is not None else None
        q = self.q_project(decoder_up)
        k = self.k_project(encoder_skip)
        spatial_gate = torch.sigmoid(
            (q * k).sum(dim=1, keepdim=True) / math.sqrt(self.skip_channels)
        )
        decoder_aligned = self.d_project(decoder_up)
        guide_feat = torch.zeros_like(encoder_skip)
        channel_gate = torch.ones_like(encoder_skip)
        refined = encoder_skip * spatial_gate * channel_gate + encoder_skip
        return self.out(refined + decoder_aligned + guide_feat)


class VesselSemanticVASRBlock(nn.Module):
    """Spatial VASR with a vessel-semantic residual refinement branch.

    The decoder-query/encoder-key spatial path is deliberately kept as the
    primary skip-refinement path. A vessel prior conditions a separate channel
    branch whose contribution is introduced through a zero-initialized,
    bounded residual scale. Thus an unreliable prior cannot suppress the
    spatial VASR path at the beginning of training.
    """

    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        spatial_dims: int = 3,
        reduction: int = 4,
        residual_scale_init: float = 0.0,
        max_residual_scale: float = 0.3,
    ) -> None:
        super().__init__()
        if skip_channels <= 0 or decoder_channels <= 0:
            raise ValueError("skip_channels and decoder_channels must be positive.")
        if reduction <= 0:
            raise ValueError("reduction must be positive.")
        if max_residual_scale <= 0.0:
            raise ValueError("max_residual_scale must be positive.")
        hidden = max(skip_channels // reduction, 1)
        conv = _conv(spatial_dims)
        pool = _adaptive_avg_pool(spatial_dims)
        self.spatial_dims = spatial_dims
        self.skip_channels = skip_channels
        self.max_residual_scale = float(max_residual_scale)
        self.d_project = conv(decoder_channels, skip_channels, kernel_size=1, bias=False)
        self.q_project = conv(decoder_channels, skip_channels, kernel_size=1, bias=False)
        self.k_project = conv(skip_channels, skip_channels, kernel_size=1, bias=False)
        self.base_out = CBR(spatial_dims, skip_channels, skip_channels, kernel_size=3)
        self.guide_proj = CBR(spatial_dims, 1, skip_channels, kernel_size=3)
        self.channel_gate = nn.Sequential(
            pool(1),
            conv(skip_channels * 3, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            conv(hidden, skip_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.guided_out = CBR(spatial_dims, skip_channels, skip_channels, kernel_size=3)
        initial = float(residual_scale_init) / self.max_residual_scale
        initial = max(min(initial, 0.999), -0.999)
        self.residual_scale = nn.Parameter(torch.tensor(math.atanh(initial), dtype=torch.float32))

    def _resize_like(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] == ref.shape[2:]:
            return x
        return F.interpolate(
            x, size=ref.shape[2:], mode=_interpolate_mode(self.spatial_dims), align_corners=False
        )

    def forward(
        self, encoder_skip: torch.Tensor, decoder_feature: torch.Tensor, vessel_prior: torch.Tensor
    ) -> torch.Tensor:
        if encoder_skip.ndim != decoder_feature.ndim or encoder_skip.ndim != vessel_prior.ndim:
            raise ValueError("VASR inputs must have the same tensor rank.")
        if vessel_prior.shape[1] != 1:
            raise ValueError(f"Vessel prior must have one channel, got {vessel_prior.shape[1]}.")
        decoder_up = self._resize_like(decoder_feature, encoder_skip)
        prior_up = self._resize_like(vessel_prior, encoder_skip)
        decoder_aligned = self.d_project(decoder_up)
        spatial_gate = torch.sigmoid(
            (self.q_project(decoder_up) * self.k_project(encoder_skip)).sum(dim=1, keepdim=True)
            / math.sqrt(self.skip_channels)
        )
        base = self.base_out(encoder_skip + encoder_skip * spatial_gate + decoder_aligned)
        guide_feat = self.guide_proj(prior_up)
        channel_gate = self.channel_gate(
            torch.cat([encoder_skip, decoder_aligned, guide_feat], dim=1)
        )
        guided_delta = self.guided_out(
            encoder_skip * spatial_gate * channel_gate + decoder_aligned + guide_feat
        )
        scale = self.max_residual_scale * torch.tanh(self.residual_scale)
        return base + scale * guided_delta
