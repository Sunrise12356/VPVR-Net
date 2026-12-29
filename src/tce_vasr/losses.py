from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


class MaskedDiceBCELoss(nn.Module):
    """Class-masked BCE-with-logits plus soft Dice loss for partial labels."""

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        smooth: float = 1e-05,
        class_loss_weights: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        if class_loss_weights is None:
            class_loss_weights = (1.0, 1.0, 1.0)
        if len(class_loss_weights) != 3:
            raise ValueError(f"class_loss_weights must contain 3 values, got {class_loss_weights}.")
        self.register_buffer(
            "class_loss_weights", torch.as_tensor(class_loss_weights, dtype=torch.float32)
        )

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor
    ) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(
                f"logits and target must have identical shape, got {logits.shape} vs {target.shape}."
            )
        if logits.ndim != 5 or logits.shape[1] != 3:
            raise ValueError(f"Expected logits shape [B, 3, D, H, W], got {logits.shape}.")
        if class_weights.shape != logits.shape[:2]:
            raise ValueError(
                f"class_weights must have shape [B, 3], got {class_weights.shape}; logits shape is {logits.shape}."
            )
        spatial_dims = tuple(range(2, logits.ndim))
        weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        weights = weights * self.class_loss_weights.to(
            device=logits.device, dtype=logits.dtype
        ).view(1, 3)
        denom = weights.sum().clamp_min(1.0)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(
            dim=spatial_dims
        )
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=spatial_dims)
        cardinality = probs.sum(dim=spatial_dims) + target.sum(dim=spatial_dims)
        dice = 1.0 - (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = self.bce_weight * bce + self.dice_weight * dice
        return (loss * weights).sum() / denom


class VesselPriorPyramidLoss(nn.Module):
    """Masked multi-scale supervision for vessel-semantic decoder priors.

    At each decoder scale, a coarse voxel is positive when it contains any
    annotated vessel voxel. This preserves thin vessels during target
    downsampling while excluding cases without vessel labels from the loss.
    """

    def __init__(
        self, bce_weight: float = 0.5, dice_weight: float = 1.0, smooth: float = 1e-05
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.smooth = float(smooth)

    def forward(
        self,
        prior_logits: list[torch.Tensor] | tuple[torch.Tensor, ...],
        target: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not prior_logits:
            raise ValueError("Vessel prior supervision requires at least one prior logit tensor.")
        if target.ndim != 5 or target.shape[1] != 3:
            raise ValueError(f"Expected target shape [B, 3, D, H, W], got {tuple(target.shape)}.")
        if class_weights.shape != target.shape[:2]:
            raise ValueError(
                f"class_weights must have shape [B, 3], got {tuple(class_weights.shape)}."
            )
        vessel_target = target[:, 1:2]
        supervision = class_weights[:, 1].to(device=target.device, dtype=target.dtype)
        losses: list[torch.Tensor] = []
        for logits in prior_logits:
            if (
                logits.ndim != target.ndim
                or logits.shape[0] != target.shape[0]
                or logits.shape[1] != 1
            ):
                raise ValueError(
                    f"Each vessel prior logit tensor must have shape [B, 1, d, h, w], got {tuple(logits.shape)}."
                )
            coarse_target = F.adaptive_max_pool3d(vessel_target, output_size=logits.shape[2:]).to(
                device=logits.device, dtype=logits.dtype
            )
            weights = supervision.to(device=logits.device, dtype=logits.dtype).view(-1, 1)
            spatial_dims = tuple(range(2, logits.ndim))
            bce = F.binary_cross_entropy_with_logits(logits, coarse_target, reduction="none").mean(
                dim=spatial_dims
            )
            probs = torch.sigmoid(logits)
            intersection = (probs * coarse_target).sum(dim=spatial_dims)
            cardinality = probs.sum(dim=spatial_dims) + coarse_target.sum(dim=spatial_dims)
            dice = 1.0 - (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
            per_case = self.bce_weight * bce + self.dice_weight * dice
            losses.append((per_case * weights).sum() / weights.sum().clamp_min(1.0))
        return torch.stack(losses).mean()
