from __future__ import annotations

import torch


@torch.no_grad()
def dice_by_class(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-class dice sums and supervised counts."""

    if logits.shape != target.shape:
        raise ValueError(
            f"logits and target must have identical shape, got {logits.shape} vs {target.shape}."
        )
    pred = torch.sigmoid(logits) > threshold
    truth = target > 0.5
    dims = tuple(range(2, logits.ndim))
    intersection = (pred & truth).sum(dim=dims).float()
    denom = pred.sum(dim=dims).float() + truth.sum(dim=dims).float()
    dice = (2.0 * intersection + eps) / (denom + eps)

    weights = class_weights.to(device=logits.device, dtype=dice.dtype)
    return (dice * weights).sum(dim=0), weights.sum(dim=0)


def format_class_metrics(
    values: torch.Tensor, names: tuple[str, ...] = ("liver", "vessel", "tumor")
) -> str:
    parts = []
    for name, value in zip(names, values.detach().cpu().tolist()):
        parts.append(f"{name}={value:.4f}")
    return ", ".join(parts)
