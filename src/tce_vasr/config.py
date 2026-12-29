from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def with_overrides(
    config: dict[str, Any],
    seed: int | None = None,
    cuda_device: int | None = None,
    variant: str | None = None,
    fold: int | None = None,
    epochs: int | None = None,
    output_dir: str | None = None,
    steps_per_epoch: int | None = None,
    val_interval: int | None = None,
    use_checkpoint: bool | None = None,
    samples_per_volume: int | None = None,
    roi_size: list[int] | None = None,
    patches_per_volume: int | None = None,
    aux_boundary_weight: float | None = None,
    complementary_loss_weight: float | None = None,
    tumor_presence_loss_weight: float | None = None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(config)
    if seed is not None:
        cfg["seed"] = seed
    if cuda_device is not None:
        cfg.setdefault("runtime", {})["cuda_device"] = cuda_device
    if variant is not None:
        cfg["model"]["variant"] = variant
    if fold is not None:
        cfg["splits"]["fold"] = fold
    if epochs is not None:
        cfg["train"]["epochs"] = epochs
    if output_dir is not None:
        cfg["output_dir"] = output_dir
    if steps_per_epoch is not None:
        cfg["train"]["steps_per_epoch"] = steps_per_epoch
    if val_interval is not None:
        cfg["train"]["val_interval"] = val_interval
    if use_checkpoint is not None:
        cfg["model"]["use_checkpoint"] = use_checkpoint
    if samples_per_volume is not None:
        cfg["data"]["samples_per_volume"] = samples_per_volume
    if roi_size is not None:
        cfg["data"]["roi_size"] = roi_size
    if patches_per_volume is not None:
        cfg["data"].setdefault("patch_cache", {})["patches_per_volume"] = patches_per_volume
    if aux_boundary_weight is not None:
        cfg.setdefault("aux_boundary", {})["weight"] = aux_boundary_weight
    if complementary_loss_weight is not None:
        cfg.setdefault("complementary_loss", {})["weight"] = complementary_loss_weight
    if tumor_presence_loss_weight is not None:
        cfg.setdefault("tumor_presence_loss", {})["weight"] = tumor_presence_loss_weight
    return cfg
