from __future__ import annotations

from typing import Any

import numpy as np
from monai.data import DataLoader, Dataset, PersistentDataset, list_data_collate
from monai.transforms import (
    Compose,
    EnsureTyped,
    Orientationd,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    Spacingd,
    SpatialPadd,
)

from .transforms import AssertLVTShapeD, CTWindowd, DeleteKeysD, LoadLVTDatad, MakeCropLabelD, MatchLabelSpatialD, RandCTWindowd
from .patch_cache import CachedPatchDataset, build_cached_patch_train_transform, patch_cache_batch_size, patch_cache_enabled
from .pcbs import PartialLabelContextBalancedSampler, pcbs_config, pcbs_enabled

ORIENTATION_LABELS = (("L", "R"), ("P", "A"), ("I", "S"))


def validate_roi_size(roi_size: list[int] | tuple[int, int, int]) -> tuple[int, int, int]:
    roi = tuple(int(x) for x in roi_size)
    if len(roi) != 3:
        raise ValueError(f"roi_size must contain 3 values, got {roi}.")
    bad = [x for x in roi if x % 32 != 0]
    if bad:
        raise ValueError(f"SwinUNETR requires roi_size values divisible by 32, got {roi}.")
    return roi


def build_train_transform(config: dict[str, Any]) -> Compose:
    roi_size = validate_roi_size(config["data"]["roi_size"])
    spacing = tuple(float(x) for x in config["data"]["target_spacing"])
    intensity = config["intensity"]
    aug = config["augmentation"]
    crop_cfg = config["data"].get("crop", {})
    pos_ratio = float(config["data"].get("foreground_pos_ratio", 0.333))
    pos = max(pos_ratio, 1.0e-6)
    neg = max(1.0 - pos_ratio, 1.0e-6)
    rotate = np.deg2rad(float(aug.get("rotate_range_degrees", 30.0)))
    scale = float(aug.get("scale_range", 0.3))

    return Compose(
        [
            LoadLVTDatad(),
            EnsureTyped(keys=("image", "label"), dtype=torch_float32()),
            Orientationd(keys=("image", "label"), axcodes="RAS", labels=ORIENTATION_LABELS),
            Spacingd(keys=("image", "label"), pixdim=spacing, mode=("bilinear", "nearest")),
            MatchLabelSpatialD(),
            SpatialPadd(keys=("image", "label"), spatial_size=roi_size, mode=("constant", "constant")),
            MakeCropLabelD(
                strategy=str(crop_cfg.get("label_strategy", "union")),
                tumor_focus_prob=float(crop_cfg.get("tumor_focus_prob", 0.0)),
            ),
            RandCropByPosNegLabeld(
                keys=("image", "label", "crop_label"),
                label_key="crop_label",
                spatial_size=roi_size,
                pos=pos,
                neg=neg,
                num_samples=int(config["data"].get("samples_per_volume", 2)),
                image_key="image",
                image_threshold=0.0,
            ),
            DeleteKeysD(keys=("crop_label",)),
            RandCTWindowd(
                keys=("image",),
                prob=float(intensity.get("random_window_prob", 0.3)),
                center_range=tuple(float(x) for x in intensity.get("random_center_range", (-80.0, 180.0))),
                width_range=tuple(float(x) for x in intensity.get("random_width_range", (120.0, 520.0))),
                fallback_center=float(intensity.get("window_center", 50.0)),
                fallback_width=float(intensity.get("window_width", 400.0)),
            ),
            RandAffined(
                keys=("image", "label"),
                prob=float(aug.get("random_affine_prob", 0.2)),
                rotate_range=(rotate, rotate, rotate),
                scale_range=(scale, scale, scale),
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            RandFlipd(keys=("image", "label"), prob=float(aug.get("flip_prob", 0.5)), spatial_axis=0),
            RandFlipd(keys=("image", "label"), prob=float(aug.get("flip_prob", 0.5)), spatial_axis=1),
            RandFlipd(keys=("image", "label"), prob=float(aug.get("flip_prob", 0.5)), spatial_axis=2),
            AssertLVTShapeD(roi_size=roi_size),
        ]
    )


def build_val_transform(config: dict[str, Any]) -> Compose:
    spacing = tuple(float(x) for x in config["data"]["target_spacing"])
    intensity = config["intensity"]
    return Compose(
        [
            LoadLVTDatad(),
            EnsureTyped(keys=("image", "label"), dtype=torch_float32()),
            Orientationd(keys=("image", "label"), axcodes="RAS", labels=ORIENTATION_LABELS),
            Spacingd(keys=("image", "label"), pixdim=spacing, mode=("bilinear", "nearest")),
            MatchLabelSpatialD(),
            CTWindowd(
                keys=("image",),
                center=float(intensity.get("window_center", 50.0)),
                width=float(intensity.get("window_width", 400.0)),
            ),
            AssertLVTShapeD(),
        ]
    )


def build_loaders(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[DataLoader, DataLoader]:
    use_patch_cache = patch_cache_enabled(config)
    train_transform = build_cached_patch_train_transform(config) if use_patch_cache else build_train_transform(config)
    val_transform = build_val_transform(config)
    if use_patch_cache:
        train_ds = CachedPatchDataset(train_samples, config, transform=train_transform)
    elif bool(config["data"].get("cache_dataset", False)):
        cache_root = config["data"].get("cache_dir", "cache/monai_persistent")
        train_ds = PersistentDataset(train_samples, transform=train_transform, cache_dir=f"{cache_root}/train")
    else:
        train_ds = Dataset(train_samples, transform=train_transform)

    if bool(config["data"].get("cache_dataset", False)):
        cache_root = config["data"].get("cache_dir", "cache/monai_persistent")
        val_ds = PersistentDataset(val_samples, transform=val_transform, cache_dir=f"{cache_root}/val")
    else:
        val_ds = Dataset(val_samples, transform=val_transform)
    batch_size = patch_cache_batch_size(config) if use_patch_cache else int(config["data"].get("batch_size", 1))
    pin_memory = bool(config["data"].get("pin_memory", True))
    train_sampler = None
    if pcbs_enabled(config):
        if not use_patch_cache or not isinstance(train_ds, CachedPatchDataset):
            raise ValueError("PCBS requires data.patch_cache.enabled=true.")
        sampling_cfg = pcbs_config(config)
        steps_per_epoch = int(config.get("train", {}).get("steps_per_epoch", 0))
        samples_per_epoch = (
            steps_per_epoch * batch_size
            if steps_per_epoch > 0
            else int(sampling_cfg.get("samples_per_epoch", len(train_ds)))
        )
        train_sampler = PartialLabelContextBalancedSampler(
            train_ds.sampling_records(
                require_case_metadata=bool(sampling_cfg.get("require_case_metadata", True))
            ),
            num_samples=samples_per_epoch,
            seed=int(config.get("seed", 2026)),
            sparse_tumor_quantile=float(sampling_cfg.get("sparse_tumor_quantile", 0.5)),
            source_case_power=float(sampling_cfg.get("source_case_power", 0.5)),
            context_case_power=float(sampling_cfg.get("context_case_power", 0.5)),
            source_weights=sampling_cfg.get("source_weights"),
            context_weights=sampling_cfg.get("context_weights"),
            replacement=bool(sampling_cfg.get("replacement", True)),
        )
        print(f"PCBS enabled: {train_sampler.describe()}")

    # Windows-safe and user-required: keep workers at zero even if config is edited.
    num_workers = 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=list_data_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def torch_float32():
    import torch

    return torch.float32
