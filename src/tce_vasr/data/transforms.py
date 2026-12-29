from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn.functional as F
from monai.data.meta_tensor import MetaTensor
from monai.transforms import LoadImage


class LoadLVTDatad:
    """Load CT and convert dataset-specific labels to [liver, vessel, tumor]."""

    def __init__(self) -> None:
        self.loader = LoadImage(image_only=True, ensure_channel_first=True)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        item = dict(data)
        image = self.loader(item["image"]).float()
        source = item["source"]

        if source == "lits":
            raw = self.loader(item["label"])
            label = self._label_from_lits(raw)
        elif source == "hepaticvessel":
            raw = self.loader(item["label"])
            label = self._label_from_hepatic(raw)
        elif source == "ircad":
            liver = self.loader(item["liver_label"])
            vessel = self.loader(item["vessel_label"])
            tumor = self.loader(item["tumor_label"])
            label = self._label_from_ircad(liver, vessel, tumor)
        else:
            raise ValueError(f"Unknown data source '{source}'.")

        if image.shape[1:] != label.shape[1:]:
            raise ValueError(
                f"Image/label spatial mismatch for {item['case_id']}: "
                f"image={tuple(image.shape)}, label={tuple(label.shape)}."
            )

        item["image"] = image
        # Dataset labels share the voxel grid with the CT image after loading.
        # Some public labels have incorrect header spacing/affines, so the
        # derived multi-channel label must inherit image metadata before MONAI
        # orientation/spacing transforms are applied.
        item["label"] = MetaTensor(label, meta=dict(image.meta))
        item["class_weights"] = torch.as_tensor(item["class_weights"], dtype=torch.float32)
        return item

    @staticmethod
    def _label_from_lits(raw: MetaTensor) -> torch.Tensor:
        raw_label = raw[0]
        liver = raw_label > 0
        tumor = raw_label == 2
        vessel = torch.zeros_like(liver, dtype=torch.bool)
        return torch.stack([liver, vessel, tumor], dim=0).float()

    @staticmethod
    def _label_from_hepatic(raw: MetaTensor) -> torch.Tensor:
        raw_label = raw[0]
        liver = torch.zeros_like(raw_label, dtype=torch.bool)
        vessel = raw_label == 1
        tumor = raw_label == 2
        return torch.stack([liver, vessel, tumor], dim=0).float()

    @staticmethod
    def _label_from_ircad(liver_raw: MetaTensor, vessel_raw: MetaTensor, tumor_raw: MetaTensor) -> torch.Tensor:
        liver = liver_raw[0] > 0
        vessel = vessel_raw[0] > 0
        tumor = tumor_raw[0] > 0
        liver = liver | vessel | tumor
        return torch.stack([liver, vessel, tumor], dim=0).float()


class CTWindowd:
    """Apply deterministic CT windowing and scale to [0, 1]."""

    def __init__(self, keys: tuple[str, ...] = ("image",), center: float = 50.0, width: float = 400.0) -> None:
        self.keys = keys
        self.center = center
        self.width = width

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        item = dict(data)
        low = self.center - self.width / 2.0
        high = self.center + self.width / 2.0
        denom = max(high - low, 1.0)
        for key in self.keys:
            item[key] = ((item[key] - low) / denom).clamp(0.0, 1.0)
        return item


class RandCTWindowd:
    """Random CT window augmentation."""

    def __init__(
        self,
        keys: tuple[str, ...] = ("image",),
        prob: float = 0.3,
        center_range: tuple[float, float] = (-80.0, 180.0),
        width_range: tuple[float, float] = (120.0, 520.0),
        fallback_center: float = 50.0,
        fallback_width: float = 400.0,
    ) -> None:
        self.keys = keys
        self.prob = prob
        self.center_range = center_range
        self.width_range = width_range
        self.fallback_center = fallback_center
        self.fallback_width = fallback_width

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if random.random() < self.prob:
            center = random.uniform(*self.center_range)
            width = random.uniform(*self.width_range)
        else:
            center = self.fallback_center
            width = self.fallback_width
        return CTWindowd(self.keys, center=center, width=width)(data)


class MatchLabelSpatialD:
    """Resize label to image spatial shape after spacing/orientation when headers round differently."""

    def __init__(self, image_key: str = "image", label_key: str = "label") -> None:
        self.image_key = image_key
        self.label_key = label_key

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        item = dict(data)
        image = item[self.image_key]
        label = item[self.label_key]
        if tuple(image.shape[1:]) == tuple(label.shape[1:]):
            return item

        case_id = item.get("case_id", "unknown")
        print(
            f"[shape-fix] {case_id}: label spatial shape {tuple(label.shape[1:])} "
            f"!= image {tuple(image.shape[1:])}; resizing label with nearest."
        )
        matched = F.interpolate(
            label.unsqueeze(0).float(),
            size=tuple(image.shape[1:]),
            mode="nearest",
        ).squeeze(0)
        if hasattr(image, "meta"):
            item[self.label_key] = MetaTensor(matched, meta=dict(image.meta))
        else:
            item[self.label_key] = matched
        return item


class MakeCropLabelD:
    """Create a single-channel crop mask, optionally biased toward tumors."""

    def __init__(
        self,
        label_key: str = "label",
        crop_label_key: str = "crop_label",
        strategy: str = "union",
        tumor_focus_prob: float = 0.0,
    ) -> None:
        if strategy not in {"union", "tumor", "tumor_biased"}:
            raise ValueError(f"Unknown crop label strategy: {strategy}.")
        self.label_key = label_key
        self.crop_label_key = crop_label_key
        self.strategy = strategy
        self.tumor_focus_prob = float(tumor_focus_prob)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        item = dict(data)
        label = item[self.label_key]
        union_label = (label > 0.5).any(dim=0, keepdim=True).float()
        crop_label = union_label

        if label.shape[0] >= 3 and self.strategy != "union":
            tumor_label = (label[2:3] > 0.5).float()
            has_tumor = bool(tumor_label.any().item())
            use_tumor = self.strategy == "tumor" or (
                self.strategy == "tumor_biased" and random.random() < self.tumor_focus_prob
            )
            if has_tumor and use_tumor:
                crop_label = tumor_label

        if hasattr(label, "meta"):
            crop_label = MetaTensor(crop_label, meta=dict(label.meta))
        item[self.crop_label_key] = crop_label
        return item


class DeleteKeysD:
    """Remove helper keys from a dictionary sample."""

    def __init__(self, keys: tuple[str, ...]) -> None:
        self.keys = keys

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        item = dict(data)
        for key in self.keys:
            item.pop(key, None)
        return item


class AssertLVTShapeD:
    """Fail early when image, label, weights, or logits-compatible shapes are invalid."""

    def __init__(
        self,
        image_key: str = "image",
        label_key: str = "label",
        weight_key: str = "class_weights",
        roi_size: tuple[int, int, int] | None = None,
    ) -> None:
        self.image_key = image_key
        self.label_key = label_key
        self.weight_key = weight_key
        self.roi_size = roi_size

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        image = data[self.image_key]
        label = data[self.label_key]
        weights = data[self.weight_key]
        case_id = data.get("case_id", "unknown")

        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError(f"{case_id}: image must be [1, D/H, H/W, W/D], got {tuple(image.shape)}.")
        if label.ndim != 4 or label.shape[0] != 3:
            raise ValueError(f"{case_id}: label must be [3, D/H, H/W, W/D], got {tuple(label.shape)}.")
        if tuple(image.shape[1:]) != tuple(label.shape[1:]):
            raise ValueError(f"{case_id}: image and label spatial shapes differ: {image.shape} vs {label.shape}.")
        if tuple(weights.shape) != (3,):
            raise ValueError(f"{case_id}: class_weights must have shape [3], got {tuple(weights.shape)}.")
        if self.roi_size is not None and tuple(image.shape[1:]) != tuple(self.roi_size):
            raise ValueError(f"{case_id}: expected ROI {self.roi_size}, got {tuple(image.shape[1:])}.")
        return data
