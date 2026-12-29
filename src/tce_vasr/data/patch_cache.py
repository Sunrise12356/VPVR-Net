from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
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
from torch.utils.data import Dataset
from tqdm import tqdm

from .transforms import (
    AssertLVTShapeD,
    DeleteKeysD,
    LoadLVTDatad,
    MakeCropLabelD,
    MatchLabelSpatialD,
    RandCTWindowd,
)
from .pcbs import PatchSamplingRecord, load_patch_sampling_records

ORIENTATION_LABELS = (("L", "R"), ("P", "A"), ("I", "S"))


def patch_cache_config(config: dict[str, Any]) -> dict[str, Any]:
    return config["data"].get("patch_cache", {})


def patch_cache_enabled(config: dict[str, Any]) -> bool:
    return bool(patch_cache_config(config).get("enabled", False))


def patch_cache_dir(config: dict[str, Any]) -> Path:
    cfg = patch_cache_config(config)
    return Path(cfg.get("cache_dir", "cache/patches_128x128x96_v1"))


def patches_per_volume(config: dict[str, Any]) -> int:
    return int(patch_cache_config(config).get("patches_per_volume", 16))


def patch_cache_batch_size(config: dict[str, Any]) -> int:
    return int(patch_cache_config(config).get("batch_size", config["data"].get("batch_size", 1)))


def build_patch_preprocess_transform(config: dict[str, Any]) -> Compose:
    roi_size = tuple(int(x) for x in config["data"]["roi_size"])
    spacing = tuple(float(x) for x in config["data"]["target_spacing"])

    return Compose(
        [
            LoadLVTDatad(),
            EnsureTyped(keys=("image", "label"), dtype=torch.float32),
            Orientationd(keys=("image", "label"), axcodes="RAS", labels=ORIENTATION_LABELS),
            Spacingd(keys=("image", "label"), pixdim=spacing, mode=("bilinear", "nearest")),
            MatchLabelSpatialD(),
            SpatialPadd(keys=("image", "label"), spatial_size=roi_size, mode=("constant", "constant")),
        ]
    )


def build_patch_crop_transform(config: dict[str, Any]) -> Compose:
    roi_size = tuple(int(x) for x in config["data"]["roi_size"])
    crop_cfg = config["data"].get("crop", {})
    pos_ratio = float(config["data"].get("foreground_pos_ratio", 0.333))
    pos = max(pos_ratio, 1.0e-6)
    neg = max(1.0 - pos_ratio, 1.0e-6)

    return Compose(
        [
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
                num_samples=1,
                image_key="image",
                image_threshold=0.0,
            ),
            DeleteKeysD(keys=("crop_label",)),
            AssertLVTShapeD(roi_size=roi_size),
        ]
    )


def build_patch_extract_transform(config: dict[str, Any]) -> Compose:
    return Compose([build_patch_preprocess_transform(config), build_patch_crop_transform(config)])


def build_cached_patch_train_transform(config: dict[str, Any]) -> Compose:
    roi_size = tuple(int(x) for x in config["data"]["roi_size"])
    intensity = config["intensity"]
    aug = config["augmentation"]
    rotate = np.deg2rad(float(aug.get("rotate_range_degrees", 30.0)))
    scale = float(aug.get("scale_range", 0.3))

    return Compose(
        [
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


class CachedPatchDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], config: dict[str, Any], transform: Compose | None = None) -> None:
        self.samples = samples
        self.cache_dir = patch_cache_dir(config)
        self.ppv = patches_per_volume(config)
        self.transform = transform
        self.patch_files = self._collect_patch_files(samples)
        self._sampling_records: list[PatchSamplingRecord] | None = None

    def _collect_patch_files(self, samples: list[dict[str, Any]]) -> list[Path]:
        files: list[Path] = []
        missing: list[Path] = []
        for sample in samples:
            for patch_id in range(self.ppv):
                path = self.cache_dir / sample["source"] / sample["case_id"] / f"patch_{patch_id:04d}.npz"
                if path.exists():
                    files.append(path)
                else:
                    missing.append(path)
        if missing:
            preview = "\n".join(str(p) for p in missing[:5])
            raise FileNotFoundError(
                "Patch cache is incomplete. Run scripts\\prepare_patch_cache.ps1 first.\n"
                f"Missing examples:\n{preview}"
            )
        return files

    def __len__(self) -> int:
        return len(self.patch_files)

    def sampling_records(self, *, require_case_metadata: bool = True) -> list[PatchSamplingRecord]:
        if self._sampling_records is None:
            self._sampling_records = load_patch_sampling_records(
                self.patch_files,
                require_case_metadata=require_case_metadata,
                case_metadata=load_patch_case_metadata_from_dir(self.cache_dir),
            )
        return self._sampling_records

    def __getitem__(self, index: int) -> dict[str, Any]:
        path = self.patch_files[index]
        with np.load(path, allow_pickle=False) as data:
            image = torch.from_numpy(data["image"].copy()).float()
            label = torch.from_numpy(data["label"].copy()).float()
            class_weights = torch.from_numpy(data["class_weights"].copy()).float()
            case_id = str(data["case_id"])
            source = str(data["source"])

        item = {
            "image": image,
            "label": label,
            "class_weights": class_weights,
            "case_id": case_id,
            "source": source,
        }
        if self.transform is not None:
            item = self.transform(item)
        return item


def prepare_patch_cache(
    samples: list[dict[str, Any]],
    config: dict[str, Any],
    force: bool = False,
    max_cases: int | None = None,
) -> None:
    cache_dir = patch_cache_dir(config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    preprocess_transform = build_patch_preprocess_transform(config)
    crop_transform = build_patch_crop_transform(config)
    ppv = patches_per_volume(config)
    selected = samples[:max_cases] if max_cases is not None else samples
    manifest: list[dict[str, Any]] = []
    metadata_path = cache_dir / "pcbs_case_metadata.json"
    if metadata_path.exists():
        metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        case_metadata: dict[str, Any] = dict(metadata_payload.get("cases", {}))
    else:
        case_metadata = {}

    total = len(selected) * ppv
    progress = tqdm(total=total, desc="preparing patch cache", dynamic_ncols=True)
    for sample in selected:
        sample_dir = cache_dir / sample["source"] / sample["case_id"]
        sample_dir.mkdir(parents=True, exist_ok=True)
        patch_jobs: list[tuple[int, Path]] = []
        for patch_id in range(ppv):
            out_path = sample_dir / f"patch_{patch_id:04d}.npz"
            if out_path.exists() and not force:
                progress.update(1)
                continue
            patch_jobs.append((patch_id, out_path))
        metadata_key = f"{sample['source']}/{sample['case_id']}"
        if patch_jobs or metadata_key not in case_metadata:
            preprocessed = preprocess_transform(sample)
            if metadata_key not in case_metadata:
                case_label = preprocessed["label"].detach().cpu().numpy()
                case_label_voxels = tuple(int(np.count_nonzero(case_label[i] > 0.5)) for i in range(3))
                case_metadata[metadata_key] = {
                    "source": sample["source"],
                    "case_id": sample["case_id"],
                    "class_weights": sample["class_weights"],
                    "case_label_voxels": list(case_label_voxels),
                }
            else:
                case_label_voxels = tuple(
                    int(x) for x in case_metadata[metadata_key]["case_label_voxels"]
                )
        else:
            preprocessed = None
            case_label_voxels = tuple(
                int(x) for x in case_metadata[metadata_key]["case_label_voxels"]
            )
        for _, out_path in patch_jobs:
            patch = crop_transform(dict(preprocessed))
            if isinstance(patch, list):
                patch = patch[0]
            save_patch(out_path, patch, case_label_voxels=case_label_voxels)
            progress.update(1)
        manifest.append(
            {
                "case_id": sample["case_id"],
                "source": sample["source"],
                "patches": ppv,
                "class_weights": sample["class_weights"],
                "case_label_voxels": list(case_label_voxels),
            }
        )
    progress.close()

    summary = {
        "roi_size": config["data"]["roi_size"],
        "target_spacing": config["data"]["target_spacing"],
        "patches_per_volume": ppv,
        "num_cases": len(selected),
        "num_patches": len(selected) * ppv,
        "samples": manifest,
    }
    (cache_dir / "patch_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metadata_summary = {
        "target_spacing": config["data"]["target_spacing"],
        "num_cases": len(case_metadata),
        "cases": case_metadata,
    }
    metadata_path.write_text(json.dumps(metadata_summary, indent=2), encoding="utf-8")
    print(f"Patch cache ready: {cache_dir.resolve()}")
    print(f"Cached patches: {len(selected) * ppv}")
    print(f"PCBS case metadata: {metadata_path.resolve()}")


def save_patch(
    path: Path,
    patch: dict[str, Any],
    *,
    case_label_voxels: tuple[int, int, int] | None = None,
) -> None:
    image = patch["image"].detach().cpu().numpy().astype(np.float16)
    label = (patch["label"].detach().cpu().numpy() > 0.5).astype(np.uint8)
    class_weights = patch["class_weights"].detach().cpu().numpy().astype(np.float32)
    patch_label_voxels = np.asarray(
        [int(np.count_nonzero(label[class_index])) for class_index in range(3)],
        dtype=np.int64,
    )
    if case_label_voxels is None:
        case_label_voxels = tuple(int(x) for x in patch_label_voxels)
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        image=image,
        label=label,
        class_weights=class_weights,
        patch_label_voxels=patch_label_voxels,
        case_label_voxels=np.asarray(case_label_voxels, dtype=np.int64),
        case_id=np.array(patch["case_id"]),
        source=np.array(patch["source"]),
    )
    tmp_path.replace(path)


def load_patch_case_metadata_from_dir(cache_dir: Path) -> dict[str, tuple[int, int, int]]:
    path = cache_dir / "pcbs_case_metadata.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(key): tuple(int(x) for x in value["case_label_voxels"])
        for key, value in payload.get("cases", {}).items()
    }
