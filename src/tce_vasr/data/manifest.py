from __future__ import annotations

import json
import hashlib
import random
import re
from pathlib import Path
from typing import Any

from sklearn.model_selection import KFold


CLASS_NAMES = ("liver", "vessel", "tumor")
LITS_WEIGHTS = (1.0, 0.0, 1.0)
HEPATIC_WEIGHTS = (0.0, 1.0, 1.0)
IRCAD_WEIGHTS = (1.0, 1.0, 1.0)
FIXED_SPLIT_PROTOCOL = "fixed_holdout_v1"


def _natural_key(path: Path) -> list[Any]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _existing_nifti(directory: Path, stem: str) -> Path | None:
    for suffix in (".nii.gz", ".nii"):
        candidate = directory / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def _discover_lits(data_root: Path, exclude_overlap: bool) -> list[dict[str, Any]]:
    root = data_root / "LiTS2017"
    image_dir = root / "ct"
    label_dir = root / "seg"
    if not image_dir.exists() or not label_dir.exists():
        return []

    samples: list[dict[str, Any]] = []
    for label_path in sorted(label_dir.glob("segmentation-*.nii*"), key=_natural_key):
        match = re.search(r"segmentation-(\d+)", label_path.name)
        if not match:
            continue
        case_num = int(match.group(1))
        if exclude_overlap and 28 <= case_num <= 47:
            continue
        image_path = _existing_nifti(image_dir, f"volume-{case_num}")
        if image_path is None:
            continue
        samples.append(
            {
                "case_id": f"lits_{case_num:03d}",
                "source": "lits",
                "image": str(image_path),
                "label": str(label_path),
                "class_weights": list(LITS_WEIGHTS),
            }
        )
    return samples


def _discover_hepatic_vessel(data_root: Path) -> list[dict[str, Any]]:
    root = data_root / "Task08_HepaticVessel"
    image_dir = root / "imagesTr"
    label_dir = root / "labelsTr"
    if not image_dir.exists() or not label_dir.exists():
        return []

    samples: list[dict[str, Any]] = []
    for label_path in sorted(label_dir.glob("hepaticvessel_*.nii*"), key=_natural_key):
        stem = label_path.name
        if stem.endswith(".nii.gz"):
            stem = stem[:-7]
        elif stem.endswith(".nii"):
            stem = stem[:-4]
        image_path = _existing_nifti(image_dir, stem)
        if image_path is None:
            continue
        case_id = stem.replace("hepaticvessel_", "hepatic_")
        samples.append(
            {
                "case_id": case_id,
                "source": "hepaticvessel",
                "image": str(image_path),
                "label": str(label_path),
                "class_weights": list(HEPATIC_WEIGHTS),
            }
        )
    return samples


def _discover_ircad(data_root: Path) -> list[dict[str, Any]]:
    root = data_root / "3Dircadb1_nifti"
    if not root.exists():
        return []

    samples: list[dict[str, Any]] = []
    for case_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=_natural_key):
        image = _existing_nifti(case_dir, "image")
        liver = _existing_nifti(case_dir, "liver")
        vessel = _existing_nifti(case_dir, "vessel")
        tumor = _existing_nifti(case_dir, "tumor")
        if None in (image, liver, vessel, tumor):
            continue
        samples.append(
            {
                "case_id": f"ircad_{case_dir.name.replace('case_', '')}",
                "source": "ircad",
                "image": str(image),
                "liver_label": str(liver),
                "vessel_label": str(vessel),
                "tumor_label": str(tumor),
                "class_weights": list(IRCAD_WEIGHTS),
            }
        )
    return samples


def collect_samples(data_root: str | Path, exclude_lits_overlap_with_ircad: bool = True) -> list[dict[str, Any]]:
    data_root = Path(data_root)
    samples = []
    samples.extend(_discover_lits(data_root, exclude_lits_overlap_with_ircad))
    samples.extend(_discover_hepatic_vessel(data_root))
    samples.extend(_discover_ircad(data_root))
    if not samples:
        raise FileNotFoundError(f"No training samples were found under {data_root.resolve()}.")
    return samples


def make_fold_split(
    samples: list[dict[str, Any]],
    num_folds: int,
    fold: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not 0 <= fold < num_folds:
        raise ValueError(f"fold must be in [0, {num_folds}), got {fold}.")

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for source in sorted({sample["source"] for sample in samples}):
        source_samples = [sample for sample in samples if sample["source"] == source]
        if len(source_samples) < num_folds:
            source_samples = sorted(source_samples, key=lambda x: x["case_id"])
            val_index = fold % len(source_samples)
            val.extend([source_samples[val_index]])
            train.extend([s for i, s in enumerate(source_samples) if i != val_index])
            continue

        kfold = KFold(n_splits=num_folds, shuffle=True, random_state=seed)
        indices = list(range(len(source_samples)))
        split_iter = kfold.split(indices)
        for split_id, (train_idx, val_idx) in enumerate(split_iter):
            if split_id == fold:
                train.extend([source_samples[i] for i in train_idx])
                val.extend([source_samples[i] for i in val_idx])
                break
    return train, val


def sample_manifest_fingerprint(samples: list[dict[str, Any]]) -> str:
    """Hash portable sample identities without embedding machine-specific paths."""
    identities = [
        {
            "case_id": str(sample["case_id"]),
            "source": str(sample["source"]),
            "class_weights": [float(value) for value in sample["class_weights"]],
        }
        for sample in sorted(samples, key=lambda item: (str(item["source"]), str(item["case_id"])))
    ]
    payload = json.dumps(identities, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_fixed_holdout_split(
    samples: list[dict[str, Any]],
    seed: int,
    train_fraction: float = 0.70,
    val_fraction: float = 0.10,
    test_fraction: float = 0.20,
) -> dict[str, list[dict[str, Any]]]:
    """Create a deterministic source-stratified patient-level holdout split."""
    fractions = (float(train_fraction), float(val_fraction), float(test_fraction))
    if any(value <= 0.0 for value in fractions):
        raise ValueError("Fixed split fractions must all be positive.")
    if abs(sum(fractions) - 1.0) > 1.0e-8:
        raise ValueError(f"Fixed split fractions must sum to 1.0, got {sum(fractions):.8f}.")

    case_keys = [(str(sample["source"]), str(sample["case_id"])) for sample in samples]
    if len(case_keys) != len(set(case_keys)):
        raise ValueError("Duplicate (source, case_id) entries prevent a patient-level split.")

    partitions: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for source in sorted({str(sample["source"]) for sample in samples}):
        source_samples = sorted(
            [sample for sample in samples if str(sample["source"]) == source],
            key=lambda item: str(item["case_id"]),
        )
        if len(source_samples) < 3:
            raise ValueError(
                f"Source '{source}' has {len(source_samples)} case(s); at least 3 are required "
                "for train/validation/test separation."
            )
        random.Random(f"{int(seed)}:{source}").shuffle(source_samples)
        n_test = max(1, int(round(len(source_samples) * test_fraction)))
        n_val = max(1, int(round(len(source_samples) * val_fraction)))
        if n_test + n_val >= len(source_samples):
            n_test = 1
            n_val = 1
        n_train = len(source_samples) - n_val - n_test
        partitions["train"].extend(source_samples[:n_train])
        partitions["val"].extend(source_samples[n_train : n_train + n_val])
        partitions["test"].extend(source_samples[n_train + n_val :])

    for role in partitions:
        partitions[role] = sorted(
            partitions[role], key=lambda item: (str(item["source"]), str(item["case_id"]))
        )
    _validate_partition_membership(partitions, samples)
    return partitions


def write_fixed_split_manifest(
    path: str | Path,
    samples: list[dict[str, Any]],
    partitions: dict[str, list[dict[str, Any]]],
    seed: int,
    train_fraction: float = 0.70,
    val_fraction: float = 0.10,
    test_fraction: float = 0.20,
    exclude_lits_overlap_with_ircad: bool = True,
) -> dict[str, Any]:
    _validate_partition_membership(partitions, samples)
    manifest = {
        "protocol": FIXED_SPLIT_PROTOCOL,
        "seed": int(seed),
        "fractions": {
            "train": float(train_fraction),
            "val": float(val_fraction),
            "test": float(test_fraction),
        },
        "exclude_lits_overlap_with_ircad": bool(exclude_lits_overlap_with_ircad),
        "sample_manifest_sha256": sample_manifest_fingerprint(samples),
        "total_count": len(samples),
        "counts": {role: len(partitions[role]) for role in ("train", "val", "test")},
        "counts_by_source": {
            role: _count_by_source(partitions[role]) for role in ("train", "val", "test")
        },
        "partitions": {
            role: [
                {"case_id": str(sample["case_id"]), "source": str(sample["source"])}
                for sample in partitions[role]
            ]
            for role in ("train", "val", "test")
        },
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_fixed_split_manifest(
    path: str | Path,
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Fixed split manifest not found: {manifest_path.resolve()}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != FIXED_SPLIT_PROTOCOL:
        raise ValueError(
            f"Unsupported fixed split protocol '{manifest.get('protocol')}', "
            f"expected '{FIXED_SPLIT_PROTOCOL}'."
        )
    expected_fingerprint = sample_manifest_fingerprint(samples)
    if manifest.get("sample_manifest_sha256") != expected_fingerprint:
        raise ValueError(
            "The discovered dataset no longer matches the frozen split manifest. "
            "Do not regenerate the split after inspecting test results; audit the dataset change instead."
        )

    sample_lookup = {
        (str(sample["source"]), str(sample["case_id"])): sample for sample in samples
    }
    partitions: dict[str, list[dict[str, Any]]] = {}
    for role in ("train", "val", "test"):
        entries = manifest.get("partitions", {}).get(role)
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Fixed split manifest has no non-empty '{role}' partition.")
        keys = [(str(entry["source"]), str(entry["case_id"])) for entry in entries]
        missing = [key for key in keys if key not in sample_lookup]
        if missing:
            raise ValueError(f"Fixed split manifest references missing cases in '{role}': {missing[:5]}")
        partitions[role] = [sample_lookup[key] for key in keys]
    _validate_partition_membership(partitions, samples)
    return partitions["train"], partitions["val"], partitions["test"]


def _validate_partition_membership(
    partitions: dict[str, list[dict[str, Any]]],
    samples: list[dict[str, Any]],
) -> None:
    expected_roles = {"train", "val", "test"}
    if set(partitions) != expected_roles:
        raise ValueError(f"Fixed split partitions must be {sorted(expected_roles)}.")
    expected = {(str(sample["source"]), str(sample["case_id"])) for sample in samples}
    observed: list[tuple[str, str]] = []
    for role in ("train", "val", "test"):
        observed.extend(
            (str(sample["source"]), str(sample["case_id"])) for sample in partitions[role]
        )
    if len(observed) != len(set(observed)):
        raise ValueError("A case appears in more than one fixed split partition.")
    if set(observed) != expected:
        missing = sorted(expected - set(observed))
        extra = sorted(set(observed) - expected)
        raise ValueError(f"Fixed split membership mismatch; missing={missing[:5]}, extra={extra[:5]}.")


def save_split_summary(path: str | Path, train: list[dict[str, Any]], val: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "train_count": len(train),
        "val_count": len(val),
        "train_by_source": _count_by_source(train),
        "val_by_source": _count_by_source(val),
        "train_cases": [{"case_id": s["case_id"], "source": s["source"]} for s in train],
        "val_cases": [{"case_id": s["case_id"], "source": s["source"]} for s in val],
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _count_by_source(samples: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample["source"]] = counts.get(sample["source"], 0) + 1
    return counts
