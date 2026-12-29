from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from monai.data import DataLoader, PersistentDataset
from monai.inferers import sliding_window_inference
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.ndimage import label as connected_components
from scipy.spatial import cKDTree
from tqdm import tqdm

from .config import load_config
from .data.dataloaders import build_val_transform, validate_roi_size
from .data.manifest import CLASS_NAMES, collect_samples, make_fold_split
from .models import build_model
from .runtime import apply_torch_runtime_settings, describe_torch_device, get_torch_device


DEFAULT_VARIANTS = ("vasr_vsp",)
POSTPROCESS_MODES = ("raw", "liver_lcc", "liver_lcc_hierarchy")
METRIC_NAMES = ("dice", "hd95", "assd", "nsd", "precision", "recall", "volume_ratio")
COUNT_NAMES = (
    "gt_voxels",
    "pred_voxels",
    "true_positive_voxels",
    "false_positive_voxels",
    "false_negative_voxels",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate final 5-fold checkpoints with overlap and boundary metrics."
    )
    parser.add_argument("--runs-dir", default="runs_final_5fold")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--variants", nargs="*", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--cuda-device", type=int, default=1)
    parser.add_argument(
        "--sw-batch-size",
        type=int,
        default=1,
        help="Sliding-window batch size. Keep at 1 for 24 GB GPUs during full-volume evaluation.",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=POSTPROCESS_MODES,
        default=["raw"],
        help=(
            "Post-processing modes scored from each inference: raw; liver_lcc; or "
            "liver_lcc_hierarchy, which also constrains vessel/tumor predictions to a "
            "dilated liver support."
        ),
    )
    parser.add_argument(
        "--hierarchy-margin-mm",
        type=float,
        default=10.0,
        help="Liver-support dilation margin used by liver_lcc_hierarchy.",
    )
    parser.add_argument(
        "--max-cases", type=int, default=None, help="Optional smoke-test limit per fold."
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    postprocess_modes = list(dict.fromkeys(args.postprocess))
    if args.hierarchy_margin_mm < 0:
        raise ValueError("--hierarchy-margin-mm must be non-negative.")
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir) if args.output_dir else runs_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    per_case_path = output_dir / "per_case.csv"
    if args.overwrite:
        per_case_path.unlink(missing_ok=True)
    ensure_current_output_schema(per_case_path)

    completed = load_completed(per_case_path)
    if completed:
        print(f"Resume enabled: found {len(completed)} completed case(s) in {per_case_path}.")
    device: torch.device | None = None
    warnings.filterwarnings(
        "ignore", message="Using a non-tuple sequence for multidimensional indexing.*"
    )
    warnings.filterwarnings("ignore", message=".*always_return_as_numpy.*", category=FutureWarning)

    for variant in args.variants:
        for fold in args.folds:
            checkpoint_path = runs_dir / variant / f"fold_{fold}" / "best.pt"
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path.resolve()}")

            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            config = checkpoint["config"]
            config.setdefault("runtime", {})["cuda_device"] = int(args.cuda_device)
            config["model"]["variant"] = variant
            config["splits"]["fold"] = int(fold)
            apply_torch_runtime_settings(config)
            validate_roi_size(config["data"]["roi_size"])
            if device is None:
                device = get_torch_device(config)
                print(f"Using device: {describe_torch_device(device)}")

            val_samples = build_val_samples(config)
            if args.max_cases is not None:
                val_samples = val_samples[: max(int(args.max_cases), 0)]
            total_cases = len(val_samples)
            val_samples = [
                sample
                for sample in val_samples
                if not all(
                    (variant, fold, str(sample["case_id"]), mode) in completed
                    for mode in postprocess_modes
                )
            ]
            if not val_samples:
                print(
                    f"Skipping completed evaluation: {variant} fold{fold} ({total_cases}/{total_cases} cases)."
                )
                del checkpoint
                continue
            if len(val_samples) < total_cases:
                print(
                    f"Resume {variant} fold{fold}: "
                    f"{total_cases - len(val_samples)} completed, {len(val_samples)} remaining."
                )
            loader = build_eval_loader(val_samples, config)

            model = build_model(config).to(device)
            model.load_state_dict(checkpoint["model"])
            del checkpoint
            model.eval()
            threshold = float(
                args.threshold
                if args.threshold is not None
                else config["infer"].get("threshold", 0.5)
            )
            tolerances = get_surface_tolerances(config)
            near_distance = float(config.get("evaluation", {}).get("near_vessel_distance_mm", 5.0))
            spacing = tuple(float(x) for x in config["data"]["target_spacing"])

            progress = tqdm(loader, desc=f"evaluate {variant} fold{fold}", dynamic_ncols=True)
            for batch in progress:
                case_id = first_string(batch["case_id"])
                source = first_string(batch["source"])
                pending_modes = [
                    mode
                    for mode in postprocess_modes
                    if (variant, fold, case_id, mode) not in completed
                ]
                if not pending_modes:
                    continue

                rows = evaluate_case(
                    model=model,
                    batch=batch,
                    config=config,
                    device=device,
                    variant=variant,
                    fold=fold,
                    case_id=case_id,
                    source=source,
                    threshold=threshold,
                    spacing=spacing,
                    tolerances=tolerances,
                    near_vessel_distance_mm=near_distance,
                    sw_batch_size=max(int(args.sw_batch_size), 1),
                    postprocess_modes=pending_modes,
                    hierarchy_margin_mm=float(args.hierarchy_margin_mm),
                )
                for row in rows:
                    append_csv(per_case_path, row)
                    completed.add((variant, fold, case_id, str(row["postprocess"])))
                progress.set_postfix(
                    **{str(row["postprocess"]): f"{row['mean_dice']:.4f}" for row in rows}
                )
                del rows, batch
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    rows = read_csv(per_case_path)
    write_summaries(rows, output_dir)
    print(f"Evaluation complete. Results saved in {output_dir.resolve()}.")


def build_val_samples(config: dict[str, Any]) -> list[dict[str, Any]]:
    samples = collect_samples(
        config["data_root"],
        exclude_lits_overlap_with_ircad=bool(
            config["splits"].get("exclude_lits_overlap_with_ircad", True)
        ),
    )
    _, val_samples = make_fold_split(
        samples,
        num_folds=int(config["splits"]["num_folds"]),
        fold=int(config["splits"]["fold"]),
        seed=int(config.get("seed", 2026)),
    )
    return val_samples


def build_eval_loader(
    val_samples: list[dict[str, Any]],
    config: dict[str, Any],
) -> DataLoader:
    cache_dir = Path(config["data"].get("cache_dir", "cache/monai_persistent")) / "val"
    dataset = PersistentDataset(
        val_samples, transform=build_val_transform(config), cache_dir=cache_dir
    )
    return DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=True)


@torch.inference_mode()
def evaluate_case(
    model: torch.nn.Module,
    batch: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    variant: str,
    fold: int,
    case_id: str,
    source: str,
    threshold: float,
    spacing: tuple[float, float, float],
    tolerances: dict[str, float],
    near_vessel_distance_mm: float,
    sw_batch_size: int,
    postprocess_modes: list[str] | tuple[str, ...] = ("raw",),
    hierarchy_margin_mm: float = 10.0,
) -> list[dict[str, Any]]:
    # Keep the full volume and stitched output on CPU. Only one ROI at a time is
    # transferred to the GPU, which prevents large cases from exhausting 24 GB.
    cpu_device = torch.device("cpu")
    image = batch["image"].to(device=cpu_device, dtype=torch.float32)
    label = batch["label"].to(device=cpu_device, dtype=torch.float32)
    class_weights = batch["class_weights"].to(device=cpu_device, dtype=torch.float32)
    logits = sliding_window_inference(
        image,
        roi_size=tuple(int(x) for x in config["data"]["roi_size"]),
        sw_batch_size=sw_batch_size,
        predictor=model,
        overlap=float(config["infer"].get("overlap", 0.5)),
        sw_device=device,
        device=cpu_device,
    )
    pred = logits.sigmoid_().gt_(threshold)[0]
    truth = label > 0.5
    del logits, image, label

    distance, group = tumor_vessel_group(
        truth=truth[0].detach().cpu(),
        class_weights=class_weights[0].detach().cpu(),
        spacing=spacing,
        near_distance_mm=near_vessel_distance_mm,
    )
    rows: list[dict[str, Any]] = []
    for mode in postprocess_modes:
        pred_mode = apply_postprocess(
            pred,
            mode,
            spacing=spacing,
            hierarchy_margin_mm=hierarchy_margin_mm,
        )
        row: dict[str, Any] = {
            "variant": variant,
            "fold": fold,
            "case_id": case_id,
            "source": source,
            "threshold": threshold,
            "postprocess": mode,
            "hierarchy_margin_mm": (
                hierarchy_margin_mm if mode == "liver_lcc_hierarchy" else math.nan
            ),
        }
        supervised_dice: list[float] = []
        for class_index, class_name in enumerate(CLASS_NAMES):
            supervised = bool(class_weights[0, class_index].item() > 0.0)
            row[f"supervised_{class_name}"] = int(supervised)
            if not supervised:
                for metric in METRIC_NAMES:
                    row[f"{metric}_{class_name}"] = math.nan
                for count_name in COUNT_NAMES:
                    row[f"{count_name}_{class_name}"] = math.nan
                continue

            pred_class = pred_mode[class_index].detach().cpu()
            truth_class = truth[0, class_index].detach().cpu()
            overlap = binary_overlap_metrics(pred_class, truth_class)
            supervised_dice.append(overlap["dice"])
            hd95, assd, nsd = boundary_metrics(
                pred_class,
                truth_class,
                spacing=spacing,
                tolerance_mm=tolerances[class_name],
            )
            row[f"dice_{class_name}"] = overlap["dice"]
            row[f"hd95_{class_name}"] = hd95
            row[f"assd_{class_name}"] = assd
            row[f"nsd_{class_name}"] = nsd
            for field, value in overlap.items():
                if field != "dice":
                    row[f"{field}_{class_name}"] = value

        row["mean_dice"] = mean(supervised_dice) if supervised_dice else math.nan
        row["tumor_vessel_distance_mm"] = distance
        row["tumor_vessel_group"] = group
        rows.append(row)
    return rows


def binary_dice(pred: torch.Tensor, truth: torch.Tensor, eps: float = 1.0e-6) -> float:
    return binary_overlap_metrics(pred, truth, eps=eps)["dice"]


def binary_overlap_metrics(
    pred: torch.Tensor,
    truth: torch.Tensor,
    eps: float = 1.0e-6,
) -> dict[str, float | int]:
    true_positive = int(torch.logical_and(pred, truth).sum().item())
    pred_voxels = int(pred.sum().item())
    gt_voxels = int(truth.sum().item())
    false_positive = pred_voxels - true_positive
    false_negative = gt_voxels - true_positive
    denominator = pred_voxels + gt_voxels
    dice = float((2.0 * true_positive + eps) / (denominator + eps))
    precision = float(true_positive / pred_voxels) if pred_voxels > 0 else math.nan
    recall = float(true_positive / gt_voxels) if gt_voxels > 0 else math.nan
    volume_ratio = float(pred_voxels / gt_voxels) if gt_voxels > 0 else math.nan
    return {
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "volume_ratio": volume_ratio,
        "gt_voxels": gt_voxels,
        "pred_voxels": pred_voxels,
        "true_positive_voxels": true_positive,
        "false_positive_voxels": false_positive,
        "false_negative_voxels": false_negative,
    }


def apply_postprocess(
    pred: torch.Tensor,
    mode: str,
    *,
    spacing: tuple[float, float, float],
    hierarchy_margin_mm: float,
) -> torch.Tensor:
    if pred.ndim != 4 or pred.shape[0] != len(CLASS_NAMES):
        raise ValueError(f"Expected prediction [3, D, H, W], got {tuple(pred.shape)}.")
    if mode == "raw":
        return pred
    if mode not in POSTPROCESS_MODES:
        raise ValueError(f"Unknown postprocess mode: {mode}")

    out = pred.clone()
    out[0] = largest_component(out[0])
    if mode == "liver_lcc" or not bool(out[0].any().item()):
        return out

    liver_support = dilate_mask_mm(
        out[0],
        spacing=spacing,
        margin_mm=hierarchy_margin_mm,
    )
    out[1] = torch.logical_and(out[1], liver_support)
    out[2] = torch.logical_and(out[2], liver_support)
    # The project uses nested multi-label targets: liver includes vessel and
    # tumor voxels. Reinforce that relationship after clipping remote findings.
    out[0] = torch.logical_or(out[0], torch.logical_or(out[1], out[2]))
    return out


def largest_component(mask: torch.Tensor) -> torch.Tensor:
    array = mask.detach().cpu().numpy().astype(bool, copy=False)
    if not array.any():
        return mask.detach().cpu().clone()
    structure = np.ones((3,) * array.ndim, dtype=np.uint8)
    labels, count = connected_components(array, structure=structure)
    if count <= 1:
        return mask.detach().cpu().clone()
    sizes = np.bincount(labels.reshape(-1))
    sizes[0] = 0
    keep = int(sizes.argmax())
    return torch.from_numpy(labels == keep)


def dilate_mask_mm(
    mask: torch.Tensor,
    *,
    spacing: tuple[float, float, float],
    margin_mm: float,
) -> torch.Tensor:
    if margin_mm < 0:
        raise ValueError("margin_mm must be non-negative.")
    array = mask.detach().cpu().numpy().astype(bool, copy=False)
    if margin_mm == 0 or not array.any():
        return mask.detach().cpu().clone()

    radii = tuple(int(math.ceil(margin_mm / step)) for step in spacing)
    starts: list[int] = []
    stops: list[int] = []
    for axis, size in enumerate(array.shape):
        reduce_axes = tuple(index for index in range(array.ndim) if index != axis)
        occupied = np.flatnonzero(array.any(axis=reduce_axes))
        starts.append(max(int(occupied[0]) - radii[axis], 0))
        stops.append(min(int(occupied[-1]) + radii[axis] + 1, size))
    crop_slices = tuple(slice(start, stop) for start, stop in zip(starts, stops))
    crop = array[crop_slices]
    support_crop = distance_transform_edt(~crop, sampling=spacing) <= margin_mm
    support = np.zeros_like(array, dtype=bool)
    support[crop_slices] = support_crop
    return torch.from_numpy(support)


def boundary_metrics(
    pred: torch.Tensor,
    truth: torch.Tensor,
    spacing: tuple[float, float, float],
    tolerance_mm: float,
) -> tuple[float, float, float]:
    pred_nonempty = bool(pred.any().item())
    truth_nonempty = bool(truth.any().item())
    if not pred_nonempty and not truth_nonempty:
        return math.nan, math.nan, math.nan

    diagonal = math.sqrt(sum((size * step) ** 2 for size, step in zip(truth.shape, spacing)))
    if pred_nonempty != truth_nonempty:
        return diagonal, diagonal, 0.0

    pred_np, truth_np = crop_to_foreground_union(pred.numpy(), truth.numpy(), margin=1)
    pred_points = surface_points_mm(pred_np, spacing)
    truth_points = surface_points_mm(truth_np, spacing)

    pred_tree = cKDTree(pred_points)
    truth_tree = cKDTree(truth_points)
    pred_to_truth = query_surface_distances(truth_tree, pred_points)
    truth_to_pred = query_surface_distances(pred_tree, truth_points)

    # Match MONAI defaults: maximum of the two directed 95th percentiles,
    # point-count-weighted symmetric mean, and point-count surface Dice.
    hd95 = max(float(np.quantile(pred_to_truth, 0.95)), float(np.quantile(truth_to_pred, 0.95)))
    total_points = pred_to_truth.size + truth_to_pred.size
    assd = float((pred_to_truth.sum() + truth_to_pred.sum()) / total_points)
    nsd = float(
        (
            np.count_nonzero(pred_to_truth <= tolerance_mm)
            + np.count_nonzero(truth_to_pred <= tolerance_mm)
        )
        / total_points
    )
    return float(hd95), float(assd), float(nsd)


def crop_to_foreground_union(
    pred: np.ndarray,
    truth: np.ndarray,
    margin: int,
) -> tuple[np.ndarray, np.ndarray]:
    slices: list[slice] = []
    for axis, size in enumerate(pred.shape):
        reduce_axes = tuple(index for index in range(pred.ndim) if index != axis)
        occupied = np.logical_or(pred.any(axis=reduce_axes), truth.any(axis=reduce_axes))
        indices = np.flatnonzero(occupied)
        start = max(int(indices[0]) - margin, 0)
        stop = min(int(indices[-1]) + margin + 1, size)
        slices.append(slice(start, stop))
    crop = tuple(slices)
    return pred[crop], truth[crop]


def surface_points_mm(mask: np.ndarray, spacing: tuple[float, float, float]) -> np.ndarray:
    edges = np.logical_xor(binary_erosion(mask), mask)
    points = np.argwhere(edges).astype(np.float64, copy=False)
    points *= np.asarray(spacing, dtype=np.float64)
    return points


def query_surface_distances(
    target_tree: cKDTree,
    source_points: np.ndarray,
    chunk_size: int = 100_000,
) -> np.ndarray:
    distances = np.empty(source_points.shape[0], dtype=np.float64)
    for start in range(0, source_points.shape[0], chunk_size):
        stop = min(start + chunk_size, source_points.shape[0])
        distances[start:stop] = target_tree.query(source_points[start:stop], k=1, workers=1)[0]
    return distances


def tumor_vessel_group(
    truth: torch.Tensor,
    class_weights: torch.Tensor,
    spacing: tuple[float, float, float],
    near_distance_mm: float,
) -> tuple[float, str]:
    if class_weights[1].item() <= 0.0 or class_weights[2].item() <= 0.0:
        return math.nan, "not_supervised"
    vessel = truth[1].numpy().astype(bool)
    tumor = truth[2].numpy().astype(bool)
    if not tumor.any():
        return math.nan, "no_tumor"
    if not vessel.any():
        return math.inf, "far"
    tumor_coords = np.where(tumor)
    margin = [max(int(math.ceil(near_distance_mm / step)), 1) for step in spacing]
    slices = tuple(
        slice(max(int(coords.min()) - pad, 0), min(int(coords.max()) + pad + 1, size))
        for coords, pad, size in zip(tumor_coords, margin, tumor.shape)
    )
    vessel_crop = vessel[slices]
    tumor_crop = tumor[slices]
    if not vessel_crop.any():
        return math.inf, "far"
    distance_map = distance_transform_edt(~vessel_crop, sampling=spacing)
    min_distance = float(distance_map[tumor_crop].min())
    return min_distance, "near" if min_distance <= near_distance_mm else "far"


def get_surface_tolerances(config: dict[str, Any]) -> dict[str, float]:
    configured = config.get("evaluation", {}).get("surface_tolerance_mm", {})
    defaults = {"liver": 3.0, "vessel": 1.0, "tumor": 2.0}
    return {name: float(configured.get(name, defaults[name])) for name in CLASS_NAMES}


def first_string(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return str(value[0])
    return str(value)


def load_completed(path: Path) -> set[tuple[str, int, str, str]]:
    if not path.exists():
        return set()
    return {
        (
            row["variant"],
            int(row["fold"]),
            row["case_id"],
            row.get("postprocess") or "raw",
        )
        for row in read_csv(path)
    }


def ensure_current_output_schema(path: Path) -> None:
    if not path.exists():
        return
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        fieldnames = set(csv.DictReader(handle).fieldnames or [])
    required = {"postprocess", "precision_liver", "recall_liver", "volume_ratio_liver"}
    missing = sorted(required - fieldnames)
    if missing:
        raise RuntimeError(
            f"Existing {path} uses the legacy evaluation schema and cannot be appended safely; "
            "choose a new --output-dir or rerun with --overwrite. "
            f"Missing columns: {', '.join(missing)}"
        )


def append_csv(path: Path, row: dict[str, Any]) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow({key: format_value(value) for key, value in row.items()})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_summaries(rows: list[dict[str, str]], output_dir: Path) -> None:
    for row in rows:
        row.setdefault("postprocess", "raw")
    by_variant = summarize(rows, ("variant", "postprocess"))
    by_fold = summarize(rows, ("variant", "fold", "postprocess"))
    by_source = summarize(rows, ("variant", "source", "postprocess"))
    by_group = summarize_tumor_groups(rows)
    write_csv(output_dir / "summary_by_variant.csv", by_variant)
    write_csv(output_dir / "summary_by_fold.csv", by_fold)
    write_csv(output_dir / "summary_by_source.csv", by_source)
    write_csv(output_dir / "tumor_vessel_groups.csv", by_group)


def summarize(rows: list[dict[str, str]], group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)

    output: list[dict[str, Any]] = []
    metric_fields = [
        f"{metric}_{class_name}"
        for class_name in CLASS_NAMES
        for metric in (*METRIC_NAMES, *COUNT_NAMES)
    ]
    metric_fields.append("mean_dice")
    for group_key, group_rows in sorted(grouped.items()):
        out: dict[str, Any] = dict(zip(group_fields, group_key))
        out["cases"] = len(group_rows)
        for field in metric_fields:
            values = valid_values(group_rows, field)
            out[f"{field}_n"] = len(values)
            out[f"{field}_mean"] = mean(values) if values else math.nan
            out[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0 if values else math.nan
        output.append(out)
    return output


def summarize_tumor_groups(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in rows:
        group = row.get("tumor_vessel_group", "")
        value = parse_finite(row.get("dice_tumor"))
        if group not in {"near", "far"} or value is None:
            continue
        grouped[(row["variant"], row.get("postprocess") or "raw", group)].append(value)

    output: list[dict[str, Any]] = []
    for (variant, postprocess, group), values in sorted(grouped.items()):
        output.append(
            {
                "variant": variant,
                "postprocess": postprocess,
                "tumor_vessel_group": group,
                "cases": len(values),
                "dice_tumor_mean": mean(values),
                "dice_tumor_std": stdev(values) if len(values) > 1 else 0.0,
            }
        )
    return output


def valid_values(rows: list[dict[str, str]], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = parse_finite(row.get(field))
        if value is not None:
            values.append(value)
    return values


def parse_finite(value: str | None) -> float | None:
    if value in (None, "", "nan", "NaN", "inf", "-inf"):
        return None
    parsed = float(value)
    return parsed if math.isfinite(parsed) else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(value) for key, value in row.items()})


def format_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return f"{value:.8f}"
    return value


if __name__ == "__main__":
    main()
