"""Export audited out-of-fold predictions and matched qualitative panels.

Heavy inference dependencies are loaded only by plan/export; render uses saved
slices and never needs the training data or a GPU.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

NAMES = ("liver", "vessel", "tumor")
COLORS = ("#4A9A88", "#336DA5", "#B94747")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_volume_export(out, case_id, variant, meta):
    record = meta.get("volume_export")
    if not record:
        return False
    for key in ("shared", "prediction"):
        path = Path(out) / record[key]["path"]
        if not path.is_file() or digest(path) != record[key]["sha256"]:
            return False
    return (
        record["shared"]["path"] == f"volumes/{case_id}/shared.npz"
        and record["prediction"]["path"] == f"volumes/{case_id}/{variant}.npz"
    )


def save_volume_export(out, case_id, variant, image, truth, prediction, spacing, visible):
    """Preserve the full validation grid, including every predicted component."""
    folder = Path(out) / "volumes" / case_id
    folder.mkdir(parents=True, exist_ok=True)
    shared = folder / "shared.npz"
    if shared.exists():
        with np.load(shared, allow_pickle=False) as old:
            for key, value in [
                ("image", image),
                ("truth", truth),
                ("spacing", spacing),
                ("visible", visible),
            ]:
                if not np.array_equal(old[key], value):
                    raise ValueError(
                        f"Full-volume CT/GT geometry mismatch: {case_id}, {key}; use a new OutputDir."
                    )
    else:
        np.savez_compressed(shared, image=image, truth=truth, spacing=spacing, visible=visible)
    dest = folder / f"{variant}.npz"
    np.savez_compressed(dest, prediction=prediction)
    return {
        key: {"path": path.relative_to(out).as_posix(), "sha256": digest(path)}
        for key, path in [("shared", shared), ("prediction", dest)]
    }


def select_cases(records, source, count, requested=()):
    eligible = {r["case_id"]: r for r in records if r["source"] == source}
    if requested:
        if len(set(requested)) != len(requested):
            raise ValueError("Duplicate requested case IDs.")
        missing = set(requested) - eligible.keys()
        if missing:
            raise ValueError(f"Cases not in source-specific OOF split: {sorted(missing)}")
        return [eligible[k] for k in requested]
    if count < 1 or len(eligible) < count:
        raise ValueError(f"Need {count} cases; source {source} has {len(eligible)}.")
    return [eligible[k] for k in sorted(eligible)[:count]]


def choose_slices(truth, visible):
    """Use only GT: maximum target area, lower-index tie break."""
    indices = []
    for c in range(3):
        if not visible[c] or not truth[c].any():
            indices.append(-1)
        else:
            indices.append(int(truth[c].sum(axis=(0, 1)).argmax()))
    return indices


def overlap(pred, gt, visible):
    values = []
    for c in range(3):
        n = int(pred[c].sum()) + int(gt[c].sum())
        values.append(
            None if not visible[c] else (2 * int((pred[c] & gt[c]).sum()) / n if n else 1.0)
        )
    return values


def crop_box(gt_slice, margin=24):
    coords = np.argwhere(gt_slice)
    if not len(coords):
        return (0, gt_slice.shape[0], 0, gt_slice.shape[1])
    lo = np.maximum(coords.min(0) - margin, 0)
    hi = np.minimum(coords.max(0) + margin + 1, gt_slice.shape)
    return int(lo[0]), int(hi[0]), int(lo[1]), int(hi[1])


def dependencies():
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from .export_method_figure_assets import load_checkpoint
    from .evaluate_final import build_val_samples, build_eval_loader

    return torch, load_checkpoint, build_val_samples, build_eval_loader


def make_plan(spec, args, out):
    torch, load, val_samples, _ = dependencies()
    methods = spec["methods"]
    reference = next(m for m in methods if m["variant"] == spec["reference"])
    records, seen = [], set()
    for fold in range(5):
        path = Path(reference["runs_dir"]) / reference["variant"] / f"fold_{fold}" / "best.pt"
        cp = load(path)
        cfg = copy.deepcopy(cp["config"])
        if int(cfg["splits"]["fold"]) != fold or int(cfg["splits"]["num_folds"]) != 5:
            raise ValueError(f"Checkpoint fold mismatch: {path}")
        if cfg["model"]["variant"] != reference["variant"]:
            raise ValueError(f"Checkpoint variant mismatch: {path}")
        if args.data_root:
            cfg["data_root"] = args.data_root
        for s in val_samples(cfg):
            key = str(s["case_id"])
            if key in seen:
                raise ValueError(f"Case appears in multiple OOF folds: {key}")
            seen.add(key)
            records.append({"case_id": key, "source": str(s["source"]), "fold": fold})
        del cp
    requested = [s.strip() for s in args.cases.split(",") if s.strip()]
    cases = select_cases(records, spec["source"], spec["number_of_cases"], requested)
    missing = []
    for method in methods:
        for fold in sorted({c["fold"] for c in cases}):
            path = Path(method["runs_dir"]) / method["variant"] / f"fold_{fold}" / "best.pt"
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            "Missing checkpoints; correct runs_dir in the JSON:\n" + "\n".join(missing)
        )
    plan = {
        "schema": 1,
        "spec": spec,
        "cases": cases,
        "data_root_override": args.data_root,
        "selection": (
            "explicit IDs"
            if requested
            else "first case IDs in lexical order, independent of prediction scores"
        ),
        "slice_selection": "maximum GT target area per class; absent or unannotated targets omitted",
        "postprocess": "raw",
        "threshold": 0.5,
        "coordinate_system": "validation-transform RAS grid; axial X-Y plane",
        "reference_oof_case_count": len(records),
    }
    write_json(out / "selection_plan.json", plan)
    print(json.dumps(plan["cases"], indent=2))
    print(
        f"PLAN OK: {len(cases)} cases x {len(methods)} models. No inference or training performed.",
        flush=True,
    )
    return plan


def run_export(plan, out, args):
    torch, load, val_samples, loader = dependencies()
    from monai.inferers import sliding_window_inference
    from .models import build_model
    from .runtime import apply_torch_runtime_settings, get_torch_device

    signatures, geometry = {}, {}
    methods = plan["spec"]["methods"]
    # Reference first establishes the exact split and transformed slice geometry.
    methods = sorted(methods, key=lambda m: m["variant"] != plan["spec"]["reference"])
    checkpoint_ids = {}
    for method in methods:
        variant = method["variant"]
        for fold in sorted({c["fold"] for c in plan["cases"]}):
            path = Path(method["runs_dir"]) / variant / f"fold_{fold}" / "best.pt"
            cp = load(path)
            cfg = copy.deepcopy(cp["config"])
            if cfg["model"]["variant"] != variant or int(cfg["splits"]["fold"]) != fold:
                raise ValueError(f"Variant/fold mismatch: {path}")
            if int(cfg["splits"]["num_folds"]) != 5:
                raise ValueError("Only five-fold OOF checkpoints are supported, not holdout runs.")
            if plan["data_root_override"]:
                cfg["data_root"] = plan["data_root_override"]
            cfg.setdefault("runtime", {})["cuda_device"] = args.cuda_device
            samples = val_samples(cfg)
            split_ids = sorted(str(s["case_id"]) for s in samples)
            sig = {k: cfg.get(k) for k in ["seed", "splits", "intensity"]}
            sig["grid"] = {k: cfg["data"].get(k) for k in ["roi_size", "target_spacing"]}
            sig["overlap"] = cfg["infer"].get("overlap", 0.5)
            sig["threshold"] = cfg["infer"].get("threshold", 0.5)
            sig["split_ids"] = split_ids
            if fold in signatures and signatures[fold] != sig:
                raise ValueError(
                    f"Preprocessing, inference settings or OOF split differs: {variant} fold {fold}"
                )
            signatures[fold] = sig
            if float(sig["threshold"]) != 0.5:
                raise ValueError("Expected the paper raw threshold 0.5.")
            selected = [
                s
                for s in samples
                if any(
                    str(s["case_id"]) == c["case_id"] and fold == c["fold"] for c in plan["cases"]
                )
            ]
            if len(selected) != sum(c["fold"] == fold for c in plan["cases"]):
                raise ValueError(f"Selected case missing from held-out fold: {variant} {fold}")
            apply_torch_runtime_settings(cfg)
            device = get_torch_device(cfg)
            sha = digest(path)
            checkpoint_ids[f"{variant}/fold_{fold}"] = {"path": str(path.resolve()), "sha256": sha}
            model = None
            for s in selected:
                case_id = str(s["case_id"])
                dest = out / "slices" / case_id
                dest.mkdir(parents=True, exist_ok=True)
                npz = dest / f"{variant}.npz"
                meta = dest / f"{variant}.json"
                can_resume = False
                if npz.exists() and meta.exists() and not args.overwrite:
                    old = json.loads(meta.read_text(encoding="utf-8"))
                    can_resume = (
                        old["checkpoint_sha256"] == sha
                        and old["protocol"] == sig
                        and old["npz_sha256"] == digest(npz)
                    )
                    if getattr(args, "save_volumes", False):
                        can_resume = can_resume and verify_volume_export(out, case_id, variant, old)
                if can_resume:
                    print(f"SKIP verified export: {variant} {case_id}", flush=True)
                    with np.load(npz, allow_pickle=False) as saved:
                        fingerprint = hashlib.sha256(
                            saved["image"].tobytes() + saved["truth"].tobytes()
                        ).hexdigest()
                    if case_id in geometry and geometry[case_id] != fingerprint:
                        raise ValueError("Resumed exports use different slice geometry.")
                    geometry[case_id] = fingerprint
                    continue
                if model is None:
                    model = build_model(cfg).to(device)
                    model.load_state_dict(cp["model"], strict=True)
                    model.eval()
                batch = next(iter(loader([s], cfg)))
                image = batch["image"].to(device="cpu", dtype=torch.float32)
                gt = batch["label"][0].cpu().numpy() > 0.5
                visible = batch["class_weights"][0].cpu().numpy() > 0
                indices = choose_slices(gt, visible)
                spacing = np.asarray(cfg["data"]["target_spacing"], dtype=np.float32)
                z = [max(i, 0) for i in indices]
                im = np.stack([image[0, 0, :, :, k].numpy() for k in z])
                truth = np.stack([gt[c, :, :, k] for c, k in enumerate(z)])
                fingerprint = hashlib.sha256(im.tobytes() + truth.tobytes()).hexdigest()
                if case_id in geometry and geometry[case_id] != fingerprint:
                    raise ValueError(f"Transformed CT/GT mismatch across models: {case_id}")
                geometry[case_id] = fingerprint
                print(
                    f"INFER {variant} fold {fold}: {case_id}; CPU stitching, GPU ROI batch=1",
                    flush=True,
                )
                with torch.inference_mode():
                    logits = sliding_window_inference(
                        image,
                        roi_size=tuple(cfg["data"]["roi_size"]),
                        sw_batch_size=1,
                        predictor=model,
                        overlap=float(sig["overlap"]),
                        mode="constant",
                        sw_device=device,
                        device=torch.device("cpu"),
                    )
                    pred = logits.sigmoid_()[0].gt(0.5).cpu().numpy()
                scores = overlap(pred, gt, visible)
                pred_slices = np.stack([pred[c, :, :, k] for c, k in enumerate(z)])
                # GT liver defines a common crop, independent of model predictions.
                crops = np.asarray(
                    [crop_box(gt[0, :, :, k] | gt[c, :, :, k]) for c, k in enumerate(z)]
                )
                np.savez_compressed(
                    npz,
                    image=im,
                    truth=truth,
                    prediction=pred_slices,
                    slice_indices=np.asarray(indices),
                    visible=visible,
                    spacing=spacing,
                    crop_boxes=crops,
                )
                volume_record = {}
                if getattr(args, "save_volumes", False):
                    volume_record["volume_export"] = save_volume_export(
                        out, case_id, variant, image[0, 0].numpy(), gt, pred, spacing, visible
                    )
                write_json(
                    meta,
                    {
                        "case_id": case_id,
                        "source": s["source"],
                        "fold": fold,
                        "variant": variant,
                        "checkpoint_sha256": sha,
                        "npz_sha256": digest(npz),
                        "protocol": sig,
                        "source_image": s.get("image"),
                        "slice_indices": indices,
                        "full_volume_dice": scores,
                        "dice_definition": "2TP/(prediction+GT); empty-empty=1; unavailable=None",
                        "window": cfg["intensity"],
                        "postprocess": "raw",
                        **volume_record,
                    },
                )
                del batch, image, logits, pred, gt
            del model, cp
            if device.type == "cuda":
                torch.cuda.empty_cache()
    write_json(out / "checkpoint_manifest.json", checkpoint_ids)


def render(plan, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    methods = plan["spec"]["methods"]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42}
    )
    for c, name in enumerate(NAMES):
        rows = []
        for case in plan["cases"]:
            folder = out / "slices" / case["case_id"]
            data, metas = [], []
            for m in methods:
                p = folder / f"{m['variant']}.npz"
                meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
                if meta["npz_sha256"] != digest(p):
                    raise ValueError(f"Export changed after inference: {p}")
                with np.load(p, allow_pickle=False) as a:
                    data.append({k: a[k].copy() for k in a.files})
                metas.append(meta)
            first = data[0]
            if not first["visible"][c] or first["slice_indices"][c] < 0:
                continue
            for a in data[1:]:
                for k in ["image", "truth", "visible", "slice_indices", "spacing", "crop_boxes"]:
                    if not np.array_equal(first[k], a[k]):
                        raise ValueError(f'Inconsistent panel geometry: {case["case_id"]}, {k}')
            rows.append((case, data, metas))
        if not rows:
            print(f"No annotated GT-positive cases for {name}; omitted.")
            continue
        ncols = len(methods) + 2
        fig, axes = plt.subplots(
            len(rows), ncols, figsize=(ncols * 1.5, len(rows) * 1.9), squeeze=False
        )
        for r, (case, data, metas) in enumerate(rows):
            first = data[0]
            x0, x1, y0, y1 = first["crop_boxes"][c]
            ct = first["image"][c, x0:x1, y0:y1].T
            masks = [None, first["truth"][c]] + [a["prediction"][c] for a in data]
            for col, mask in enumerate(masks):
                ax = axes[r, col]
                ax.imshow(
                    ct,
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    origin="lower",
                    interpolation="nearest",
                    aspect=float(first["spacing"][1] / first["spacing"][0]),
                )
                if mask is not None:
                    mask = mask[x0:x1, y0:y1].T
                    rgba = np.zeros((*mask.shape, 4))
                    rgba[..., :3] = to_rgb(COLORS[c])
                    rgba[..., 3] = mask * 0.28
                    ax.imshow(
                        rgba,
                        origin="lower",
                        interpolation="nearest",
                        aspect=float(first["spacing"][1] / first["spacing"][0]),
                    )
                    if mask.any() and not mask.all():
                        ax.contour(
                            mask.astype(float), levels=[0.5], colors=[COLORS[c]], linewidths=0.55
                        )
                if r == 0:
                    ax.set_title(
                        (["CT", "Ground truth"] + [m["label"] for m in methods])[col],
                        fontsize=8,
                        pad=5,
                    )
                if col >= 2:
                    score = metas[col - 2]["full_volume_dice"][c]
                    ax.text(
                        0.03,
                        0.03,
                        f"3D Dice {score:.3f}",
                        transform=ax.transAxes,
                        color="white",
                        fontsize=6,
                        bbox={"facecolor": "black", "alpha": 0.65, "pad": 1, "edgecolor": "none"},
                    )
                if col == 0:
                    ax.set_ylabel(
                        f"{case['case_id']} | fold {case['fold']}\nz={int(first['slice_indices'][c])}",
                        fontsize=7,
                    )
                    # Physical scale from the reoriented/resampled X spacing.
                    length = min(20.0, ct.shape[1] * float(first["spacing"][0]) * 0.3)
                    pixels = length / float(first["spacing"][0])
                    ax.plot([5, 5 + pixels], [5, 5], color="white", lw=1.5)
                    ax.text(5, 8, f"{length:g} mm", color="white", fontsize=6)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
        fig.suptitle(
            f"{name.title()} segmentation | matched axial slices (RAS: R right, A up)", fontsize=9
        )
        fig.subplots_adjust(
            left=0.06, right=0.995, top=0.90, bottom=0.025, wspace=0.06, hspace=0.12
        )
        for ext in ["png", "svg", "pdf"]:
            fig.savefig(out / f"qualitative_{name}.{ext}", dpi=300, facecolor="white")
        plt.close(fig)
    print(f"Figures and audit files: {out.resolve()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/qualitative_comparison.json")
    p.add_argument("--stage", choices=["plan", "export", "render", "all"], default="plan")
    p.add_argument(
        "--cases", default="", help="Explicit comma-separated source-specific held-out IDs."
    )
    p.add_argument("--cuda-device", type=int, default=0)
    p.add_argument("--data-root", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--save-volumes",
        action="store_true",
        help="Export full CT/GT and raw 3D masks for slice review and surface rendering.",
    )
    args = p.parse_args()
    spec = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    variants = [m["variant"] for m in spec["methods"]]
    if len(variants) != len(set(variants)) or spec["reference"] not in variants:
        raise ValueError("Methods must be unique and include the reference.")
    out = Path(args.output_dir or spec["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "selection_plan.json"
    if args.stage == "plan":
        if plan_path.exists() and not args.overwrite:
            raise FileExistsError(
                "Plan already exists; use a new OutputDir or explicit --overwrite."
            )
        make_plan(spec, args, out)
        return
    if not plan_path.exists():
        if args.stage != "all":
            raise FileNotFoundError("Run stage plan first.")
        plan = make_plan(spec, args, out)
    else:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        if plan["spec"] != spec:
            raise ValueError("Config differs from frozen plan; use a new OutputDir and re-plan.")
        if args.cases or (args.data_root and args.data_root != plan["data_root_override"]):
            raise ValueError("Change cases/data-root at plan stage, not during export or render.")
    if args.stage in ["export", "all"]:
        run_export(plan, out, args)
    if args.stage in ["render", "all"]:
        render(plan, out)


if __name__ == "__main__":
    main()
