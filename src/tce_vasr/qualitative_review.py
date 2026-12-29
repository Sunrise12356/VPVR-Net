"""Load verified volume exports and calculate metrics for qualitative plots."""

from __future__ import annotations
import json
import numpy as np
from .qualitative_comparison import digest, overlap, verify_volume_export


def binary_metrics(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    p, g = (int(np.count_nonzero(pred)), int(np.count_nonzero(truth)))
    return {
        "dice": 2 * tp / (p + g) if p + g else 1.0,
        "precision": tp / p if p else None,
        "recall": tp / g if g else None,
        "tp": tp,
        "fp": p - tp,
        "fn": g - tp,
        "pred_voxels": p,
        "gt_voxels": g,
    }


def load_case(root, plan, case):
    cid = case["case_id"]
    predictions, metadata, signatures, hashes = ({}, {}, [], {})
    shared = None
    for method in plan["spec"]["methods"]:
        variant = method["variant"]
        meta_path = root / "slices" / cid / f"{variant}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not verify_volume_export(root, cid, variant, meta):
            raise ValueError(
                f"Missing or corrupted full-volume export: {cid}/{variant}. Re-export with -SaveVolumes."
            )
        if (
            meta["case_id"] != cid
            or meta["variant"] != variant
            or meta["fold"] != case["fold"]
            or (cid not in meta["protocol"]["split_ids"])
            or (meta["postprocess"] != "raw")
            or (meta["protocol"]["threshold"] != 0.5)
        ):
            raise ValueError(f"OOF identity/threshold mismatch: {meta_path}")
        signatures.append(meta["protocol"])
        record = meta["volume_export"]
        if shared is None:
            with np.load(root / record["shared"]["path"], allow_pickle=False) as z:
                shared = {k: z[k].copy() for k in z.files}
        elif (
            record["shared"]["sha256"]
            != metadata[next(iter(metadata))]["volume_export"]["shared"]["sha256"]
        ):
            raise ValueError("Models must share the identical full CT/GT file.")
        with np.load(root / record["prediction"]["path"], allow_pickle=False) as z:
            pred = z["prediction"]
        if (
            pred.dtype != bool
            or shared["truth"].dtype != bool
            or pred.shape != shared["truth"].shape
        ):
            raise ValueError("Expected same-grid boolean masks.")
        if pred.shape != (3, *shared["image"].shape):
            raise ValueError("Image and prediction shapes differ.")
        scores = overlap(pred, shared["truth"], shared["visible"])
        for actual, expected in zip(scores, meta["full_volume_dice"]):
            if (actual is None) != (expected is None) or (
                actual is not None and abs(actual - expected) > 1e-10
            ):
                raise ValueError("Stored 3D Dice does not match raw full-volume masks.")
        predictions[variant], metadata[variant] = (pred, meta)
        for item in record.values():
            hashes[item["path"]] = item["sha256"]
        hashes[str(meta_path.relative_to(root))] = digest(meta_path)
    if any((sig != signatures[0] for sig in signatures)):
        raise ValueError("Methods use different OOF/inference protocols.")
    return (shared, predictions, metadata, hashes)


def init_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42}
    )
    return plt


def crop(array, box):
    x0, x1, y0, y1 = map(int, box)
    result = np.zeros((x1 - x0, y1 - y0), dtype=array.dtype)
    a, b, c, d = (max(x0, 0), min(x1, array.shape[0]), max(y0, 0), min(y1, array.shape[1]))
    if a < b and c < d:
        result[a - x0 : b - x0, c - y0 : d - y0] = array[a:b, c:d]
    return result
