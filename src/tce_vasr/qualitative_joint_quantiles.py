"""GT-extent quantile review sheets and fixed-median joint segmentation plates."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from .qualitative_joint import PLANES, GROUPS, render, plane_slice, detail_box, write_csv
from .qualitative_comparison import NAMES, digest, write_json
from .qualitative_review import load_case, binary_metrics

CASES = ("ircad_01", "ircad_04")
QUANTILES = (0.25, 0.5, 0.75)


def gt_quantile_indices(truth, axis):
    if truth.dtype != bool or truth.ndim != 4 or truth.shape[0] != 3 or axis not in (1, 2):
        raise ValueError("Expected three boolean GT channels and axial/coronal axis.")
    counts = truth.sum(axis=tuple(i + 1 for i in range(3) if i != axis))
    eligible = np.flatnonzero((counts[0] > 0) & (counts[2] > 0))
    if not len(eligible):
        raise ValueError("No liver/tumor-positive GT plane.")
    return [
        {
            "quantile": q,
            "index": int(eligible[int(np.floor(q * (len(eligible) - 1)))]),
            "gt_counts": counts[:, eligible[int(np.floor(q * (len(eligible) - 1)))]]
            .astype(int)
            .tolist(),
        }
        for q in QUANTILES
    ]


def run(args):
    root, out = Path(args.input_dir), Path(args.output_dir)
    if root.resolve() == out.resolve() or root.resolve() in out.resolve().parents:
        raise ValueError("Do not write into raw exports.")
    out.mkdir(parents=True, exist_ok=True)
    plan_path = root / "selection_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    methods = plan["spec"]["methods"]
    expected = set(GROUPS["cnn"]) | set(GROUPS["transformer_modern"])
    if {m["variant"] for m in methods} != expected or len(methods) != 7:
        raise ValueError("Require the original seven-model export.")
    cases = {c["case_id"]: c for c in plan["cases"]}
    selection = []
    inputs = {str(plan_path.resolve()): digest(plan_path)}
    # Freeze the GT-only rule before loading any prediction arrays or scores.
    for cid in CASES:
        path = root / "volumes" / cid / "shared.npz"
        inputs[str(path.resolve())] = digest(path)
        with np.load(path, allow_pickle=False) as z:
            gt = z["truth"]
            for plane, (axis, *_) in PLANES.items():
                for r in gt_quantile_indices(gt, axis):
                    selection.append({"case_id": cid, "plane": plane, "axis": axis, **r})
    rule = {
        "case_scope": "Retain previously reviewed illustrative cases ircad_01 and ircad_04; not a random cohort sample.",
        "plane_rule": "Eligible positions have GT liver and GT tumor pixels. Select floor(q*(N-1)) in sorted eligible positions for q=0.25,0.50,0.75. Missing GT vessel is explicitly marked, not used to change positions.",
        "main_rule": "Use q=0.50 for both axes in both retained cases, without ranking predictions or scores.",
        "timing": "Display rule revised after previous figures were reviewed; not a preregistered selection.",
        "selection": selection,
    }
    frozen = out / "frozen_gt_selection.json"
    if frozen.exists():
        assert json.loads(frozen.read_text(encoding="utf-8")) == rule
    else:
        write_json(frozen, rule)
    records = []
    volume_rows = []
    plane_rows = []
    fov = 0.0
    for cid in CASES:
        shared, predictions, metadata, hashes = load_case(root, plan, cases[cid])
        inputs.update({str((root / k).resolve()): v for k, v in hashes.items()})
        if not shared["visible"].all():
            raise ValueError("Joint examples require all three annotated classes.")
        for variant, pred in predictions.items():
            for c, name in enumerate(NAMES):
                volume_rows.append(
                    {
                        "case_id": cid,
                        "fold": cases[cid]["fold"],
                        "variant": variant,
                        "class": name,
                        **binary_metrics(pred[c], shared["truth"][c]),
                    }
                )
        for selected in [r for r in selection if r["case_id"] == cid]:
            plane, axis, index = selected["plane"], selected["axis"], selected["index"]
            _, kept, up, down = PLANES[plane]
            image = plane_slice(shared["image"], axis, index)
            truth = plane_slice(shared["truth"], axis, index)
            pred = {v: plane_slice(p, axis, index) for v, p in predictions.items()}
            spacing = shared["spacing"][list(kept)].copy()
            for variant, p in pred.items():
                for c, name in enumerate(NAMES):
                    plane_rows.append(
                        {
                            **selected,
                            "fold": cases[cid]["fold"],
                            "variant": variant,
                            "class": name,
                            **binary_metrics(p[c], truth[c]),
                        }
                    )
            records.append(
                {
                    **selected,
                    "fold": cases[cid]["fold"],
                    "up": up,
                    "down": down,
                    "spacing": spacing,
                    "image": image,
                    "truth": truth,
                    "prediction": pred,
                    "roi": detail_box(truth[2], spacing),
                    "volume_dice": {v: m["full_volume_dice"] for v, m in metadata.items()},
                }
            )
            fov = max(fov, float(max(np.asarray(image.shape) * spacing)))
            print(
                f'GT q={selected["quantile"]}: {cid} {plane} {index}, L/V/T={selected["gt_counts"]}',
                flush=True,
            )
        del shared, predictions
    by_variant = {m["variant"]: m for m in methods}
    figures = {}
    if not getattr(args, "main_figures_only", False):
        for cid in CASES:
            for plane in PLANES:
                rows = [r for r in records if r["case_id"] == cid and r["plane"] == plane]
                stem = f"review_{cid}_{plane}_quartiles"
                figures[stem] = render(out, stem, rows, methods, fov, True, score_space="plane")
    median = [r for r in records if r["quantile"] == 0.5]
    assert len(median) == 4
    for group, variants in GROUPS.items():
        stem = "joint_median_" + group
        figures[stem] = render(
            out,
            stem,
            median,
            [by_variant[v] for v in variants],
            fov,
            True,
            score_space="plane",
            show_notes=not getattr(args, "no_main_notes", False),
        )
    write_csv(out / "volume_metrics.csv", volume_rows)
    write_csv(out / "candidate_plane_metrics.csv", plane_rows)
    write_csv(out / "main_plane_metrics.csv", [r for r in plane_rows if r["quantile"] == 0.5])
    for path, sha in inputs.items():
        assert digest(path) == sha, "Raw input changed: " + path
    write_json(
        out / "manifest.json",
        {
            "rule": rule,
            "inputs_sha256": inputs,
            "figures": figures,
            "metrics": "Figure labels are complete-plane 2D Dice L/V/T. Whole-case 3D Dice is in volume_metrics.csv, not repeated beneath slices.",
            "display": "Same colors, physical aspect, CT intensity window, scale bars and GT-defined ROI as previous plates; no mask or connected-component edits.",
            "review_outputs": "Four quartile contact sheets for audit only; not supplementary submission figures.",
            "main_figure_notes": (
                "Omitted; definitions retained in manuscript captions and Section 4.6."
                if getattr(args, "no_main_notes", False)
                else "Bottom explanatory lines retained."
            ),
        },
    )
    print("PASS: 4 GT-only median views, 2 main grouped plates; raw inputs unchanged.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", default="results/qualitative_comparison_7models")
    p.add_argument("--output-dir", default="figures/qualitative_joint_median_review")
    p.add_argument("--main-figures-only", action="store_true")
    p.add_argument("--no-main-notes", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
