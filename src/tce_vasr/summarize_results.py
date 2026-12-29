from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev


METRIC_FIELDS = ("mean_dice", "dice_liver", "dice_vessel", "dice_tumor", "val_loss")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize best fold metrics from metrics.csv files."
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Root output directory containing variant/fold_x folders.",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory for summary CSV/Markdown files."
    )
    parser.add_argument("--variants", nargs="*", default=None, help="Optional variants to include.")
    parser.add_argument(
        "--folds", nargs="*", type=int, default=None, help="Optional folds to include."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output_dir) if args.output_dir else runs_dir / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_best_rows(runs_dir, args.variants, args.folds)
    if not rows:
        raise RuntimeError(f"No valid metrics.csv files found under {runs_dir.resolve()}.")

    variant_rows = summarize_by_variant(rows)
    write_csv(output_dir / "summary_by_fold.csv", rows)
    write_csv(output_dir / "summary_by_variant.csv", variant_rows)
    write_markdown(output_dir / "summary.md", variant_rows)

    print("Saved summaries:")
    print(f"  {(output_dir / 'summary_by_fold.csv').resolve()}")
    print(f"  {(output_dir / 'summary_by_variant.csv').resolve()}")
    print(f"  {(output_dir / 'summary.md').resolve()}")


def collect_best_rows(
    runs_dir: Path, variants: list[str] | None, folds: list[int] | None
) -> list[dict[str, object]]:
    variant_filter = set(variants) if variants else None
    fold_filter = set(folds) if folds else None
    rows: list[dict[str, object]] = []

    for metrics_path in sorted(runs_dir.glob("*/fold_*/metrics.csv")):
        variant = metrics_path.parent.parent.name
        fold_name = metrics_path.parent.name
        if not fold_name.startswith("fold_"):
            continue
        try:
            fold = int(fold_name.replace("fold_", ""))
        except ValueError:
            continue
        if variant_filter is not None and variant not in variant_filter:
            continue
        if fold_filter is not None and fold not in fold_filter:
            continue

        metric_rows = select_last_run(read_metrics(metrics_path))
        valid_rows = [row for row in metric_rows if is_valid_number(row.get("mean_dice"))]
        if not valid_rows:
            continue
        best = max(valid_rows, key=lambda row: float(row["mean_dice"]))
        rows.append(
            {
                "variant": variant,
                "fold": fold,
                "best_epoch": int(best["epoch"]),
                "mean_dice": float(best["mean_dice"]),
                "dice_liver": float(best["dice_liver"]),
                "dice_vessel": float(best["dice_vessel"]),
                "dice_tumor": float(best["dice_tumor"]),
                "val_loss": float(best["val_loss"]),
                "metrics_path": str(metrics_path),
            }
        )
    return rows


def summarize_by_variant(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    variants = sorted({str(row["variant"]) for row in rows})
    summary: list[dict[str, object]] = []
    for variant in variants:
        variant_rows = [row for row in rows if row["variant"] == variant]
        out: dict[str, object] = {"variant": variant, "folds": len(variant_rows)}
        for field in METRIC_FIELDS:
            values = [float(row[field]) for row in variant_rows]
            out[f"{field}_mean"] = mean(values)
            out[f"{field}_std"] = stdev(values) if len(values) > 1 else 0.0
        summary.append(out)
    summary.sort(key=lambda row: float(row["mean_dice_mean"]), reverse=True)
    return summary


def read_metrics(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def select_last_run(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    start = 0
    previous_epoch: int | None = None
    for index, row in enumerate(rows):
        epoch = int(row["epoch"])
        if previous_epoch is not None and epoch < previous_epoch:
            start = index
        previous_epoch = epoch
    return rows[start:]


def is_valid_number(value: str | None) -> bool:
    if value in (None, "", "nan", "NaN"):
        return False
    return math.isfinite(float(value))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_value(row[key]) for key in fieldnames})


def write_markdown(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "# Experiment Summary",
        "",
        "| Variant | Folds | Mean Dice | Liver | Vessel | Tumor | Val Loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {variant} | {folds} | {mean_dice} | {liver} | {vessel} | {tumor} | {val_loss} |".format(
                variant=row["variant"],
                folds=row["folds"],
                mean_dice=mean_std(row, "mean_dice"),
                liver=mean_std(row, "dice_liver"),
                vessel=mean_std(row, "dice_vessel"),
                tumor=mean_std(row, "dice_tumor"),
                val_loss=mean_std(row, "val_loss"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mean_std(row: dict[str, object], field: str) -> str:
    return f"{float(row[f'{field}_mean']):.4f} +/- {float(row[f'{field}_std']):.4f}"


def format_value(value: object) -> object:
    if isinstance(value, float):
        return f"{value:.8f}"
    return value


if __name__ == "__main__":
    main()
