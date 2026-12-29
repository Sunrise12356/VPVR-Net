from __future__ import annotations

import argparse
import hashlib
import json
import platform
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MM_PER_INCH = 25.4
METRICS = ("dice_liver", "dice_vessel", "dice_tumor", "mean_dice")
METRIC_LABELS = {
    "dice_liver": "Liver Dice",
    "dice_vessel": "Vessel Dice",
    "dice_tumor": "Tumor Dice",
    "mean_dice": "Mean Dice",
}
VARIANT_LABELS = {
    "baseline": "Swin UNETR",
    "vasr_vsp_no_aux": "VPVR-Net (no auxiliary loss)",
    "vasr_vsp": "VPVR-Net",
}
COLORS = {
    "baseline": "#6B7280",
    "vasr_vsp_no_aux": "#E69F00",
    "vasr_vsp": "#0072B2",
}
MARKERS = {"baseline": "o", "vasr_vsp_no_aux": "s", "vasr_vsp": "D"}
LINESTYLES = {"baseline": "--", "vasr_vsp_no_aux": ":", "vasr_vsp": "-"}
EDGE = "#20252B"
GRID = "#D9DEE5"
ZERO = "#747B84"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate manuscript Figures 2 and 3 from real paired five-fold results."
    )
    parser.add_argument(
        "--baseline-dir",
        type=Path,
        required=True,
        help="Evaluation directory containing the Swin UNETR per_case.csv.",
    )
    parser.add_argument(
        "--vsp-dir",
        type=Path,
        required=True,
        help="Evaluation directory containing VSP-VASR and no-aux per_case.csv.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    return parser.parse_args()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_seed(seed: int, label: str) -> int:
    return (seed + zlib.crc32(label.encode("utf-8"))) % (2**32 - 1)


def bootstrap_mean_ci(
    values: np.ndarray, *, samples: int, seed: int, label: str
) -> tuple[float, float, float, int]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(stable_seed(seed, label))
    means = np.empty(samples, dtype=float)
    chunk_size = 1_000
    for start in range(0, samples, chunk_size):
        size = min(chunk_size, samples - start)
        indices = rng.integers(0, len(finite), size=(size, len(finite)))
        means[start : start + size] = finite[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(finite.mean()), float(low), float(high), int(len(finite))


def load_variant(path: Path, variant: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {
        "variant",
        "fold",
        "case_id",
        "source",
        "postprocess",
        "tumor_vessel_group",
        *METRICS,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.loc[frame["variant"].eq(variant) & frame["postprocess"].eq("raw")].copy()
    keys = ["fold", "case_id", "source"]
    if frame.duplicated(keys).any():
        raise ValueError(f"Duplicate paired keys in {path} for variant={variant}.")
    if len(frame) != 434:
        raise ValueError(f"Expected 434 raw cases for {variant}; found {len(frame)}.")
    return frame.sort_values(keys).reset_index(drop=True)


def load_paired_data(baseline_path: Path, vsp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = load_variant(baseline_path, "baseline")
    no_aux = load_variant(vsp_path, "vasr_vsp_no_aux")
    full = load_variant(vsp_path, "vasr_vsp")
    keys = ["fold", "case_id", "source"]
    keep = keys + ["tumor_vessel_group", *METRICS]
    paired = baseline[keep].merge(
        no_aux[keep], on=keys, how="inner", suffixes=("_baseline", "_no_aux"), validate="one_to_one"
    )
    paired = paired.merge(full[keep], on=keys, how="inner", validate="one_to_one")
    paired = paired.rename(
        columns={
            "tumor_vessel_group": "tumor_vessel_group_full",
            **{metric: f"{metric}_full" for metric in METRICS},
        }
    )
    if len(paired) != 434:
        raise ValueError(f"Expected 434 aligned cases; found {len(paired)}.")
    group_cols = [
        "tumor_vessel_group_baseline",
        "tumor_vessel_group_no_aux",
        "tumor_vessel_group_full",
    ]
    normalized = [paired[col].fillna("missing").astype(str) for col in group_cols]
    if not (normalized[0].equals(normalized[1]) and normalized[0].equals(normalized[2])):
        raise ValueError("Tumor-vessel group labels do not match across paired variants.")
    paired["tumor_vessel_group"] = paired["tumor_vessel_group_full"]
    for metric in METRICS:
        paired[f"delta_{metric}"] = paired[f"{metric}_full"] - paired[f"{metric}_baseline"]
    long_rows: list[pd.DataFrame] = []
    for variant, suffix in (
        ("baseline", "baseline"),
        ("vasr_vsp_no_aux", "no_aux"),
        ("vasr_vsp", "full"),
    ):
        columns = keys + [f"{metric}_{suffix}" for metric in METRICS]
        part = paired[columns].copy()
        part.columns = keys + list(METRICS)
        part.insert(3, "variant", variant)
        long_rows.append(part)
    return paired, pd.concat(long_rows, ignore_index=True)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def finish_axis(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.55, alpha=0.8)
    ax.tick_params(length=3, width=0.7, color=EDGE)


def save_bundle(fig: plt.Figure, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for suffix, kwargs in (
        (".pdf", {}),
        (".svg", {}),
        (".png", {"dpi": 600}),
    ):
        path = stem.with_suffix(suffix)
        fig.savefig(path, bbox_inches=None, facecolor="white", **kwargs)
        outputs.append(str(path))
    plt.close(fig)
    return outputs


def make_figure2(
    paired: pd.DataFrame, output_dir: Path, samples: int, seed: int
) -> tuple[list[str], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        mean, low, high, n = bootstrap_mean_ci(
            paired[f"delta_{metric}"].to_numpy(float),
            samples=samples,
            seed=seed,
            label=f"figure2:{metric}",
        )
        rows.append(
            {
                "metric": metric,
                "label": METRIC_LABELS[metric],
                "n_pairs": n,
                "mean_delta": mean,
                "ci95_lower": low,
                "ci95_upper": high,
                "bootstrap_samples": samples,
                "seed": stable_seed(seed, f"figure2:{metric}"),
            }
        )
    source = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(150 / MM_PER_INCH, 72 / MM_PER_INCH), layout="constrained")
    y = np.arange(len(source))[::-1]
    values = source["mean_delta"].to_numpy(float) * 100
    lows = source["ci95_lower"].to_numpy(float) * 100
    highs = source["ci95_upper"].to_numpy(float) * 100
    ax.errorbar(
        values,
        y,
        xerr=[values - lows, highs - values],
        fmt="D",
        color=COLORS["vasr_vsp"],
        markerfacecolor=COLORS["vasr_vsp"],
        markeredgecolor="white",
        markeredgewidth=0.7,
        markersize=5.8,
        linewidth=1.35,
        capsize=2.5,
    )
    for ypos, value, high in zip(y, values, highs):
        ax.text(high + 0.45, ypos, f"{value:+.2f}", va="center", fontsize=7.0)
    ax.axvline(0, color=ZERO, linewidth=0.85, linestyle="--")
    ax.set_yticks(y, source["label"])
    ax.set_xlabel("Paired Dice difference: VPVR-Net minus Swin UNETR (percentage points)")
    ax.set_title("Case-level paired effects with 95% bootstrap confidence intervals", pad=7)
    finish_axis(ax, axis="x")
    max_abs = max(abs(lows.min()), abs(highs.max()))
    ax.set_xlim(min(-0.8, lows.min() - 0.8), max_abs + 2.4)
    outputs = save_bundle(fig, output_dir / "Figure2_paired_effects")
    source.to_csv(output_dir / "Figure2_source_data.csv", index=False)
    return outputs, source


def make_figure3(
    paired: pd.DataFrame,
    long_frame: pd.DataFrame,
    output_dir: Path,
    samples: int,
    seed: int,
) -> tuple[list[str], dict[str, pd.DataFrame]]:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(180 / MM_PER_INCH, 118 / MM_PER_INCH),
        layout="constrained",
    )
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    fold_summary = (
        long_frame.groupby(["variant", "fold"], as_index=False)["mean_dice"]
        .mean()
        .sort_values(["variant", "fold"])
    )
    folds = np.arange(5)
    for variant in ("baseline", "vasr_vsp_no_aux", "vasr_vsp"):
        subset = fold_summary.loc[fold_summary["variant"].eq(variant)].set_index("fold").loc[folds]
        values = subset["mean_dice"].to_numpy(float)
        ax_a.plot(
            folds,
            values,
            color=COLORS[variant],
            marker=MARKERS[variant],
            linestyle=LINESTYLES[variant],
            linewidth=1.35,
            markersize=4.5,
        )
        direct_label = {
            "baseline": "Swin UNETR",
            "vasr_vsp_no_aux": "No auxiliary loss",
            "vasr_vsp": "VPVR-Net",
        }[variant]
        ax_a.text(
            4.10,
            values[-1],
            direct_label,
            color=COLORS[variant],
            fontsize=6.2,
            va="center",
            ha="left",
        )
    ax_a.set_xticks(folds, [f"F{i}" for i in folds])
    ax_a.set_xlim(-0.2, 5.05)
    ax_a.set_ylabel("Mean Dice")
    ax_a.set_title("Fold-wise performance")
    finish_axis(ax_a, axis="y")
    add_panel_label(ax_a, "A")

    heatmap_rows: list[dict[str, object]] = []
    heat = np.empty((len(METRICS), 5), dtype=float)
    for row_idx, metric in enumerate(METRICS):
        for fold in folds:
            values = paired.loc[paired["fold"].eq(fold), f"delta_{metric}"].dropna()
            heat[row_idx, fold] = values.mean() * 100
            heatmap_rows.append(
                {
                    "metric": metric,
                    "fold": int(fold),
                    "n_pairs": int(len(values)),
                    "mean_delta_pp": float(heat[row_idx, fold]),
                }
            )
    bound = float(np.ceil(np.nanmax(np.abs(heat)) * 2.0) / 2.0)
    boundaries = np.linspace(-bound, bound, 22)
    heat_cmap = mpl.colormaps["RdBu_r"].resampled(len(boundaries) - 1)
    norm = mpl.colors.BoundaryNorm(boundaries, heat_cmap.N)
    x_edges = np.arange(heat.shape[1] + 1) - 0.5
    y_edges = np.arange(heat.shape[0] + 1) - 0.5
    image = ax_b.pcolormesh(
        x_edges,
        y_edges,
        heat,
        cmap=heat_cmap,
        norm=norm,
        shading="flat",
        edgecolors="white",
        linewidth=0.35,
    )
    for (row_idx, col_idx), value in np.ndenumerate(heat):
        ax_b.text(
            col_idx,
            row_idx,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=6.3,
            color="white" if abs(value) > bound * 0.55 else EDGE,
        )
    ax_b.set_xticks(folds, [f"F{i}" for i in folds])
    ax_b.set_yticks(np.arange(len(METRICS)), [METRIC_LABELS[m] for m in METRICS])
    ax_b.set_xlim(-0.5, 4.5)
    ax_b.set_ylim(3.5, -0.5)
    ax_b.set_title("VPVR-Net minus Swin UNETR by fold (pp)")
    ax_b.tick_params(length=0)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(
        image,
        ax=ax_b,
        fraction=0.045,
        pad=0.03,
        boundaries=boundaries,
        spacing="proportional",
        drawedges=True,
    )
    colorbar.set_ticks([-10, -5, 0, 5, 10])
    colorbar.set_label("Dice difference (pp)")
    add_panel_label(ax_b, "B")

    source_rows: list[dict[str, object]] = []
    source_order = ("lits", "hepaticvessel", "ircad")
    source_labels = {"lits": "LiTS", "hepaticvessel": "HepaticVessel", "ircad": "3D-IRCADb"}
    source_plot = []
    for source_name in source_order:
        values = (
            paired.loc[paired["source"].eq(source_name), "delta_mean_dice"].dropna().to_numpy(float)
        )
        mean, low, high, n = bootstrap_mean_ci(
            values,
            samples=samples,
            seed=seed,
            label=f"figure3:source:{source_name}",
        )
        source_rows.append(
            {
                "source": source_name,
                "label": source_labels[source_name],
                "n_pairs": n,
                "mean_delta": mean,
                "ci95_lower": low,
                "ci95_upper": high,
                "bootstrap_samples": samples,
                "seed": stable_seed(seed, f"figure3:source:{source_name}"),
            }
        )
        source_plot.append((mean * 100, low * 100, high * 100, n))
    y = np.arange(len(source_order))[::-1]
    values = np.array([row[0] for row in source_plot])
    lows = np.array([row[1] for row in source_plot])
    highs = np.array([row[2] for row in source_plot])
    ax_c.errorbar(
        values,
        y,
        xerr=[values - lows, highs - values],
        fmt="o",
        color=COLORS["vasr_vsp"],
        markeredgecolor="white",
        markeredgewidth=0.6,
        markersize=5.2,
        linewidth=1.25,
        capsize=2.2,
    )
    ax_c.axvline(0, color=ZERO, linewidth=0.8, linestyle="--")
    ax_c.set_yticks(
        y,
        [
            f"{source_labels[name]} (n={source_plot[idx][3]})"
            for idx, name in enumerate(source_order)
        ],
    )
    ax_c.set_xlabel("Paired Mean Dice difference (pp)")
    ax_c.set_title("Effects by data source")
    finish_axis(ax_c, axis="x")
    add_panel_label(ax_c, "C")

    subgroup_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(stable_seed(seed, "figure3:subgroup:jitter"))
    groups = ("near", "far")
    for xpos, group in enumerate(groups):
        values_raw = (
            paired.loc[paired["tumor_vessel_group"].eq(group), "delta_dice_tumor"]
            .dropna()
            .to_numpy(float)
        )
        mean, low, high, n = bootstrap_mean_ci(
            values_raw,
            samples=samples,
            seed=seed,
            label=f"figure3:subgroup:{group}",
        )
        jitter = rng.uniform(-0.17, 0.17, size=len(values_raw))
        ax_d.scatter(
            np.full(len(values_raw), xpos) + jitter,
            values_raw * 100,
            s=7,
            color="#7AAED6",
            alpha=0.32,
            linewidth=0,
            rasterized=False,
        )
        ax_d.errorbar(
            xpos,
            mean * 100,
            yerr=[[mean * 100 - low * 100], [high * 100 - mean * 100]],
            fmt="D",
            color=EDGE,
            markerfacecolor=COLORS["vasr_vsp"],
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=5.6,
            linewidth=1.25,
            capsize=2.5,
            zorder=5,
        )
        for case_id, value in (
            paired.loc[paired["tumor_vessel_group"].eq(group), ["case_id", "delta_dice_tumor"]]
            .dropna()
            .itertuples(index=False)
        ):
            subgroup_rows.append(
                {
                    "group": group,
                    "case_id": case_id,
                    "delta_dice_tumor": value,
                    "group_mean_delta": mean,
                    "ci95_lower": low,
                    "ci95_upper": high,
                    "n_pairs": n,
                    "bootstrap_samples": samples,
                    "seed": stable_seed(seed, f"figure3:subgroup:{group}"),
                }
            )
    ax_d.axhline(0, color=ZERO, linewidth=0.8, linestyle="--")
    counts = [int(paired["tumor_vessel_group"].eq(group).sum()) for group in groups]
    ax_d.set_xticks(np.arange(2), [f"Near (n={counts[0]})", f"Far (n={counts[1]})"])
    ax_d.set_ylabel("Paired Tumor Dice difference (pp)")
    ax_d.set_title("Tumor effects by tumor-vessel proximity")
    finish_axis(ax_d, axis="y")
    add_panel_label(ax_d, "D")

    outputs = save_bundle(fig, output_dir / "Figure3_stability_and_heterogeneity")
    tables = {
        "fold_performance": fold_summary,
        "fold_effects": pd.DataFrame(heatmap_rows),
        "source_effects": pd.DataFrame(source_rows),
        "subgroup_case_effects": pd.DataFrame(subgroup_rows),
    }
    for name, table in tables.items():
        table.to_csv(output_dir / f"Figure3_{name}.csv", index=False)
    return outputs, tables


def main() -> None:
    args = parse_args()
    configure_style()
    baseline_path = args.baseline_dir / "per_case.csv"
    vsp_path = args.vsp_dir / "per_case.csv"
    if not baseline_path.is_file() or not vsp_path.is_file():
        raise FileNotFoundError("Both evaluation directories must contain per_case.csv.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paired, long_frame = load_paired_data(baseline_path, vsp_path)
    figure2, figure2_source = make_figure2(
        paired, args.output_dir, args.bootstrap_samples, args.seed
    )
    figure3, _ = make_figure3(
        paired, long_frame, args.output_dir, args.bootstrap_samples, args.seed
    )
    manifest = {
        "status": "observed_real_data_only",
        "analysis_unit": "case-level paired five-fold out-of-fold predictions",
        "postprocess": "raw",
        "baseline_variant": "baseline",
        "candidate_variant": "vasr_vsp",
        "ablation_variant": "vasr_vsp_no_aux",
        "paired_cases": int(len(paired)),
        "bootstrap": {
            "method": "case-level nonparametric percentile bootstrap of the paired mean difference",
            "samples": args.bootstrap_samples,
            "base_seed": args.seed,
            "confidence_interval": "95% percentile",
        },
        "inputs": [
            {"path": str(baseline_path.resolve()), "sha256": sha256(baseline_path)},
            {"path": str(vsp_path.resolve()), "sha256": sha256(vsp_path)},
        ],
        "outputs": {"figure2": figure2, "figure3": figure3},
        "software": {
            "python": platform.python_version(),
            "matplotlib": matplotlib.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "figure2_effects": figure2_source.to_dict(orient="records"),
    }
    (args.output_dir / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
