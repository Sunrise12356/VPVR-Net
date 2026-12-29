"""Rebuild paper tables and retained cross-method paired analyses from raw CSV."""

import argparse
import hashlib
import json
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tce_vasr.statistics import holm_adjust, paired_bootstrap_mean_ci, wilcoxon_signed_rank

METRICS = ["dice_liver", "dice_vessel", "dice_tumor", "mean_dice"]
KEYS = ["fold", "case_id", "source"]
COMPARISON = ["unet3d", "segresnet", "nnunetv2", "unetr", "baseline", "mednext_s", "vasr_vsp"]
ABLATION = ["baseline", "vasr_spatial_only", "vasr_vsp_no_aux", "vasr_vsp"]
# Keep the historical random-stream identifier of each retained comparator.
STREAMS = {"baseline": 0, "unet3d": 1, "segresnet": 2, "nnunetv2": 4, "unetr": 5, "mednext_s": 6}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-case", default="results/paper_raw_per_case.csv")
    p.add_argument("--output-dir", default="results/reproduced_tables")
    p.add_argument("--bootstrap-samples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    if args.bootstrap_samples < 1000:
        raise ValueError("Use at least 1000 bootstrap samples.")
    path = Path(args.per_case)
    df = pd.read_csv(path)
    expected = set(COMPARISON + ABLATION)
    assert set(df.variant) == expected
    assert set(df.postprocess) == {"raw"}
    assert not df.duplicated(["variant"] + KEYS).any()
    for variant, g in df.groupby("variant"):
        assert len(g) == 434 and set(g.fold) == set(range(5))
        assert [g[m].notna().sum() for m in METRICS] == [131, 323, 434, 434]
        expected_means = g[["dice_liver", "dice_vessel", "dice_tumor"]].mean(axis=1)
        assert np.allclose(expected_means, g.mean_dice, atol=1e-7, rtol=0)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    means = df.groupby("variant")[METRICS].mean()
    means.loc[COMPARISON].to_csv(out / "comparison_table.csv")
    means.loc[ABLATION].to_csv(out / "ablation_table.csv")
    df.groupby(["variant", "fold"])[METRICS].mean().to_csv(out / "fold_means.csv")
    df.groupby(["variant", "source"])[METRICS].mean().to_csv(out / "source_means.csv")
    primary = []
    for metric in METRICS:
        base = df.loc[df.variant == "baseline", KEYS + [metric]]
        full = df.loc[df.variant == "vasr_vsp", KEYS + [metric]]
        pair = base.merge(full, on=KEYS, validate="one_to_one").dropna()
        diff = (pair[metric + "_y"] - pair[metric + "_x"]).to_numpy()
        seed = (args.seed + zlib.crc32(f"figure2:{metric}".encode("utf-8"))) % (2**32 - 1)
        lo, hi = paired_bootstrap_mean_ci(diff, args.bootstrap_samples, seed)
        primary.append(
            {
                "metric": metric,
                "n": len(diff),
                "difference": float(diff.mean()),
                "ci95_low": lo,
                "ci95_high": hi,
                "bootstrap_seed": seed,
                "p_raw": wilcoxon_signed_rank(diff)["p_value"],
            }
        )
    for row, padj in zip(primary, holm_adjust([r["p_raw"] for r in primary])):
        row["p_holm_four_endpoints"] = padj
    pd.DataFrame(primary).to_csv(out / "primary_same_backbone.csv", index=False)
    tests = []
    for mi, metric in enumerate(METRICS):
        family = []
        for comparator, stream in STREAMS.items():
            a = df.loc[df.variant == "vasr_vsp", KEYS + [metric]]
            b = df.loc[df.variant == comparator, KEYS + [metric]]
            pair = a.merge(b, on=KEYS, validate="one_to_one").dropna()
            diff = (pair[metric + "_x"] - pair[metric + "_y"]).to_numpy()
            lo, hi = paired_bootstrap_mean_ci(
                diff, args.bootstrap_samples, args.seed + mi * 100 + stream
            )
            test = wilcoxon(diff, alternative="two-sided", method="auto")
            family.append(
                {
                    "metric": metric,
                    "comparator": comparator,
                    "n": len(diff),
                    "difference": float(diff.mean()),
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "p_raw": float(test.pvalue),
                    "wilcoxon_w": float(test.statistic),
                }
            )
        for row, padj in zip(family, holm_adjust([r["p_raw"] for r in family])):
            row["p_holm_within_metric"] = padj
        tests.extend(family)
    pd.DataFrame(tests).to_csv(out / "cross_method_paired.csv", index=False)
    (out / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "seed": args.seed,
                "bootstrap_samples": args.bootstrap_samples,
                "wilcoxon": "scipy.stats.wilcoxon, two-sided, method=auto",
                "holm_family": "Six retained comparators, separately for each Dice endpoint",
                "stream_ids": STREAMS,
                "score": "raw; case-visible Mean Dice is not the mean of class aggregate means",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(means.loc[COMPARISON].round(8).to_string())


if __name__ == "__main__":
    main()
