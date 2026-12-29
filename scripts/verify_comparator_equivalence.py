"""Compare baseline model factories with the archived training code."""

import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
import types
import torch
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-source", type=Path, required=True)
    p.add_argument("--mednext-source", type=Path)
    p.add_argument("--output", type=Path, default=Path("verification/comparator_equivalence.json"))
    args = p.parse_args()
    if args.mednext_source:
        sys.path.insert(0, str(args.mednext_source))
    torch.set_num_threads(2)
    from tce_vasr.models import build_model

    package = types.ModuleType("_vpvr_comparator_reference")
    package.__path__ = [str(args.reference_source / "src/tce_vasr")]
    sys.modules[package.__name__] = package
    original = importlib.import_module(package.__name__ + ".models.build").build_model
    records = []
    for variant in ["unet3d", "segresnet", "nnunetv2", "unetr", "mednext_s"]:
        run = (
            "runs_external_baselines_200x150_seed2026"
            if variant == "segresnet"
            else "runs_comparison_5fold_200x150_seed2026"
        )
        cfg = yaml.safe_load(
            (args.reference_source / run / variant / "fold_0/config.yaml").read_text(
                encoding="utf-8-sig"
            )
        )
        if variant == "unetr":
            cfg["model"]["unetr_img_size"] = [64, 64, 64]
        torch.manual_seed(2026)
        a = original(cfg).eval()
        torch.manual_seed(2026)
        b = build_model(cfg).eval()
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb)
        assert all(torch.equal(sa[k], sb[k]) for k in sa), variant
        x = torch.randn(1, 1, 64, 64, 64)
        with torch.no_grad():
            ya, yb = a(x), b(x)
        assert torch.equal(ya, yb), variant
        records.append(
            {
                "variant": variant,
                "state_and_initialization_equal": True,
                "logits_max_abs_diff": float((ya - yb).abs().max()),
                "test_input": [1, 1, 64, 64, 64],
                "unetr_image_size_override_for_test": variant == "unetr",
            }
        )
        print("PASS:", variant, flush=True)
        del a, b, sa, sb, ya, yb, x
        gc.collect()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scope": "CPU model-factory equivalence, not retraining or GPU benchmarking",
                "tests": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
