from __future__ import annotations

import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .config import load_config
from .config import with_overrides
from .data.manifest import collect_samples
from .data.patch_cache import prepare_patch_cache
from .runtime import apply_torch_runtime_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare offline training patch cache.")
    parser.add_argument("--config", default="configs/lvt_swinunetr.yaml")
    parser.add_argument("--force", action="store_true", help="Overwrite existing patch files.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional debug limit.")
    parser.add_argument("--patches-per-volume", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = with_overrides(load_config(args.config), patches_per_volume=args.patches_per_volume)
    apply_torch_runtime_settings(config)
    samples = collect_samples(
        config["data_root"],
        exclude_lits_overlap_with_ircad=bool(
            config["splits"].get("exclude_lits_overlap_with_ircad", True)
        ),
    )
    prepare_patch_cache(samples, config, force=args.force, max_cases=args.max_cases)


if __name__ == "__main__":
    main()
