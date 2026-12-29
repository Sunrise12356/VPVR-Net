"""Compare model parameters and outputs with the archived training code."""

import argparse
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import types
import torch


def reference_package(source):
    name = "_vpvr_reference"
    package = types.ModuleType(name)
    package.__path__ = [str(source / "src/tce_vasr")]
    sys.modules[name] = package
    return importlib.import_module(name + ".models.build").build_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-source", type=Path, required=True)
    p.add_argument("--full-checkpoint", type=Path)
    p.add_argument("--spatial-checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("verification/model_equivalence.json"))
    args = p.parse_args()
    torch.set_num_threads(2)
    from tce_vasr.models import build_model, MODEL_VARIANTS
    from tce_vasr.losses import MaskedDiceBCELoss, VesselPriorPyramidLoss
    from tce_vasr.train import segmentation_loss

    reference = reference_package(args.reference_source)
    original_train = importlib.import_module("_vpvr_reference.train")
    results = []
    for variant in ["baseline", "vasr_spatial_only", "vasr_vsp", "vasr_vsp_no_aux"]:
        cfg = {"model": {"variant": variant, "feature_size": 12, "depths": [1, 1, 1, 1]}}
        torch.manual_seed(2026)
        a = reference(cfg).eval()
        torch.manual_seed(2026)
        b = build_model(cfg).eval()
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb), variant
        assert all(torch.equal(sa[k], sb[k]) for k in sa), "Initialization differs: " + variant
        x = torch.randn(1, 1, 64, 64, 64)
        with torch.no_grad():
            ya, yb = a(x), b(x)
        delta = float((ya - yb).abs().max())
        assert delta == 0, (variant, delta)
        if variant == "vasr_vsp":
            a.train()
            b.train()
            ya, yb = a(x), b(x)
            assert torch.equal(ya["logits"], yb["logits"])
            assert all(
                torch.equal(i, j)
                for i, j in zip(ya["vessel_prior_logits"], yb["vessel_prior_logits"])
            )
            target = (torch.rand_like(ya["logits"]) > 0.9).float()
            mask = torch.tensor([[0.0, 1.0, 1.0]])
            criterion = MaskedDiceBCELoss(class_loss_weights=[1, 1, 1.5])
            aux = VesselPriorPyramidLoss()
            la, _ = original_train.segmentation_loss(
                ya, target, mask, criterion, vessel_prior_criterion=aux, vessel_prior_weight=0.1
            )
            lb, _ = segmentation_loss(
                yb, target, mask, criterion, vessel_prior_criterion=aux, vessel_prior_weight=0.1
            )
            assert torch.equal(la, lb)
            la.backward()
            lb.backward()
            assert all(
                (pa.grad is None and pb.grad is None)
                or (pa.grad is not None and pb.grad is not None and torch.equal(pa.grad, pb.grad))
                for pa, pb in zip(a.parameters(), b.parameters())
            )
        results.append(
            {
                "variant": variant,
                "state_and_initialization_equal": True,
                "eval_logits_max_abs_diff": delta,
                "training_loss_and_gradients_checked": variant == "vasr_vsp",
            }
        )
        del a, b, sa, sb, ya, yb
    # Checkpoint deserialization is opt-in and only for trusted locally supplied files.
    for variant, path in [
        ("vasr_vsp", args.full_checkpoint),
        ("vasr_spatial_only", args.spatial_checkpoint),
    ]:
        if path is None:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        print("Checkpoint fields:", list(checkpoint), flush=True)
        model = build_model(checkpoint["config"]).eval()
        state = checkpoint.get("model_state", checkpoint.get("model"))
        if state is None:
            state = checkpoint["model_state_dict"]
        model.load_state_dict(state, strict=True)
        with torch.no_grad():
            y = model(torch.zeros(1, 1, 64, 64, 64))
        assert torch.isfinite(y).all() and tuple(y.shape) == (1, 3, 64, 64, 64)
        results.append(
            {
                "variant": variant,
                "trained_checkpoint_strict_load": True,
                "finite_output_shape": list(y.shape),
                "checkpoint_epoch": checkpoint.get("epoch"),
            }
        )
        del model, checkpoint, state, y
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "scope": "CPU; compact reference comparison; optional actual checkpoint load",
                "paper_variants": list(MODEL_VARIANTS),
                "tests": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("PASS: model equivalence checks", flush=True)


if __name__ == "__main__":
    main()
