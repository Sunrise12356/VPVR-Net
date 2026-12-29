"""Export real OOF feature diagnostics without changing model forward methods."""

from __future__ import annotations
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from .qualitative_comparison import digest, write_json


def fixed_patch(truth, roi):
    """Fixed GT median axial plane; XY center covers the GT tumor bounding-box center."""
    counts = truth.sum(axis=(1, 2))
    eligible = np.flatnonzero((counts[0] > 0) & (counts[2] > 0))
    if not len(eligible):
        raise ValueError("No liver/tumor-positive plane.")
    z = int(eligible[(len(eligible) - 1) // 2])
    xy = np.argwhere(truth[2, :, :, z])
    center = np.r_[(xy.min(0) + xy.max(0) + 1) / 2, z]
    shape = np.array(truth.shape[1:])
    roi = np.array(roi, dtype=int)
    start = np.clip(np.floor(center - roi / 2).astype(int), 0, np.maximum(shape - roi, 0))
    return start.tolist(), z


def extract_patch(array, start, size):
    slices = tuple(
        slice(int(s), int(min(s + n, d))) for s, n, d in zip(start, size, array.shape[-3:])
    )
    value = array[(...,) + slices]
    pads = [(0, 0)] * (array.ndim - 3) + [(0, n - d) for n, d in zip(size, value.shape[-3:])]
    return np.pad(value, pads, mode="constant")


def signature(cfg, samples):
    return {
        "seed": cfg.get("seed"),
        "splits": cfg["splits"],
        "intensity": cfg["intensity"],
        "roi_size": cfg["data"]["roi_size"],
        "target_spacing": cfg["data"]["target_spacing"],
        "val_ids": sorted(str(s["case_id"]) for s in samples),
    }


class FeatureCapture:
    """Hooks return None and never replace a tensor or enable training mode."""

    def __init__(self, model):
        self.model, self.handles, self.values = model, [], {}

    def __enter__(self):
        def save(name):
            def hook(module, inputs, output):
                self.values[name] = output.detach().clone()

            return hook

        def skip_hook(module, inputs):
            self.values["skip"] = inputs[1].detach().clone()

        self.handles.append(self.model.decoder1.register_forward_pre_hook(skip_hook))
        block = getattr(self.model, "vasr_enc0", None)
        if block is not None:

            def inputs_hook(module, inputs):
                self.values["encoder"] = inputs[0].detach().clone()
                if len(inputs) > 2 and inputs[2] is not None:
                    self.values["prior"] = inputs[2].detach().clone()

            self.handles.append(block.register_forward_pre_hook(inputs_hook))
            for name in ("q_project", "k_project", "base_out", "guided_out", "channel_gate"):
                if hasattr(block, name) and getattr(block, name) is not None:
                    self.handles.append(getattr(block, name).register_forward_hook(save(name)))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def diagnostic_maps(capture, roi, local_z):
    import torch
    import torch.nn.functional as F

    values = capture.values

    def plane(tensor, aggregate=True):
        value = tensor.float()
        if aggregate:
            value = value.abs().mean(1, keepdim=True)
        value = F.interpolate(value, size=tuple(roi), mode="trilinear", align_corners=False)
        return value[0, 0, :, :, local_z].cpu().numpy()

    maps = {"feature": plane(values["skip"])}
    if "q_project" in values and "k_project" in values:
        q, k = values["q_project"], values["k_project"]
        gate = torch.sigmoid((q * k).sum(1, keepdim=True) / (k.shape[1] ** 0.5))
        maps["spatial_gate"] = plane(gate, False)
    if "prior" in values:
        maps["prior"] = plane(values["prior"], False)
    if "guided_out" in values:
        block = capture.model.vasr_enc0
        scale = block.max_residual_scale * torch.tanh(block.residual_scale)
        injected = scale * values["guided_out"]
        base = values["base_out"]
        torch.testing.assert_close(values["skip"], base + injected, rtol=1e-5, atol=1e-6)
        maps["base"] = plane(base)
        maps["injection"] = plane(injected)
        maps["injection_ratio"] = plane(
            injected.abs().mean(1, keepdim=True) / (base.abs().mean(1, keepdim=True) + 1e-6), False
        )
        maps["channel_gate"] = values["channel_gate"][0, :, 0, 0, 0].float().cpu().numpy()
        maps["alpha"] = np.array(float(scale.detach().cpu()))
    return maps


def export(args):
    from .qualitative_comparison import dependencies

    torch, load, val_samples, loader = dependencies()
    from .models import build_model
    from .runtime import apply_torch_runtime_settings, get_torch_device

    spec = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output already contains files. Use a new OutputDir; no silent overwrite.")
    # Preflight every weight before any expensive inference.
    for case in spec["cases"]:
        for method in spec["methods"]:
            path = Path(method["runs_dir"]) / method["variant"] / f"fold_{case['fold']}" / "best.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing existing OOF weight (do not retrain): {path}")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "export_spec.json", spec)
    records = []
    for case in spec["cases"]:
        cid, fold = case["case_id"], case["fold"]
        reference = None
        shared = None
        for method in spec["methods"]:
            variant = method["variant"]
            path = Path(method["runs_dir"]) / variant / f"fold_{fold}" / "best.pt"
            checkpoint = load(path)
            cfg = deepcopy(checkpoint["config"])
            if (
                cfg["model"]["variant"] != variant
                or int(cfg["splits"]["fold"]) != fold
                or int(cfg["splits"]["num_folds"]) != 5
                or int(cfg["seed"]) != 2026
            ):
                raise ValueError(f"Variant, five-fold split or seed mismatch: {path}")
            if args.data_root:
                cfg["data_root"] = args.data_root
            cfg.setdefault("runtime", {})["cuda_device"] = args.cuda_device
            samples = val_samples(cfg)
            sig = signature(cfg, samples)
            if reference is not None and reference != sig:
                raise ValueError(f"OOF split or preprocessing differs: {path}")
            reference = sig
            selected = [s for s in samples if str(s["case_id"]) == cid]
            if len(selected) != 1:
                raise ValueError(f"{cid} is not uniquely held out in fold {fold}.")
            batch = next(iter(loader(selected, cfg)))
            image = batch["image"][0].cpu().numpy().astype(np.float32)
            truth = batch["label"][0].cpu().numpy() > 0.5
            if not (batch["class_weights"][0].cpu().numpy() > 0).all():
                raise ValueError("All three GT classes must be annotated for these cases.")
            roi = list(cfg["data"]["roi_size"])
            start, z = fixed_patch(truth, roi)
            local_z = z - start[2]
            patch = extract_patch(image, start, roi)
            gt = extract_patch(truth, start, roi)
            if shared is not None and not (
                np.array_equal(shared[0], patch) and np.array_equal(shared[1], gt)
            ):
                raise ValueError("Transformed CT/GT changed across models.")
            shared = (patch, gt)
            folder = out / cid
            folder.mkdir(exist_ok=True)
            if not (folder / "shared.npz").exists():
                np.savez_compressed(
                    folder / "shared.npz",
                    image=patch[0, :, :, local_z],
                    truth=gt[:, :, :, local_z],
                    spacing=np.asarray(cfg["data"]["target_spacing"][:2]),
                    start=np.asarray(start),
                    roi=np.asarray(roi),
                    global_z=z,
                    local_z=local_z,
                )
            apply_torch_runtime_settings(cfg)
            device = get_torch_device(cfg)
            model = build_model(cfg).to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            x = torch.from_numpy(patch[None]).to(device)
            print(f"EXPORT {cid} fold={fold} variant={variant} patch={start}+{roi}", flush=True)
            with torch.inference_mode():
                original = model(x).detach().cpu()
                with FeatureCapture(model) as capture:
                    observed = model(x)
                torch.testing.assert_close(original, observed.cpu(), rtol=1e-5, atol=1e-6)
                error = float((original - observed.cpu()).abs().max())
                maps = diagnostic_maps(capture, roi, local_z)
                maps["prediction"] = observed.sigmoid()[0, :, :, :, local_z].gt(0.5).cpu().numpy()
            file = folder / f"{variant}.npz"
            np.savez_compressed(file, **maps)
            scales = {
                name: float(
                    (module.max_residual_scale * torch.tanh(module.residual_scale)).detach().cpu()
                )
                for name, module in model.named_modules()
                if hasattr(module, "max_residual_scale") and hasattr(module, "residual_scale")
            }
            records.append(
                {
                    "case_id": cid,
                    "fold": fold,
                    "variant": variant,
                    "checkpoint": str(path.resolve()),
                    "checkpoint_sha256": digest(path),
                    "protocol": sig,
                    "start": start,
                    "roi": roi,
                    "z": z,
                    "max_logit_difference_with_hooks": error,
                    "bounded_scales": scales,
                    "file": file.relative_to(out).as_posix(),
                    "sha256": digest(file),
                }
            )
            del capture, original, observed, maps, model, x, checkpoint, batch, image, truth
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del shared
    write_json(
        out / "manifest.json",
        {
            "complete": True,
            "records": records,
            "selection": "Existing illustrative cases, GT liver/tumor-positive median axial plane; local patch centered on GT tumor bounding-box center, clamped to volume extent.",
            "feature": "Mean absolute activation across channels at decoder1 skip input, full-resolution stage; display is descriptive, not calibrated cross-model importance.",
            "prior": "Actual enc0 prior input, trilinearly aligned to local patch grid; it is a model prediction, not GT.",
            "injection": "Actual alpha*guided_delta; alpha may be negative. Bounded coefficient does not bound the tensor norm.",
            "scope": "Local patch inference, not stitched whole-volume inference; patch context may differ from Figure 4/5. No Dice from earlier figures is reused.",
            "shared_files": {str(p.relative_to(out)): digest(p) for p in out.glob("*/shared.npz")},
            "source_sha256": digest(Path(__file__)),
        },
    )
    print(f"COMPLETE: {len(records)} case/model exports; no training performed. {out}", flush=True)


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    root, out = Path(args.output_dir), Path(args.figure_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not manifest["complete"]:
        raise ValueError("Incomplete export.")
    spec = json.loads((root / "export_spec.json").read_text(encoding="utf-8"))
    for name, sha in manifest["shared_files"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Shared data changed: {name}")
    data = {}
    for record in manifest["records"]:
        file = root / record["file"]
        if digest(file) != record["sha256"]:
            raise ValueError(f"Feature archive changed: {file}")
        with np.load(file, allow_pickle=False) as z:
            data[(record["case_id"], record["variant"])] = {k: z[k].copy() for k in z.files}
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42}
    )
    cases = [c["case_id"] for c in spec["cases"]]
    methods = spec["methods"]

    def limit(key, variants):
        arrays = [data[c, v][key].ravel() for c in cases for v in variants if key in data[c, v]]
        return max(float(np.percentile(np.concatenate(arrays), 99)), 1e-8)

    feature_max = limit("feature", [m["variant"] for m in methods])
    injection_max = limit("injection", ["vasr_vsp"])
    figure, axes = plt.subplots(4, 6, figsize=(190 / 25.4, 162 / 25.4))
    figure.subplots_adjust(left=0.035, right=0.99, top=0.94, bottom=0.105, hspace=0.42, wspace=0.08)
    colors = ["#4A9A88", "#336DA5", "#B94747"]
    top_labels = ["CT", "Reference", "Swin UNETR", "Spatial only", "No auxiliary", "VPVR-Net"]
    lower_labels = [
        "CT",
        "Vessel reference",
        "No-aux prior",
        "Full-model prior",
        "Spatial gate",
        "Actual injection",
    ]
    for row, cid in enumerate(cases + cases):
        with np.load(root / cid / "shared.npz", allow_pickle=False) as shared:
            image, truth = shared["image"], shared["truth"]
            spacing, z = shared["spacing"], int(shared["global_z"])
        extent = (0, image.shape[0] * spacing[0], 0, image.shape[1] * spacing[1])
        for col, ax in enumerate(axes[row]):
            ax.imshow(
                image.T,
                cmap="gray",
                vmin=0,
                vmax=1,
                origin="lower",
                extent=extent,
                interpolation="nearest",
            )
            title = top_labels[col] if row < 2 else lower_labels[col]
            if row in (0, 2):
                ax.set_title(title, fontsize=6.4, pad=4)
            if col == 0:
                ax.text(
                    0,
                    1.24 if row in (0, 2) else 1.06,
                    f'{"A" if row < 2 else "B"}{row%2+1}  {cid} | z={z}',
                    transform=ax.transAxes,
                    fontsize=6,
                    fontweight="bold",
                )
            if col == 1:
                for c in (range(3) if row < 2 else [1]):
                    if truth[c].any() and not truth[c].all():
                        ax.contour(
                            truth[c].T.astype(float),
                            levels=[0.5],
                            colors=[colors[c]],
                            linewidths=0.6,
                            origin="lower",
                            extent=extent,
                        )
            elif row < 2 and col >= 2:
                values = data[cid, methods[col - 2]["variant"]]["feature"]
                ax.imshow(
                    values.T,
                    cmap="magma",
                    vmin=0,
                    vmax=feature_max,
                    alpha=0.65,
                    origin="lower",
                    extent=extent,
                )
            elif row >= 2 and col >= 2:
                model = "vasr_vsp_no_aux" if col == 2 else "vasr_vsp"
                key = "prior" if col in (2, 3) else ("spatial_gate" if col == 4 else "injection")
                values = data[cid, model][key]
                ax.imshow(
                    values.T,
                    cmap="viridis" if col < 5 else "magma",
                    vmin=0,
                    vmax=1 if col < 5 else injection_max,
                    alpha=0.65,
                    origin="lower",
                    extent=extent,
                )
                if col == 5:
                    ax.text(
                        0.03,
                        0.95,
                        f"alpha={float(data[cid, model]['alpha']):+.4f}",
                        color="white",
                        va="top",
                        fontsize=5.5,
                        transform=ax.transAxes,
                    )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.plot([5, 25], [5, 5], color="white", lw=1.2)
            ax.text(5, 8, "20 mm", color="white", fontsize=5)
    figure.legend(
        handles=[
            Line2D([0], [0], color=color, label=label)
            for color, label in zip(colors, ["Liver", "Vessel", "Tumor"])
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        frameon=False,
        fontsize=6,
    )
    for left, bottom, cmap, vmax, label in [
        (0.10, 0.055, "magma", feature_max, "Mean absolute skip response"),
        (0.40, 0.055, "viridis", 1, "Prior / spatial gate"),
        (0.70, 0.055, "magma", injection_max, "Mean absolute injected residual"),
    ]:
        axis = figure.add_axes([left, bottom, 0.20, 0.012])
        sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, vmax), cmap=cmap)
        bar = figure.colorbar(sm, cax=axis, orientation="horizontal")
        bar.ax.tick_params(labelsize=5)
        bar.set_label(label, fontsize=5.5)
    outputs = {}
    for ext in ("svg", "pdf", "png"):
        path = out / f"feature_ablation.{ext}"
        figure.savefig(path, dpi=600, facecolor="white")
        outputs[path.name] = digest(path)
    plt.close(figure)
    write_json(
        out / "render_manifest.json",
        {
            "source_manifest_sha256": digest(root / "manifest.json"),
            "feature_shared_vmax": feature_max,
            "injection_shared_vmax": injection_max,
            "probability_limits": [0, 1],
            "normalization": "Fixed shared nonnegative color limits across displayed cases/models. Upper bound is pooled 99th percentile; upper 1% is color-saturated, no values changed.",
            "scope": "Local patch features; mean-channel amplitude is not cross-model calibrated importance. Low-resolution priors are aligned by trilinear interpolation.",
            "files": outputs,
        },
    )
    print(f"FIGURES: {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["export", "render", "all"], default="all")
    parser.add_argument("--config", default="configs/feature_ablation.json")
    parser.add_argument("--output-dir", default="results/feature_ablation")
    parser.add_argument("--figure-dir", default="figures/feature_ablation")
    parser.add_argument("--cuda-device", type=int, default=0)
    parser.add_argument("--data-root", default="")
    args = parser.parse_args()
    if args.stage in ("export", "all"):
        export(args)
    if args.stage in ("render", "all"):
        render(args)
    if args.stage in ("export", "all"):
        from zipfile import ZipFile, ZIP_DEFLATED

        archive = Path.cwd() / "feature_ablation_for_review.zip"
        if archive.exists():
            raise FileExistsError(f"Archive exists; rename before packaging: {archive}")
        folders = [("feature_ablation_results", Path(args.output_dir))]
        if args.stage == "all":
            folders.append(("feature_ablation_figures", Path(args.figure_dir)))
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for prefix, folder in folders:
                for path in sorted(folder.rglob("*")):
                    if path.is_file():
                        z.write(path, f"{prefix}/{path.relative_to(folder).as_posix()}")
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Result archive verification failed.")
        print(f"DOWNLOAD: {archive}", flush=True)


if __name__ == "__main__":
    main()
