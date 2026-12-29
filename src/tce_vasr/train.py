from __future__ import annotations
import argparse
import itertools
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism
from tqdm import tqdm
from .config import load_config, save_config, with_overrides
from .data.dataloaders import build_loaders, validate_roi_size
from .data.manifest import (
    collect_samples,
    load_fixed_split_manifest,
    make_fold_split,
    save_split_summary,
)
from .losses import MaskedDiceBCELoss, VesselPriorPyramidLoss
from .logging_utils import MetricLogger, count_parameters, format_seconds, now
from .metrics import dice_by_class, format_class_metrics
from .models import MODEL_VARIANTS, build_model
from .runtime import apply_torch_runtime_settings, describe_torch_device, get_torch_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train LVT segmentation models with partial-label masking."
    )
    parser.add_argument(
        "--config",
        default="configs/lvt_swinunetr_vsp_confirmation_200x150.yaml",
        help="Path to YAML config.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="CUDA device index, e.g. 1 for the second GPU.",
    )
    parser.add_argument("--variant", choices=MODEL_VARIANTS, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--val-interval", type=int, default=None)
    parser.add_argument("--use-checkpoint", choices=["true", "false"], default=None)
    parser.add_argument("--samples-per-volume", type=int, default=None)
    parser.add_argument("--patches-per-volume", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", default=None, help="Optional checkpoint path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = with_overrides(
        load_config(args.config),
        seed=args.seed,
        cuda_device=args.cuda_device,
        variant=args.variant,
        fold=args.fold,
        epochs=args.epochs,
        output_dir=args.output_dir,
        steps_per_epoch=args.steps_per_epoch,
        val_interval=args.val_interval,
        use_checkpoint=parse_optional_bool(args.use_checkpoint),
        samples_per_volume=args.samples_per_volume,
        patches_per_volume=args.patches_per_volume,
    )
    set_determinism(seed=int(config.get("seed", 2026)))
    apply_torch_runtime_settings(config)
    validate_roi_size(config["data"]["roi_size"])
    variant = config["model"]["variant"]
    fold = int(config["splits"].get("fold", 0))
    run_dir = Path(config["output_dir"]) / variant / split_run_name(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, run_dir / "config.yaml")
    split_start = now()
    print(f"Scanning datasets under: {Path(config['data_root']).resolve()}")
    train_samples, val_samples = build_split(config)
    print(f"Dataset scan and fold split finished in {format_seconds(now() - split_start)}.")
    save_split_summary(run_dir / "split_summary.json", train_samples, val_samples)
    print_split_summary(train_samples, val_samples)
    loader_start = now()
    cache_enabled = bool(config["data"].get("cache_dataset", False))
    cache_dir = config["data"].get("cache_dir", "cache/monai_persistent")
    print(
        f"Building MONAI datasets and DataLoaders (num_workers=0, cache_dataset={cache_enabled})."
    )
    if cache_enabled:
        print(f"Persistent cache directory: {Path(cache_dir).resolve()}")
    train_loader, val_loader = build_loaders(train_samples, val_samples, config)
    print(f"DataLoaders ready in {format_seconds(now() - loader_start)}.")
    device = get_torch_device(config)
    print(f"Using device: {describe_torch_device(device)}")
    model = build_model(config).to(device)
    total_params, trainable_params = count_parameters(model)
    print(f"Model variant: {variant}")
    print(f"Parameters: total={total_params:,}, trainable={trainable_params:,}")
    criterion = MaskedDiceBCELoss(**config["loss"])
    vessel_prior_criterion, vessel_prior_weight = build_vessel_prior_loss(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=build_lr_lambda(config))
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(config["train"].get("amp", True)) and device.type == "cuda"
    )
    start_epoch = 0
    best_metric = -1.0
    early_state = build_early_stop_state(config, best_metric)
    if args.resume:
        start_epoch, best_metric, early_state = load_checkpoint(
            args.resume, model, optimizer, scheduler, scaler, device, config
        )
    metric_logger = MetricLogger(
        run_dir / "metrics.csv", run_dir / "metrics.jsonl", append=start_epoch > 0
    )
    epochs = int(config["train"]["epochs"])
    experiment_start = now()
    for epoch in range(start_epoch, epochs):
        epoch_start = now()
        train_loss, train_time = train_one_epoch(
            model,
            train_loader,
            criterion,
            vessel_prior_criterion,
            vessel_prior_weight,
            optimizer,
            scaler,
            config,
            device,
            epoch,
        )
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        do_val = (epoch + 1) % int(config["train"].get("val_interval", 1)) == 0
        val_loss = float("nan")
        dice_values = torch.full((3,), float("nan"))
        mean_dice = float("nan")
        val_time = 0.0
        if do_val:
            val_loss, dice_values, mean_dice, val_time = validate(
                model, val_loader, criterion, config, device
            )
            metric_str = format_class_metrics(dice_values)
            print(
                f"Epoch {epoch + 1:04d}/{epochs} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | mean_dice={mean_dice:.4f} | {metric_str} | train_time={format_seconds(train_time)} | val_time={format_seconds(val_time)}"
            )
            checkpoint_improved = is_raw_improved(mean_dice, best_metric, config)
            early_improved = is_improved(
                mean_dice, float(early_state.get("best_metric", best_metric)), config
            )
            if early_improved:
                early_state["best_metric"] = mean_dice
                early_state["bad_checks"] = 0
            else:
                early_state["bad_checks"] += 1
            if checkpoint_improved:
                best_metric = mean_dice
                save_checkpoint(
                    run_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch + 1,
                    best_metric,
                    config,
                    early_state=early_state,
                )
                print(f"New best mean_dice={best_metric:.4f}; saved best.pt.")
            if not early_improved and early_state["enabled"]:
                print(
                    f"Early stop monitor did not improve by min_delta. bad_checks={early_state['bad_checks']}/{early_state['patience']}."
                )
        else:
            print(
                f"Epoch {epoch + 1:04d}/{epochs} | train_loss={train_loss:.5f} | train_time={format_seconds(train_time)}"
            )
        epoch_time = now() - epoch_start
        metric_logger.log(
            {
                "epoch": epoch + 1,
                "variant": variant,
                "fold": fold,
                "lr": lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "mean_dice": mean_dice,
                "dice_liver": dice_values[0],
                "dice_vessel": dice_values[1],
                "dice_tumor": dice_values[2],
                "best_mean_dice": best_metric,
                "early_stop_bad_checks": early_state["bad_checks"],
                "early_stop_patience": early_state["patience"],
                "train_time_sec": train_time,
                "val_time_sec": val_time,
                "epoch_time_sec": epoch_time,
                "elapsed_time_sec": now() - experiment_start,
            }
        )
        if bool(config["train"].get("save_last", True)):
            save_checkpoint(
                run_dir / "last.pt",
                model,
                optimizer,
                scheduler,
                scaler,
                epoch + 1,
                best_metric,
                config,
                early_state=early_state,
            )
        if early_state["enabled"] and early_state["bad_checks"] >= early_state["patience"]:
            print(
                f"Early stopping triggered at epoch {epoch + 1}. No {config['early_stop'].get('monitor', 'mean_dice')} improvement larger than {early_state['min_delta']} for {early_state['patience']} validation checks."
            )
            break
    print(
        f"Training finished in {format_seconds(now() - experiment_start)}. Best mean Dice: {best_metric:.4f}. Checkpoints and metrics saved in {run_dir.resolve()}."
    )


def build_split(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples = collect_samples(
        config["data_root"],
        exclude_lits_overlap_with_ircad=bool(
            config["splits"].get("exclude_lits_overlap_with_ircad", True)
        ),
    )
    strategy = str(config.get("splits", {}).get("strategy", "kfold")).lower()
    if strategy == "fixed_manifest":
        train, val, _ = load_fixed_split_manifest(config["splits"]["manifest"], samples)
        return (train, val)
    if strategy != "kfold":
        raise ValueError(f"Unsupported splits.strategy='{strategy}'.")
    return make_fold_split(
        samples,
        num_folds=int(config["splits"]["num_folds"]),
        fold=int(config["splits"]["fold"]),
        seed=int(config.get("seed", 2026)),
    )


def split_run_name(config: dict[str, Any]) -> str:
    split_cfg = config.get("splits", {})
    strategy = str(split_cfg.get("strategy", "kfold")).lower()
    if strategy == "fixed_manifest":
        run_name = str(split_cfg.get("run_name", "holdout")).strip()
        if not run_name or any((character in run_name for character in '<>:"/\\|?*')):
            raise ValueError(f"Invalid splits.run_name='{run_name}'.")
        return run_name
    if strategy == "kfold":
        return f"fold_{int(split_cfg['fold'])}"
    raise ValueError(f"Unsupported splits.strategy='{strategy}'.")


def parse_optional_bool(value: str | None) -> bool | None:
    if value is None:
        return None
    return value.lower() == "true"


def print_split_summary(
    train_samples: list[dict[str, Any]], val_samples: list[dict[str, Any]]
) -> None:

    def counts(samples: list[dict[str, Any]]) -> dict[str, int]:
        result: dict[str, int] = {}
        for sample in samples:
            result[sample["source"]] = result.get(sample["source"], 0) + 1
        return result

    print(f"Train samples: {len(train_samples)} {counts(train_samples)}")
    print(f"Val samples:   {len(val_samples)} {counts(val_samples)}")


def build_lr_lambda(config: dict[str, Any]):
    epochs = max(int(config["train"]["epochs"]), 1)
    warmup = max(int(config["train"].get("warmup_epochs", 0)), 0)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_early_stop_state(config: dict[str, Any], best_metric: float) -> dict[str, Any]:
    cfg = config.get("early_stop", {})
    enabled = bool(cfg.get("enabled", False))
    patience = int(cfg.get("patience", 0))
    if enabled and patience <= 0:
        raise ValueError("early_stop.patience must be positive when early stopping is enabled.")
    return {
        "enabled": enabled,
        "monitor": cfg.get("monitor", "mean_dice"),
        "mode": cfg.get("mode", "max"),
        "patience": patience,
        "min_delta": float(cfg.get("min_delta", 0.0)),
        "bad_checks": 0,
        "best_metric": best_metric,
    }


def is_improved(current: float, best: float, config: dict[str, Any]) -> bool:
    cfg = config.get("early_stop", {})
    mode = cfg.get("mode", "max")
    min_delta = float(cfg.get("min_delta", 0.0))
    if mode == "max":
        return current > best + min_delta
    if mode == "min":
        return current < best - min_delta
    raise ValueError(f"Unsupported early_stop.mode='{mode}'.")


def is_raw_improved(current: float, best: float, config: dict[str, Any]) -> bool:
    mode = config.get("early_stop", {}).get("mode", "max")
    if mode == "max":
        return current > best
    if mode == "min":
        return current < best
    raise ValueError(f"Unsupported early_stop.mode='{mode}'.")


def move_batch(
    batch: dict[str, Any], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    image = batch["image"].to(device=device, dtype=torch.float32)
    label = batch["label"].to(device=device, dtype=torch.float32)
    class_weights = batch["class_weights"].to(device=device, dtype=torch.float32)
    assert_batch_shapes(image, label, class_weights)
    return (image, label, class_weights)


def assert_batch_shapes(
    image: torch.Tensor, label: torch.Tensor, class_weights: torch.Tensor
) -> None:
    if image.ndim != 5 or image.shape[1] != 1:
        raise ValueError(f"Expected image shape [B, 1, D, H, W], got {tuple(image.shape)}.")
    if label.ndim != 5 or label.shape[1] != 3:
        raise ValueError(f"Expected label shape [B, 3, D, H, W], got {tuple(label.shape)}.")
    if image.shape[0] != label.shape[0] or image.shape[2:] != label.shape[2:]:
        raise ValueError(
            f"Image/label batch or spatial mismatch: {tuple(image.shape)} vs {tuple(label.shape)}."
        )
    if class_weights.shape != (image.shape[0], 3):
        raise ValueError(f"Expected class_weights shape [B, 3], got {tuple(class_weights.shape)}.")


def assert_logits_shape(logits: torch.Tensor, label: torch.Tensor) -> None:
    if logits.shape != label.shape:
        raise ValueError(f"Expected logits shape {tuple(label.shape)}, got {tuple(logits.shape)}.")


def primary_logits(outputs: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "logits" not in outputs:
            raise ValueError(f"Model output dict must contain 'logits', got {sorted(outputs)}.")
        return outputs["logits"]
    return outputs


def build_vessel_prior_loss(config: dict[str, Any]) -> tuple[VesselPriorPyramidLoss | None, float]:
    variant = str(config.get("model", {}).get("variant", "")).lower()
    cfg = config.get("vessel_prior_aux", {})
    enabled = bool(cfg.get("enabled", False))
    weight = float(cfg.get("weight", 0.0))
    variants = {str(v).lower() for v in cfg.get("variants", ("vasr_vsp",))}
    if not enabled or weight <= 0.0 or variant not in variants:
        return (None, 0.0)
    return (
        VesselPriorPyramidLoss(
            bce_weight=float(cfg.get("bce_weight", 0.5)),
            dice_weight=float(cfg.get("dice_weight", 1.0)),
        ),
        weight,
    )


def segmentation_loss(
    outputs: torch.Tensor | dict[str, torch.Tensor],
    label: torch.Tensor,
    class_weights: torch.Tensor,
    criterion: MaskedDiceBCELoss,
    vessel_prior_criterion: VesselPriorPyramidLoss | None = None,
    vessel_prior_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = primary_logits(outputs)
    assert_logits_shape(logits, label)
    loss = criterion(logits, label, class_weights)
    if (
        vessel_prior_criterion is not None
        and vessel_prior_weight > 0.0
        and isinstance(outputs, dict)
        and ("vessel_prior_logits" in outputs)
    ):
        loss = loss + vessel_prior_weight * vessel_prior_criterion(
            outputs["vessel_prior_logits"], label, class_weights
        )
    return (loss, logits)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion: MaskedDiceBCELoss,
    vessel_prior_criterion: VesselPriorPyramidLoss | None,
    vessel_prior_weight: float,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    model.train()
    start = now()
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
    steps_per_epoch = int(config["train"].get("steps_per_epoch", 0))
    total_steps = steps_per_epoch if steps_per_epoch > 0 else len(loader)
    data_iter = itertools.cycle(loader) if steps_per_epoch > 0 else iter(loader)
    amp_enabled = bool(config["train"].get("amp", True)) and device.type == "cuda"
    grad_clip = float(config["train"].get("grad_clip_norm", 0.0))
    running_loss = 0.0
    progress = tqdm(
        range(total_steps), desc=f"train epoch {epoch + 1}", leave=False, dynamic_ncols=True
    )
    for _ in progress:
        batch = next(data_iter)
        image, label, class_weights = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(image)
            loss, _ = segmentation_loss(
                outputs,
                label,
                class_weights,
                criterion,
                vessel_prior_criterion,
                vessel_prior_weight,
            )
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running_loss += float(loss.detach().cpu())
        progress.set_postfix(
            loss=f"{running_loss / max(progress.n + 1, 1):.5f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )
    return (running_loss / max(total_steps, 1), now() - start)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    criterion: MaskedDiceBCELoss,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[float, torch.Tensor, float, float]:
    model.eval()
    start = now()
    roi_size = tuple((int(x) for x in config["data"]["roi_size"]))
    sw_batch_size = int(config["infer"].get("sw_batch_size", 1))
    overlap = float(config["infer"].get("overlap", 0.5))
    threshold = float(config["infer"].get("threshold", 0.5))
    dice_sum = torch.zeros(3, device=device)
    dice_count = torch.zeros(3, device=device)
    loss_sum = 0.0
    n = 0
    progress = tqdm(loader, desc="validating", leave=False, dynamic_ncols=True)
    for batch in progress:
        image, label, class_weights = move_batch(batch, device)
        logits = sliding_window_inference(
            image, roi_size=roi_size, sw_batch_size=sw_batch_size, predictor=model, overlap=overlap
        )
        logits = primary_logits(logits)
        assert_logits_shape(logits, label)
        loss = criterion(logits, label, class_weights)
        per_class_sum, per_class_count = dice_by_class(
            logits, label, class_weights, threshold=threshold
        )
        dice_sum += per_class_sum
        dice_count += per_class_count
        loss_sum += float(loss.detach().cpu())
        n += 1
        dice_values = dice_sum / dice_count.clamp_min(1.0)
        supervised = dice_count > 0
        mean_dice = (
            float(dice_values[supervised].mean().detach().cpu()) if supervised.any() else 0.0
        )
        progress.set_postfix(loss=f"{loss_sum / max(n, 1):.5f}", mean_dice=f"{mean_dice:.4f}")
    dice_values = dice_sum / dice_count.clamp_min(1.0)
    supervised = dice_count > 0
    mean_dice = float(dice_values[supervised].mean().detach().cpu()) if supervised.any() else 0.0
    return (loss_sum / max(n, 1), dice_values.detach().cpu(), mean_dice, now() - start)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    early_state: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "early_stop": early_state,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    config: dict[str, Any],
) -> tuple[int, float, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    best_metric = float(checkpoint.get("best_metric", -1.0))
    early_state = checkpoint.get("early_stop") or build_early_stop_state(config, best_metric)
    return (int(checkpoint["epoch"]), best_metric, early_state)


if __name__ == "__main__":
    main()
