"""Evaluate a trained U-Net reconstruction checkpoint on the test split."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__:
    from .train_reconstruction import UNetGenerator, XrayDataset, config_path, load_config, resolve_path
else:
    from train_reconstruction import UNetGenerator, XrayDataset, config_path, load_config, resolve_path


def create_metric_totals():
    """Create sums used to aggregate pixel metrics across the full split."""
    return {
        "absolute_error": 0.0,
        "squared_error": 0.0,
        "roi_error": 0.0,
        "context_error": 0.0,
        "roi_weight": 0.0,
        "context_weight": 0.0,
        "outside_error": 0.0,
        "outside_pixels": 0,
        "pixel_count": 0,
    }


def accumulate_metrics(totals, prediction, target, mask):
    """Accumulate whole-image, soft-ROI, and strictly unmasked errors."""
    absolute_error = torch.abs(prediction - target)
    context_mask = 1.0 - mask
    outside_mask = mask == 0
    totals["absolute_error"] += absolute_error.sum().item()
    totals["squared_error"] += F.mse_loss(prediction, target, reduction = "sum").item()
    totals["roi_error"] += (absolute_error * mask).sum().item()
    totals["context_error"] += (absolute_error * context_mask).sum().item()
    totals["roi_weight"] += mask.sum().item()
    totals["context_weight"] += context_mask.sum().item()
    totals["outside_error"] += absolute_error[outside_mask].sum().item()
    totals["outside_pixels"] += int(outside_mask.sum().item())
    totals["pixel_count"] += target.numel()


def summarize_metrics(totals):
    """Convert accumulated errors into normalized image metrics."""
    if totals["pixel_count"] == 0 or totals["outside_pixels"] == 0:
        raise ValueError("The test split contains no pixels.")
    if totals["roi_weight"] == 0 or totals["context_weight"] == 0:
        raise ValueError("Test masks must contain ROI, soft context, and unmasked pixels.")

    pixel_count = totals["pixel_count"]
    mse = totals["squared_error"] / pixel_count
    return {
        "mae": totals["absolute_error"] / pixel_count,
        "mse": mse,
        "psnr_db": float(10 * np.log10(4.0 / max(mse, 1e-12))),
        "roi_mae": totals["roi_error"] / totals["roi_weight"],
        "context_mae": totals["context_error"] / totals["context_weight"],
        "unmasked_mae": totals["outside_error"] / totals["outside_pixels"],
    }


def parse_args():
    """Read checkpoint and report output options."""
    parser = ArgumentParser(description = "Evaluate the U-Net reconstruction model on test data.")
    parser.add_argument("--checkpoint", type = Path, default = None)
    parser.add_argument("--output-dir", type = Path, default = None)
    return parser


def main():
    """Evaluate the selected best checkpoint without training or model selection."""
    args = parse_args().parse_args()
    default_config = load_config(config_path)
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = resolve_path(str(default_config["output_dir"])) / "best.pt"
    elif not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location = device, weights_only = True)
    if checkpoint.get("model") != "unet_reconstruction":
        raise ValueError(f"Not a U-Net reconstruction checkpoint: {checkpoint_path}")
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint does not contain a valid training config.")

    generator = UNetGenerator(int(config.get("base_channels", 32))).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    data_dir = resolve_path(str(config["data_dir"]))
    dataset = XrayDataset("test", data_dir, int(config["image_size"]))
    checkpoint_mask_source = checkpoint.get("mask_source", "estimated_from_pairs")
    data_mask_source = (
        "saved_masks" if dataset.uses_saved_masks else "estimated_from_pairs"
    )
    if checkpoint_mask_source != data_mask_source:
        raise ValueError(
            f"Checkpoint expects {checkpoint_mask_source} but test data uses "
            f"{data_mask_source}; evaluate with matching preprocessing."
        )
    loader = DataLoader(
        dataset,
        batch_size = int(config.get("batch_size", 4)),
        shuffle = False,
        num_workers = int(config.get("workers", 0)),
        pin_memory = device.type == "cuda",
    )
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = checkpoint_path.parent / "test_evaluation"
    elif not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents = True, exist_ok = True)

    baseline_totals = create_metric_totals()
    reconstruction_totals = create_metric_totals()
    exact_preserved_pixels = 0
    total_mask_weight = 0.0
    total_pixels = 0

    with torch.inference_mode():
        for masked, mask, original in loader:
            masked = masked.to(device, non_blocking = True)
            mask = mask.to(device, non_blocking = True)
            original = original.to(device, non_blocking = True)
            generated = generator(masked, mask)

            accumulate_metrics(baseline_totals, masked, original, mask)
            accumulate_metrics(reconstruction_totals, generated, original, mask)
            outside_mask = mask == 0
            exact_preserved_pixels += torch.eq(generated[outside_mask], masked[outside_mask]).sum().item()
            total_mask_weight += mask.sum().item()
            total_pixels += original.numel()

    baseline_metrics = summarize_metrics(baseline_totals)
    reconstruction_metrics = summarize_metrics(reconstruction_totals)
    preservation_rate = exact_preserved_pixels / reconstruction_totals["outside_pixels"]
    mask_coverage = total_mask_weight / total_pixels
    mask_source = "saved masks" if dataset.uses_saved_masks else "estimated from paired images"
    validation_metrics = checkpoint.get("val_metrics")
    if not isinstance(validation_metrics, dict):
        validation_metrics = {}
    best_validation_roi_mae = float(
        checkpoint.get(
            "best_roi_mae",
            validation_metrics.get("roi_mae", checkpoint["best_mae"]),
        )
    )

    report = {
        "split": "test",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_mae": float(checkpoint["best_mae"]),
        "best_validation_roi_mae": best_validation_roi_mae,
        "device": str(device),
        "images": len(dataset),
        "image_size": int(config["image_size"]),
        "roi_mask_source": mask_source,
        "soft_mask_coverage": mask_coverage,
        "unmasked_exact_preservation": preservation_rate,
        "metric_range": "images normalized to [-1, 1]",
        "masked_input_baseline": baseline_metrics,
        "reconstruction": reconstruction_metrics,
    }

    report_path = output_dir / "test_metrics.json"
    with report_path.open("w", encoding = "utf-8") as file:
        json.dump(report, file, indent = 2)

    print(f"Checkpoint: {checkpoint_path} (epoch {report['checkpoint_epoch']})")
    print(f"Best validation ROI MAE: {best_validation_roi_mae:.6f}")
    print(f"Test images: {len(dataset)} | device: {device} | ROI masks: {mask_source}")
    print(f"Soft-mask coverage: {mask_coverage:.2%}")
    print(f"Exact copy outside mask: {preservation_rate:.2%}")
    print("Metrics are normalized to [-1, 1].")
    for name, metrics in (
        ("Masked input", baseline_metrics),
        ("Reconstruction", reconstruction_metrics),
    ):
        print(
            f"{name}: MAE={metrics['mae']:.6f} ROI MAE={metrics['roi_mae']:.6f} "
            f"Context MAE={metrics['context_mae']:.6f} "
            f"Unmasked MAE={metrics['unmasked_mae']:.6f} "
            f"MSE={metrics['mse']:.6f} PSNR={metrics['psnr_db']:.2f} dB"
        )
    print(f"Saved test metrics: {report_path}")


if __name__ == "__main__":
    main()
