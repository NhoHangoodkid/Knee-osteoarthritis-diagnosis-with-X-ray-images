"""Export and verify the trained classifier, segmentation, and reconstruction models."""

import argparse
from pathlib import Path

import torch

from .config.settings import BackendSettings
from .exporters import (
    export_classifier,
    export_reconstruction,
    export_segmentation,
)


def parse_args():
    """Parse export directory and configuration options."""
    parser = argparse.ArgumentParser(
        description="Export trained project models to ONNX for backend inference."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent / "config" / "backend_config.yml",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main():
    """Export all model artifacts once; the API never exports during startup."""
    args = parse_args()
    torch.manual_seed(42)
    settings = BackendSettings.load(args.config)
    output_dir = args.output_dir or settings.onnx_model_dir
    if not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check every checkpoint first so an incomplete setup does not produce partial exports.
    for checkpoint in (
        settings.classifier_checkpoint,
        settings.segmentation_checkpoint,
        settings.reconstruction_checkpoint,
    ):
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")

    print("Exporting static batch-2 models on CPU; this is a one-time operation.")
    export_classifier(settings, output_dir)
    export_segmentation(settings, output_dir)
    export_reconstruction(settings, output_dir)
    print(f"ONNX exports are ready in: {output_dir}")


if __name__ == "__main__":
    main()
