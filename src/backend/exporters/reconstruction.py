"""ONNX export for the reconstruction U-Net."""

import torch

from src.Reconstruction.train_reconstruction import UNetGenerator

from .common import verify_torch_export


def export_reconstruction(settings, output_dir):
    """Export the U-Net generator using the fixed 224-pixel bilateral input shape."""
    checkpoint = torch.load(
        settings.reconstruction_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    if checkpoint.get("model") != "unet_reconstruction":
        raise ValueError(f"Not a U-Net reconstruction checkpoint: {settings.reconstruction_checkpoint}")
    model_config = checkpoint.get("config")
    if not isinstance(model_config, dict):
        raise ValueError("Reconstruction checkpoint has no valid model configuration.")

    mask_source = checkpoint.get("mask_source", "estimated_from_pairs")
    if mask_source not in {"saved_masks", "estimated_from_pairs"}:
        raise ValueError(f"Unsupported reconstruction mask source: {mask_source}")
    image_size = int(model_config["image_size"])
    model = UNetGenerator(int(model_config.get("base_channels", 32)))
    model.load_state_dict(checkpoint["generator"])
    output_path = output_dir / "reconstruction.onnx"
    # Keep both the masked image and ROI mask in the export so runtime inputs match training.
    verify_torch_export(
        model,
        (
            torch.rand(2, 1, image_size, image_size) * 2.0 - 1.0,
            torch.rand(2, 1, image_size, image_size),
        ),
        input_names=["masked_image", "roi_mask"],
        output_name="reconstructed_image",
        output_path=output_path,
        metadata={
            "reconstruction_metadata": {
                "mask_source": mask_source,
                "image_size": image_size,
            }
        },
    )
    return output_path
