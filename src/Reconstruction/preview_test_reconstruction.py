"""Save side-by-side original and reconstructed samples from the test split."""

from argparse import ArgumentParser
from pathlib import Path
import random

import cv2
import numpy as np
import torch

if __package__:
    from .train_reconstruction import UNetGenerator, XrayDataset, resolve_path
else:
    from train_reconstruction import UNetGenerator, XrayDataset, resolve_path


def parse_args():
    """Parse preview selection and output options."""
    parser = ArgumentParser(
        description="Preview original and reconstructed X-rays from the test split."
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_comparison(original, reconstructed):
    """Create original, reconstruction, and color-coded overlay panels."""
    image_height, image_width = original.shape
    header_height = 32
    overlay = np.stack(
        (reconstructed, reconstructed, original),
        axis=2,
    )
    panels = (
        cv2.cvtColor(original, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(reconstructed, cv2.COLOR_GRAY2BGR),
        overlay,
    )
    labels = (
        "Original",
        "Reconstruction",
        "Overlay: orig red, recon cyan",
    )
    comparison = np.full(
        (image_height + header_height, image_width * len(panels), 3),
        255,
        dtype=np.uint8,
    )
    for index, (panel, label) in enumerate(zip(panels, labels)):
        x_offset = index * image_width
        comparison[header_height:, x_offset:x_offset + image_width] = panel
        cv2.putText(
            comparison,
            label,
            (x_offset + 4, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38 if index == 2 else 0.6,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return comparison


def main():
    """Reconstruct a deterministic sample of test images and save comparisons."""
    args = parse_args()
    if args.count <= 0:
        raise ValueError("--count must be a positive integer.")

    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = (
            Path(__file__).resolve().parent
            / "runs"
            / "unet_reconstruction_224"
            / "best.pt"
        )
    elif not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    if checkpoint.get("model") != "unet_reconstruction":
        raise ValueError(f"Not a U-Net reconstruction checkpoint: {checkpoint_path}")
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint does not contain a valid training config.")

    dataset = XrayDataset(
        "test",
        resolve_path(str(config["data_dir"])),
        int(config["image_size"]),
    )
    checkpoint_mask_source = checkpoint.get("mask_source", "estimated_from_pairs")
    data_mask_source = (
        "saved_masks" if dataset.uses_saved_masks else "estimated_from_pairs"
    )
    if checkpoint_mask_source != data_mask_source:
        raise ValueError(
            f"Checkpoint expects {checkpoint_mask_source} but test data uses "
            f"{data_mask_source}; preview with matching preprocessing."
        )
    if args.count > len(dataset):
        raise ValueError(
            f"Requested {args.count} previews, but the test split has {len(dataset)} images."
        )

    generator = UNetGenerator(int(config.get("base_channels", 32))).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = checkpoint_path.parent / "test_previews"
    elif not output_dir.is_absolute():
        output_dir = Path.cwd() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_indices = random.Random(args.seed).sample(range(len(dataset)), args.count)
    for index in sample_indices:
        masked, mask, original = dataset[index]
        with torch.inference_mode():
            reconstructed = generator(
                masked.unsqueeze(0).to(device),
                mask.unsqueeze(0).to(device),
            )[0, 0]

        original_image = (
            (original[0].cpu().numpy() + 1.0) * 127.5
        ).clip(0, 255).astype(np.uint8)
        reconstructed_image = (
            (reconstructed.cpu().numpy() + 1.0) * 127.5
        ).clip(0, 255).astype(np.uint8)
        image_name = Path(dataset.image_names[index]).stem
        output_path = output_dir / f"{image_name}_comparison.png"
        if not cv2.imwrite(
            str(output_path),
            make_comparison(original_image, reconstructed_image),
        ):
            raise OSError(f"Could not write preview image: {output_path}")
        print(output_path)


if __name__ == "__main__":
    main()
