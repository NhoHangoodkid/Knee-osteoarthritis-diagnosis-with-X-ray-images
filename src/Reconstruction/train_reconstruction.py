"""Train a U-Net to restore masked knee X-ray images."""
from argparse import ArgumentParser
from pathlib import Path
import time
import warnings

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.amp.autocast_mode import autocast
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader, Dataset


config_path = Path(__file__).resolve().with_name("train_reconstruction.yml")
root_dir = Path(__file__).resolve().parent


class XrayDataset(Dataset):
    """Load masked images, soft ROI masks, and their original targets."""

    def __init__(self, split: str, data_dir: Path, image_size: int = 224):
        """Set up image paths for one dataset split."""
        self.masked_dir = data_dir / split / "masked"
        self.mask_dir = data_dir / split / "mask"
        self.original_dir = data_dir / split / "original"
        self.image_size = image_size

        if not self.masked_dir.is_dir() or not self.original_dir.is_dir():
            raise FileNotFoundError(f"Missing GAN data folders: {self.masked_dir} or {self.original_dir}")

        # Match by filename so every input has the correct original target.
        masked_names = {path.name for path in self.masked_dir.glob("*.png")}
        original_names = {path.name for path in self.original_dir.glob("*.png")}
        missing_original = sorted(masked_names - original_names)
        missing_masked = sorted(original_names - masked_names)
        if missing_original or missing_masked:
            raise ValueError(
                "Masked/original filenames do not match exactly "
                f"(missing originals: {len(missing_original)}, "
                f"missing masked: {len(missing_masked)})."
            )
        mask_names = (
            {path.name for path in self.mask_dir.glob("*.png")}
            if self.mask_dir.is_dir()
            else set()
        )
        if mask_names and mask_names != masked_names:
            raise ValueError(
                "ROI mask filenames do not match masked/original filenames "
                f"(missing masks: {len(masked_names - mask_names)}, "
                f"unexpected masks: {len(mask_names - masked_names)})."
            )
        self.uses_saved_masks = mask_names == masked_names
        if not self.uses_saved_masks:
            warnings.warn(
                f"No complete ROI masks found for split '{split}'; estimating masks "
                "from masked/original pairs. Re-run data_reconstruction.py to save "
                "exact masks.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.image_names = sorted(masked_names)
        if not self.image_names:
            raise ValueError(f"No PNG image pairs found for split '{split}'.")

    def __len__(self):
        """Return the number of image pairs."""
        return len(self.image_names)

    def load_image(self, path: Path):
        """Read and normalize a grayscale image."""
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        if image.shape != (self.image_size, self.image_size):
            image = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation = cv2.INTER_AREA
            )
        image = image.astype(np.float32)
        # The model uses [-1, 1] instead of [0, 255].
        tensor = torch.from_numpy(image).unsqueeze(0)
        return tensor / 127.5 - 1.0

    def load_mask(self, path: Path):
        """Read a soft ROI mask and normalize it to [0, 1]."""
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot read ROI mask: {path}")
        if mask.shape != (self.image_size, self.image_size):
            mask = cv2.resize(
                mask,
                (self.image_size, self.image_size),
                interpolation = cv2.INTER_AREA,
            )
        return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0) / 255.0

    def __getitem__(self, index: int):
        """Return a masked image, its ROI mask, and original target."""
        image_name = self.image_names[index]
        masked = self.load_image(self.masked_dir / image_name)
        original = self.load_image(self.original_dir / image_name)
        if self.uses_saved_masks:
            mask = self.load_mask(self.mask_dir / image_name)
        else:
            # White pixels hide the blend strength, so legacy datasets cannot recover it.
            remaining = 1.0 - original
            mask = torch.where(
                remaining > 1e-6,
                ((masked - original) / remaining.clamp_min(1e-6)),
                torch.zeros_like(original),
            ).clamp_(0.0, 1.0)
        return masked, mask, original


class ResidualBlock(nn.Module):
    """Keep image features while refining them with two convolutions."""

    def __init__(self, in_channels, out_channels):
        """Create two feature-refinement layers."""
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, bias = False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace = True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_channels, out_channels, kernel_size = 3, bias = False),
            nn.InstanceNorm2d(out_channels),
        )

    def forward(self, x):
        """Add refined features to the input."""
        return x + self.block(x)


class ConvBlock(nn.Module):
    """Refine features after combining encoder and decoder outputs."""

    def __init__(self, in_channels: int, out_channels: int):
        """Create two convolutional feature-refinement layers."""
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace = True),
            nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1, bias = False),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(inplace = True),
        )

    def forward(self, x):
        """Refine a concatenated skip connection."""
        return self.block(x)


class DownBlock(nn.Module):
    """Reduce spatial size while increasing feature channels."""

    def __init__(self, in_channels: int, out_channels: int):
        """Create one encoder downsampling stage."""
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size = 4, stride = 2, padding = 1, bias = False),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace = True),
        )

    def forward(self, x):
        """Encode features at half the spatial resolution."""
        return self.model(x)


class UNetGenerator(nn.Module):
    """U-Net generator conditioned on the masked image and its ROI mask."""

    def __init__(self, base_channels: int = 32):
        """Build a U-Net with residual refinement at its bottleneck."""
        super().__init__()
        c = base_channels
        self.encoder1 = ConvBlock(2, c)
        self.encoder2 = nn.Sequential(DownBlock(c, c * 2), ConvBlock(c * 2, c * 2))
        self.encoder3 = nn.Sequential(DownBlock(c * 2, c * 4), ConvBlock(c * 4, c * 4))
        self.encoder4 = nn.Sequential(DownBlock(c * 4, c * 8), ConvBlock(c * 8, c * 8))
        self.bottleneck = nn.Sequential(
            DownBlock(c * 8, c * 8),
            ResidualBlock(c * 8, c * 8),
        )

        self.up4 = nn.Conv2d(c * 8, c * 8, kernel_size = 3, padding = 1, bias = False)
        self.decoder4 = ConvBlock(c * 16, c * 8)
        self.up3 = nn.Conv2d(c * 8, c * 4, kernel_size = 3, padding = 1, bias = False)
        self.decoder3 = ConvBlock(c * 8, c * 4)
        self.up2 = nn.Conv2d(c * 4, c * 2, kernel_size = 3, padding = 1, bias = False)
        self.decoder2 = ConvBlock(c * 4, c * 2)
        self.up1 = nn.Conv2d(c * 2, c, kernel_size = 3, padding = 1, bias = False)
        self.decoder1 = ConvBlock(c * 2, c)
        self.output = nn.Sequential(nn.Conv2d(c, 1, kernel_size = 1), nn.Tanh())

    def upsample(self, x, skip, layer):
        """Resize decoder features to the matching encoder dimensions."""
        x = F.interpolate(x, size = skip.shape[-2:], mode = "bilinear", align_corners = False)
        return layer(x)

    def forward(self, masked, mask):
        """Generate a restored image using image and ROI skip connections."""
        if masked.shape[0] != mask.shape[0] or masked.shape[-2:] != mask.shape[-2:]:
            raise ValueError("Masked images and ROI masks must have matching batch and spatial dimensions.")
        x = torch.cat([masked, mask], dim = 1)
        encoder1 = self.encoder1(x)
        encoder2 = self.encoder2(encoder1)
        encoder3 = self.encoder3(encoder2)
        encoder4 = self.encoder4(encoder3)
        x = self.bottleneck(encoder4)

        # Skip connections retain fine image details while the bottleneck adds context.
        x = self.decoder4(torch.cat([self.upsample(x, encoder4, self.up4), encoder4], dim = 1))
        x = self.decoder3(torch.cat([self.upsample(x, encoder3, self.up3), encoder3], dim = 1))
        x = self.decoder2(torch.cat([self.upsample(x, encoder2, self.up2), encoder2], dim = 1))
        x = self.decoder1(torch.cat([self.upsample(x, encoder1, self.up1), encoder1], dim = 1))
        generated = self.output(x)
        # Any nonzero soft-mask pixel belongs to the repair region; preserve all others exactly.
        return torch.where(mask > 0, generated, masked)


def load_config(config_path) -> dict:
    """Load and check the training configuration."""
    with config_path.open("r", encoding = "utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML object.")
    required = {
        "data_dir", "output_dir", "epochs", "batch_size", "lr",
        "image_size", "seed", "patience", "roi_loss_weight",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"Missing training config keys: {missing}")
    roi_loss_weight = float(config["roi_loss_weight"])
    if not np.isfinite(roi_loss_weight) or roi_loss_weight < 1.0:
        raise ValueError("roi_loss_weight must be a finite value of at least 1.")
    return config


def resolve_path(value):
    """Resolve a data or output path relative to this script."""
    path = Path(str(value))
    return path if path.is_absolute() else root_dir / path


def weights_init(module: nn.Module):
    """Initialize convolution and normalization layers."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


@torch.no_grad()
def save_examples(masked, generated, original, output_path):
    """Save masked, generated, and original images in rows."""
    count = min(masked.shape[0], 4)
    rows = []
    for index in range(count):
        row = torch.cat([
            (masked[index] + 1.0) * 0.5,
            (generated[index] + 1.0) * 0.5,
            (original[index] + 1.0) * 0.5,
        ], dim = 2)
        rows.append(row)
    grid = torch.cat(rows, dim = 1).clamp(0, 1).mul(255).byte().squeeze(0).cpu().numpy()
    cv2.imwrite(str(output_path), grid)


@torch.no_grad()
def validate(generator: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Measure overall and ROI/context reconstruction errors."""
    generator.eval()
    absolute_error_sum = squared_error_sum = 0.0
    roi_error_sum = context_error_sum = 0.0
    pixel_count = roi_weight = context_weight = 0.0
    batches = 0
    for masked, mask, original in loader:
        masked = masked.to(device)
        mask = mask.to(device)
        original = original.to(device)
        generated = generator(masked, mask)
        absolute_error = torch.abs(generated - original)
        context_mask = 1.0 - mask
        absolute_error_sum += absolute_error.sum().item()
        squared_error_sum += F.mse_loss(generated, original, reduction = "sum").item()
        roi_error_sum += (absolute_error * mask).sum().item()
        context_error_sum += (absolute_error * context_mask).sum().item()
        pixel_count += original.numel()
        roi_weight += mask.sum().item()
        context_weight += context_mask.sum().item()
        batches += 1
    if batches == 0:
        raise ValueError("Validation loader is empty.")
    if roi_weight == 0 or context_weight == 0:
        raise ValueError("Validation masks must contain both ROI and unmasked context pixels.")
    mae = absolute_error_sum / pixel_count
    mse = squared_error_sum / pixel_count
    # Images are normalized to [-1, 1], so the maximum pixel range is 2.
    return {
        "mae": mae,
        "mse": mse,
        "roi_mae": roi_error_sum / roi_weight,
        "context_mae": context_error_sum / context_weight,
        "psnr": float(10 * np.log10(4.0 / max(mse, 1e-12))),
    }


def roi_gradient_loss(generated: torch.Tensor, original: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compare image gradients where the ROI mask indicates reconstruction."""
    horizontal_error = torch.abs(
        (generated[:, :, :, 1:] - generated[:, :, :, :-1])
        - (original[:, :, :, 1:] - original[:, :, :, :-1])
    )
    vertical_error = torch.abs(
        (generated[:, :, 1:, :] - generated[:, :, :-1, :])
        - (original[:, :, 1:, :] - original[:, :, :-1, :])
    )
    horizontal_weight = torch.maximum(mask[:, :, :, 1:], mask[:, :, :, :-1])
    vertical_weight = torch.maximum(mask[:, :, 1:, :], mask[:, :, :-1, :])
    total_weight = horizontal_weight.sum() + vertical_weight.sum()
    weighted_error = (
        (horizontal_error * horizontal_weight).sum()
        + (vertical_error * vertical_weight).sum()
    )
    return weighted_error / total_weight.clamp_min(1.0)


def train(config: dict, resume: Path | None = None) -> None:
    """Train the U-Net reconstruction model and save its best/latest checkpoints."""
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {resume}. Start without --resume for a new run, "
            "or pass the path to an existing checkpoint."
        )

    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = resolve_path(str(config["data_dir"]))
    output_dir = resolve_path(str(config["output_dir"]))
    output_dir.mkdir(parents = True, exist_ok = True)
    image_size = int(config["image_size"])
    train_dataset = XrayDataset("train", data_dir, image_size)
    val_dataset = XrayDataset("val", data_dir, image_size)
    if train_dataset.uses_saved_masks != val_dataset.uses_saved_masks:
        raise ValueError("Train and validation splits must use the same ROI mask source.")
    batch_size = int(config["batch_size"])
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True, num_workers = int(config.get("workers", 0)), pin_memory = device.type == "cuda")
    val_loader = DataLoader(val_dataset, batch_size = batch_size, shuffle = False, num_workers = int(config.get("workers", 0)), pin_memory = device.type == "cuda")

    base_channels = int(config.get("base_channels", 32))
    generator = UNetGenerator(base_channels).to(device)
    generator.apply(weights_init)

    roi_loss_weight = float(config["roi_loss_weight"])
    roi_gradient_weight = float(config.get("roi_gradient_weight", 0.2))
    if not np.isfinite(roi_gradient_weight) or roi_gradient_weight < 0:
        raise ValueError("roi_gradient_weight must be a finite non-negative value.")
    optimizer = torch.optim.Adam(generator.parameters(), lr = float(config["lr"]), betas = (0.5, 0.999))
    scaler = GradScaler(enabled = device.type == "cuda")

    start_epoch = 1
    best_mae = float("inf")
    best_roi_mae = float("inf")
    epochs_without_improvement = 0
    if resume is not None:
        checkpoint = torch.load(resume, map_location = device)
        if checkpoint.get("model") != "unet_reconstruction":
            raise ValueError(
                "This checkpoint is not a U-Net reconstruction checkpoint and cannot be resumed. "
                "Start a new run or pass a compatible checkpoint."
            )
        current_mask_source = (
            "saved_masks" if train_dataset.uses_saved_masks else "estimated_from_pairs"
        )
        checkpoint_mask_source = checkpoint.get("mask_source", "estimated_from_pairs")
        if checkpoint_mask_source != current_mask_source:
            raise ValueError(
                "Cannot resume with a different ROI mask source. Start a new run "
                "after preparing the matching data."
            )
        generator.load_state_dict(checkpoint["generator"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_mae = float(checkpoint.get("best_mae", float("inf")))
        best_roi_mae = float(
            checkpoint.get(
                "best_roi_mae",
                checkpoint.get("val_metrics", {}).get("roi_mae", float("inf")),
            )
        )
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        print(f"Resumed from epoch {start_epoch - 1}: {resume}")

    parameter_count = sum(parameter.numel() for parameter in generator.parameters())
    train_mask_source = "saved masks" if train_dataset.uses_saved_masks else "estimated masks"
    val_mask_source = "saved masks" if val_dataset.uses_saved_masks else "estimated masks"
    print(
        "Training setup:\n"
        f"  Device: {device} | mixed precision: {'enabled' if device.type == 'cuda' else 'disabled'}\n"
        f"  Model: U-Net reconstruction | base channels: {base_channels} "
        f"| parameters: {parameter_count:,}\n"
        f"  Data: {data_dir}\n"
        f"  Pairs: train={len(train_dataset)} ({len(train_loader)} batches), "
        f"val={len(val_dataset)} ({len(val_loader)} batches)\n"
        f"  ROI masks: train={train_mask_source}, val={val_mask_source}\n"
        f"  Checkpoint selection: validation ROI MAE\n"
        f"  Image size: {image_size}x{image_size} | batch size: {batch_size} "
        f"| workers: {int(config.get('workers', 0))}\n"
        f"  Optimizer: Adam | learning rate: {float(config['lr']):g} "
        f"| ROI pixel weight: {roi_loss_weight:g} "
        f"| ROI gradient weight: {roi_gradient_weight:g}\n"
        f"  Epochs: 1-{int(config['epochs'])} | patience: {int(config['patience'])} "
        f"| seed: {seed}\n"
        f"  Output: {output_dir}"
    )
    if resume is not None:
        print(
            f"  Resume: epoch {start_epoch - 1} checkpoint, "
            f"best validation MAE: {best_mae:.4f}"
        )

    max_epochs = int(config["epochs"])
    patience = int(config["patience"])
    epoch_times = []
    for epoch in range(start_epoch, max_epochs + 1):
        epoch_start = time.perf_counter()
        generator.train()
        loss_running = l1_running = 0.0

        for batch_index, (masked, mask, original) in enumerate(train_loader, start = 1):
            masked = masked.to(device, non_blocking = True)
            mask = mask.to(device, non_blocking = True)
            original = original.to(device, non_blocking = True)

            optimizer.zero_grad(set_to_none = True)
            with autocast(device_type = "cuda", enabled = device.type == "cuda"):
                generated = generator(masked, mask)
                # Emphasize restoration inside the ROI while still supervising the context.
                pixel_weights = 1.0 + (roi_loss_weight - 1.0) * mask
                pixel_loss = (
                    torch.abs(generated - original) * pixel_weights
                ).sum() / pixel_weights.sum()
                gradient_loss = roi_gradient_loss(generated, original, mask)
                loss = pixel_loss + roi_gradient_weight * gradient_loss
                loss_l1 = F.l1_loss(generated, original)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_running += loss.item()
            l1_running += loss_l1.item()

            if batch_index == 1 or batch_index % int(config.get("log_every", 20)) == 0:
                print(
                    f"Epoch {epoch}/{int(config['epochs'])} "
                    f"batch {batch_index}/{len(train_loader)} "
                    f"Loss={loss.item():.4f} "
                    f"L1={loss_l1.item():.4f}"
                )

        train_batches = len(train_loader)
        metrics = validate(generator, val_loader, device)
        improved = metrics["roi_mae"] < best_roi_mae
        if improved:
            best_mae = metrics["mae"]
            best_roi_mae = metrics["roi_mae"]
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        elapsed = time.perf_counter() - epoch_start
        epoch_times.append(elapsed)
        average_epoch_time = sum(epoch_times) / len(epoch_times)
        eta_seconds = int(average_epoch_time * max(0, max_epochs - epoch))
        eta_hours, eta_remainder = divmod(eta_seconds, 3600)
        eta_minutes, eta_seconds = divmod(eta_remainder, 60)
        if improved:
            status = "new best"
        elif patience > 0:
            status = f"no improvement {epochs_without_improvement}/{patience}"
        else:
            status = f"no improvement {epochs_without_improvement}"
        print(
            f"Epoch {epoch}/{max_epochs}: train Loss={loss_running / train_batches:.4f} "
            f"L1={l1_running / train_batches:.4f} "
            f"| val MAE={metrics['mae']:.4f} ROI MAE={metrics['roi_mae']:.4f} "
            f"context MAE={metrics['context_mae']:.4f} MSE={metrics['mse']:.4f} "
            f"PSNR={metrics['psnr']:.2f} dB "
            f"| best ROI MAE={best_roi_mae:.4f} "
            f"(whole-image MAE={best_mae:.4f}; {status}) "
            f"| lr={optimizer.param_groups[0]['lr']:.2e} "
            f"| time={elapsed / 60:.1f} min "
            f"| ETA(max)={eta_hours:02d}:{eta_minutes:02d}:{eta_seconds:02d}"
        )

        checkpoint = {
            "model": "unet_reconstruction",
            "mask_source": (
                "saved_masks" if train_dataset.uses_saved_masks else "estimated_from_pairs"
            ),
            "epoch": epoch,
            "generator": generator.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_mae": best_mae,
            "best_roi_mae": best_roi_mae,
            "epochs_without_improvement": epochs_without_improvement,
            "config": config,
            "val_metrics": metrics
        }
        torch.save(checkpoint, output_dir / "last.pt")

        if improved:
            torch.save(checkpoint, output_dir / "best.pt")
            # Keep one preview that always corresponds to the current best checkpoint.
            with torch.no_grad():
                masked, mask, original = next(iter(val_loader))
                masked = masked.to(device)
                mask = mask.to(device)
                original = original.to(device)
                generated = generator(masked, mask)
            save_examples(masked, generated, original, output_dir / "best_examples.png")
            print(f"Saved new best checkpoint: {output_dir / 'best.pt'}")

        if patience > 0 and epochs_without_improvement >= patience:
            # Stop when validation MAE has not improved for the configured patience.
            print(f"Early stopping: no MAE improvement for {patience} epochs.")
            break


def parse_args():
    """Read command-line options."""
    parser = ArgumentParser(description = "Train masked X-ray restoration with a U-Net.")
    parser.add_argument("--config", type = Path, default = config_path)
    parser.add_argument("--resume", type = Path, default = None)
    return parser


def main():
    """Start training from the selected configuration."""
    args = parse_args().parse_args()
    config = load_config(args.config)
    if args.resume is not None:
        args.resume = args.resume if args.resume.is_absolute() else Path.cwd() / args.resume
    train(config, args.resume)


if __name__ == "__main__":
    main()
