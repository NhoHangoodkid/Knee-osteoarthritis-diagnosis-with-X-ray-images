"""Image decoding, preview encoding, and inference visualization helpers."""

import base64
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class ImageInputError(ValueError):
    """Raised when an uploaded image is unsupported or invalid."""


@dataclass(frozen=True)
class XrayImage:
    """Image representations used by the classifier and image-processing models."""

    rgb: np.ndarray
    gray: np.ndarray
    bgr: np.ndarray


def decode_xray(data, max_image_pixels):
    """Validate an upload and derive RGB, grayscale, and OpenCV color views."""
    if not data:
        raise ImageInputError("Uploaded image is empty.")

    try:
        with Image.open(BytesIO(data)) as opened_image:
            if opened_image.format not in {"PNG", "JPEG"}:
                raise ImageInputError("Only PNG and JPEG X-ray images are supported.")
            if getattr(opened_image, "n_frames", 1) != 1:
                raise ImageInputError("Animated or multi-frame images are not supported.")
            # Check dimensions before converting the image, which can allocate large arrays.
            if opened_image.width * opened_image.height > max_image_pixels:
                raise ImageInputError(
                    f"Image exceeds the maximum of {max_image_pixels:,} pixels."
                )
            # Respect camera orientation metadata so model inputs match the displayed image.
            oriented_image = ImageOps.exif_transpose(opened_image)
            rgb = np.asarray(oriented_image.convert("RGB"), dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise ImageInputError("Could not decode the uploaded image.") from error

    # Keep one canonical RGB image and derive the formats expected by each model.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return XrayImage(rgb=rgb, gray=gray, bgr=bgr)


def encode_preview(image, max_side, jpeg_quality):
    """Encode a size-limited image preview as a JPEG data URL."""
    if image.ndim == 2:
        preview = Image.fromarray(image.astype(np.uint8), mode="L")
    elif image.ndim == 3 and image.shape[2] == 3:
        preview = Image.fromarray(image.astype(np.uint8), mode="RGB")
    else:
        raise ValueError(f"Unsupported preview image shape: {image.shape}")

    # thumbnail bounds the response size while preserving the original aspect ratio.
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=jpeg_quality, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_visualizations(original_rgb, femur_mask, tibia_mask, roi_mask, reconstructed_gray):
    """Render model outputs while keeping the original X-ray visible as context."""
    if (
        original_rgb.shape[:2] != femur_mask.shape
        or original_rgb.shape[:2] != tibia_mask.shape
        or original_rgb.shape[:2] != roi_mask.shape
        or original_rgb.shape[:2] != reconstructed_gray.shape
    ):
        raise ValueError("All visualization inputs must have matching image dimensions.")

    segmentation_overlay = original_rgb.astype(np.float32).copy()
    femur_pixels = femur_mask > 0
    tibia_pixels = tibia_mask > 0
    segmentation_overlay[femur_pixels] = (
        segmentation_overlay[femur_pixels] * 0.55
        + np.array([45.0, 210.0, 255.0], dtype=np.float32) * 0.45
    )
    segmentation_overlay[tibia_pixels] = (
        segmentation_overlay[tibia_pixels] * 0.55
        + np.array([255.0, 145.0, 35.0], dtype=np.float32) * 0.45
    )

    roi_alpha = roi_mask.astype(np.float32) / 255.0
    reconstructed_rgb = np.repeat(reconstructed_gray[:, :, None], 3, axis=2)
    reconstruction_overlay = (
        original_rgb.astype(np.float32) * (1.0 - roi_alpha[:, :, None])
        + reconstructed_rgb.astype(np.float32) * roi_alpha[:, :, None]
    )

    original_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    reconstructed = reconstructed_gray.astype(np.float32) / 255.0
    # Only compare pixels inside the ROI; use a high percentile so a few outliers
    # do not make the rest of the residual heatmap hard to see.
    residual = np.abs(original_gray - reconstructed) * roi_alpha
    valid_residuals = residual[roi_alpha > 0.1]
    scale = float(np.percentile(valid_residuals, 99)) if valid_residuals.size else 0.0

    if scale > 1e-8:
        normalized_residual = np.clip(residual / scale, 0.0, 1.0)
    else:
        normalized_residual = np.zeros_like(residual)

    heatmap_bgr = cv2.applyColorMap(
        (normalized_residual * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_alpha = (roi_alpha * 0.6)[:, :, None]
    residual_overlay = (
        original_rgb.astype(np.float32) * (1.0 - heatmap_alpha)
        + heatmap_rgb.astype(np.float32) * heatmap_alpha
    )

    return {
        "segmentation_overlay": np.clip(segmentation_overlay, 0, 255).astype(np.uint8),
        "roi_mask": roi_mask,
        "reconstruction_overlay": np.clip(reconstruction_overlay, 0, 255).astype(np.uint8),
        "residual_heatmap": np.clip(residual_overlay, 0, 255).astype(np.uint8),
    }


def build_residual_heatmap(original_rgb, reconstructed_gray, roi_mask, sensitivity=70):
    """Overlay ROI reconstruction residuals; higher sensitivity reveals more pixels."""
    if (
        original_rgb.ndim != 3
        or original_rgb.shape[2] != 3
        or original_rgb.shape[:2] != reconstructed_gray.shape
        or original_rgb.shape[:2] != roi_mask.shape
    ):
        raise ValueError("Heatmap inputs must have matching image dimensions.")
    if not 0 <= sensitivity <= 100:
        raise ValueError("Heatmap sensitivity must be between 0 and 100.")

    original_gray = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    residual = np.abs(
        original_gray - reconstructed_gray.astype(np.float32)
    )
    roi_alpha = roi_mask.astype(np.float32) / 255.0
    valid_residuals = residual[roi_alpha > 0.1]
    if not valid_residuals.size:
        return original_rgb.copy()

    cutoff = float(np.percentile(valid_residuals, 100 - sensitivity))
    scale = float(np.percentile(valid_residuals, 99))
    visible = (residual > 0) & (residual >= cutoff) & (roi_alpha > 0.1)
    normalized_residual = np.zeros_like(residual)
    if scale > 1e-8:
        normalized_residual = np.clip(residual / scale, 0.0, 1.0)

    heatmap_bgr = cv2.applyColorMap(
        (normalized_residual * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_alpha = (roi_alpha * visible * 0.7)[:, :, None]
    return (
        original_rgb.astype(np.float32) * (1.0 - heatmap_alpha)
        + heatmap_rgb.astype(np.float32) * heatmap_alpha
    ).clip(0, 255).astype(np.uint8)


def build_activation_overlay(original_rgb, activation_map):
    """Blend a full-image classifier activation map with the original X-ray."""
    if original_rgb.ndim != 3 or original_rgb.shape[2] != 3:
        raise ValueError("The original image must be an RGB image.")
    if activation_map.ndim != 2 or not np.isfinite(activation_map).all():
        raise ValueError("The classifier activation map must be a finite 2D array.")

    height, width = original_rgb.shape[:2]
    activation = cv2.resize(
        activation_map.astype(np.float32),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    activation = np.clip(activation, 0.0, 1.0)
    activation = cv2.GaussianBlur(activation, (0, 0), sigmaX=1.0)
    activation = np.clip(activation, 0.0, 1.0)

    heatmap_bgr = cv2.applyColorMap(
        (activation * 255).astype(np.uint8),
        cv2.COLORMAP_TURBO,
    )
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    alpha = (np.power(activation, 0.7) * 0.6)[:, :, None]
    overlay = (
        original_rgb.astype(np.float32) * (1.0 - alpha)
        + heatmap_rgb.astype(np.float32) * alpha
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def build_attention_overlay(original_rgb, attention_map):
    """Blend a full-image classifier attention map with the original X-ray."""
    return build_activation_overlay(original_rgb, attention_map)
