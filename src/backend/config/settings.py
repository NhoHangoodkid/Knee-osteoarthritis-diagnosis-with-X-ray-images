"""Load backend configuration and resolve model checkpoint locations."""

from dataclasses import dataclass
import os
from pathlib import Path

import yaml


project_root = Path(__file__).resolve().parents[3]
default_config_path = Path(__file__).resolve().with_name("backend_config.yml")


@dataclass(frozen=True)
class BackendSettings:
    """Validated runtime settings shared by the API and inference services."""

    classifier_checkpoint: Path
    segmentation_checkpoint: Path
    reconstruction_checkpoint: Path
    onnx_model_dir: Path
    inference_engine: str
    onnx_intra_op_threads: int
    device: str
    max_upload_bytes: int
    max_image_pixels: int
    segmentation_confidence: float
    segmentation_image_size: int
    roi_dilation_kernel: int
    roi_blur_kernel: int
    roi_blur_sigma: float
    preview_max_side: int
    preview_jpeg_quality: int

    @classmethod
    def load(cls, config_path = None):
        """Read YAML settings, allowing checkpoint and device environment overrides."""
        # An explicit argument or environment variable takes precedence over the YAML path.
        selected_config = config_path or Path(os.environ.get("KNEE_BACKEND_CONFIG", default_config_path))
        if not selected_config.is_absolute():
            selected_config = project_root / selected_config
        if not selected_config.is_file():
            raise FileNotFoundError(f"Backend configuration not found: {selected_config}")

        with selected_config.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, dict):
            raise ValueError(f"Backend configuration must be a YAML mapping: {selected_config}")

        models = config.get("models")
        inference = config.get("inference")
        if not isinstance(models, dict) or not isinstance(inference, dict):
            raise ValueError("Backend configuration must contain 'models' and 'inference' mappings.")

        def checkpoint_path(config_key, environment_key):
            # Environment variables override YAML; relative paths always start at the project root.
            value = os.environ.get(environment_key, models.get(config_key))
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing model checkpoint setting: {config_key}")
            path = Path(value)
            return (project_root / path).resolve() if not path.is_absolute() else path.resolve()

        onnx_dir_value = os.environ.get(
            "KNEE_ONNX_MODEL_DIR",
            models.get("onnx_model_dir", "src/backend/models/onnx"),
        )
        if not isinstance(onnx_dir_value, str) or not onnx_dir_value.strip():
            raise ValueError("Missing ONNX model directory setting.")
        onnx_model_dir = Path(onnx_dir_value)
        if not onnx_model_dir.is_absolute():
            onnx_model_dir = (project_root / onnx_model_dir).resolve()

        inference_engine = os.environ.get(
            "KNEE_INFERENCE_ENGINE",
            str(inference.get("engine", "auto")),
        )
        if inference_engine not in {"auto", "pytorch", "onnx"}:
            raise ValueError(f"Unsupported inference engine: {inference_engine}")

        device = os.environ.get("KNEE_DEVICE", str(inference.get("device", "auto")))
        if device not in {"auto", "cpu", "cuda", "cuda:0"}:
            raise ValueError(f"Unsupported inference device: {device}")

        settings = cls(
            classifier_checkpoint = checkpoint_path(
                "classifier_checkpoint", "KNEE_CLASSIFIER_CHECKPOINT"
            ),
            segmentation_checkpoint = checkpoint_path(
                "segmentation_checkpoint", "KNEE_SEGMENTATION_CHECKPOINT"
            ),
            reconstruction_checkpoint = checkpoint_path(
                "reconstruction_checkpoint", "KNEE_RECONSTRUCTION_CHECKPOINT"
            ),
            onnx_model_dir = onnx_model_dir,
            inference_engine = inference_engine,
            onnx_intra_op_threads = int(inference.get("onnx_intra_op_threads", 0)),
            device = device,
            max_upload_bytes = int(inference.get("max_upload_mb", 15)) * 1024 * 1024,
            max_image_pixels = int(inference.get("max_image_pixels", 25_000_000)),
            segmentation_confidence = float(inference.get("segmentation_confidence", 0.25)),
            segmentation_image_size = int(inference.get("segmentation_image_size", 512)),
            roi_dilation_kernel = int(inference.get("roi_dilation_kernel", 41)),
            roi_blur_kernel = int(inference.get("roi_blur_kernel", 31)),
            roi_blur_sigma = float(inference.get("roi_blur_sigma", 7.0)),
            preview_max_side = int(inference.get("preview_max_side", 1400)),
            preview_jpeg_quality = int(inference.get("preview_jpeg_quality", 88)),
        )
        settings.validate()
        return settings

    @property
    def classifier_onnx(self):
        """Return the ONNX classifier artifact path."""
        return self.onnx_model_dir / "classifier.onnx"

    @property
    def segmentation_onnx(self):
        """Return the ONNX segmentation artifact path."""
        return self.onnx_model_dir / "segmentation.onnx"

    @property
    def reconstruction_onnx(self):
        """Return the ONNX reconstruction artifact path."""
        return self.onnx_model_dir / "reconstruction.onnx"

    def select_engine(self):
        """Choose ONNX when exported models exist, unless PyTorch CUDA avoids CPU-only ONNX."""
        onnx_paths = (
            self.classifier_onnx,
            self.segmentation_onnx,
            self.reconstruction_onnx,
        )
        if self.inference_engine == "pytorch":
            return "pytorch"
        if self.inference_engine == "onnx":
            missing = [path for path in onnx_paths if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "ONNX inference was requested, but artifacts are missing: "
                    + ", ".join(str(path) for path in missing)
                )
            return "onnx"
        # Auto mode must use one engine for the whole pipeline, so require every ONNX artifact.
        if not all(path.is_file() for path in onnx_paths):
            return "pytorch"

        # If GPU inference is allowed and ONNX Runtime lacks CUDA while PyTorch has CUDA,
        # prefer PyTorch CUDA over CPU-only ONNX for much faster bilateral inference.
        if self.device != "cpu":
            import torch

            from ..inference.onnx_utils import available_onnx_providers

            if (
                "CUDAExecutionProvider" not in available_onnx_providers()
                and torch.cuda.is_available()
            ):
                return "pytorch"
        return "onnx"

    def validate(self):
        """Reject invalid resource limits and image-processing settings early."""
        # Fail at startup rather than passing invalid limits to image or OpenCV operations.
        if self.max_upload_bytes <= 0 or self.max_image_pixels <= 0:
            raise ValueError("Upload byte and image pixel limits must be positive.")
        if self.onnx_intra_op_threads < 0:
            raise ValueError("ONNX intra-op thread count cannot be negative.")
        if not 0.0 < self.segmentation_confidence < 1.0:
            raise ValueError("Segmentation confidence must be between 0 and 1.")
        if self.segmentation_image_size <= 0:
            raise ValueError("Segmentation image size must be positive.")
        if self.roi_dilation_kernel <= 0 or self.roi_dilation_kernel % 2 == 0:
            raise ValueError("ROI dilation kernel must be a positive odd number.")
        if self.roi_blur_kernel <= 0 or self.roi_blur_kernel % 2 == 0:
            raise ValueError("ROI blur kernel must be a positive odd number.")
        if self.roi_blur_sigma <= 0:
            raise ValueError("ROI blur sigma must be positive.")
        if self.preview_max_side <= 0:
            raise ValueError("Preview maximum side must be positive.")
        if not 1 <= self.preview_jpeg_quality <= 100:
            raise ValueError("Preview JPEG quality must be between 1 and 100.")
