"""Batched ROI reconstruction using the trained U-Net generator."""

import cv2
import numpy as np
import torch

from src.Reconstruction.train_reconstruction import UNetGenerator
from src.roi_mask.create_ROI_mask import apply_roi_mask

from ..inference.onnx_utils import create_onnx_session


class ReconstructionService:
    """Restore masked joint regions and return full-resolution grayscale previews."""

    def __init__(self, checkpoint_path, device, engine = "pytorch", onnx_path = None, onnx_intra_op_threads = 0, onnx_providers = None):
        self.engine = engine
        self.generator = None
        self.session = None
        self.input_names = None
        self.output_name = ""
        if engine == "onnx":
            if onnx_path is None:
                raise ValueError("An ONNX reconstruction path is required for ONNX inference.")
            if onnx_providers is None:
                raise ValueError("ONNX execution providers must be configured.")
            self.session = create_onnx_session(
                onnx_path,
                onnx_intra_op_threads,
                onnx_providers,
            )
            self.input_names = tuple(item.name for item in self.session.get_inputs())
            if len(self.input_names) != 2:
                raise ValueError("ONNX reconstruction must have two input tensors.")
            self.output_name = self.session.get_outputs()[0].name
            input_shape = self.session.get_inputs()[0].shape
            # Reconstruction uses a fixed square size, shared by preprocessing and ONNX.
            if len(input_shape) != 4 or not isinstance(input_shape[-1], int):
                raise ValueError("ONNX reconstruction input must have a fixed spatial size.")
            self.image_size = input_shape[-1]
        else:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Reconstruction checkpoint not found: {checkpoint_path}"
                )
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if checkpoint.get("model") != "unet_reconstruction":
                raise ValueError(f"Not a U-Net reconstruction checkpoint: {checkpoint_path}")
            model_config = checkpoint.get("config")
            if not isinstance(model_config, dict):
                raise ValueError("Reconstruction checkpoint has no valid model configuration.")

            self.image_size = int(model_config["image_size"])
            self.generator = UNetGenerator(int(model_config.get("base_channels", 32)))
            self.generator.load_state_dict(checkpoint["generator"])
            self.generator.to(device).eval()
        self.device = device
        self.use_amp = device.type == "cuda"

    def reconstruct_pair(self, images, roi_masks):
        """Inpaint both masked ROIs in one generator call."""
        if len(images) != 2 or len(roi_masks) != 2:
            raise ValueError("Reconstruction inference requires a bilateral image pair.")

        masked_tensors = []
        mask_tensors = []
        for image, roi_mask in zip(images, roi_masks):
            if image.gray.shape != roi_mask.shape:
                raise ValueError("Image and ROI mask dimensions must match.")
            masked_image, estimated_mask = self._prepare_image(image.gray, roi_mask)
            masked_tensors.append(masked_image)
            mask_tensors.append(estimated_mask)

        masked_batch = torch.stack(masked_tensors).to(self.device)
        mask_batch = torch.stack(mask_tensors).to(self.device)
        if self.engine == "onnx":
            if self.session is None or self.input_names is None:
                raise RuntimeError("ONNX reconstruction session was not initialized.")
            onnx_output = self.session.run(
                [self.output_name],
                {
                    self.input_names[0]: masked_batch.numpy(),
                    self.input_names[1]: mask_batch.numpy(),
                },
            )[0]
            if not isinstance(onnx_output, np.ndarray):
                raise TypeError("ONNX reconstruction must return a dense tensor.")
            reconstructed = onnx_output
        else:
            if self.generator is None:
                raise RuntimeError("PyTorch reconstruction model was not initialized.")
            with torch.inference_mode():
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    reconstructed = self.generator(masked_batch, mask_batch).float().cpu().numpy()

        outputs = []
        for index, image in enumerate(images):
            # Convert the model's [-1, 1] output back to grayscale pixels, then restore
            # the uploaded image dimensions for consistent API visualizations.
            restored_224 = ((reconstructed[index, 0] + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            outputs.append(
                cv2.resize(
                    restored_224,
                    (image.gray.shape[1], image.gray.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            )
        return outputs

    def _prepare_image(self, image, roi_mask):
        """Match masked-image generation and mask estimation used during GAN training."""
        masked_full_size = apply_roi_mask(image[:, :, None], roi_mask)[:, :, 0]
        resized_original = cv2.resize(
            image,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA,
        )
        resized_image = cv2.resize(
            masked_full_size,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_AREA,
        )
        original_tensor = (
            torch.from_numpy(resized_original.astype(np.float32)).unsqueeze(0) / 127.5
            - 1.0
        )
        masked_tensor = (
            torch.from_numpy(resized_image.astype(np.float32)).unsqueeze(0) / 127.5
            - 1.0
        )

        # Training estimated masks from the masked/original pair when no mask files existed.
        remaining = 1.0 - original_tensor
        estimated_mask = torch.where(
            remaining > 1e-6,
            (masked_tensor - original_tensor) / remaining.clamp_min(1e-6),
            torch.zeros_like(original_tensor),
        ).clamp_(0.0, 1.0)
        return masked_tensor, estimated_mask
