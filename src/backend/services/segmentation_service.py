"""Batched bone segmentation and joint ROI-mask generation."""

from src.roi_mask.create_ROI_mask import (
    blur_contour_mask,
    create_binary_mask,
    dilate_contour_mask,
    draw_joint_contours,
    extract_contours,
    select_joint_facing_points,
)


class SegmentationError(ValueError):
    """Raised when femur/tibia segmentation cannot produce a valid joint ROI."""


class SegmentationService:
    """Batch femur/tibia segmentation and derive the trained soft joint ROI mask."""

    def __init__(self, settings, device, engine = "pytorch"):
        # Load Ultralytics only when this service is constructed.
        from ultralytics import YOLO

        model_path = (
            settings.segmentation_onnx
            if engine == "onnx" else settings.segmentation_checkpoint
        )
        if not model_path.is_file():
            raise FileNotFoundError(f"Segmentation model not found: {model_path}")
        self.model = YOLO(str(model_path))
        self.device = device
        self.settings = settings
        self.engine = engine

    def create_pair_masks(self, images):
        """Create femur, tibia, and soft ROI masks for both uploaded images."""
        results = list(
            self.model.predict(
                source=[image.bgr for image in images],
                conf=self.settings.segmentation_confidence,
                imgsz=self.settings.segmentation_image_size,
                device=str(self.device),
                quantize=(
                    # Use half precision only for CUDA PyTorch inference.
                    16
                    if self.engine == "pytorch" and self.device.type == "cuda"
                    else None
                ),
                verbose=False,
                stream=False,
            )
        )
        if len(results) != len(images):
            raise SegmentationError("Segmentation did not return one result per image.")

        pair_masks = []
        for image, result in zip(images, results):
            try:
                femur_mask, tibia_mask = create_binary_mask(image.bgr, result)
                femur_contours, tibia_contours = extract_contours(femur_mask, tibia_mask)
                # Derive the ROI from the facing edges of the two segmented bones.
                femur_segments, tibia_segments = select_joint_facing_points(
                    femur_contours,
                    tibia_contours,
                )
                contour_mask = draw_joint_contours(
                    image.bgr.shape,
                    femur_segments,
                    tibia_segments,
                )
                dilated_mask = dilate_contour_mask(
                    contour_mask,
                    kernel_size=self.settings.roi_dilation_kernel,
                )
                roi_mask = blur_contour_mask(
                    dilated_mask,
                    blur_kernel_size=self.settings.roi_blur_kernel,
                    sigma=self.settings.roi_blur_sigma,
                )
            except ValueError as error:
                raise SegmentationError(
                    f"Could not create a valid joint ROI from segmentation: {error}"
                ) from error

            pair_masks.append(
                {
                    "femur": femur_mask,
                    "tibia": tibia_mask,
                    "roi": roi_mask,
                }
            )
        return pair_masks
