"""Coordinate bilateral classification, segmentation, ROI reconstruction, and overlays."""

from threading import Lock

import torch

from ..api.schemas import ImageResult, InferenceResponse
from ..imaging import (
    build_attention_overlay,
    build_visualizations,
    decode_xray,
    encode_preview,
)
from ..services.classifier_service import ClassifierService
from ..services.reconstruction_service import ReconstructionService
from ..services.segmentation_service import SegmentationService
from .onnx_utils import available_onnx_providers


class KneeInferencePipeline:
    """Keep model objects warm and process each left/right pair as one request."""

    def __init__(self, settings):
        self.settings = settings
        self.engine = settings.select_engine()
        self.onnx_providers = []
        if self.engine == "onnx":
            available_providers = available_onnx_providers()
            # A CPU request must not silently use CUDA just because it is installed.
            if settings.device == "cpu":
                self.onnx_providers = ["CPUExecutionProvider"]
            else:
                self.onnx_providers = available_providers
            uses_cuda = "CUDAExecutionProvider" in self.onnx_providers
            if settings.device in {"cuda", "cuda:0"} and not uses_cuda:
                raise RuntimeError(
                    "CUDA was requested, but the installed ONNX Runtime has no "
                    "CUDAExecutionProvider. Install a compatible onnxruntime-gpu build "
                    "or set KNEE_DEVICE=cpu."
                )
            device = torch.device("cuda" if uses_cuda else "cpu")
        elif settings.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(settings.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this environment.")

        self.device = device
        # Load all three models once; requests then share these warm instances.
        self.classifier = ClassifierService(
            settings.classifier_checkpoint,
            device,
            engine=self.engine,
            onnx_path=settings.classifier_onnx,
            onnx_intra_op_threads=settings.onnx_intra_op_threads,
            onnx_providers=self.onnx_providers or None,
        )
        self.segmentation = SegmentationService(settings, device, engine=self.engine)
        self.reconstruction = ReconstructionService(
            settings.reconstruction_checkpoint,
            device,
            engine=self.engine,
            onnx_path=settings.reconstruction_onnx,
            onnx_intra_op_threads=settings.onnx_intra_op_threads,
            onnx_providers=self.onnx_providers or None,
        )
        self._inference_lock = Lock()

    def _run_pair_models(
        self,
        left_bytes,
        right_bytes,
        include_attention=False,
        include_gradcam=False,
    ):
        """Decode both knees and run classifier, segmentation, and reconstruction in one batch."""
        # Decode before taking the inference lock so requests can prepare inputs concurrently.
        images = [
            decode_xray(left_bytes, self.settings.max_image_pixels),
            decode_xray(right_bytes, self.settings.max_image_pixels),
        ]

        # Serializing access protects the shared Ultralytics predictor and limits GPU peaks.
        with self._inference_lock:
            classifications = self.classifier.predict_pair(
                images,
                include_attention=include_attention,
                include_gradcam=include_gradcam,
            )
            masks = self.segmentation.create_pair_masks(images)
            reconstructions = self.reconstruction.reconstruct_pair(
                images,
                [item["roi"] for item in masks],
            )
        return images, classifications, masks, reconstructions

    def predict_pair_raw(self, left_bytes, right_bytes, include_gradcam=False):
        """Run batched bilateral inference and return full-resolution arrays without preview encoding."""
        images, classifications, masks, reconstructions = self._run_pair_models(
            left_bytes,
            right_bytes,
            include_attention=False,
            include_gradcam=include_gradcam,
        )
        results = []
        for image, classification, image_masks, reconstruction in zip(
            images,
            classifications,
            masks,
            reconstructions,
        ):
            result = {
                "original": image.rgb,
                "reconstructed": reconstruction,
                "roi_mask": image_masks["roi"],
                "predicted_kl_grade": classification["predicted_kl_grade"],
                "probabilities": classification["probabilities"],
            }
            if include_gradcam:
                result["gradcam_map"] = classification["gradcam_map"]
            results.append(result)
        return results

    def predict_pair(
        self,
        left_bytes,
        right_bytes,
        clinical_context_provided,
        include_attention=False,
    ):
        """Run both model branches and encode bounded previews for the API response."""
        images, classifications, masks, reconstructions = self._run_pair_models(
            left_bytes,
            right_bytes,
            include_attention=include_attention,
        )

        side_results = []
        for side, image, classification, image_masks, reconstruction in zip(("left", "right"), images, classifications, masks, reconstructions):
            visualizations = build_visualizations(
                original_rgb=image.rgb,
                femur_mask=image_masks["femur"],
                tibia_mask=image_masks["tibia"],
                roi_mask=image_masks["roi"],
                reconstructed_gray=reconstruction,
            )
            if include_attention:
                visualizations["classifier_attention"] = build_attention_overlay(
                    image.rgb,
                    classification["attention_map"],
                )
            encoded_images = {
                "original": encode_preview(
                    image.rgb,
                    self.settings.preview_max_side,
                    self.settings.preview_jpeg_quality,
                ),
                **{
                    name: encode_preview(
                        preview,
                        self.settings.preview_max_side,
                        self.settings.preview_jpeg_quality,
                    )
                    for name, preview in visualizations.items()
                },
            }
            side_results.append(
                ImageResult(
                    side=side,
                    predicted_kl_grade=str(classification["predicted_kl_grade"]),
                    probabilities=classification["probabilities"],
                    images=encoded_images,
                )
            )

        return InferenceResponse(
            left=side_results[0],
            right=side_results[1],
            clinical_context_provided=clinical_context_provided,
            clinical_context_used_by_models=False,
            inference_engine=self.engine,
            device=str(self.device),
            model_versions={
                "classifier": self.settings.classifier_checkpoint.parent.name,
                "segmentation": self.settings.segmentation_checkpoint.parent.parent.name,
                "reconstruction": self.settings.reconstruction_checkpoint.parent.name,
            },
            notes=[
                "Side assignment follows the upload fields; the service does not verify laterality.",
                "Left and right KL grades are predicted independently; clinical fields are not model inputs.",
                "The reconstruction checkpoint was trained from KL0 images; its residual heatmap is experimental, not a validated abnormality detector.",
                "This research demo is not a substitute for review by a qualified clinician.",
            ],
        )

    def predict_image(self, image_bytes, include_attention=False):
        """Generate full-resolution reconstruction visualizations for one X-ray."""
        image = decode_xray(image_bytes, self.settings.max_image_pixels)

        with self._inference_lock:
            classification = self.classifier.predict_pair(
                [image, image],
                include_attention=include_attention,
            )[0]
            # Exported ONNX models use a fixed bilateral batch, even for one image.
            image_masks = self.segmentation.create_pair_masks([image, image])[0]
            reconstruction = self.reconstruction.reconstruct_image(
                image,
                image_masks["roi"],
            )

        visualizations = build_visualizations(
            original_rgb=image.rgb,
            femur_mask=image_masks["femur"],
            tibia_mask=image_masks["tibia"],
            roi_mask=image_masks["roi"],
            reconstructed_gray=reconstruction,
        )
        if include_attention:
            visualizations["classifier_attention"] = build_attention_overlay(
                image.rgb,
                classification["attention_map"],
            )
        return {
            "original": image.rgb,
            "reconstructed": reconstruction,
            "roi_mask": image_masks["roi"],
            "predicted_kl_grade": classification["predicted_kl_grade"],
            "probabilities": classification["probabilities"],
            **visualizations,
        }
