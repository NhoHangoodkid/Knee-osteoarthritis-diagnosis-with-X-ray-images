"""Batched inference service for the trained KL image classifier."""

import json

import torch
from PIL import Image
from torchvision import transforms
from torchvision.models.vision_transformer import EncoderBlock, VisionTransformer

from src.classifier.train_classifier import make_model

from ..inference.onnx_utils import create_onnx_session


def rollout_attention(attention_weights, grid_height, grid_width):
    """Combine transformer attention layers into class-token patch importance."""
    if not attention_weights:
        raise ValueError("At least one transformer attention matrix is required.")

    batch_size = attention_weights[0].shape[0]
    token_count = grid_height * grid_width + 1
    identity = torch.eye(
        token_count,
        dtype=torch.float32,
        device=attention_weights[0].device,
    )
    rollout = identity.unsqueeze(0).repeat(batch_size, 1, 1)

    for layer_attention in attention_weights:
        if tuple(layer_attention.shape) != (batch_size, token_count, token_count):
            raise ValueError("Transformer attention matrices have incompatible shapes.")
        residual_attention = layer_attention.float() + identity.unsqueeze(0)
        residual_attention = residual_attention / residual_attention.sum(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-8)
        rollout = torch.bmm(residual_attention, rollout)

    patch_importance = rollout[:, 0, 1:].reshape(
        batch_size,
        grid_height,
        grid_width,
    )
    minimum = patch_importance.amin(dim=(1, 2), keepdim=True)
    maximum = patch_importance.amax(dim=(1, 2), keepdim=True)
    return (patch_importance - minimum) / (maximum - minimum).clamp_min(1e-8)


class ClassifierService:
    """Load the selected KL classifier once and infer on both sides as one batch."""

    def __init__(self, checkpoint_path, device, engine = "pytorch", onnx_path = None, onnx_intra_op_threads = 0, onnx_providers = None):
        self.checkpoint_path = checkpoint_path
        self.engine = engine
        self.model = None
        self.session = None
        self.architecture = None
        checkpoint = None
        if engine == "onnx":
            if onnx_path is None:
                raise ValueError("An ONNX classifier path is required for ONNX inference.")
            if onnx_providers is None:
                raise ValueError("ONNX execution providers must be configured.")
            self.session = create_onnx_session(
                onnx_path,
                onnx_intra_op_threads,
                onnx_providers,
            )
            metadata = self.session.get_modelmeta().custom_metadata_map
            try:
                # Exported metadata keeps ONNX preprocessing aligned with the trained model.
                classifier_metadata = json.loads(metadata["classifier_metadata"])
                self.architecture = classifier_metadata.get("architecture")
                self.class_names = list(classifier_metadata["class_names"])
                self.image_size = int(classifier_metadata["image_size"])
                imagenet_mean = tuple(classifier_metadata["imagenet_mean"])
                imagenet_std = tuple(classifier_metadata["imagenet_std"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"ONNX classifier metadata is missing or invalid: {onnx_path}"
                ) from error
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
        else:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Classifier checkpoint not found: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.architecture = checkpoint["architecture"]
            self.class_names = list(checkpoint["class_names"])
            self.image_size = int(checkpoint["image_size"])
            imagenet_mean = tuple(checkpoint["imagenet_mean"])
            imagenet_std = tuple(checkpoint["imagenet_std"])
            self.model = make_model(
                architecture=checkpoint["architecture"],
                pretrained=False,
                weights_name="",
                num_classes=len(self.class_names),
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(device).eval()
        self.device = device
        # These transforms must match the preprocessing used when training the classifier.
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(imagenet_mean, imagenet_std),
            ]
        )
        self.use_amp = device.type == "cuda"

    def _load_vit_model(self):
        if self.architecture != "vit_b_16":
            raise ValueError(
                "Classifier visualization maps are supported only for the vit_b_16 model."
            )
        if self.model is not None:
            return
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Classifier checkpoint not found: {self.checkpoint_path}"
            )

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        if checkpoint["architecture"] != self.architecture:
            raise ValueError("Classifier checkpoint architecture does not match ONNX metadata.")
        model = make_model(
            architecture=checkpoint["architecture"],
            pretrained=False,
            weights_name="",
            num_classes=len(checkpoint["class_names"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        self.model = model.to(self.device).eval()

    def _forward_with_attention(self, image_batch):
        self._load_vit_model()
        model = self.model
        if not isinstance(model, VisionTransformer):
            raise ValueError("Classifier attention maps require a Vision Transformer model.")
        layers = tuple(model.encoder.layers.children())
        if not layers:
            raise ValueError("The classifier has no Vision Transformer encoder layers.")

        attention_weights = []
        hooks = []

        def request_attention_weights(_module, args, kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            return args, kwargs

        def collect_attention_weights(_module, _args, _kwargs, output):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError("The Vision Transformer did not return attention weights.")
            attention_weights.append(weights.detach().float().mean(dim=1))

        for layer in layers:
            if not isinstance(layer, EncoderBlock):
                raise ValueError("The classifier encoder contains an unsupported layer.")
            attention = layer.self_attention
            hooks.append(
                attention.register_forward_pre_hook(
                    request_attention_weights,
                    with_kwargs=True,
                )
            )
            hooks.append(
                attention.register_forward_hook(
                    collect_attention_weights,
                    with_kwargs=True,
                )
            )

        try:
            with torch.inference_mode():
                with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                    logits = model(image_batch.to(self.device))
        finally:
            for hook in hooks:
                hook.remove()

        stride = getattr(model.conv_proj, "stride", None)
        if not isinstance(stride, tuple) or len(stride) != 2:
            raise ValueError("The classifier patch projection has an unsupported stride.")
        patch_height, patch_width = stride
        attention_map = rollout_attention(
            attention_weights,
            image_batch.shape[-2] // patch_height,
            image_batch.shape[-1] // patch_width,
        )
        return logits, attention_map

    @staticmethod
    def _reshape_and_normalize_patch_maps(maps, model, image_batch):
        stride = getattr(model.conv_proj, "stride", None)
        if not isinstance(stride, tuple) or len(stride) != 2:
            raise ValueError("The classifier patch projection has an unsupported stride.")
        patch_height, patch_width = stride
        grid_height = image_batch.shape[-2] // patch_height
        grid_width = image_batch.shape[-1] // patch_width
        token_count = grid_height * grid_width
        if maps.shape[1] != token_count:
            raise ValueError("Classifier visualization tokens do not match the patch grid.")
        maps = maps.reshape(image_batch.shape[0], grid_height, grid_width)
        minimum = maps.amin(dim=(1, 2), keepdim=True)
        maximum = maps.amax(dim=(1, 2), keepdim=True)
        return (maps - minimum) / (maximum - minimum).clamp_min(1e-8)

    def _forward_with_gradcam(self, image_batch, target_indices=None):
        self._load_vit_model()
        model = self.model
        if not isinstance(model, VisionTransformer):
            raise ValueError("Classifier Grad-CAM requires a Vision Transformer model.")
        layers = tuple(model.encoder.layers.children())
        if not layers:
            raise ValueError("The classifier has no Vision Transformer encoder layers.")

        layer_activations = []

        def collect_layer_input(_module, args):
            if not args or not isinstance(args[0], torch.Tensor):
                raise RuntimeError("The Vision Transformer layer input is unsupported.")
            layer_activations.append(args[0])

        hook = layers[-1].register_forward_pre_hook(collect_layer_input)
        try:
            with torch.enable_grad():
                logits = model(image_batch.to(self.device))
                if len(layer_activations) != 1:
                    raise RuntimeError("Could not capture the final Vision Transformer layer input.")
                activations = layer_activations[0]
                if activations.ndim != 3:
                    raise ValueError("The final Vision Transformer layer input has an unsupported shape.")
                if target_indices is None:
                    target_indices = logits.argmax(dim=1)
                target_indices = torch.as_tensor(
                    target_indices,
                    dtype=torch.long,
                    device=self.device,
                )
                if target_indices.shape != (image_batch.shape[0],):
                    raise ValueError("Grad-CAM requires one target class per image.")
                target_scores = logits.gather(1, target_indices[:, None]).sum()
                gradients = torch.autograd.grad(target_scores, activations)[0]
        finally:
            hook.remove()

        patch_activations = activations[:, 1:, :].float()
        patch_gradients = gradients[:, 1:, :].float()
        if patch_activations.shape[1] == 0:
            raise ValueError("The Vision Transformer produced no image patch tokens.")
        channel_weights = patch_gradients.mean(dim=1, keepdim=True)
        patch_maps = torch.relu((channel_weights * patch_activations).sum(dim=-1))
        gradcam_maps = self._reshape_and_normalize_patch_maps(
            patch_maps,
            model,
            image_batch,
        )
        return logits.detach(), gradcam_maps

    def predict_pair(self, images, include_attention=False, include_gradcam=False):
        """Run one batched forward pass for the left and right X-rays."""
        if len(images) != 2:
            raise ValueError("Classifier inference requires exactly two X-ray images.")
        if include_attention and include_gradcam:
            raise ValueError("Request either attention maps or Grad-CAM, not both.")

        image_tensors = []
        for image in images:
            transformed = self.transform(Image.fromarray(image.rgb, mode="RGB"))
            if not isinstance(transformed, torch.Tensor):
                raise TypeError("Classifier preprocessing must return a tensor.")
            image_tensors.append(transformed)
        image_batch = torch.stack(image_tensors)
        attention_maps = None
        gradcam_maps = None
        if self.engine == "onnx":
            if self.session is None:
                raise RuntimeError("ONNX classifier session was not initialized.")
            logits = self.session.run(
                [self.output_name],
                {self.input_name: image_batch.numpy()},
            )[0]
            probabilities = torch.softmax(torch.from_numpy(logits), dim=1)
            if include_attention:
                _, attention_maps = self._forward_with_attention(image_batch)
            elif include_gradcam:
                target_indices = probabilities.argmax(dim=1)
                _, gradcam_maps = self._forward_with_gradcam(
                    image_batch,
                    target_indices,
                )
        else:
            if self.model is None:
                raise RuntimeError("PyTorch classifier model was not initialized.")
            if include_attention:
                logits, attention_maps = self._forward_with_attention(image_batch)
            elif include_gradcam:
                logits, gradcam_maps = self._forward_with_gradcam(image_batch)
            else:
                image_batch = image_batch.to(self.device)
                with torch.inference_mode():
                    with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                        logits = self.model(image_batch)
            probabilities = torch.softmax(logits.float(), dim=1).cpu()

        predictions = []
        for index, sample_probabilities in enumerate(probabilities):
            predicted_index = int(sample_probabilities.argmax())
            prediction = {
                "predicted_kl_grade": self.class_names[predicted_index],
                "probabilities": {
                    class_name: float(sample_probabilities[class_index])
                    for class_index, class_name in enumerate(self.class_names)
                },
            }
            if attention_maps is not None:
                prediction["attention_map"] = (
                    attention_maps[index].detach().cpu().numpy()
                )
            if gradcam_maps is not None:
                prediction["gradcam_map"] = (
                    gradcam_maps[index].detach().cpu().numpy()
                )
            predictions.append(prediction)
        return predictions
