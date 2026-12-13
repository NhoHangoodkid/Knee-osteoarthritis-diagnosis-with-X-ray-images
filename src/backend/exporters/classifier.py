"""ONNX export for the trained KL-grade classifier."""

import torch

from src.classifier.train_classifier import make_model

from .common import verify_torch_export


def export_classifier(settings, output_dir):
    """Export the trained KL classifier and include its preprocessing metadata."""
    checkpoint = torch.load(
        settings.classifier_checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    model = make_model(
        architecture=checkpoint["architecture"],
        pretrained=False,
        weights_name="",
        num_classes=len(checkpoint["class_names"]),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    image_size = int(checkpoint["image_size"])
    example = (torch.randn(2, 3, image_size, image_size),)
    output_path = output_dir / "classifier.onnx"
    verify_torch_export(
        model,
        example,
        input_names=["images"],
        output_name="logits",
        output_path=output_path,
        metadata={
            "classifier_metadata": {
                "architecture": checkpoint["architecture"],
                "class_names": checkpoint["class_names"],
                "image_size": image_size,
                "imagenet_mean": checkpoint["imagenet_mean"],
                "imagenet_std": checkpoint["imagenet_std"],
            }
        },
    )
    return output_path
