"""Train and run inference with a KL-grade image classifier."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    recall_score
)
from torch.amp.grad_scaler import GradScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights


splits = {"train", "val", "test"}


def load_config(config_path):
    """Load settings and reject unsupported data splits."""
    with config_path.open("r", encoding = "utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {config_path}")

    data_config = config.get("data")
    if not isinstance(data_config, dict):
        raise ValueError("Config must contain a 'data' mapping.")
    split_config = data_config.get("splits")
    if not isinstance(split_config, dict) or set(split_config) != splits:
        raise ValueError("Configure exactly the train, val, and test splits; auto_test is not supported.")
    for split_name, split_path in split_config.items():
        if any(part.lower() == "auto_test" for part in Path(str(split_path)).parts):
            raise ValueError(f"The auto_test split is not allowed: {split_name}={split_path}")

    model_config = config.get("model")
    training_config = config.get("training")
    output_config = config.get("output")
    if not isinstance(model_config, dict):
        raise ValueError("Config must contain a 'model' mapping.")
    if not isinstance(training_config, dict):
        raise ValueError("Config must contain a 'training' mapping.")
    if not isinstance(output_config, dict):
        raise ValueError("Config must contain an 'output' mapping.")
    selection_metric = training_config.get("selection_metric", "quadratic_kappa")
    if selection_metric not in {"balanced_accuracy", "macro_f1", "quadratic_kappa"}:
        raise ValueError(f"Unsupported checkpoint selection metric: {selection_metric}")

    if model_config.get("architecture") not in {"resnet50", "vit_b_16"}:
        raise ValueError("Supported architectures are 'resnet50' and 'vit_b_16'.")
    classes = data_config.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(item, str) for item in classes):
        raise ValueError("'data.classes' must be a non-empty list of folder names.")
    if classes != ["0", "1", "2", "3", "4"]:
        raise ValueError(f"Expected KL class folders ['0', '1', '2', '3', '4']; got {classes}.")

    return config


def resolve_path(base_dir, configured_path):
    """Resolve a configured path relative to its config directory."""
    path = Path(configured_path)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def make_model(architecture, pretrained, weights_name, num_classes):
    """Build a supported classifier with the requested number of classes."""
    if architecture == "resnet50":
        weights_enum = ResNet50_Weights
    elif architecture == "vit_b_16":
        weights_enum = ViT_B_16_Weights
    else:
        raise ValueError(f"Unsupported model architecture: {architecture}")

    weights = None
    if pretrained:
        weights = getattr(weights_enum, weights_name, None)
        if weights is None:
            raise ValueError(f"Unknown {architecture} weights entry: {weights_name}")

    if architecture == "resnet50":
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


def calculate_metrics(true_labels, predicted_labels, num_classes):
    """Calculate classification metrics, including ordinal agreement."""
    quadratic_kappa = cohen_kappa_score(true_labels, predicted_labels, weights="quadratic")
    if not math.isfinite(float(quadratic_kappa)):
        quadratic_kappa = None
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "quadratic_kappa": (float(quadratic_kappa) if quadratic_kappa is not None else None),
    }
    per_class_recall = np.atleast_1d(
        recall_score(
            true_labels,
            predicted_labels,
            labels = list(range(num_classes)),
            average = None,
            zero_division = 0,
        )
    )
    metrics.update(
        {
            f"recall_{class_index}": float(value)
            for class_index, value in enumerate(per_class_recall)
        }
    )
    return metrics


def run_epoch(model, loader, criterion, device, use_amp, optimizer = None, scaler = None):
    """Run one training or evaluation pass over a data loader."""
    training = optimizer is not None
    if training and scaler is None:
        raise ValueError("A gradient scaler is required for training.")

    model.train(training)
    total_loss = 0.0
    sample_count = 0
    num_classes = None
    true_labels = []
    predicted_labels = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            num_classes = logits.shape[1]
            if optimizer is not None and scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * labels.size(0)
        sample_count += labels.size(0)
        true_labels.extend(labels.detach().cpu().tolist())
        predicted_labels.extend(logits.argmax(dim=1).detach().cpu().tolist())

    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty dataset.")
    metrics = calculate_metrics(true_labels, predicted_labels, num_classes)
    metrics["loss"] = total_loss / sample_count
    return metrics, true_labels, predicted_labels


class KneeKLImageDataset(Dataset):
    """Load source images and match them with KL labels by filename."""
    def __init__(self, image_dir, kl_labels_dir, transform, class_names):
        """Create image and KL-label pairs for one data split."""
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not kl_labels_dir.is_dir():
            raise FileNotFoundError(f"Missing KL label directory: {kl_labels_dir}")

        supported_extensions = {".png", ".jpg", ".jpeg"}
        class_to_index = {
            class_name: index for index, class_name in enumerate(class_names)
        }
        labels_by_filename = {}
        for class_name, class_index in class_to_index.items():
            class_dir = kl_labels_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Missing KL class directory: {class_dir}")
            for path in class_dir.iterdir():
                if path.is_file() and path.suffix.lower() in supported_extensions:
                    if path.name in labels_by_filename:
                        raise ValueError(f"Duplicate KL label filename: {path.name}")
                    labels_by_filename[path.name] = class_index

        images_by_filename = {
            path.name: path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported_extensions
        }
        image_names = set(images_by_filename)
        label_names = set(labels_by_filename)
        if image_names != label_names:
            missing_labels = sorted(image_names - label_names)[:5]
            missing_images = sorted(label_names - image_names)[:5]
            raise ValueError(
                f"Image/KL filename mismatch in {image_dir}; "
                f"images without KL labels: {missing_labels}; "
                f"KL labels without images: {missing_images}"
            )
        if not images_by_filename:
            raise ValueError(f"No supported images found in {image_dir}")

        self.samples = [
            (images_by_filename[name], labels_by_filename[name])
            for name in sorted(images_by_filename)
        ]
        self.transform = transform

    def __len__(self):
        """Return the number of matched samples."""
        return len(self.samples)

    def __getitem__(self, index):
        """Return one transformed image and its KL class index."""
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_datasets(image_root, kl_label_root, split_config, class_names, image_size):
    """Build PyTorch datasets from source images and KL label folders."""
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    transforms_by_split = {
        "train": transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p = 0.5),
                transforms.RandomAffine(
                    degrees = 3,
                    translate = (0.02, 0.02),
                    scale = (0.95, 1.05),
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
        "val": transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        ),
        "test": transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    }

    datasets_by_split = {}
    # Load only the configured train, validation, and test splits.
    for split_name in ("train", "val", "test"):
        configured_split = split_config[split_name]
        image_dir = image_root / configured_split / "images"
        kl_labels_dir = kl_label_root / configured_split
        image_dataset = KneeKLImageDataset(
            image_dir,
            kl_labels_dir,
            transforms_by_split[split_name],
            class_names,
        )
        datasets_by_split[split_name] = image_dataset
    return datasets_by_split, transforms_by_split


def predict_image(image_path, checkpoint_path, device):
    """Predict a KL grade and class probabilities for one image."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only = True)
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint["image_size"])
    resize = transforms.Resize((image_size, image_size))
    normalize = transforms.Normalize(
        tuple(checkpoint["imagenet_mean"]),
        tuple(checkpoint["imagenet_std"])
    )
    model = make_model(
        architecture = checkpoint["architecture"],
        pretrained = False,
        weights_name="",
        num_classes=len(class_names),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    with Image.open(image_path) as image:
        resized_image = resize(image.convert("RGB"))
        image_tensor = transforms.ToTensor()(resized_image)
        image_tensor = normalize(image_tensor).unsqueeze(0).to(device)
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        with torch.autocast(device_type = device.type, enabled = use_amp):
            probabilities = torch.softmax(model(image_tensor), dim=1)[0].float().cpu()

    predicted_index = int(probabilities.argmax())
    return {
        "image": str(image_path),
        "predicted_kl_grade": class_names[predicted_index],
        "probabilities": {
            class_name: float(probabilities[index])
            for index, class_name in enumerate(class_names)
        }
    }


def train_and_evaluate(config, config_dir):
    """Train the model, select it on validation, and evaluate on test."""
    data_config = config["data"]
    model_config = config["model"]
    training_config = config["training"]
    split_config = data_config["splits"]
    class_names = data_config["classes"]

    image_root = resolve_path(config_dir, data_config["image_root"])
    kl_label_root = resolve_path(config_dir, data_config["kl_label_root"])
    output_dir = resolve_path(config_dir, config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.pt"

    seed = int(training_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(training_config["amp"]) and device.type == "cuda"
    print(f"Device: {device}; mixed precision: {use_amp}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    image_size = int(model_config["image_size"])
    dataset_by_split, _ = build_datasets(
        image_root,
        kl_label_root,
        split_config,
        class_names,
        image_size
    )
    for split_name in ("train", "val", "test"):
        print(f"{split_name}: {len(dataset_by_split[split_name])} images")

    train_dataset = dataset_by_split["train"]
    class_counts = np.bincount(
        [label for _, label in train_dataset.samples],
        minlength=len(class_names),
    )
    if np.any(class_counts == 0):
        raise ValueError(f"Missing training examples for a class: {class_counts.tolist()}")
    print("Train class counts:", dict(zip(class_names, class_counts.tolist())))

    class_weights = None
    effective_class_weights = None
    class_weight_multipliers = training_config.get("class_weight_multipliers", {})
    if not isinstance(class_weight_multipliers, dict):
        raise ValueError("'training.class_weight_multipliers' must be a mapping.")
    if bool(training_config["class_weighted_loss"]):
        # Give more loss weight to underrepresented KL grades.
        class_weights = len(train_dataset) / (
            len(class_names) * torch.tensor(class_counts, dtype=torch.float32)
        )
        for class_name, multiplier in class_weight_multipliers.items():
            if class_name not in class_names:
                raise ValueError(f"Unknown class in class_weight_multipliers: {class_name}")
            multiplier = float(multiplier)
            if not math.isfinite(multiplier) or multiplier <= 0:
                raise ValueError(f"Weight multiplier must be positive and finite: {class_name}")
            class_weights[class_names.index(class_name)] *= multiplier
        class_weights = class_weights.to(device)
        effective_class_weights = [float(value) for value in class_weights.cpu()]
        print(
            "Class weights:",
            [round(value, 3) for value in effective_class_weights],
        )
    elif class_weight_multipliers:
        raise ValueError("Class weight multipliers require class_weighted_loss to be enabled.")

    generator = torch.Generator()
    generator.manual_seed(seed)
    batch_size = int(training_config["batch_size"])
    num_workers = int(training_config["num_workers"])
    loaders = {
        "train": DataLoader(
            train_dataset,
            batch_size = batch_size,
            shuffle = True,
            num_workers = num_workers,
            pin_memory = device.type == "cuda",
            generator = generator,
        ),
        "val": DataLoader(
            dataset_by_split["val"],
            batch_size = batch_size,
            shuffle = False,
            num_workers = num_workers,
            pin_memory = device.type == "cuda",
        ),
        "test": DataLoader(
            dataset_by_split["test"],
            batch_size = batch_size,
            shuffle = False,
            num_workers = num_workers,
            pin_memory = device.type == "cuda",
        ),
    }

    model = make_model(
        architecture = str(model_config["architecture"]),
        pretrained = bool(model_config["pretrained"]),
        weights_name = str(model_config["weights"]),
        num_classes = len(class_names),
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay = float(training_config["weight_decay"]),
    )
    scaler = GradScaler("cuda", enabled=use_amp)

    epochs = int(training_config["epochs"])
    patience = int(training_config["patience"])
    selection_metric = training_config.get("selection_metric", "quadratic_kappa")
    best_score = -float("inf")
    best_macro_f1 = -float("inf")
    epochs_without_improvement = 0
    history = []
    print(f"Checkpoint selection metric: {selection_metric}")

    for epoch in range(1, epochs + 1):
        train_metrics, _, _ = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            use_amp,
            optimizer = optimizer,
            scaler = scaler
        )
        val_metrics, _, _ = run_epoch(
            model,
            loaders["val"],
            criterion,
            device,
            use_amp,
        )
        history_row = {"epoch": epoch}
        history_row.update({f"train_{key}": value for key, value in train_metrics.items()})
        history_row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(history_row)

        # Select checkpoints with the configured validation metric, never test.
        val_qwk = val_metrics["quadratic_kappa"]
        val_macro_f1_value = val_metrics["macro_f1"]
        if val_macro_f1_value is None:
            raise RuntimeError("Validation did not produce a macro-F1 score.")
        selected_val_score = val_metrics[selection_metric]
        if selected_val_score is None:
            score = -1.0
        else:
            score = float(selected_val_score)
        val_macro_f1 = val_macro_f1_value
        improved = score > best_score or (score == best_score and val_macro_f1 > best_macro_f1)
        if improved:
            best_score = score
            best_macro_f1 = val_macro_f1
            epochs_without_improvement = 0
            torch.save(
                {
                    "architecture": model_config["architecture"],
                    "class_names": class_names,
                    "image_size": image_size,
                    "imagenet_mean": (0.485, 0.456, 0.406),
                    "imagenet_std": (0.229, 0.224, 0.225),
                    "model_state_dict": model.state_dict(),
                    "class_weights": effective_class_weights,
                    "class_weight_multipliers": class_weight_multipliers,
                    "selection_metric": selection_metric,
                    "best_validation_score": score,
                    "best_val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "best_val_quadratic_kappa": val_qwk,
                    "best_val_macro_f1": best_macro_f1,
                },
                checkpoint_path
            )
        else:
            epochs_without_improvement += 1

        per_class_recall = ", ".join(
            f"KL{class_index}={val_metrics[f'recall_{class_index}']:.3f}"
            for class_index in range(len(class_names))
        )
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss={train_metrics['loss']:.4f}, "
            f"macro-F1={train_metrics['macro_f1']:.4f} | "
            f"val loss={val_metrics['loss']:.4f}, "
            f"balanced-acc={val_metrics['balanced_accuracy']:.4f}, "
            f"macro-F1={val_macro_f1:.4f}, recalls=[{per_class_recall}], "
            f"QWK={val_qwk if val_qwk is not None else 'N/A'}"
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {patience} epochs without validation improvement.")
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training finished without producing a best checkpoint.")

    history_path = output_dir / "training_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.DictWriter(history_file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(checkpoint_path, map_location = device, weights_only = True)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Evaluate the selected checkpoint on the test split once.
    test_metrics, y_true, y_pred = run_epoch(
        model,
        loaders["test"],
        criterion,
        device,
        use_amp
    )
    test_results = {
        "test_split": "Data/test",
        "class_weights": effective_class_weights,
        "class_weight_multipliers": class_weight_multipliers,
        "selection_metric": selection_metric,
        "test_metrics": test_metrics,
        "best_validation": {
            "selection_metric": checkpoint["selection_metric"],
            "selection_score": checkpoint["best_validation_score"],
            "balanced_accuracy": checkpoint["best_val_balanced_accuracy"],
            "quadratic_kappa": checkpoint["best_val_quadratic_kappa"],
            "macro_f1": checkpoint["best_val_macro_f1"],
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names = [f"KL {name}" for name in class_names],
            output_dict = True,
            zero_division = 0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
        ).tolist(),
    }
    metrics_path = output_dir / "test_metrics.json"
    metrics_path.write_text(
        json.dumps(test_results, indent = 2, allow_nan = False),
        encoding = "utf-8",
    )

    print("Test metrics:", json.dumps(test_metrics, indent = 2))
    print("Per-class report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names = [f"KL {name}" for name in class_names],
            zero_division = 0
        )
    )
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Training history: {history_path}")


def parse_args():
    """Parse command-line options for training and inference."""
    parser = argparse.ArgumentParser(description="Train or run inference with the KL image classifier.")
    parser.add_argument(
        "--config",
        type = Path,
        default = Path(__file__).with_name("classifier_config.yml"),
        help = "Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--predict",
        type = Path,
        help = "Predict the KL grade for one image instead of training.",
    )
    parser.add_argument(
        "--checkpoint",
        type = Path,
        help = "Checkpoint to use for inference; defaults to the configured output directory.",
    )
    return parser.parse_args()


def main():
    """Load configuration and start training or single-image inference."""
    args = parse_args()
    config_path = args.config.resolve()
    config = load_config(config_path)
    config_dir = config_path.parent

    if args.predict is not None:
        configured_output = resolve_path(config_dir, config["output"]["directory"])
        checkpoint_path = (
            args.checkpoint.resolve()
            if args.checkpoint is not None
            else configured_output / "best.pt"
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        prediction = predict_image(args.predict.resolve(), checkpoint_path, device)
        print(json.dumps(prediction, indent = 2))
        return

    train_and_evaluate(config, config_dir)


if __name__ == "__main__":
    main()
