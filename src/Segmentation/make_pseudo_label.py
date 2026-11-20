"""This script uses trained model to make pseudolabel for a bigger segmentation task."""

from pathlib import Path
from ultralytics import YOLO
import shutil
import filecmp

data_dir = Path(__file__).resolve().parents[2] / "Data"
output_dir = Path(__file__).resolve().parent / "data_segmentation"

model_path = Path(__file__).resolve().parent / "runs" / "finetune_yolo11n_seg" / "weights" / "best.pt"

if not model_path.is_file():
    raise FileNotFoundError(f"Not found: {model_path}")

model = YOLO(str(model_path))
print("Model classes:", model.names)

def create_pseudo_mask(model, image_path, label_path, confident_threshold):
    """Make pseudo mask from the trained model."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Not found: {image_path}")

    if label_path.exists():
        raise FileExistsError(f"Label exists: {label_path}")

    results = model.predict(
        source = str(image_path),
        conf = confident_threshold,
        verbose = False
    )


    result = results[0]
    lines = []
    if result.masks is not None:

        class_ids = result.boxes.cls.tolist()
        polygons = result.masks.xyn

        for class_id, polygon in zip(class_ids, polygons):
            class_id = int(class_id)

            coordinates = " ".join( f"{float(x):.6f} {float(y):.6f}" for x, y in polygon)
            lines.append(f"{class_id} {coordinates}")

    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding = "utf-8",)
    return len(lines)



confident_threshold = 0.25 


for split in ("train", "val", "test"):
    split_dir = data_dir / split
    target_dir = output_dir / split
    label_dir = target_dir / "labels"
    image_dir = target_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    label_dir.mkdir(parents = True, exist_ok = True)
    existing_label_stems = {label.stem for label in label_dir.glob("*.txt")}
    images_to_label = []

    for kl in ("0", "1", "2", "3", "4"):
        kl_dir = split_dir / kl


        images = [image for image in kl_dir.iterdir() if image.is_file() and image.suffix.lower() == ".png"]
        unlabeled_images = [image for image in images if image.stem not in existing_label_stems]
        images_to_label.extend(unlabeled_images)

        print(
            f"{split}/KL {kl}: "
            f"{len(unlabeled_images)} need to create mask."
            f"{len(images) - len(unlabeled_images)} have mask."
        )

    print(f"{split}: Total {len(images_to_label)} need to create mask.")
    for image_path in images_to_label:
        destination_image = image_dir / image_path.name
        label_path = label_dir / f"{image_path.stem}.txt"

        if destination_image.exists():
            if not filecmp.cmp(image_path, destination_image, shallow = False):
                raise FileExistsError(f"Image exists but not in the same source: {destination_image}")
        else:
            shutil.copy2(image_path, destination_image)

        mask_count = create_pseudo_mask(
            model,
            image_path,
            label_path,
            confident_threshold
        )
        existing_label_stems.add(image_path.stem)
        print(f"{split}: {image_path.name} —  {mask_count} mask")

