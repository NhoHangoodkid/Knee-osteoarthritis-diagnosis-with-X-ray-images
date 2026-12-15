from pathlib import Path
import shutil
import sys

import cv2

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.roi_mask.create_ROI_mask import (
    apply_roi_mask,
    blur_contour_mask,
    create_binary_mask,
    create_joint_gap_mask,
    dilate_contour_mask,
    segment_image,
)


output_dir = Path(__file__).resolve().parent / "Data_GAN"


def prepare_data():
    from ultralytics import YOLO

    data_dir = Path(__file__).resolve().parents[2] / "Data"
    model_path = (
        Path(__file__).resolve().parents[1]
        / "Segmentation"
        / "runs"
        / "finetune_yolo11n_seg-2"
        / "weights"
        / "best.pt"
    )
    model = YOLO(str(model_path))

    for split in ("train", "val", "test"):
        # Use KL 0 only, while keeping train, validation, and test separate.
        source_dir = data_dir / split / "0"
        if not source_dir.is_dir():
            raise FileNotFoundError(f"KL 0 data directory not found: {source_dir}")

        target_dir = output_dir / split
        original_dir = target_dir / "original"
        masked_dir = target_dir / "masked"
        mask_dir = target_dir / "mask"
        original_dir.mkdir(parents = True, exist_ok = True)
        masked_dir.mkdir(parents = True, exist_ok = True)
        mask_dir.mkdir(parents = True, exist_ok = True)

        images = sorted(image for image in source_dir.iterdir() if image.is_file() and image.suffix.lower() == ".png")

        for image_path in images:
            # Segment the bones and build a soft mask from the joint gap.
            image, result = segment_image(image_path, model, confidence = 0.25)
            femur_mask, tibia_mask = create_binary_mask(image, result)
            gap_mask = create_joint_gap_mask(femur_mask, tibia_mask)
            dilated_mask = dilate_contour_mask(gap_mask, kernel_size = 41)
            soft_mask = blur_contour_mask(
                dilated_mask,
                blur_kernel_size = 31,
                sigma = 7.0
            )
            masked_image = apply_roi_mask(image, soft_mask)
            shutil.copy2(image_path, original_dir / image_path.name)
            masked_path = masked_dir / image_path.name
            if not cv2.imwrite(str(masked_path), masked_image):
                raise OSError(f"Could not write masked image: {masked_path}")
            mask_path = mask_dir / image_path.name
            if not cv2.imwrite(str(mask_path), soft_mask):
                raise OSError(f"Could not write ROI mask: {mask_path}")

        print(f"{split}: prepared {len(images)} KL 0 image pairs.")


if __name__ == "__main__":
    prepare_data()
