from pathlib import Path
import shutil

import cv2

from src.roi_mask.create_ROI_mask import (
    apply_roi_mask,
    blur_contour_mask,
    create_binary_mask,
    data_dir,
    dilate_contour_mask,
    draw_joint_contours,
    extract_contours,
    model,
    segment_image,
    select_joint_facing_points
)


output_dir = Path(__file__).resolve().parent / "Data_GAN"


def prepare_data():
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
            # Segment the bones and build a soft mask around the joint-facing contours.
            image, result = segment_image(image_path, model, confidence = 0.25)
            femur_mask, tibia_mask = create_binary_mask(image, result)
            femur_contours, tibia_contours = extract_contours(
                femur_mask,
                tibia_mask
            )
            femur_segments, tibia_segments = select_joint_facing_points(
                femur_contours,
                tibia_contours
            )
            contour_mask = draw_joint_contours(
                image.shape,
                femur_segments,
                tibia_segments
            )
            dilated_mask = dilate_contour_mask(contour_mask, kernel_size = 41)
            soft_mask = blur_contour_mask(
                dilated_mask,
                blur_kernel_size = 31,
                sigma = 7.0
            )
            # Save the exact mask so the reconstruction model receives it as input.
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
