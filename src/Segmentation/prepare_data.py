"""This script chooses 200/100/100 image from train/val/test respectively, preparing for segmentation."""


from pathlib import Path
import random
import shutil

seed = 10
random.seed(seed)

data_dir = Path(__file__).resolve().parents[2] / "Data"
output_dir = Path(__file__).resolve().parent / "data_segmentation"

for split in ("train", "val", "test"):
    split_dir = data_dir / split
    target_dir = output_dir / split

    # Create image and mask folders
    (target_dir / "images").mkdir(parents=True, exist_ok = True)
    (target_dir / "masks").mkdir(parents=True, exist_ok = True)

    # Number of images per class
    num_samples = 40 if split == "train" else 20

    for kl in ("0", "1", "2", "3", "4"):
        kl_dir = split_dir / kl

        # Get images
        images = [p for p in kl_dir.iterdir() if p.suffix.lower() == ".png"]

        # Random sampling
        selected = random.sample(images, num_samples)

        # Copy images
        for image in selected:
            shutil.copy2(image, target_dir / "images" / image.name)

        print(f"{split} - class {kl}: {len(selected)} images")

                
                  
        


    