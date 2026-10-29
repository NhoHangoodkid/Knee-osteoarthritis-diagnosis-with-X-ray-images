from pathlib import Path
import cv2
from collections import Counter
import hashlib
import numpy as np
import re

data_dir = Path(__file__).resolve().parents[2] / "Data"

# Count all files in the data
all_files = [path for path in data_dir.rglob("*") if path.is_file()]
print(f"Total files: {len(all_files)}")

# Count the number of files in each split
for split in ("train", "val", "test", "auto_test"):
    split_dir = data_dir / split
    file_count = sum(1 for path in split_dir.rglob("*") if path.is_file())
    print(f"{split}: {file_count}")

    for kl in ("0", "1", "2", "3", "4"):
        kl_dir = split_dir / kl
        kl_count = sum(1 for path in kl_dir.rglob("*") if path.is_file())
        print(f"KL {kl}: {kl_count}")
        print(f"Percent: {kl_count/file_count *100}")

# Check file extension
extensions = set()

for file in all_files: 
    extensions.add(file.suffix.lower())

print(extensions)

# Check image
shape_counts = Counter()
gray_count = 0
color_count = 0
other_count = 0

for file in all_files:
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)

    shape_counts[image.shape] += 1

    if image.ndim == 2:
        gray_count += 1
    elif image.ndim == 3 and image.shape[2] == 3:
        color_count += 1
    else:
        other_count += 1

print("Shape and the number of image:")
for shape, count in shape_counts.items():
    print(f"{shape}: {count}")

print(f"Grayscale: {gray_count}")
print(f"3 channel: {color_count}")
print(f"Others: {other_count}")

# Check duplicated image
def sha256_image(image):
    """Sha256 image for checking duplicates."""
    image_np = np.asarray(image)
    hasher = hashlib.sha256()

    hasher.update(str(image_np.shape).encode())
    hasher.update(str(image_np.dtype).encode())
    hasher.update(image_np.tobytes())

    return hasher.hexdigest()

seen_hashes = {}

for file in all_files:
    image = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)

    image_hash = sha256_image(image)

    if image_hash in seen_hashes:
        print("Duplicate:")
        print(f"Last file: {seen_hashes[image_hash]}")
        print(f"This file:   {file}")
    else:
        seen_hashes[image_hash] = file

print(f"checked: {len(seen_hashes)} image ")


# Check name of file
name_to_paths = {}
patient_to_paths = {}
patient_to_splits = {}
unrecognized_names = []

name_pattern = re.compile(r"(\d+)(?:_[12]|[LR])$", re.IGNORECASE)

for file in all_files:
    relative_path = file.relative_to(data_dir)
    parts = relative_path.parts

    # Save files that have the same name
    name_to_paths.setdefault(file.name.lower(), []).append(file)

    # Take the patient id from the file not inclduding the extension
    match = name_pattern.fullmatch(file.stem)
    if match is None:
        unrecognized_names.append(file)
        continue

    patient_id = match.group(1)
    split = parts[0]  # train, val, test, auto_test

    patient_to_paths.setdefault(patient_id, []).append(file)
    patient_to_splits.setdefault(patient_id, set()).add(split)

duplicate_names = [paths for paths in name_to_paths.values() if len(paths) > 1]

patients_in_multiple_splits = {patient_id: splits for patient_id, splits in patient_to_splits.items() if len(splits) > 1}

print(f"Duplicate name: {len(duplicate_names)}")
for paths in duplicate_names[:10]:
    print("The name of duplicate file:")
    for path in paths:
        print(f"  {path.relative_to(data_dir)}")

print(f"Patient ID is readable: {len(patient_to_paths)}")
print(f"Patient ID in different groups: {len(patients_in_multiple_splits)}")
for patient_id, splits in list(patients_in_multiple_splits.items())[:10]:
    print(f"  {patient_id}: {', '.join(sorted(splits))}")

print(f"The name is not expected: {len(unrecognized_names)}")
for file in unrecognized_names[:10]:
    print(f"  {file.relative_to(data_dir)}")