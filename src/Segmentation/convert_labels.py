"""This script converts json label to YOLO format."""

from pathlib import Path
import json 


data_dir = Path(__file__).resolve().parent / "data_segmentation"
output_dir = data_dir

class_label = {"femur": 0, "tibia": 1}

def convert_label(json_mask_file, txt_label_file):
    """This function converts json mask to txt format that fits YOLO requirements."""

    # Convert json format to Python object (dict)
    with open(json_mask_file, "r", encoding = "utf-8") as file:
        data = json.load(file)
        width = data["imageWidth"]
        height = data["imageHeight"]
        shapes = data["shapes"]


    # Checking some information
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0):
        raise ValueError("Image width and height must be positive integers.")

    if not isinstance(shapes, list):
        raise ValueError("Shapes must be a list.")

    for index, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            raise ValueError(f"Shape {index} must be an object.")

        label = shape.get("label")
        if not isinstance(label, str) or label.strip().lower() not in class_label:
            raise ValueError(f"Shape {index} has an unsupported label: {label!r}")

        if shape.get("shape_type") != "polygon":
            raise ValueError(f"Shape {index} must be a polygon.")

        points = shape.get("points")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"Shape {index} must have at least 3 points.")

    # Scaling coordinates and creating YOLO segmentation labels
    labels = []
    for index, shape in enumerate(shapes):
        label = shape["label"].strip().lower()
        points = shape["points"]
        coordinates = []

        for point_index, point in enumerate(points):
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError(f"Point {point_index} in shape {index} must contain x and y coordinates.")

            x, y = point
            if (isinstance(x, bool) or not isinstance(x, (int, float)) or isinstance(y, bool) or not isinstance(y, (int, float))):
                raise ValueError(f"Point {point_index} in shape {index} must contain numeric coordinates.")

            tolerance = 1e-6
            if not (-tolerance <= x <= width + tolerance and -tolerance <= y <= height + tolerance):
                raise ValueError(f"Point {point_index} in shape {index} is outside the image.")

            x = min(max(x, 0), width)
            y = min(max(y, 0), height)
            coordinates.extend((f"{x / width:.6f}", f"{y / height:.6f}"))

        class_id = class_label[label]
        labels.append(f"{class_id} " + " ".join(coordinates))

    with open(txt_label_file, "w", encoding = "utf-8") as file:
        if labels:
            file.write("\n".join(labels) + "\n")


for split in ("train", "val", "test"):
    print(f"Split: {split}")
    image_dir = data_dir / split / "images"
    mask_dir = data_dir / split / "masks"
    target_dir = output_dir / split 

    # Create labels folder according to split 
    (target_dir / "labels").mkdir(parents = True, exist_ok = True)

    # Get image and mask to check if there is missing
    images = {p.stem: p for p in image_dir.glob("*.png")}
    masks = list(mask_dir.glob("*.json"))

    for mask_path in masks:
        image_path = images.get(mask_path.stem)
        if image_path is None:
            raise FileNotFoundError(f"Not found image for {mask_path.name}")

        label_path = target_dir / "labels" / f"{mask_path.stem}.txt"
        convert_label(mask_path, label_path)

