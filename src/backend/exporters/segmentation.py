"""ONNX export and smoke test for Ultralytics YOLO segmentation."""

from pathlib import Path
import shutil

import numpy as np
import onnx

def export_segmentation(settings, output_dir):
    """Export Ultralytics YOLO segmentation as a fixed-batch ONNX model."""
    from ultralytics import YOLO

    model = YOLO(str(settings.segmentation_checkpoint))
    exported_path = model.export(
        format="onnx",
        imgsz=settings.segmentation_image_size,
        batch=2,
        dynamic=False,
        simplify=False,
        device="cpu",
        nms=False,
    )
    source_path = Path(exported_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Ultralytics did not create its ONNX export: {source_path}")

    output_path = output_dir / "segmentation.onnx"
    # Ultralytics may write beside the checkpoint; collect the artifact in the export directory.
    if source_path.resolve() != output_path.resolve():
        shutil.copy2(source_path, output_path)
    onnx.checker.check_model(onnx.load(str(output_path)))

    exported_model = YOLO(str(output_path))
    # A two-image smoke test catches export/runtime incompatibilities before deployment.
    smoke_results = list(
        exported_model.predict(
            source=[
                np.zeros((settings.segmentation_image_size,) * 2 + (3,), dtype=np.uint8),
                np.zeros((settings.segmentation_image_size,) * 2 + (3,), dtype=np.uint8),
            ],
            imgsz=settings.segmentation_image_size,
            device="cpu",
            verbose=False,
        )
    )
    if len(smoke_results) != 2:
        raise RuntimeError("The exported YOLO ONNX model failed its two-image smoke test.")
    print(f"Exported and smoke-tested: {output_path}")
    return output_path
