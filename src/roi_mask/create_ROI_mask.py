"""This script create ROI mask for GAN tasks."""

import cv2
import numpy as np

def segment_image(image_dir, model, confidence):
    """This function calls a segmentation model to segment an image."""

    if model is None:
        raise ValueError("Model has to be selected.")
    if image_dir is None:
        raise ValueError("Image path must be provided.")

    image = cv2.imread(str(image_dir))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_dir}")

    results = model.predict(source = image, conf = confidence, verbose = False)
    result = results[0]

    if result.boxes is None or result.masks is None:
        raise ValueError("The model did not return segmentation masks.")

    return image, result


def create_binary_mask(image, result):
    """This function creates binary mask, preparing for finding contour task later."""
    height, width = image.shape[:2]
    # Create zero mask
    femur_mask = np.zeros((height, width), dtype = np.uint8)
    tibia_mask = np.zeros((height, width), dtype = np.uint8)

    # Reverse the mapping
    names = result.names
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    class_ids = {class_name.strip().lower(): int(class_id) for class_id, class_name in names.items()}

    if "femur" not in class_ids or "tibia" not in class_ids:
        raise ValueError(f"Model classes must include femur and tibia; got {names}.")

    # Merge the mask in to the corresponding one.
    for class_tensor, mask_tensor in zip(result.boxes.cls, result.masks.data):
        class_id = int(class_tensor.item())

        mask = mask_tensor.detach().cpu().numpy()
        binary_mask = (mask > 0.5).astype(np.uint8) * 255

        if binary_mask.shape != (height, width):
            binary_mask = cv2.resize(
                        binary_mask,
                        (width, height),
                        interpolation = cv2.INTER_NEAREST
                        )

        if class_id == class_ids["femur"]:
            femur_mask = np.maximum(femur_mask, binary_mask)
        elif class_id == class_ids["tibia"]:
            tibia_mask = np.maximum(tibia_mask, binary_mask)
        else:
            raise ValueError(f"Unexpected model class ID: {class_id}")

    if not np.any(femur_mask) or not np.any(tibia_mask):
        raise ValueError("The model must detect both femur and tibia.")

    return femur_mask, tibia_mask


def create_joint_gap_mask(femur_mask, tibia_mask):
    """Create a mask for the visible gap between the femur and tibia."""
    if femur_mask.ndim != 2 or tibia_mask.ndim != 2:
        raise ValueError("Femur and tibia masks must be two-dimensional.")
    if femur_mask.shape != tibia_mask.shape:
        raise ValueError("Femur and tibia masks must have matching dimensions.")

    height, width = femur_mask.shape
    # Image y-coordinates increase downward, so max y is the femur's lower edge.
    y_coordinates = np.arange(height)[:, np.newaxis]
    femur_bottom = np.where(femur_mask > 0, y_coordinates, -1).max(axis=0)
    tibia_top = np.where(tibia_mask > 0, y_coordinates, height).min(axis=0)
    # Keep columns where both bones exist and there is at least one gap pixel.
    valid_columns = ((femur_bottom >= 0) & (tibia_top < height) & (femur_bottom + 1 < tibia_top))
    if not np.any(valid_columns):
        raise ValueError("No vertical joint gap was found between the bone masks.")

    # Exclude unusually wide gaps that likely come from segmentation at the edges.
    gap_heights = tibia_top - femur_bottom - 1
    lower_quartile, upper_quartile = np.percentile(gap_heights[valid_columns], (25, 75))
    max_gap_height = upper_quartile + 1.5 * (upper_quartile - lower_quartile)
    valid_columns &= gap_heights <= max_gap_height

    # Fill only the pixels between the two bone edges in each valid column.
    gap_mask = np.zeros((height, width), dtype = np.uint8)
    for x_coordinate in np.flatnonzero(valid_columns):
        gap_mask[femur_bottom[x_coordinate] + 1:tibia_top[x_coordinate], x_coordinate] = 255

    return gap_mask


def extract_contours(femur_mask, tibia_mask):
    """Extract contours from masks. The algorithm stands behind cv2.findContours is Suzuki Algorithm"""
    femur_contours, _ = cv2.findContours(
        femur_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )
    tibia_contours, _ = cv2.findContours(
        tibia_mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not femur_contours or not tibia_contours:
        raise ValueError("Could not find contours for both bones.")

    return femur_contours, tibia_contours

def select_contiguous_segments(contour, selected):
    """Split selected contour points into connected segments."""
    points = contour.reshape(-1, 2)
    indices = np.flatnonzero(selected)
    if indices.size == 0:
        return []

    segments = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    if (len(segments) > 1 and segments[0][0] == 0 and segments[-1][-1] == len(points) - 1):
        # The contour is cyclic, so join the selected tail and head in contour order.
        segments = [np.concatenate((segments[-1], segments[0])), *segments[1:-1]]

    return [points[segment] for segment in segments if len(segment) > 1]


def select_joint_facing_points(femur_contours, tibia_contours):
    """Select the contour halves facing the knee-joint gap."""
    femur_contour = max(femur_contours, key = cv2.contourArea)
    tibia_contour = max(tibia_contours, key = cv2.contourArea)

    femur_points = femur_contour.reshape(-1, 2)
    tibia_points = tibia_contour.reshape(-1, 2)

    femur_mean_y = femur_points[:, 1].mean()
    tibia_mean_y = tibia_points[:, 1].mean()

    femur_segments = select_contiguous_segments(femur_contour, femur_points[:, 1] >= femur_mean_y)
    tibia_segments = select_contiguous_segments(tibia_contour, tibia_points[:, 1] <= tibia_mean_y)

    return femur_segments, tibia_segments


def draw_joint_contours(image_shape, femur_segments, tibia_segments):
    """Draw the selected open contours on a black binary canvas."""
    height, width = image_shape[:2]
    contour_mask = np.zeros((height, width), dtype = np.uint8)

    if not femur_segments or not tibia_segments:
        raise ValueError("Joint-facing contour points cannot be empty.")

    for segment in (*femur_segments, *tibia_segments):
        cv2.polylines(
            contour_mask,
            [segment.astype(np.int32).reshape(-1, 1, 2)],
            isClosed=False,
            color = 255,
            thickness = 1
        )

    return contour_mask

def dilate_contour_mask(contour_mask, kernel_size):
    """Expand the white contour lines in a binary mask."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd number.")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    return cv2.dilate(contour_mask, kernel, iterations = 1)

def blur_contour_mask(dilated_mask, blur_kernel_size, sigma):
    """Apply Gaussian blur to soften the edges of a dilated mask."""
    if blur_kernel_size <= 0 or blur_kernel_size % 2 == 0:
        raise ValueError("blur_kernel_size must be a positive odd number.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    return cv2.GaussianBlur(
        dilated_mask,
        (blur_kernel_size, blur_kernel_size),
        sigmaX = sigma,
    )

def apply_roi_mask(image, soft_mask):
    """Blend the ROI toward white while preserving the unmasked image."""
    if image.shape[:2] != soft_mask.shape:
        raise ValueError("Image and ROI mask dimensions must match.")

    image_float = image.astype(np.float32) / 255.0
    mask_float = soft_mask.astype(np.float32) / 255.0

    mask_float = mask_float[..., np.newaxis]
    masked_image = image_float * (1.0 - mask_float) + mask_float
    return np.clip(masked_image * 255.0, 0, 255).astype(np.uint8)
