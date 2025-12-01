"""Bounding box utilities for oriented bounding box calculation."""

from typing import List, Optional, Tuple

import cv2
import numpy as np


def mask_to_bbox(
    mask: np.ndarray, threshold: float = 0.5
) -> List[Tuple[float, float, float, float]]:
    """
    Convert a binary segmentation mask to axis-aligned bounding boxes.

    Args:
        mask: Binary segmentation mask as numpy array (H, W) with values 0 or 1/255

    Returns:
        List of bounding boxes, each as (x1, y1, x2, y2) in pixel coordinates
        Returns empty list if no contours found
    """
    # Ensure mask is uint8 and binary (0 or 255)
    if mask.dtype != np.uint8:
        if mask.max() <= 1.0:
            mask = (mask * 255).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

    # Ensure binary mask (0 or 255) for cv2.findContours
    mask = (mask > 255 * threshold).astype(np.uint8)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    bboxes = []

    for contour in contours:
        # Skip very small contours
        if len(contour) < 3:
            continue

        # Get axis-aligned bounding box
        x, y, w, h = cv2.boundingRect(contour)
        x2 = x + w
        y2 = y + h

        bboxes.append((float(x), float(y), float(x2), float(y2)))

    return bboxes


def mask_to_oriented_bbox(
    mask: np.ndarray,
    confidence_map: Optional[np.ndarray] = None,
    conf_threshold: float = 0.5,
    min_component_area: int = 10,
    connectivity: int = 8,
) -> List[Tuple[float, float, float, float, float]]:
    """
    Convert a binary segmentation mask to oriented bounding boxes.

    Args:
        mask: Binary segmentation mask as numpy array (H, W)
        confidence_map: Optional confidence map aligned with the mask. When provided,
            clustering operates on this map instead of the raw mask values.
        conf_threshold: Confidence threshold (0-1) used to decide which pixels belong
            to a cluster.
        min_component_area: Minimum pixel area for a connected component to be
            considered valid.
        connectivity: Pixel connectivity (4 or 8) passed to OpenCV when clustering.

    Returns:
        List of oriented bounding boxes, each as (center_x, center_y, width, height, angle_degrees)
        Returns empty list if no contours found
    """
    if mask is None or mask.size == 0:
        return []

    confidence_source = confidence_map if confidence_map is not None else mask

    # Normalize confidence source to [0, 1]
    confidence = confidence_source.astype(np.float32)
    max_val = confidence.max()
    if max_val > 0:
        if max_val > 1.0:
            confidence = confidence / 255.0
    else:
        return []

    confidence = np.clip(confidence, 0.0, 1.0)

    # Threshold to keep only the confident pixels and convert to uint8 mask
    clustered_mask = (confidence >= conf_threshold).astype(np.uint8)
    if clustered_mask.max() == 0:
        return []

    num_components, labels, stats, _ = cv2.connectedComponentsWithStats(
        clustered_mask, connectivity=connectivity
    )

    oriented_bboxes = []

    for component_idx in range(1, num_components):
        area = stats[component_idx, cv2.CC_STAT_AREA]
        if area < min_component_area:
            continue

        component_mask = np.where(labels == component_idx, 255, 0).astype(np.uint8)

        contours, _ = cv2.findContours(
            component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        contour = max(contours, key=cv2.contourArea)
        if len(contour) < 5:
            continue

        rect = cv2.minAreaRect(contour)
        center, (w, h), angle = rect
        oriented_bboxes.append((center[0], center[1], w, h, angle))

    return oriented_bboxes


def normalize_bbox(
    bbox: Tuple[float, float, float, float], image_width: int, image_height: int
) -> Tuple[float, float, float, float]:
    """
    Normalize bounding box coordinates to [0, 1] range.

    Args:
        bbox: Bounding box as (x1, y1, x2, y2)
        image_width: Original image width
        image_height: Original image height

    Returns:
        Normalized bounding box as (x1, y1, x2, y2) in [0, 1] range
    """
    x1, y1, x2, y2 = bbox
    return (x1 / image_width, y1 / image_height, x2 / image_width, y2 / image_height)


def denormalize_bbox(
    bbox: Tuple[float, float, float, float], image_width: int, image_height: int
) -> Tuple[float, float, float, float]:
    """
    Denormalize bounding box coordinates from [0, 1] to pixel coordinates.

    Args:
        bbox: Normalized bounding box as (x1, y1, x2, y2) in [0, 1] range
        image_width: Target image width
        image_height: Target image height

    Returns:
        Denormalized bounding box as (x1, y1, x2, y2) in pixel coordinates
    """
    x1, y1, x2, y2 = bbox
    return (x1 * image_width, y1 * image_height, x2 * image_width, y2 * image_height)


def corners_to_obb5(pts: list | np.ndarray) -> List[float]:
    """
    pts: 4x2 array of corner points in order
         (either clockwise or counter-clockwise)
    returns: [cx, cy, w, h, angle] (in degrees)
    """

    pts = np.asarray(pts, dtype=float)

    # 1) center
    cx = pts[:, 0].mean()
    cy = pts[:, 1].mean()

    # 2) pick one edge direction (p1 → p2)
    edge1 = pts[1] - pts[0]
    edge2 = pts[2] - pts[1]

    # lengths
    w = np.linalg.norm(edge1)
    h = np.linalg.norm(edge2)

    # 3) angle of the first edge
    theta = np.arctan2(edge1[1], edge1[0])

    # -------------------------------
    # Normalize θ to be in [-π/2, 0)
    # -------------------------------
    # 1) Wrap angle to [-π, π)
    theta = (theta + np.pi) % (2 * np.pi) - np.pi

    # 2) Convert representation so that width is the long edge
    #    (optional depending on your convention)
    if theta < -np.pi / 2:
        # Rotate by +90° and swap w/h
        theta += np.pi / 2
        w, h = h, w
    elif theta >= 0:
        # Rotate by -90° and swap w/h
        theta -= np.pi / 2
        w, h = h, w

    return [cx, cy, w, h, np.rad2deg(theta)]  # type: ignore


def obb5_to_corners(cx, cy, w, h, theta):
    """
    Convert oriented bounding box (cx, cy, w, h, theta) to its 4 corner points.
    theta is in radians and expected in [-pi/2, 0)

    Returns: 4x2 array of corner points in CCW order
    """

    # half sizes
    dw = w / 2.0
    dh = h / 2.0

    # local corners before rotation (centered at 0,0)
    # CCW order: bottom-left, bottom-right, top-right, top-left
    local = np.array([[-dw, -dh], [dw, -dh], [dw, dh], [-dw, dh]])

    # rotation matrix
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    R = np.array([[cos_t, -sin_t], [sin_t, cos_t]])

    # rotate + translate
    pts = (R @ local.T).T
    pts[:, 0] += cx
    pts[:, 1] += cy

    return pts
