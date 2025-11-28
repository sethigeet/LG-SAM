"""Bounding box utilities for oriented bounding box calculation."""

from typing import List, Tuple

import cv2
import numpy as np


def mask_to_bbox(mask: np.ndarray) -> List[Tuple[float, float, float, float]]:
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
    mask = (mask > 0).astype(np.uint8) * 255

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
) -> List[Tuple[float, float, float, float, float]]:
    """
    Convert a binary segmentation mask to oriented bounding boxes.

    Args:
        mask: Binary segmentation mask as numpy array (H, W) with values 0 or 1/255

    Returns:
        List of oriented bounding boxes, each as (center_x, center_y, width, height, angle_degrees)
        Returns empty list if no contours found
    """
    # Ensure mask is uint8 and binary (0 or 255)
    if mask.dtype != np.uint8:
        if mask.max() <= 1.0:
            mask = (mask * 255).astype(np.uint8)
        else:
            mask = mask.astype(np.uint8)

    # Ensure binary mask (0 or 255) for cv2.findContours
    mask = (mask > 0).astype(np.uint8) * 255

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    oriented_bboxes = []

    for contour in contours:
        # Skip very small contours
        if len(contour) < 5:
            continue

        # Get minimum area rectangle
        rect = cv2.minAreaRect(contour)

        # rect format: ((center_x, center_y), (width, height), angle)
        # Note: angle is in degrees, and width/height might be swapped
        center, (w, h), angle = rect

        # Normalize angle to [-90, 0] range (OpenCV convention)
        # We'll keep it as is for now, but note that width/height might be swapped
        # when angle is not 0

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
