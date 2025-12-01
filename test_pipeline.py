import json
import multiprocessing as mp
import random
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from shapely.geometry import Polygon, box
from tqdm import tqdm

from pipelines.qwen_remotesam_sam3 import QwenRemoteSAMSAM3Pipeline


def oriented_bbox_to_corners(
    center_x: float,
    center_y: float,
    width: float,
    height: float,
    angle_degrees: float,
) -> np.ndarray:
    """
    Convert oriented bounding box to 4 corner points.

    Args:
        center_x: Center x coordinate
        center_y: Center y coordinate
        width: Width of the box
        height: Height of the box
        angle_degrees: Rotation angle in degrees

    Returns:
        Array of shape (4, 2) with corner coordinates [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
    """
    # Convert angle to radians
    angle_rad = np.deg2rad(angle_degrees)

    # Half dimensions
    half_w = width / 2.0
    half_h = height / 2.0

    # Define corners relative to center (before rotation)
    corners = np.array(
        [
            [-half_w, -half_h],  # top-left
            [half_w, -half_h],  # top-right
            [half_w, half_h],  # bottom-right
            [-half_w, half_h],  # bottom-left
        ]
    )

    # Rotation matrix
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)
    rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    # Rotate corners
    rotated_corners = corners @ rotation_matrix.T

    # Translate to center
    corners = rotated_corners + np.array([center_x, center_y])

    return corners


def obj_corner_to_polygon(
    obj_corner: List[float], image_width: int, image_height: int
) -> Polygon:
    """
    Convert obj_corner format to a Shapely Polygon.

    Args:
        obj_corner: List of 8 values [x1, y1, x2, y2, x3, y3, x4, y4] in normalized coordinates
        image_width: Image width in pixels
        image_height: Image height in pixels

    Returns:
        Shapely Polygon object
    """
    # Extract coordinates
    coords = np.array(obj_corner).reshape(4, 2).astype(float)

    x_coords = coords[:, 0]
    y_coords = coords[:, 1]

    # Most common case: normalized [0, 1] coordinates
    if (
        np.all(x_coords >= 0)
        and np.all(x_coords <= 1)
        and np.all(y_coords >= 0)
        and np.all(y_coords <= 1)
    ):
        pixel_coords = coords.copy()
        pixel_coords[:, 0] *= image_width
        pixel_coords[:, 1] *= image_height
    # Case with negative values: might be normalized [-1, 1] or relative coordinates
    elif (
        np.min(x_coords) >= -1.5
        and np.max(x_coords) <= 1.5
        and np.min(y_coords) >= -1.5
        and np.max(y_coords) <= 1.5
    ):
        # Try [-1, 1] normalization first
        pixel_coords = coords.copy()
        pixel_coords[:, 0] = ((pixel_coords[:, 0] + 1.0) / 2.0) * image_width
        pixel_coords[:, 1] = ((pixel_coords[:, 1] + 1.0) / 2.0) * image_height
        # If this results in unreasonable coordinates, try alternative
        if np.any(pixel_coords < -image_width * 0.1) or np.any(
            pixel_coords > image_width * 1.1
        ):
            # Alternative: treat as [0, 1] normalized but handle negatives by clipping
            pixel_coords = coords.copy()
            pixel_coords[:, 0] = np.clip(pixel_coords[:, 0], 0, 1) * image_width
            pixel_coords[:, 1] = np.clip(pixel_coords[:, 1], 0, 1) * image_height
    else:
        # Fallback: assume already in pixel coordinates or use clipping
        pixel_coords = coords.copy()
        pixel_coords[:, 0] = np.clip(pixel_coords[:, 0], 0, image_width)
        pixel_coords[:, 1] = np.clip(pixel_coords[:, 1], 0, image_height)

    # Ensure coordinates are within image bounds
    pixel_coords[:, 0] = np.clip(pixel_coords[:, 0], 0, image_width)
    pixel_coords[:, 1] = np.clip(pixel_coords[:, 1], 0, image_height)

    # Create polygon (ensure it's closed)
    return Polygon(pixel_coords)


def polygon_iou(poly1: Polygon, poly2: Polygon) -> float:
    """
    Calculate IoU between two polygons.

    Args:
        poly1: First polygon
        poly2: Second polygon

    Returns:
        IoU value between 0 and 1
    """
    if not poly1.is_valid or not poly2.is_valid:
        # Try to fix invalid polygons
        poly1 = poly1.buffer(0)
        poly2 = poly2.buffer(0)

    if not poly1.is_valid or not poly2.is_valid:
        return 0.0

    try:
        intersection = poly1.intersection(poly2)
        union = poly1.union(poly2)

        if union.area == 0:
            return 0.0

        iou = intersection.area / union.area
        return max(0.0, min(1.0, iou))
    except Exception:
        return 0.0


def match_predictions_to_ground_truth(
    pred_polygons: List[Polygon], gt_polygons: List[Polygon]
) -> List[Tuple[int, int, float]]:
    """
    Match predicted polygons to ground truth polygons using greedy IoU matching.

    Args:
        pred_polygons: List of predicted polygons
        gt_polygons: List of ground truth polygons

    Returns:
        List of tuples (pred_idx, gt_idx, iou) for matched pairs
    """
    if len(pred_polygons) == 0 or len(gt_polygons) == 0:
        return []

    # Calculate IoU matrix
    iou_matrix = np.zeros((len(pred_polygons), len(gt_polygons)))
    for i, pred_poly in enumerate(pred_polygons):
        for j, gt_poly in enumerate(gt_polygons):
            iou_matrix[i, j] = polygon_iou(pred_poly, gt_poly)

    # Greedy matching: match highest IoU pairs first
    matches = []
    used_pred = set()
    used_gt = set()

    # Sort by IoU descending
    sorted_indices = np.dstack(
        np.unravel_index(np.argsort(-iou_matrix.ravel()), iou_matrix.shape)
    )[0]

    for idx in sorted_indices:
        pred_idx = int(idx[0])
        gt_idx = int(idx[1])
        if pred_idx not in used_pred and gt_idx not in used_gt:
            iou = float(iou_matrix[pred_idx, gt_idx])
            if iou > 0:
                matches.append((pred_idx, gt_idx, iou))
                used_pred.add(pred_idx)
                used_gt.add(gt_idx)

    return matches


def visualize_result(
    image: np.ndarray,
    result: dict,
    referring_sentence: str,
    gt_poly: Polygon,
    output_path: str,
) -> None:
    """
    Visualize detection result with referring sentence in header.

    Args:
        image: Original image as BGR numpy array
        result: Detection result dictionary
        referring_sentence: The text prompt used for detection
        gt_poly: Ground truth polygon
        output_path: Path to save the visualization
    """
    # Create copy of image
    vis_image = image.copy()

    # Draw ground truth polygon (blue)
    if gt_poly.is_valid:
        try:
            # Extract coordinates
            if gt_poly.geom_type == "Polygon":
                x, y = gt_poly.exterior.xy
                points = np.array(list(zip(x, y)), dtype=np.int32)
                cv2.polylines(
                    vis_image, [points], isClosed=True, color=(255, 0, 0), thickness=2
                )
            elif gt_poly.geom_type == "MultiPolygon":
                for poly in gt_poly.geoms:
                    x, y = poly.exterior.xy
                    points = np.array(list(zip(x, y)), dtype=np.int32)
                    cv2.polylines(
                        vis_image,
                        [points],
                        isClosed=True,
                        color=(255, 0, 0),
                        thickness=2,
                    )
        except Exception as e:
            print(f"Error drawing GT polygon: {e}")

    # Draw initial bbox (yellow)
    x1, y1, x2, y2 = result["initial_bbox"]
    cv2.rectangle(vis_image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

    # Draw oriented bbox (green)
    center_x, center_y, width, height, angle = result["oriented_bbox"]
    rotated_rect = ((int(center_x), int(center_y)), (int(width), int(height)), angle)
    box_points = cv2.boxPoints(rotated_rect)
    box_points = np.int32(box_points)
    cv2.drawContours(vis_image, [box_points], 0, (0, 255, 0), 2)

    # Overlay mask
    mask = result["mask"]
    if mask is not None:
        colored_mask = np.zeros_like(vis_image, dtype=np.uint8)
        colored_mask[mask == 1] = [0, 255, 0]
        vis_image = cv2.addWeighted(vis_image, 0.7, colored_mask, 0.3, 0)

    # Add header with text and legend
    header_height = 100
    header = np.zeros((header_height, vis_image.shape[1], 3), dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    font_thickness = 2

    # Dynamic font scale for referring sentence
    target_width = vis_image.shape[1] - 20  # 10px padding on each side
    text_size = cv2.getTextSize(referring_sentence, font, font_scale, font_thickness)[0]

    if text_size[0] > target_width:
        font_scale = font_scale * (target_width / text_size[0])

    # 1. Draw referring sentence
    cv2.putText(
        header,
        referring_sentence,
        (10, 40),
        font,
        font_scale,
        (255, 255, 255),
        font_thickness,
    )

    # 2. Draw Legend
    legend_font_scale = 0.5
    legend_thickness = 1

    # Ground Truth - Blue (255, 0, 0)
    cv2.rectangle(header, (10, 60), (30, 80), (255, 0, 0), -1)
    cv2.putText(
        header,
        "Ground Truth",
        (40, 75),
        font,
        legend_font_scale,
        (255, 255, 255),
        legend_thickness,
    )

    # Initial Box - Yellow (0, 255, 255)
    cv2.rectangle(header, (160, 60), (180, 80), (0, 255, 255), -1)
    cv2.putText(
        header,
        "Initial Box",
        (190, 75),
        font,
        legend_font_scale,
        (255, 255, 255),
        legend_thickness,
    )

    # Prediction - Green (0, 255, 0)
    cv2.rectangle(header, (290, 60), (310, 80), (0, 255, 0), -1)
    cv2.putText(
        header,
        "Prediction",
        (320, 75),
        font,
        legend_font_scale,
        (255, 255, 255),
        legend_thickness,
    )

    # Stack header and image
    final_image = np.vstack([header, vis_image])

    cv2.imwrite(output_path, final_image)


def process_annotation_batch(
    ann_file_paths: List[str],
    images_dir: str,
    gpu_id: int,
    box_threshold: float,
    text_threshold: float,
    progress_counter: Optional[Any] = None,
    batch_size: int = 4,
    viz_dir: Optional[str] = None,
    rewrite_prompt: bool = False,
) -> List[Tuple[str, List[float]]]:
    """
    Process a batch of annotation files using batched inference.

    Args:
        ann_file_paths: List of paths to annotation JSON files
        images_dir: Directory containing images
        gpu_id: GPU ID to use (0, 1, 2, etc.)
        box_threshold: Confidence threshold for bounding boxes
        text_threshold: Confidence threshold for text matching
        progress_counter: Shared counter for progress tracking
        batch_size: Number of image-prompt pairs to process in parallel
        viz_dir: Directory to save visualizations (optional)
        rewrite_prompt: Whether to rewrite the prompt

    Returns:
        List of tuples (annotation_filename, list_of_ious)
    """
    images_path = Path(images_dir)

    if viz_dir:
        Path(viz_dir).mkdir(parents=True, exist_ok=True)

    # Set CUDA device for this process
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"

    # Initialize pipeline for this GPU (load once for the batch)
    pipeline = QwenRemoteSAMSAM3Pipeline(device=device)
    pipeline.load_models()

    results = {}  # Map filename to list of IOUs

    # Buffers for batch processing
    batch_images = []
    batch_prompts = []
    batch_metadata = []  # (ann_filename, gt_poly, referring_sentence, obj_idx)

    def flush_batch():
        if not batch_images:
            return

        try:
            # Run batched inference
            batch_results = pipeline.process_batch(
                batch_images,
                batch_prompts,
                rewrite_prompt=rewrite_prompt,
            )

            # Process results
            for i, detection_results in enumerate(batch_results):
                ann_filename, gt_poly, referring_sentence, obj_idx = batch_metadata[i]

                if ann_filename not in results:
                    results[ann_filename] = []

                if not detection_results:
                    continue

                # Find best prediction by score
                best_result = max(detection_results, key=lambda x: x["score"])
                best_oriented_bbox = best_result["oriented_bbox"]

                # Convert predictions to polygons
                center_x, center_y, width, height, angle = best_oriented_bbox
                corners = oriented_bbox_to_corners(
                    center_x, center_y, width, height, angle
                )

                if viz_dir:
                    try:
                        # Use generated image if available, otherwise original
                        if "generated_image" in best_result:
                            pil_img = best_result["generated_image"]
                            # Resize to match original image size to ensure annotations align
                            if pil_img.size != batch_images[i].size:
                                pil_img = pil_img.resize(
                                    batch_images[i].size, Image.BILINEAR
                                )
                        else:
                            pil_img = batch_images[i]

                        # Convert PIL image to cv2 (BGR)
                        cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                        output_filename = f"{Path(ann_filename).stem}_{obj_idx}.png"
                        output_path = str(Path(viz_dir) / output_filename)

                        visualize_result(
                            cv2_img,
                            best_result,
                            referring_sentence,
                            gt_poly,
                            output_path,
                        )
                    except Exception as e:
                        print(f"Error visualizing result: {e}")

                try:
                    pred_poly = Polygon(corners)

                    # Calculate initial box IoU
                    initial_iou = 0.0
                    if "initial_bbox" in best_result:
                        x1, y1, x2, y2 = best_result["initial_bbox"]
                        initial_poly = box(x1, y1, x2, y2)
                        if initial_poly.is_valid and initial_poly.area > 0:
                            initial_iou = polygon_iou(initial_poly, gt_poly)

                    if pred_poly.is_valid and pred_poly.area > 0:
                        iou = polygon_iou(pred_poly, gt_poly)
                        results[ann_filename].append((iou, initial_iou))
                except Exception:
                    continue

        except Exception as e:
            print(f"Error in batch processing: {e}\n{traceback.format_exc()}")
        finally:
            # Clear buffers
            batch_images.clear()
            batch_prompts.clear()
            batch_metadata.clear()

    # Process each annotation file
    for ann_file_path in ann_file_paths:
        ann_file = Path(ann_file_path)

        # Initialize result list for this file if not present
        if ann_file.name not in results:
            results[ann_file.name] = []

        try:
            with open(ann_file, "r") as f:
                ann_data = json.load(f)
        except Exception:
            continue

        image_filename = ann_data.get("image", None)
        if image_filename is None:
            image_filename = ann_file.stem + ".png"

        image_path = images_path / image_filename
        if not image_path.exists():
            image_path = images_path / (ann_file.stem + ".jpg")
        if not image_path.exists():
            continue

        try:
            # We need to open image to get size for GT polygon validation
            # And we pass the PIL image to the batch to avoid re-opening
            image = Image.open(image_path).convert("RGB")
            image_width, image_height = image.size
        except Exception:
            continue

        # Flag to track if we processed this file
        file_processed = False

        for obj_idx, obj in enumerate(ann_data.get("objects", [])):
            referring_sentence = obj.get("referring_sentence", "")
            if not referring_sentence:
                continue

            obj_corner = obj.get("obj_corner")
            if obj_corner is None or len(obj_corner) != 8:
                continue

            try:
                gt_poly = obj_corner_to_polygon(obj_corner, image_width, image_height)
                if not gt_poly.is_valid or gt_poly.area <= 0:
                    continue
            except Exception:
                continue

            # Add to batch
            batch_images.append(image)  # Use loaded PIL image
            batch_prompts.append(referring_sentence)
            batch_metadata.append((ann_file.name, gt_poly, referring_sentence, obj_idx))
            file_processed = True

            if len(batch_images) >= batch_size:
                flush_batch()

        if file_processed and progress_counter is not None:
            progress_counter.value += 1

    # Process remaining items
    flush_batch()

    return list(results.items())


def process_annotation_objects_batch(
    ann_objects: List[dict],
    images_dir: str,
    gpu_id: int,
    box_threshold: float,
    text_threshold: float,
    progress_counter: Optional[Any] = None,
    batch_size: int = 4,
    viz_dir: Optional[str] = None,
    rewrite_prompt: bool = False,
) -> List[Tuple[str, List[float]]]:
    """
    Process a batch of annotation objects using batched inference.

    Args:
        ann_objects: List of annotation objects (dicts with 'image', 'objects', etc.)
        images_dir: Directory containing images
        gpu_id: GPU ID to use (0, 1, 2, etc.)
        box_threshold: Confidence threshold for bounding boxes
        text_threshold: Confidence threshold for text matching
        progress_counter: Shared counter for progress tracking
        batch_size: Number of image-prompt pairs to process in parallel
        viz_dir: Directory to save visualizations (optional)
        rewrite_prompt: Whether to rewrite the prompt

    Returns:
        List of tuples (annotation_identifier, list_of_ious)
    """
    images_path = Path(images_dir)

    if viz_dir:
        Path(viz_dir).mkdir(parents=True, exist_ok=True)

    # Set CUDA device for this process
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"

    # Initialize pipeline for this GPU (load once for the batch)
    pipeline = QwenRemoteSAMSAM3Pipeline(device=device)
    pipeline.load_models()

    results = {}  # Map identifier to list of IOUs

    # Buffers for batch processing
    batch_images = []
    batch_prompts = []
    batch_metadata = []  # (ann_identifier, gt_poly, referring_sentence, obj_idx)

    def flush_batch():
        if not batch_images:
            return

        try:
            # Run batched inference
            batch_results = pipeline.process_batch(
                batch_images,
                batch_prompts,
                rewrite_prompt=rewrite_prompt,
            )

            # Process results
            for i, detection_results in enumerate(batch_results):
                ann_identifier, gt_poly, referring_sentence, obj_idx = batch_metadata[i]

                if ann_identifier not in results:
                    results[ann_identifier] = []

                if not detection_results:
                    continue

                # Find best prediction by score
                best_result = max(detection_results, key=lambda x: x["score"])
                best_oriented_bbox = best_result["oriented_bbox"]

                # Convert predictions to polygons
                center_x, center_y, width, height, angle = best_oriented_bbox
                corners = oriented_bbox_to_corners(
                    center_x, center_y, width, height, angle
                )

                if viz_dir:
                    try:
                        # Use generated image if available, otherwise original
                        if "generated_image" in best_result:
                            pil_img = best_result["generated_image"]
                            # Resize to match original image size to ensure annotations align
                            if pil_img.size != batch_images[i].size:
                                pil_img = pil_img.resize(
                                    batch_images[i].size, Image.BILINEAR
                                )
                        else:
                            pil_img = batch_images[i]

                        # Convert PIL image to cv2 (BGR)
                        cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                        output_filename = f"{ann_identifier}_{obj_idx}.png"
                        output_path = str(Path(viz_dir) / output_filename)

                        visualize_result(
                            cv2_img,
                            best_result,
                            referring_sentence,
                            gt_poly,
                            output_path,
                        )
                    except Exception as e:
                        print(f"Error visualizing result: {e}")

                try:
                    pred_poly = Polygon(corners)

                    # Calculate initial box IoU
                    initial_iou = 0.0
                    if "initial_bbox" in best_result:
                        x1, y1, x2, y2 = best_result["initial_bbox"]
                        initial_poly = box(x1, y1, x2, y2)
                        if initial_poly.is_valid and initial_poly.area > 0:
                            initial_iou = polygon_iou(initial_poly, gt_poly)

                    if pred_poly.is_valid and pred_poly.area > 0:
                        iou = polygon_iou(pred_poly, gt_poly)
                        results[ann_identifier].append((iou, initial_iou))
                except Exception:
                    continue

        except Exception as e:
            print(f"Error in batch processing: {e}\n{traceback.format_exc()}")
        finally:
            # Clear buffers
            batch_images.clear()
            batch_prompts.clear()
            batch_metadata.clear()

    # Process each annotation object
    for ann_idx, ann_data in enumerate(ann_objects):
        # Use image filename or index as identifier
        image_filename = ann_data.get("image", None)
        if image_filename:
            ann_identifier = Path(image_filename).stem
        else:
            ann_identifier = f"annotation_{ann_idx}"

        # Initialize result list for this annotation if not present
        if ann_identifier not in results:
            results[ann_identifier] = []

        if image_filename is None:
            continue

        image_path = images_path / image_filename
        if not image_path.exists():
            # Try common extensions
            for ext in [".png", ".jpg", ".jpeg"]:
                alt_path = images_path / (Path(image_filename).stem + ext)
                if alt_path.exists():
                    image_path = alt_path
                    break
            else:
                continue

        try:
            # We need to open image to get size for GT polygon validation
            # And we pass the PIL image to the batch to avoid re-opening
            image = Image.open(image_path).convert("RGB")
            image_width, image_height = image.size
        except Exception:
            continue

        # Flag to track if we processed this annotation
        annotation_processed = False

        for obj_idx, obj in enumerate(ann_data.get("objects", [])):
            referring_sentence = obj.get("referring_sentence", "")
            if not referring_sentence:
                continue

            obj_corner = obj.get("obj_corner")
            if obj_corner is None or len(obj_corner) != 8:
                continue

            try:
                gt_poly = obj_corner_to_polygon(obj_corner, image_width, image_height)
                if not gt_poly.is_valid or gt_poly.area <= 0:
                    continue
            except Exception:
                continue

            # Add to batch
            batch_images.append(image)  # Use loaded PIL image
            batch_prompts.append(referring_sentence)
            batch_metadata.append(
                (ann_identifier, gt_poly, referring_sentence, obj_idx)
            )
            annotation_processed = True

            if len(batch_images) >= batch_size:
                flush_batch()

        if annotation_processed and progress_counter is not None:
            progress_counter.value += 1

    # Process remaining items
    flush_batch()

    return list(results.items())


def test_pipeline_on_vrsbench(
    annotations_dir: Optional[str] = "data/vrsbench/annotations",
    annotations_file: Optional[str] = "data/vrsbench/annotations.json",
    images_dir: str = "data/vrsbench/images",
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    num_gpus: Optional[int] = None,
    num_workers_per_gpu: int = 2,
    num_images: Optional[int] = None,
    batch_size: int = 4,
    viz_dir: Optional[str] = None,
    rewrite_prompt: bool = False,
) -> float:
    """
    Test the pipeline on vrsbench data and calculate mean IoU with parallel processing.

    Args:
        annotations_dir: Directory containing annotation JSON files (used if annotations_file is None)
        annotations_file: JSON file containing an array of annotation objects (alternative to annotations_dir)
        images_dir: Directory containing images
        box_threshold: Confidence threshold for bounding boxes
        text_threshold: Confidence threshold for text matching
        num_gpus: Number of GPUs to use (None = auto-detect)
        num_workers_per_gpu: Number of worker processes per GPU
        batch_size: Batch size for inference
        viz_dir: Directory to save visualizations
        rewrite_prompt: Whether to rewrite the prompt

    Returns:
        Mean IoU score
    """
    use_annotations_file = annotations_file is not None
    annotation_objects = None
    annotation_files = None

    if use_annotations_file:
        # Read annotation objects from JSON file
        annotations_file_path = Path(annotations_file)
        if not annotations_file_path.exists():
            raise ValueError(f"Annotations file not found: {annotations_file}")

        try:
            with open(annotations_file_path, "r") as f:
                annotation_objects = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in annotations file: {e}")

        if not isinstance(annotation_objects, list):
            raise ValueError("Annotations file must contain a JSON array")

        if len(annotation_objects) == 0:
            raise ValueError(f"No annotation objects found in {annotations_file}")

        if num_images is not None:
            print(f"Sampling {num_images} random annotation objects")
            annotation_objects = random.sample(annotation_objects, num_images)

        print(f"Found {len(annotation_objects)} annotation objects")
    else:
        # Use annotations_dir (original behavior)
        if annotations_dir is None:
            raise ValueError(
                "Either annotations_dir or annotations_file must be provided"
            )

        annotations_path = Path(annotations_dir)
        if not annotations_path.exists():
            raise ValueError(f"Annotations directory not found: {annotations_dir}")

        # Find all annotation files starting with "P"
        annotation_files = sorted(annotations_path.glob("P*.json"))

        if len(annotation_files) == 0:
            raise ValueError(
                f"No annotation files found starting with 'P' in {annotations_dir}"
            )

        if num_images is not None:
            print(f"Sampling {num_images} random annotation files")
            annotation_files = random.sample(annotation_files, num_images)

        print(f"Found {len(annotation_files)} annotation files")

    if viz_dir:
        print(f"Saving visualizations to {viz_dir}")
        Path(viz_dir).mkdir(parents=True, exist_ok=True)

    # Detect available GPUs
    if torch.cuda.is_available():
        available_gpus = torch.cuda.device_count()
        if num_gpus is None:
            num_gpus = available_gpus
        else:
            num_gpus = min(num_gpus, available_gpus)
        print(f"Using {num_gpus} GPU(s) out of {available_gpus} available")
    else:
        print("No CUDA GPUs available, using CPU")
        num_gpus = 1

    # Create batches based on whether we're using annotation files or objects
    max_workers = num_gpus * num_workers_per_gpu
    tasks = []

    if use_annotations_file:
        # Group annotation objects by GPU (round-robin)
        objects_per_gpu = [[] for _ in range(num_gpus)]
        for idx, ann_obj in enumerate(annotation_objects):
            gpu_id = idx % num_gpus
            objects_per_gpu[gpu_id].append(ann_obj)

        # Create batches: distribute objects across workers for each GPU
        for gpu_id in range(num_gpus):
            gpu_objects = objects_per_gpu[gpu_id]
            # Split objects for this GPU across workers
            objects_per_worker = len(gpu_objects) // num_workers_per_gpu
            for worker_idx in range(num_workers_per_gpu):
                start_idx = worker_idx * objects_per_worker
                if worker_idx == num_workers_per_gpu - 1:
                    # Last worker gets remaining objects
                    batch_objects = gpu_objects[start_idx:]
                else:
                    batch_objects = gpu_objects[
                        start_idx : start_idx + objects_per_worker
                    ]

                if batch_objects:  # Only add non-empty batches
                    tasks.append(
                        (
                            batch_objects,
                            images_dir,
                            gpu_id,
                            box_threshold,
                            text_threshold,
                            batch_size,
                            viz_dir,
                            rewrite_prompt,
                        )
                    )

        print(
            f"Processing {len(annotation_objects)} annotation objects in {len(tasks)} batches across {num_gpus} GPU(s)"
        )
    else:
        # Group files by GPU (round-robin) and create batches for each worker
        files_per_gpu = [[] for _ in range(num_gpus)]
        for idx, ann_file in enumerate(annotation_files):
            gpu_id = idx % num_gpus
            files_per_gpu[gpu_id].append(str(ann_file))

        # Create batches: distribute files across workers for each GPU
        for gpu_id in range(num_gpus):
            gpu_files = files_per_gpu[gpu_id]
            # Split files for this GPU across workers
            files_per_worker = len(gpu_files) // num_workers_per_gpu
            for worker_idx in range(num_workers_per_gpu):
                start_idx = worker_idx * files_per_worker
                if worker_idx == num_workers_per_gpu - 1:
                    # Last worker gets remaining files
                    batch_files = gpu_files[start_idx:]
                else:
                    batch_files = gpu_files[start_idx : start_idx + files_per_worker]

                if batch_files:  # Only add non-empty batches
                    tasks.append(
                        (
                            batch_files,
                            images_dir,
                            gpu_id,
                            box_threshold,
                            text_threshold,
                            batch_size,
                            viz_dir,
                            rewrite_prompt,
                        )
                    )

        print(
            f"Processing {len(annotation_files)} files in {len(tasks)} batches across {num_gpus} GPU(s)"
        )

    # Process in parallel using ProcessPoolExecutor
    all_ious = []
    results_dict = {}

    # Create shared counter for progress tracking using Manager
    # Manager allows sharing objects across processes with 'spawn' method
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    progress_counter = manager.Value("i", 0)  # Shared integer counter

    # Add progress counter to all tasks and determine processing function
    tasks_with_progress = []
    process_func = (
        process_annotation_objects_batch
        if use_annotations_file
        else process_annotation_batch
    )
    # Calculate total items based on which mode we're using
    if use_annotations_file:
        total_items = len(annotation_objects)
    else:
        total_items = len(annotation_files)

    for task in tasks:
        (
            batch_data,
            images_dir_arg,
            gpu_id,
            box_thresh,
            text_thresh,
            batch_size_arg,
            viz_dir_arg,
            rewrite_prompt_arg,
        ) = task
        tasks_with_progress.append(
            (
                batch_data,
                images_dir_arg,
                gpu_id,
                box_thresh,
                text_thresh,
                progress_counter,
                batch_size_arg,
                viz_dir_arg,
                rewrite_prompt_arg,
            )
        )

    # Use ProcessPoolExecutor with workers equal to number of GPUs * workers per GPU
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
        # Submit all batch tasks
        future_to_task = {}
        for task in tasks_with_progress:
            future = executor.submit(process_func, *task)
            future_to_task[future] = task

        # Create progress bar that updates based on shared counter
        pbar = tqdm(total=total_items, desc="Processing batches", unit="batch")
        last_count = 0
        stop_polling = threading.Event()

        # Function to poll and update progress bar
        def update_progress():
            nonlocal last_count
            while not stop_polling.is_set():
                # Manager.Value() proxies handle synchronization internally
                current_count = progress_counter.value
                if current_count > last_count:
                    pbar.update(current_count - last_count)
                    last_count = current_count
                time.sleep(0.1)  # Poll every 100ms

        # Start progress polling thread
        progress_thread = threading.Thread(target=update_progress, daemon=True)
        progress_thread.start()

        try:
            # Process completed batches
            for future in as_completed(future_to_task):
                try:
                    batch_results = future.result()
                    for ann_filename, image_ious in batch_results:
                        if image_ious:
                            all_ious.extend(image_ious)
                            results_dict[ann_filename] = image_ious
                except Exception as e:
                    task = future_to_task[future]
                    print(f"Error processing batch on GPU {task[2]}: {e}")

            # Stop polling and do final update
            stop_polling.set()
            progress_thread.join(timeout=1.0)

            # Final update to ensure progress bar reaches 100%
            final_count = progress_counter.value
            if final_count > last_count:
                pbar.update(final_count - last_count)
        finally:
            stop_polling.set()
            pbar.close()

    # Print summary
    for ann_filename, image_results in sorted(results_dict.items()):
        if not image_results:
            continue

        # Unpack results
        results_arr = np.array(image_results)
        mean_final = np.mean(results_arr[:, 0])
        mean_initial = np.mean(results_arr[:, 1])

        print(
            f"{ann_filename}: {len(image_results)} objects matched, "
            f"mean IoU: {mean_final:.4f}, mean Initial IoU: {mean_initial:.4f}"
        )

    if len(all_ious) == 0:
        print("Warning: No IoU values computed!")
        return 0.0

    all_results_arr = np.array(all_ious)
    mean_final_iou = np.mean(all_results_arr[:, 0])
    mean_initial_iou = np.mean(all_results_arr[:, 1])

    print(f"\nOverall: {len(all_ious)} matched detections")
    print(f"Mean Initial IoU: {mean_initial_iou:.4f}")
    print(f"Mean Final IoU: {mean_final_iou:.4f}")

    return mean_final_iou


if __name__ == "__main__":
    # Set multiprocessing start method to 'spawn' for CUDA compatibility
    # This must be done before creating any ProcessPoolExecutor
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # Already set, ignore
        pass

    import argparse

    parser = argparse.ArgumentParser(description="Test pipeline on vrsbench data")

    # Create mutually exclusive group for annotations_dir and annotations_file
    annotations_group = parser.add_mutually_exclusive_group()
    annotations_group.add_argument(
        "--annotations_dir",
        type=str,
        default="data/vrsbench/annotations",
        help="Directory containing annotation JSON files",
    )
    annotations_group.add_argument(
        "--annotations_file",
        type=str,
        help="JSON file containing an array of annotation file paths (mutually exclusive with annotations_dir)",
    )
    parser.add_argument(
        "--images_dir",
        type=str,
        default="data/vrsbench/images",
        help="Directory containing images",
    )
    parser.add_argument(
        "--box_threshold",
        type=float,
        default=0.1,
        help="Confidence threshold for bounding boxes",
    )
    parser.add_argument(
        "--text_threshold",
        type=float,
        default=0.1,
        help="Confidence threshold for text matching",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: auto-detect all available)",
    )
    parser.add_argument(
        "--num_workers_per_gpu",
        type=int,
        default=1,
        help="Number of worker processes per GPU (default: 2)",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=None,
        help="Number of images to process (default: all)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for inference (default: 4)",
    )
    parser.add_argument(
        "--viz_dir",
        type=str,
        default=None,
        help="Directory to save visualizations (default: None, no visualization)",
    )
    parser.add_argument(
        "--rewrite_prompt",
        action="store_true",
        help="Whether to rewrite the prompt using Qwen3-VL",
    )

    args = parser.parse_args()

    assert args.num_images is None or args.num_images > 0
    assert args.num_gpus is None or args.num_gpus > 0
    assert args.num_workers_per_gpu is None or args.num_workers_per_gpu > 0
    assert args.batch_size > 0
    assert (
        args.box_threshold is not None
        and args.box_threshold >= 0.0
        and args.box_threshold <= 1.0
    )
    assert (
        args.text_threshold is not None
        and args.text_threshold >= 0.0
        and args.text_threshold <= 1.0
    )
    # Validate that either annotations_file or annotations_dir is provided (mutually exclusive)
    # Note: argparse's mutually_exclusive_group prevents both from being explicitly provided,
    # but annotations_dir may still have its default value even if annotations_file is provided.
    # The function will use annotations_file if provided and ignore annotations_dir.
    if args.annotations_file is not None:
        assert Path(args.annotations_file).exists(), (
            f"Annotations file not found: {args.annotations_file}"
        )
        # If annotations_file is provided, annotations_dir should not be explicitly set
        # (mutually_exclusive_group handles this, but we ensure annotations_dir is None for clarity)
        args.annotations_dir = None
    else:
        assert (
            args.annotations_dir is not None and Path(args.annotations_dir).exists()
        ), f"Annotations directory not found: {args.annotations_dir}"
    assert args.images_dir is not None and Path(args.images_dir).exists()

    mean_iou = test_pipeline_on_vrsbench(
        annotations_dir=args.annotations_dir,
        annotations_file=args.annotations_file,
        images_dir=args.images_dir,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        num_gpus=args.num_gpus,
        num_workers_per_gpu=args.num_workers_per_gpu,
        num_images=args.num_images,
        batch_size=args.batch_size,
        viz_dir=args.viz_dir,
        rewrite_prompt=args.rewrite_prompt,
    )

    print(f"\nFinal Mean IoU: {mean_iou:.4f}")
