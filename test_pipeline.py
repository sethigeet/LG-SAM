import json
import multiprocessing as mp
import random
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from shapely.geometry import Polygon
from tqdm import tqdm

from pipelines.flux2_sam3 import Flux2SAM3Pipeline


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


def process_annotation_batch(
    ann_file_paths: List[str],
    images_dir: str,
    gpu_id: int,
    box_threshold: float,
    text_threshold: float,
    progress_counter: Optional[Any] = None,
    batch_size: int = 4,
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

    Returns:
        List of tuples (annotation_filename, list_of_ious)
    """
    images_path = Path(images_dir)

    # Set CUDA device for this process
    if torch.cuda.is_available():
        device = f"cuda:{gpu_id}"
        torch.cuda.set_device(gpu_id)
    else:
        device = "cpu"

    # Initialize pipeline for this GPU (load once for the batch)
    pipeline = Flux2SAM3Pipeline(device=device)
    pipeline.load_models()

    results = {}  # Map filename to list of IOUs

    # Buffers for batch processing
    batch_images = []
    batch_prompts = []
    batch_metadata = []  # (ann_filename, gt_poly)

    def flush_batch():
        if not batch_images:
            return

        try:
            # Run batched inference
            batch_results = pipeline.process_batch(
                batch_images,
                batch_prompts,
            )

            # Process results
            for i, detection_results in enumerate(batch_results):
                ann_filename, gt_poly = batch_metadata[i]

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

                try:
                    pred_poly = Polygon(corners)
                    if pred_poly.is_valid and pred_poly.area > 0:
                        iou = polygon_iou(pred_poly, gt_poly)
                        results[ann_filename].append(iou)
                except Exception:
                    continue

        except Exception as e:
            print(f"Error in batch processing: {e}")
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

        for obj in ann_data.get("objects", []):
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
            batch_metadata.append((ann_file.name, gt_poly))
            file_processed = True

            if len(batch_images) >= batch_size:
                flush_batch()

        if file_processed and progress_counter is not None:
            progress_counter.value += 1

    # Process remaining items
    flush_batch()

    return list(results.items())


def test_pipeline_on_vrsbench(
    annotations_dir: str = "data/vrsbench/annotations",
    images_dir: str = "data/vrsbench/images",
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    num_gpus: Optional[int] = None,
    num_workers_per_gpu: int = 2,
    num_images: Optional[int] = None,
    batch_size: int = 4,
) -> float:
    """
    Test the pipeline on vrsbench data and calculate mean IoU with parallel processing.

    Args:
        annotations_dir: Directory containing annotation JSON files
        images_dir: Directory containing images
        box_threshold: Confidence threshold for bounding boxes
        text_threshold: Confidence threshold for text matching
        num_gpus: Number of GPUs to use (None = auto-detect)
        num_workers_per_gpu: Number of worker processes per GPU
        batch_size: Batch size for inference

    Returns:
        Mean IoU score
    """
    annotations_path = Path(annotations_dir)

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

    # Group files by GPU (round-robin) and create batches for each worker
    files_per_gpu = [[] for _ in range(num_gpus)]
    for idx, ann_file in enumerate(annotation_files):
        gpu_id = idx % num_gpus
        files_per_gpu[gpu_id].append(str(ann_file))

    # Create batches: distribute files across workers for each GPU
    max_workers = num_gpus * num_workers_per_gpu
    tasks = []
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

    # Add progress counter to all tasks
    tasks_with_progress = []
    for task in tasks:
        (
            batch_files,
            images_dir_arg,
            gpu_id,
            box_thresh,
            text_thresh,
            batch_size_arg,
        ) = task
        tasks_with_progress.append(
            (
                batch_files,
                images_dir_arg,
                gpu_id,
                box_thresh,
                text_thresh,
                progress_counter,
                batch_size_arg,
            )
        )

    # Use ProcessPoolExecutor with workers equal to number of GPUs * workers per GPU
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
        # Submit all batch tasks
        future_to_task = {}
        for task in tasks_with_progress:
            future = executor.submit(process_annotation_batch, *task)
            future_to_task[future] = task

        # Create progress bar that updates based on shared counter
        pbar = tqdm(total=len(annotation_files), desc="Processing images", unit="image")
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
    for ann_filename, image_ious in sorted(results_dict.items()):
        print(
            f"{ann_filename}: {len(image_ious)} objects matched, "
            f"mean IoU: {np.mean(image_ious):.4f}"
        )

    if len(all_ious) == 0:
        print("Warning: No IoU values computed!")
        return 0.0

    mean_iou = np.mean(all_ious)
    print(f"\nOverall: {len(all_ious)} matched detections, Mean IoU: {mean_iou:.4f}")

    return mean_iou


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
    parser.add_argument(
        "--annotations_dir",
        type=str,
        default="data/vrsbench/annotations",
        help="Directory containing annotation JSON files",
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
        default=2,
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
    assert args.annotations_dir is not None and Path(args.annotations_dir).exists()
    assert args.images_dir is not None and Path(args.images_dir).exists()

    mean_iou = test_pipeline_on_vrsbench(
        annotations_dir=args.annotations_dir,
        images_dir=args.images_dir,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        num_gpus=args.num_gpus,
        num_workers_per_gpu=args.num_workers_per_gpu,
        num_images=args.num_images,
        batch_size=args.batch_size,
    )

    print(f"\nFinal Mean IoU: {mean_iou:.4f}")
