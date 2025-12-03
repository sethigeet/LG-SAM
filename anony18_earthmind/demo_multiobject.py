"""
Demo script for multi-object segmentation using EarthMind.

This script demonstrates the two-stage approach:
1. Count objects of a specific type
2. Generate segmentation masks for each object

Usage:
    python demo_multi_object.py --image_folder demo_images --text "segment the chimneys" --select 1
    python demo_multi_object.py --image_folder demo_images --text "segment the cooling towers" --select 1
"""

import argparse
import os

import cv2
import numpy as np
from PIL import Image
from transformers import AutoModel, AutoTokenizer

# Color palette for multiple objects
COLORS = [
    (0, 255, 0),  # Green
    (255, 0, 0),  # Blue (BGR)
    (0, 0, 255),  # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (128, 0, 255),  # Purple
    (255, 128, 0),  # Orange
    (0, 128, 255),  # Light blue
    (128, 255, 0),  # Lime
]


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-Object Segmentation Demo")
    parser.add_argument(
        "--image_folder", default="demo_images", help="Path to image folder"
    )
    parser.add_argument(
        "--model_path", default="/scqian/EarthMind-4B", help="Path to model"
    )
    parser.add_argument("--work-dir", default="result_multi", help="Output directory")
    parser.add_argument(
        "--text",
        type=str,
        default="segment the chimneys",
        help='Segmentation query (e.g., "segment the chimneys")',
    )
    parser.add_argument(
        "--select", type=int, default=1, help="Select specific image (1-indexed)"
    )
    parser.add_argument(
        "--max_objects", type=int, default=10, help="Maximum objects to segment"
    )
    parser.add_argument(
        "--object_type",
        type=str,
        default=None,
        help='Override object type (e.g., "chimneys")',
    )
    args = parser.parse_args()
    return args


def visualize_multi_masks(pred_masks, image_path, work_dir, object_type="object"):
    """
    Visualize multiple segmentation masks with different colors.

    Args:
        pred_masks: List of masks, each mask is numpy array of shape (H, W)
        image_path: Path to original image
        work_dir: Output directory
        object_type: Type of object for labeling
    """
    img = cv2.imread(image_path)
    overlay = img.copy()

    num_masks = len(pred_masks)
    print(f"Visualizing {num_masks} {object_type} masks...")

    for idx, mask in enumerate(pred_masks):
        color = COLORS[idx % len(COLORS)]

        # Create colored mask
        mask_bool = mask.astype(bool)
        overlay[mask_bool] = (overlay[mask_bool] * 0.6 + np.array(color) * 0.4).astype(
            np.uint8
        )

        # Find centroid for labeling
        if mask_bool.any():
            y_coords, x_coords = np.where(mask_bool)
            centroid_x = int(np.mean(x_coords))
            centroid_y = int(np.mean(y_coords))

            # Add label
            label = f"{object_type} {idx + 1}"
            cv2.putText(
                overlay,
                label,
                (centroid_x - 20, centroid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

    # Add legend
    legend_y = 30
    for idx in range(min(num_masks, len(COLORS))):
        color = COLORS[idx % len(COLORS)]
        cv2.rectangle(overlay, (10, legend_y - 15), (30, legend_y + 5), color, -1)
        cv2.putText(
            overlay,
            f"{object_type} {idx + 1}",
            (35, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        legend_y += 25

    # Save result
    os.makedirs(work_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(work_dir, f"{base_name}_multi_seg.jpg")
    cv2.imwrite(output_path, overlay)
    print(f"Saved visualization to: {output_path}")

    # Also save individual masks
    for idx, mask in enumerate(pred_masks):
        mask_path = os.path.join(
            work_dir, f"{base_name}_{object_type}_{idx + 1}_mask.png"
        )
        cv2.imwrite(mask_path, (mask * 255).astype(np.uint8))

    return output_path


def visualize_single_mask(pred_mask, image_path, work_dir, color=(0, 255, 0)):
    """Visualize a single mask."""
    img = cv2.imread(image_path)
    overlay = img.copy()

    mask_bool = pred_mask.astype(bool)
    overlay[mask_bool] = (overlay[mask_bool] * 0.6 + np.array(color) * 0.4).astype(
        np.uint8
    )

    os.makedirs(work_dir, exist_ok=True)
    output_path = os.path.join(work_dir, os.path.basename(image_path))
    cv2.imwrite(output_path, overlay)
    return output_path


if __name__ == "__main__":
    cfg = parse_args()
    model_path = cfg.model_path

    print(f"Loading model from: {model_path}")
    model = AutoModel.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="cuda:0",
        trust_remote_code=True,
        use_flash_attn=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Load images
    image_files = []
    image_paths = []
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}
    for filename in sorted(list(os.listdir(cfg.image_folder))):
        if os.path.splitext(filename)[1].lower() in image_extensions:
            image_files.append(filename)
            image_paths.append(os.path.join(cfg.image_folder, filename))

    if not image_paths:
        print(f"No images found in {cfg.image_folder}")
        exit(1)

    # Select image
    if cfg.select > 0 and cfg.select <= len(image_paths):
        selected_idx = cfg.select - 1
    else:
        selected_idx = 0

    image_path = image_paths[selected_idx]
    img = Image.open(image_path).convert("RGB")

    print(f"\n{'=' * 60}")
    print(f"Processing image: {image_path}")
    print(f"Query: {cfg.text}")
    print(f"{'=' * 60}\n")

    # Add <image> tag if not present
    text = cfg.text
    if "<image>" not in text:
        text = "<image>" + text

    # Use multi-object segmentation
    print("Using multi-object segmentation approach...")
    result = model.predict_forward_multi_object(
        image=img,
        text=text,
        tokenizer=tokenizer,
        object_type=cfg.object_type,
        max_objects=cfg.max_objects,
    )

    prediction = result["prediction"]
    print(f"\nModel output:\n{prediction}")

    if "object_count" in result:
        print(
            f"\nDetected {result['object_count']} {result.get('object_type', 'objects')}"
        )

    # Visualize results
    if "[SEG]" in prediction and result.get("prediction_masks"):
        num_masks = len(result["prediction_masks"])
        print(f"\nGenerated {num_masks} segmentation masks")

        # Extract all masks for this frame
        all_masks = []
        for mask_idx in range(num_masks):
            # Each prediction_mask is for one object, index [0] for first frame
            mask = result["prediction_masks"][mask_idx][0]
            all_masks.append(mask)

        # Visualize all masks together
        object_type = result.get("object_type", "object")
        output_path = visualize_multi_masks(
            all_masks, image_path, cfg.work_dir, object_type=object_type
        )
        print(f"\nVisualization saved to: {output_path}")

    else:
        print("\nNo segmentation masks generated.")
        print("The model did not produce [SEG] tokens in the response.")
        print("Try rephrasing the query or check if the object type is correct.")

    print(f"\n{'=' * 60}")
    print("Done!")
    print(f"{'=' * 60}")
