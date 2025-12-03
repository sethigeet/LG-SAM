#!/usr/bin/env python
"""
VRSBench Benchmark Script for EarthMind Model (Two-Pass Multi-Object)

This script benchmarks the EarthMind model on the VRSBench dataset using
the two-pass multi-object segmentation approach:
1. First pass: Count objects of the specified type
2. Second pass: Segment each object with positional hints

It merges overlapping masks from multiple <seg> tokens to avoid
counting the same region multiple times.

Usage:
    python benchmark_vrsbench.py --model_path EarthMind-4B
    python benchmark_vrsbench.py --model_path EarthMind-4B --max_samples 10  # For testing
"""

import argparse
import os
import json
import ast
import warnings
import logging
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Suppress warnings and logs
warnings.filterwarnings('ignore')
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("torch").setLevel(logging.ERROR)
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'


def parse_image_list(file_path):
    """Parse the image_name_list.txt file to get list of image names."""
    with open(file_path, 'r') as f:
        content = f.read()
    
    # The file contains a Python list literal on the first line
    first_line = content.strip().split('\n')[0]
    image_list = ast.literal_eval(first_line)
    return image_list


def contour_to_obb(contour):
    """
    Convert a single contour to oriented bounding box corners.
    
    Args:
        contour: OpenCV contour
    
    Returns:
        corners: numpy array of shape (4, 2) with corner coordinates
    """
    if len(contour) < 5:
        # Not enough points for minAreaRect, use bounding rect
        x, y, w, h = cv2.boundingRect(contour)
        corners = np.array([
            [x, y],
            [x + w, y],
            [x + w, y + h],
            [x, y + h]
        ], dtype=np.float32)
    else:
        # Get minimum area rotated rectangle
        rect = cv2.minAreaRect(contour)
        corners = cv2.boxPoints(rect)
    return corners


def merge_masks(masks, image_width, image_height):
    """
    Merge multiple binary masks into a single mask using logical OR.
    This prevents counting the same region multiple times when multiple
    <seg> tokens segment overlapping regions.
    
    Args:
        masks: List of binary masks
        image_width: Target image width
        image_height: Target image height
    
    Returns:
        Single merged binary mask (numpy array)
    """
    if not masks:
        return None
    
    # Initialize empty mask
    merged = np.zeros((image_height, image_width), dtype=np.uint8)
    
    for mask in masks:
        # Ensure mask is binary uint8
        if mask.dtype != np.uint8:
            mask = (mask > 0).astype(np.uint8) * 255
        
        # Resize mask to target dimensions if needed
        mask_h, mask_w = mask.shape[:2]
        if mask_w != image_width or mask_h != image_height:
            mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
        
        # Merge using logical OR
        merged = np.maximum(merged, mask)
    
    return merged


def mask_to_oriented_bbox(mask, image_width, image_height):
    """
    Convert a binary mask to an oriented bounding box with 8 corner points.
    Returns OBB for the LARGEST contour only (single object).
    
    Args:
        mask: Binary mask (numpy array)
        image_width: Original image width
        image_height: Original image height
    
    Returns:
        List of 8 pixel coordinates [x1,y1, x2,y2, x3,y3, x4,y4] in clockwise order (integers)
    """
    # Ensure mask is binary uint8
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    
    # Resize mask to original image dimensions if needed
    mask_h, mask_w = mask.shape[:2]
    if mask_w != image_width or mask_h != image_height:
        mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # Return empty/default bbox if no contours found
        return [0] * 8
    
    # Get the largest contour
    largest_contour = max(contours, key=cv2.contourArea)
    corners = contour_to_obb(largest_contour)
    
    # Order corners clockwise starting from top-left
    corners = order_corners_clockwise(corners)
    
    # Return pixel coordinates as integers
    pixel_corners = []
    for corner in corners:
        x_px = int(round(float(corner[0])))
        y_px = int(round(float(corner[1])))
        # Clamp to image bounds
        x_px = max(0, min(image_width, x_px))
        y_px = max(0, min(image_height, y_px))
        pixel_corners.extend([x_px, y_px])
    
    return pixel_corners


def mask_to_all_oriented_bboxes(mask, image_width, image_height, min_area=100):
    """
    Convert a binary mask to oriented bounding boxes for ALL objects in the mask.
    Each connected component (contour) gets its own OBB.
    
    Args:
        mask: Binary mask (numpy array)
        image_width: Original image width
        image_height: Original image height
        min_area: Minimum contour area to consider (filters noise)
    
    Returns:
        List of OBBs, each OBB is [x1,y1, x2,y2, x3,y3, x4,y4] in clockwise order (integers)
    """
    # Ensure mask is binary uint8
    if mask.dtype != np.uint8:
        mask = (mask > 0).astype(np.uint8) * 255
    
    # Resize mask to original image dimensions if needed
    mask_h, mask_w = mask.shape[:2]
    if mask_w != image_width or mask_h != image_height:
        mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
    
    # Find ALL contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return []
    
    all_obbs = []
    
    # Process each contour (each separate object in the mask)
    for contour in contours:
        # Filter out tiny contours (noise)
        if cv2.contourArea(contour) < min_area:
            continue
        
        corners = contour_to_obb(contour)
        
        # Order corners clockwise starting from top-left
        corners = order_corners_clockwise(corners)
        
        # Convert to pixel coordinates as integers
        pixel_corners = []
        for corner in corners:
            x_px = int(round(float(corner[0])))
            y_px = int(round(float(corner[1])))
            pixel_corners.extend([x_px, y_px])
        
        all_obbs.append(pixel_corners)
    
    # Sort by area (largest first) for consistency
    all_obbs.sort(key=lambda obb: -((obb[2]-obb[0])**2 + (obb[3]-obb[1])**2))
    
    return all_obbs if all_obbs else [[0] * 8]


def order_corners_clockwise(corners):
    """
    Order 4 corners in clockwise order starting from top-left.
    
    Args:
        corners: Array of shape (4, 2) with corner coordinates
    
    Returns:
        Ordered corners array (4, 2)
    """
    corners = np.array(corners)
    
    # Calculate centroid
    centroid = np.mean(corners, axis=0)
    
    # Calculate angles from centroid
    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
    
    # Sort by angle (clockwise means decreasing angle from top)
    # Adjust to start from top-left (-135 to -180 degrees or so)
    sorted_indices = np.argsort(angles)
    
    # Reorder to start from top-left (smallest y, then smallest x)
    sorted_corners = corners[sorted_indices]
    
    # Find top-left: minimum sum of x + y
    sums = sorted_corners[:, 0] + sorted_corners[:, 1]
    top_left_idx = np.argmin(sums)
    
    # Rotate array to start from top-left and go clockwise
    ordered = np.roll(sorted_corners, -top_left_idx, axis=0)
    
    # Verify clockwise order (cross product should be negative for clockwise)
    # If not clockwise, reverse the order (except first point)
    v1 = ordered[1] - ordered[0]
    v2 = ordered[2] - ordered[1]
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    
    if cross > 0:  # Counter-clockwise, need to reverse
        ordered = np.array([ordered[0], ordered[3], ordered[2], ordered[1]])
    
    return ordered


class VRSBenchEvaluator:
    """Evaluator class for VRSBench dataset."""
    
    def __init__(self, model_path, device="cuda:0"):
        """Initialize the model."""
        print(f"Loading EarthMind model from {model_path}...")
        
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map=device,
            trust_remote_code=True,
            use_flash_attn=True,
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        print("Model loaded successfully!")
    
    def process_referring_sentence(self, image, referring_sentence):
        """
        Process a referring sentence using two-stage multi-object approach:
        1. First, count objects of the specified type
        2. Then, segment each object individually with positional hints
        
        Args:
            image: PIL Image
            referring_sentence: Text describing the object
        
        Returns:
            List of segmentation masks or empty list if no masks generated
        """
        # Construct prompt for grounding/segmentation
        prompt = f'<image>Please segment {referring_sentence}'
        
        # Use two-stage multi-object segmentation
        result = self.model.predict_forward_multi_object(
            image=image,
            text=prompt,
            tokenizer=self.tokenizer,
            max_objects=10,
        )
        
        # Check if segmentation masks were generated
        masks = []
        if result.get('prediction_masks') and len(result['prediction_masks']) > 0:
            # Return ALL masks (each prediction_mask contains frames, we take first frame)
            for pred_mask in result['prediction_masks']:
                if isinstance(pred_mask, (list, np.ndarray)) and len(pred_mask) > 0:
                    mask = pred_mask[0]  # First frame
                    masks.append(mask)
        
        return masks
    
    def evaluate_image(self, image_path, annotation_path):
        """
        Evaluate a single image with its annotations.
        
        Args:
            image_path: Path to the image
            annotation_path: Path to the annotation JSON
        
        Returns:
            Dictionary with results for each object
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_width, image_height = image.size
        
        # Load annotations
        with open(annotation_path, 'r') as f:
            annotation = json.load(f)
        
        objects = annotation.get('objects', [])
        
        results = []
        
        for obj in objects:
            obj_id = obj.get('obj_id')
            referring_sentence = obj.get('referring_sentence', '')
            obj_cls = obj.get('obj_cls', '')
            
            if not referring_sentence:
                continue
            
            # Get ALL segmentation masks from multi-object approach
            masks = self.process_referring_sentence(image, referring_sentence)
            
            if masks:
                # IMPORTANT: Merge all masks first to avoid duplicate counting
                # When multiple <seg> tokens segment overlapping regions,
                # merging ensures each pixel is counted only once
                merged_mask = merge_masks(masks, image_width, image_height)
                
                if merged_mask is not None:
                    # Extract OBBs for all contours in the merged mask
                    obj_corners = mask_to_all_oriented_bboxes(merged_mask, image_width, image_height)
                else:
                    obj_corners = [[0] * 8]
            else:
                # No mask generated, use empty list with one default OBB
                obj_corners = [[0] * 8]
            
            results.append({
                'obj_id': obj_id,
                'referring_sentence': referring_sentence,
                'obj_cls': obj_cls,
                'bounding_boxes': obj_corners  # List of lists: [[8 values], [8 values], ...]
            })
        
        return {'objects': results}


def main():
    parser = argparse.ArgumentParser(description='VRSBench Benchmark for EarthMind')
    parser.add_argument('--model_path', default='EarthMind-4B',
                        help='Path to EarthMind model')
    parser.add_argument('--device', default='cuda:0',
                        help='Device to use')
    parser.add_argument('--vrsbench_dir', default='vrsbench',
                        help='Path to VRSBench dataset directory')
    parser.add_argument('--image_list', default='vrsbench/image_name_list.txt',
                        help='Path to image name list file (500 sampled images)')
    parser.add_argument('--output_dir', default='vrsbench_results',
                        help='Output directory for results')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process (default: all in list)')
    parser.add_argument('--start_idx', type=int, default=0,
                        help='Starting index for processing (for resuming)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Parse the image_name_list.txt to get the 500 sampled image names
    print(f"Loading image list from {args.image_list}...")
    image_names = parse_image_list(args.image_list)
    print(f"Found {len(image_names)} images in the sample list")
    
    # Apply start_idx and max_samples
    if args.max_samples:
        image_names = image_names[args.start_idx:args.start_idx + args.max_samples]
    else:
        image_names = image_names[args.start_idx:]
    print(f"Processing {len(image_names)} images (from index {args.start_idx})")
    
    images_dir = os.path.join(args.vrsbench_dir, 'Images_val')
    annotations_dir = os.path.join(args.vrsbench_dir, 'Annotations_val')
    
    # Initialize evaluator
    evaluator = VRSBenchEvaluator(args.model_path, device=args.device)
    
    successful = 0
    failed = 0
    skipped = 0
    
    for img_name in tqdm(image_names, desc="Processing images", unit="image"):
        try:
            # Image name format: P1390_0046.png
            # Annotation format: P1390_0046.json
            base_name = img_name.replace('.png', '')
            
            image_path = os.path.join(images_dir, img_name)
            annotation_path = os.path.join(annotations_dir, f"{base_name}.json")
            
            # Check if output already exists (for resuming)
            output_filename = f"{base_name}.json"
            output_path = os.path.join(args.output_dir, output_filename)
            
            if os.path.exists(output_path):
                skipped += 1
                continue
            
            if not os.path.exists(image_path):
                tqdm.write(f"Warning: Image not found: {image_path}")
                failed += 1
                continue
            
            if not os.path.exists(annotation_path):
                tqdm.write(f"Warning: Annotation not found: {annotation_path}")
                failed += 1
                continue
            
            # Process image
            results = evaluator.evaluate_image(image_path, annotation_path)
            
            # Save results
            with open(output_path, 'w') as f:
                json.dump(results, f, indent=4)
            
            successful += 1
            
        except Exception as e:
            tqdm.write(f"Error processing {img_name}: {e}")
            failed += 1
    
    print(f"\n{'='*50}")
    print(f"Benchmark completed!")
    print(f"Successful: {successful}")
    print(f"Skipped (already done): {skipped}")
    print(f"Failed: {failed}")
    print(f"Results saved to: {args.output_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

