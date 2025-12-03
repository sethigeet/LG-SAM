#!/usr/bin/env python
"""
Quick test script to verify grounding/segmentation with OBB output.

Usage:
    python test_grounding.py --image demo_images/00004.jpg --query "segment all the chimneys"
"""

import argparse
import os
import json
import numpy as np
import cv2
from PIL import Image
from transformers import AutoModel, AutoTokenizer

# Import the mask_to_oriented_bbox function from benchmark
from benchmark_vrsbench import mask_to_oriented_bbox, order_corners_clockwise


# Colors for visualization
COLORS = [
    (0, 255, 0),    # Green
    (255, 0, 0),    # Blue
    (0, 0, 255),    # Red
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
]


def draw_obb_on_image(image, corners, color, label=None):
    """Draw OBB on image."""
    pts = np.array([
        [corners[0], corners[1]],
        [corners[2], corners[3]],
        [corners[4], corners[5]],
        [corners[6], corners[7]]
    ], dtype=np.int32)
    
    cv2.polylines(image, [pts], True, color, 2)
    
    # Draw corner points
    for i in range(4):
        cv2.circle(image, (int(corners[i*2]), int(corners[i*2+1])), 5, color, -1)
    
    if label:
        cv2.putText(image, label, (int(corners[0]), int(corners[1]) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return image


def main():
    parser = argparse.ArgumentParser(description='Test Grounding with OBB')
    parser.add_argument('--model_path', default='EarthMind-4B',
                        help='Path to EarthMind model')
    parser.add_argument('--image', required=True,
                        help='Path to test image')
    parser.add_argument('--query', required=True,
                        help='Referring sentence/query')
    parser.add_argument('--output_dir', default='test_output',
                        help='Output directory')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    model = AutoModel.from_pretrained(
        args.model_path,
        torch_dtype="auto",
        device_map="cuda:0",
        trust_remote_code=True,
        use_flash_attn=True,
    )
    
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True
    )
    print("Model loaded!")
    
    # Load image
    image = Image.open(args.image).convert('RGB')
    image_width, image_height = image.size
    print(f"Image size: {image_width} x {image_height}")
    
    # Prepare prompt
    prompt = f'<image>Please segment {args.query}'
    print(f"\nQuery: {args.query}")
    print(f"Full prompt: {prompt}")
    
    # Run inference
    print("\nRunning inference...")
    result = model.predict_forward(
        image=image,
        text=prompt,
        tokenizer=tokenizer,
    )
    
    print(f"\nModel response: {result['prediction']}")
    
    # Process masks
    masks = []
    if result.get('prediction_masks') and len(result['prediction_masks']) > 0:
        for pred_mask in result['prediction_masks']:
            if isinstance(pred_mask, (list, np.ndarray)) and len(pred_mask) > 0:
                mask = pred_mask[0]
                masks.append(mask)
    
    print(f"\nNumber of masks generated: {len(masks)}")
    
    if not masks:
        print("No segmentation masks generated!")
        return
    
    # Convert masks to OBBs
    bounding_boxes = []
    for i, mask in enumerate(masks):
        obb = mask_to_oriented_bbox(mask, image_width, image_height)
        bounding_boxes.append(obb)
        print(f"\nOBB {i+1}: {obb}")
    
    # Save JSON result
    result_json = {
        "image": os.path.basename(args.image),
        "query": args.query,
        "image_size": [image_width, image_height],
        "num_objects_detected": len(bounding_boxes),
        "bounding_boxes": bounding_boxes
    }
    
    json_path = os.path.join(args.output_dir, "test_result.json")
    with open(json_path, 'w') as f:
        json.dump(result_json, f, indent=4)
    print(f"\nJSON result saved to: {json_path}")
    
    # Visualize
    img_cv = cv2.imread(args.image)
    
    for i, obb in enumerate(bounding_boxes):
        color = COLORS[i % len(COLORS)]
        draw_obb_on_image(img_cv, obb, color, f"Object {i+1}")
    
    # Save visualization
    vis_path = os.path.join(args.output_dir, "test_visualization.jpg")
    cv2.imwrite(vis_path, img_cv)
    print(f"Visualization saved to: {vis_path}")
    
    print(f"\n{'='*50}")
    print(f"SUMMARY")
    print(f"{'='*50}")
    print(f"Query: {args.query}")
    print(f"Objects detected: {len(bounding_boxes)}")
    print(f"Bounding boxes (pixel coords):")
    for i, obb in enumerate(bounding_boxes):
        print(f"  {i+1}: {[round(x, 1) for x in obb]}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()

