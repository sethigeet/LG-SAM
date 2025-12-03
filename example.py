import cv2
import numpy as np

from pipelines.qwen_sam3 import QwenSAM3Pipeline

image_path = "sample.png"
text_prompt = "the tennis court which have no courts its right"

pipeline = QwenSAM3Pipeline()
results = pipeline.process_image(
    image=image_path,
    text_prompt=text_prompt,
    # box_threshold=0.4,
    # text_threshold=0.3,
)

print(f"\nFound {len(results)} objects:")
for i, result in enumerate(results):
    print(f"\nObject {i + 1}:")
    print(f"  Score: {result['score']:.3f}")
    points = np.array(result["oriented_bbox"]).reshape(4, 2).astype(np.int32)
    print(f"  Oriented bbox: points=({points}), ")
    print(f"  Mask shape: {result['mask'].shape}")

# Draw the results on the image
img = cv2.imread(image_path)

# Visualize the mask

for i, result in enumerate(results):
    image = cv2.imread(image_path)
    mask = result["mask"]
    colored_mask = np.zeros_like(image, dtype=np.uint8)
    colored_mask[mask == 1] = [0, 255, 0]  # Set green color for masked area

    # Blend the original image and the colored mask
    # alpha (image transparency), beta (mask transparency), gamma (constant added to result)
    overlay = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)

    points = np.array(result["oriented_bbox"]).reshape(4, 2).astype(np.int32)
    cv2.polylines(overlay, [points], isClosed=True, color=(0, 255, 0), thickness=2)

    cv2.imwrite(f"result_{i}.png", overlay)
