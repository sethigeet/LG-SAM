import cv2
import numpy as np

from pipelines.remotesam_sam3 import RemoteSAMSAM3Pipeline

image_path = "samples/baseball.jpg"
text_prompt = "swimming pool"

pipeline = RemoteSAMSAM3Pipeline(
    checkpoint_path="../RemoteSAM/checkpoints/remotesamv1.pth"
)
results = pipeline.process_image(
    image=image_path,
    text_prompt=text_prompt,
    # box_threshold=0.4,
    # text_threshold=0.3,
)

print(f"\nFound {len(results)} objects:")
for i, result in enumerate(results):
    print(f"\nObject {i + 1}:")
    print(f"  Label: {result['label']}")
    print(f"  Score: {result['score']:.3f}")
    print(f"  Initial bbox: {result['initial_bbox']}")
    center_x, center_y, width, height, angle = result["oriented_bbox"]
    print(
        f"  Oriented bbox: center=({center_x:.1f}, {center_y:.1f}), "
        f"size=({width:.1f}, {height:.1f}), angle={angle:.1f}°"
    )
    print(f"  Mask shape: {result['mask'].shape}")

# Draw the results on the image
img = cv2.imread(image_path)

# for result in results:
#     center_x, center_y, width, height, angle = result["oriented_bbox"]
#     cv2.rectangle(
#         img,
#         (int(center_x - width / 2), int(center_y - height / 2)),
#         (int(center_x + width / 2), int(center_y + height / 2)),
#         (0, 0, 255),
#         2,
#     )

# Visualize the mask

for i, result in enumerate(results):
    image = cv2.imread(image_path)
    mask = result["mask"]
    colored_mask = np.zeros_like(image, dtype=np.uint8)
    colored_mask[mask == 1] = [0, 255, 0]  # Set green color for masked area

    # Blend the original image and the colored mask
    # alpha (image transparency), beta (mask transparency), gamma (constant added to result)
    overlay = cv2.addWeighted(image, 0.7, colored_mask, 0.3, 0)

    x1, y1, x2, y2 = result["initial_bbox"]
    cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)

    center_x, center_y, width, height, angle = result["oriented_bbox"]
    rotated_rect = ((center_x, center_y), (width, height), angle)
    box_points = cv2.boxPoints(rotated_rect)
    box_points = np.int32(box_points)  # Convert to integer coordinates
    cv2.drawContours(overlay, [box_points], 0, (0, 255, 0), 2)

    cv2.imwrite(f"result_{i}.png", overlay)
