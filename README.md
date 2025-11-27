# Grounded DINO + SAM 3 Oriented Bounding Box Pipeline

A complete pipeline that combines Grounded DINO for initial object detection and SAM 3 for segmentation to calculate oriented bounding boxes from images.

## Overview

This pipeline performs the following steps:

1. **Grounded DINO**: Detects objects in images using text prompts and returns initial bounding boxes
2. **SAM 3**: Generates precise segmentation masks from the bounding boxes
3. **Oriented BBox Calculation**: Computes oriented bounding boxes (center, width, height, angle) from segmentation masks

## Usage

### Basic Usage

```python
from pipeline import DetectionPipeline

# Initialize pipeline
pipeline = DetectionPipeline()

# Process an image
results = pipeline.process_image(
    image="path/to/image.jpg",
    text_prompt="a cat. a dog.",
    box_threshold=0.4,
    text_threshold=0.3
)

# Access results
for result in results:
    print(f"Label: {result['label']}")
    print(f"Score: {result['score']}")
    print(f"Initial bbox: {result['initial_bbox']}")
    print(f"Oriented bbox: {result['oriented_bbox']}")
    print(f"Mask shape: {result['mask'].shape}")
```

### Batch Processing

```python
from pipeline import process_batch

images = ["image1.jpg", "image2.jpg", "image3.jpg"]
results = process_batch(
    images=images,
    text_prompt="a person. a car.",
    box_threshold=0.4,
    text_threshold=0.3
)

# results[i] contains detections for images[i]
```

### Get Only Oriented Bounding Boxes

```python
from pipeline import DetectionPipeline

pipeline = DetectionPipeline()
oriented_bboxes = pipeline.get_oriented_bboxes(
    image="path/to/image.jpg",
    text_prompt="a bicycle."
)

# Each bbox is (center_x, center_y, width, height, angle_degrees)
for cx, cy, w, h, angle in oriented_bboxes:
    print(f"Center: ({cx}, {cy}), Size: ({w}, {h}), Angle: {angle}°")
```

## Output Format

Each detection result contains:

- `initial_bbox`: `[x1, y1, x2, y2]` - Initial bounding box from Grounded DINO (pixel coordinates)
- `mask`: `numpy.ndarray` - Binary segmentation mask (H, W) with values 0 or 1
- `oriented_bbox`: `(center_x, center_y, width, height, angle_degrees)` - Oriented bounding box
- `score`: `float` - Confidence score from Grounded DINO
- `label`: `str` - Detected object label

## Text Prompt Format

**Important**: Text prompts for Grounded DINO must be:
- Lowercased
- End with a period (.)

Examples:
- ✅ `"a cat. a dog."`
- ✅ `"a person. a bicycle."`
- ❌ `"A Cat"` (will be auto-corrected to `"a cat."`)

## Models

- **Grounded DINO**: Uses `IDEA-Research/grounding-dino-base` from HuggingFace (auto-downloaded)
- **SAM 3**: Uses the `sam3` package (ensure it's installed)

## Notes

- Models are automatically downloaded on first use
- The pipeline supports both PIL Images and numpy arrays as input
- Oriented bounding boxes use OpenCV's `minAreaRect` for calculation
- Angle is in degrees, following OpenCV convention

## References

- [Grounded DINO on HuggingFace](https://huggingface.co/IDEA-Research/grounding-dino-base)
- [SAM 3 on HuggingFace](https://huggingface.co/facebook/sam3)

