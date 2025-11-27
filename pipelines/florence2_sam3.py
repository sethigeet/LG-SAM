"""Main pipeline for Florence-2 + SAM 3 oriented bounding box detection."""

from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.florence2 import Florence2Detector
from models.sam3 import SAM3Segmenter
from utils.bbox_utils import mask_to_oriented_bbox
from utils.image_utils import load_image


class Florence2SAM3Pipeline:
    """Complete pipeline for object detection and oriented bounding box calculation."""

    def __init__(
        self,
        device: Optional[torch.device | str] = None,
        task: str = "open_vocabulary_detection",
    ):
        """
        Initialize the detection pipeline.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
            task: Task type - "open_vocabulary_detection" or "object_detection"
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.florence2 = Florence2Detector(device=self.device)
        self.sam3 = SAM3Segmenter(device=self.device)
        self.task = task
        self._models_loaded = False

    def load_models(self):
        """Load both Florence-2 and SAM 3 models."""
        if not self._models_loaded:
            self.florence2.load()
            self.sam3.load()
            self._models_loaded = True

    def process_image(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text_prompt: Optional[str] = None,
    ) -> List[Dict]:
        """
        Process a single image and return oriented bounding boxes.

        Args:
            image: Image input (file path, PIL Image, or numpy array)
            text_prompt: Text description of objects to detect (required for open_vocabulary_detection)

        Returns:
            List of dictionaries, each containing:
            - 'initial_bbox': [x1, y1, x2, y2] from Florence-2
            - 'mask': Binary segmentation mask as numpy array
            - 'oriented_bbox': (center_x, center_y, width, height, angle_degrees)
            - 'score': Confidence score from Florence-2 (default 1.0)
            - 'label': Detected label
        """
        if not self._models_loaded:
            self.load_models()

        # Load image
        pil_image = load_image(image)

        # Step 1: Detect objects with Florence-2
        # For object_detection task, text_prompt is not needed
        detect_text = (
            text_prompt
            if (self.task == "open_vocabulary_detection" and text_prompt)
            else ""
        )
        bboxes, scores, labels = self.florence2.detect(
            pil_image, detect_text, task=self.task
        )

        if len(bboxes) == 0:
            return []

        # Step 2: Generate segmentation masks with SAM 3
        # Use text_prompt for SAM 3 if available, otherwise use empty string
        sam_text = text_prompt if text_prompt else ""
        masks = self.sam3.segment(pil_image, bboxes, sam_text)

        # Step 3: Calculate oriented bounding boxes from masks
        results = []
        for i, (bbox, mask, score, label) in enumerate(
            zip(bboxes, masks, scores, labels)
        ):
            # Calculate oriented bbox from mask
            oriented_bboxes = mask_to_oriented_bbox(mask)

            # Use the first (largest) oriented bbox if multiple found
            if len(oriented_bboxes) > 0:
                oriented_bbox = oriented_bboxes[
                    0
                ]  # (center_x, center_y, width, height, angle)
            else:
                # Fallback to axis-aligned bbox if no oriented bbox found
                x1, y1, x2, y2 = bbox
                center_x = (x1 + x2) / 2.0
                center_y = (y1 + y2) / 2.0
                width = x2 - x1
                height = y2 - y1
                oriented_bbox = (center_x, center_y, width, height, 0.0)

            results.append(
                {
                    "initial_bbox": bbox,
                    "mask": mask,
                    "oriented_bbox": oriented_bbox,
                    "score": score,
                    "label": label,
                }
            )

        return results
