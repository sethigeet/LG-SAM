"""Main pipeline for Grounded DINO + SAM 3 oriented bounding box detection."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from models.grounded_dino import GroundedDINODetector
from models.sam3 import SAM3Segmenter
from utils.bbox_utils import mask_to_oriented_bbox
from utils.image_utils import load_image


class DetectionPipeline:
    """Complete pipeline for object detection and oriented bounding box calculation."""

    def __init__(
        self,
        grounded_dino_model_id: str = "IDEA-Research/grounding-dino-base",
        device: Optional[str] = None,
    ):
        """
        Initialize the detection pipeline.

        Args:
            grounded_dino_model_id: HuggingFace model ID for Grounded DINO
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.grounded_dino = GroundedDINODetector(
            model_id=grounded_dino_model_id, device=self.device
        )
        self.sam3 = SAM3Segmenter(device=self.device)
        self._models_loaded = False

    def load_models(self):
        """Load both Grounded DINO and SAM 3 models."""
        if not self._models_loaded:
            self.grounded_dino.load()
            self.sam3.load()
            self._models_loaded = True

    def process_image(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> List[Dict]:
        """
        Process a single image and return oriented bounding boxes.

        Args:
            image: Image input (file path, PIL Image, or numpy array)
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for Grounded DINO bounding boxes
            text_threshold: Confidence threshold for Grounded DINO text matching

        Returns:
            List of dictionaries, each containing:
            - 'initial_bbox': [x1, y1, x2, y2] from Grounded DINO
            - 'mask': Binary segmentation mask as numpy array
            - 'oriented_bbox': (center_x, center_y, width, height, angle_degrees)
            - 'score': Confidence score from Grounded DINO
            - 'label': Detected label
        """
        if not self._models_loaded:
            self.load_models()

        # Load image
        pil_image = load_image(image)

        # Step 1: Detect objects with Grounded DINO
        bboxes, scores, labels = self.grounded_dino.detect(
            pil_image, text_prompt, box_threshold, text_threshold
        )

        if len(bboxes) == 0:
            return []

        # Step 2: Generate segmentation masks with SAM 3
        masks = self.sam3.segment(pil_image, bboxes, text_prompt)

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

    def process_batch(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> List[List[Dict]]:
        """
        Process a batch of images and return oriented bounding boxes.

        Args:
            images: List of image inputs (file paths, PIL Images, or numpy arrays)
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for Grounded DINO bounding boxes
            text_threshold: Confidence threshold for Grounded DINO text matching

        Returns:
            List of lists, where each inner list contains detection results for one image
            (same format as process_image)
        """
        if not self._models_loaded:
            self.load_models()

        results = []
        for image in images:
            image_results = self.process_image(
                image, text_prompt, box_threshold, text_threshold
            )
            results.append(image_results)

        return results

    def get_oriented_bboxes(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Get only the oriented bounding boxes for an image.

        Args:
            image: Image input (file path, PIL Image, or numpy array)
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for Grounded DINO bounding boxes
            text_threshold: Confidence threshold for Grounded DINO text matching

        Returns:
            List of oriented bounding boxes, each as (center_x, center_y, width, height, angle_degrees)
        """
        results = self.process_image(image, text_prompt, box_threshold, text_threshold)
        return [result["oriented_bbox"] for result in results]


# Convenience functions for direct usage
def process_image(
    image: Union[str, Image.Image, np.ndarray],
    text_prompt: str,
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    model_id: str = "IDEA-Research/grounding-dino-base",
    device: Optional[str] = None,
) -> List[Dict]:
    """
    Process a single image and return oriented bounding boxes.

    Args:
        image: Image input (file path, PIL Image, or numpy array)
        text_prompt: Text description of objects to detect
        box_threshold: Confidence threshold for Grounded DINO bounding boxes
        text_threshold: Confidence threshold for Grounded DINO text matching
        model_id: HuggingFace model ID for Grounded DINO
        device: Device to run on ('cuda', 'cpu', or None for auto-detection)

    Returns:
        List of detection results (same format as DetectionPipeline.process_image)
    """
    pipeline = DetectionPipeline(grounded_dino_model_id=model_id, device=device)
    return pipeline.process_image(image, text_prompt, box_threshold, text_threshold)


def process_batch(
    images: List[Union[str, Image.Image, np.ndarray]],
    text_prompt: str,
    box_threshold: float = 0.4,
    text_threshold: float = 0.3,
    model_id: str = "IDEA-Research/grounding-dino-base",
    device: Optional[str] = None,
) -> List[List[Dict]]:
    """
    Process a batch of images and return oriented bounding boxes.

    Args:
        images: List of image inputs (file paths, PIL Images, or numpy arrays)
        text_prompt: Text description of objects to detect
        box_threshold: Confidence threshold for Grounded DINO bounding boxes
        text_threshold: Confidence threshold for Grounded DINO text matching
        model_id: HuggingFace model ID for Grounded DINO
        device: Device to run on ('cuda', 'cpu', or None for auto-detection)

    Returns:
        List of lists, where each inner list contains detection results for one image
    """
    pipeline = DetectionPipeline(grounded_dino_model_id=model_id, device=device)
    return pipeline.process_batch(images, text_prompt, box_threshold, text_threshold)
