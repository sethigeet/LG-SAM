from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from utils.bbox_utils import mask_to_oriented_bbox
from utils.image_utils import load_image


class BasePipeline(ABC):
    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Initialize the detection pipeline.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._models_loaded = False
        self._initialize_models()

    @abstractmethod
    def _initialize_models(self):
        """
        Initialize detector and segmenter models.
        This method should be implemented by subclasses to set up:
        - self.detector: The detection model
        - self.sam3: The SAM3Segmenter instance
        """
        pass

    def load_models(self):
        """Load all models. Override in subclass if custom loading logic is needed."""
        if not self._models_loaded:
            if hasattr(self, "detector") and hasattr(self.detector, "load"):
                self.detector.load()
            if hasattr(self, "sam3") and hasattr(self.sam3, "load"):
                self.sam3.load()
            self._models_loaded = True

    @abstractmethod
    def _detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        **kwargs,
    ) -> Tuple[List[List[float]], List[float]]:
        """
        Detect objects in an image using the detector model.

        Args:
            image: PIL Image in RGB format
            text_prompt: Optional text description of objects to detect
            **kwargs: Additional arguments for detection (e.g., thresholds)

        Returns:
            Tuple of (bboxes, scores) where:
            - bboxes: List of bounding boxes, each as [x1, y1, x2, y2]
            - scores: List of confidence scores
        """
        pass

    def _calculate_oriented_bboxes(
        self,
        bboxes: List[List[float]],
        masks: List[np.ndarray],
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Calculate oriented bounding boxes from masks.

        Args:
            bboxes: List of initial bounding boxes [x1, y1, x2, y2]
            masks: List of binary segmentation masks

        Returns:
            List of oriented bounding boxes, each as (center_x, center_y, width, height, angle_degrees)
        """
        oriented_bboxes_list = []
        for bbox, mask in zip(bboxes, masks):
            # Calculate oriented bbox from mask
            oriented_bboxes = mask_to_oriented_bbox(mask)

            # Use the first (largest) oriented bbox if multiple found
            if len(oriented_bboxes) > 0:
                oriented_bbox = oriented_bboxes[0]
            else:
                # Fallback to axis-aligned bbox if no oriented bbox found
                x1, y1, x2, y2 = bbox
                center_x = (x1 + x2) / 2.0
                center_y = (y1 + y2) / 2.0
                width = x2 - x1
                height = y2 - y1
                oriented_bbox = (center_x, center_y, width, height, 0.0)

            oriented_bboxes_list.append(oriented_bbox)

        return oriented_bboxes_list

    def _create_result_dicts(
        self,
        bboxes: List[List[float]],
        masks: List[np.ndarray],
        scores: List[float],
        oriented_bboxes: List[Tuple[float, float, float, float, float]],
    ) -> List[Dict]:
        """
        Create result dictionaries from detection outputs.

        Args:
            bboxes: List of initial bounding boxes [x1, y1, x2, y2]
            masks: List of binary segmentation masks
            scores: List of confidence scores
            oriented_bboxes: List of oriented bounding boxes

        Returns:
            List of dictionaries, each containing:
            - 'initial_bbox': [x1, y1, x2, y2] from detector
            - 'mask': Binary segmentation mask as numpy array
            - 'oriented_bbox': (center_x, center_y, width, height, angle_degrees)
            - 'score': Confidence score
        """
        results = []
        for bbox, mask, score, oriented_bbox in zip(
            bboxes, masks, scores, oriented_bboxes
        ):
            results.append(
                {
                    "initial_bbox": bbox,
                    "mask": mask,
                    "oriented_bbox": oriented_bbox,
                    "score": score,
                }
            )
        return results

    def process_image(
        self,
        image: Union[str, Image.Image, np.ndarray],
        text_prompt: str,
        **kwargs,
    ) -> List[Dict]:
        """
        Process a single image and return oriented bounding boxes.

        Args:
            image: Image input (file path, PIL Image, or numpy array)
            text_prompt: Optional text description of objects to detect
            **kwargs: Additional arguments passed to _detect_objects

        Returns:
            List of dictionaries, each containing:
            - 'initial_bbox': [x1, y1, x2, y2] from detector
            - 'mask': Binary segmentation mask as numpy array
            - 'oriented_bbox': (center_x, center_y, width, height, angle_degrees)
            - 'score': Confidence score
        """
        if not self._models_loaded:
            self.load_models()

        pil_image = load_image(image)

        bboxes, scores = self._detect_objects(
            pil_image, text_prompt=text_prompt, **kwargs
        )

        if len(bboxes) == 0:
            return []

        if not hasattr(self, "sam3"):
            raise AttributeError(
                "sam3 attribute not found. Ensure _initialize_models() sets self.sam3"
            )
        masks = self.sam3.segment(pil_image, bboxes, text_prompt)

        oriented_bboxes = self._calculate_oriented_bboxes(bboxes, masks)
        results = self._create_result_dicts(bboxes, masks, scores, oriented_bboxes)

        return results
