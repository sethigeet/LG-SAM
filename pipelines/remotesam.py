from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Dict, List, Optional, Tuple, Union
from pipelines.base import BasePipeline
from utils.bbox import corners_to_obb5
import numpy as np
import torch
from PIL import Image
from models.remotesam import RemoteSAM
import cv2

class RemoteSAMBSegmenter(BasePipeline):
    """Wrapper for RemoteSAM segmentation model."""

    def __init__(self, device: Optional[torch.device | str] = None):
        """
        Initialize RemoteSAM segmenter.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)
    
    def _initialize_models(self):
        """
        Initialize detector and segmenter models.
        This method should be implemented by subclasses to set up:
        - self.detector: The detection model
        - self.sam3: The SAM3Segmenter instance
        """
        self.model = RemoteSAM(device=self.device)

    def load_models(self):
        """Load all models. Override in subclass if custom loading logic is needed."""
        if not self._models_loaded:
            if hasattr(self, "detector") and hasattr(self.detector, "load"):
                self.model.load()
            self._models_loaded = True
    
    def _detect_objects(self, image, text_prompt, **kwargs):
        raise NotImplementedError("This method is not implemented for RemoteSAMBSegmenter.")
    
    def _create_result_dicts(
        self,
        bboxes: List[List[float]],
        scores: List[float],
    ) -> List[Dict]:
        """
        Create result dictionaries from detection outputs.

        Args:
            bboxes: List of initial bounding boxes [x1, y1, x2, y2]
            masks: List of binary segmentation masks
            scores: List of confidence scores
            oriented_bboxes: List of oriented bounding boxes
            confidence_maps: Optional list of per-pixel confidence maps

        Returns:
            List of dictionaries, each containing:
            - 'initial_bbox': [x1, y1, x2, y2] from detector
            - 'mask': Binary segmentation mask as numpy array
            - 'oriented_bbox': (center_x, center_y, width, height, angle_degrees)
            - 'score': Confidence score
            Optionally includes:
            - 'confidence_map': Per-pixel confidence aligned with the mask
        """
        results = []
        for idx, (bbox, score) in enumerate(
            zip(bboxes, scores)
        ):
            result = {
                "initial_bbox": [0, 0, 1, 1],
                "mask": None,
                # "oriented_bbox": corners_to_obb5(np.array(bbox).reshape(4, 2)),
                "oriented_bbox": [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, bbox[2] - bbox[0], bbox[3] - bbox[1], -90.0],
                "score": score,
            }
            results.append(result)
        return results

    def process_batch(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        text_prompts: List[str],
        **kwargs,
    ) -> List[List[dict]]:
        """
        Process a batch of images and text prompts to generate segmentation masks.

        Args:
            images: List of PIL Images or numpy arrays
            text_prompts: List of text descriptions for each image
        Returns:
            List of lists of dictionaries containing 'mask' and 'prob' for each image
        """
        
        if not self._models_loaded:
            self.load_models()

        if len(images) != len(text_prompts):
            raise ValueError("Number of images must match number of text prompts.")
        
        bboxes_list, scores_list = self.model.detect_batch(
            images, text_prompts, **kwargs
        )
        
        results = []
        for idx, (bboxes, scores) in enumerate(
            zip(bboxes_list, scores_list)
        ):
            print("BBoxes:", bboxes)
            if len(bboxes) == 0:
                results.append([])
                continue
            image_result = self._create_result_dicts(
                bboxes=bboxes,
                scores=scores,
            )
            results.append(image_result)
        return results














