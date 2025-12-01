from copy import deepcopy
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from models.remotesam import RemoteSAM
import cv2

class RemoteSAMBSegmenter:
    """Wrapper for RemoteSAM segmentation model."""

    def __init__(self, device: Optional[torch.device | str] = None):
        """
        Initialize RemoteSAM segmenter.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False
    
    def _create_result_dicts(
        self,
        bboxes: List[List[float]],
        masks: List[np.ndarray],
        scores: List[float],
        oriented_bboxes: List[Tuple[float, float, float, float, float]],
        confidence_maps: Optional[List[np.ndarray]] = None,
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
        for idx, (bbox, mask, score, oriented_bbox) in enumerate(
            zip(bboxes, masks, scores, oriented_bboxes)
        ):
            result = {
                "initial_bbox": bbox,
                "mask": mask,
                "oriented_bbox": oriented_bbox,
                "score": score,
            }
            if confidence_maps is not None and idx < len(confidence_maps):
                result["confidence_map"] = confidence_maps[idx]
            results.append(result)
        return results

    def load(self):
        """Load the RemoteSAM model."""
        if self._loaded:
            return

        print("Loading RemoteSAM model...")
        self.model = RemoteSAM(device=self.device)
        self.model.load()
        self._loaded = True
        print(f"RemoteSAM model loaded on {self.device}")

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
        
        if not self._loaded:
            self.load()

        if len(images) != len(text_prompts):
            raise ValueError("Number of images must match number of text prompts.")
        
        bboxes_list, scores_list = self.model.detect_batch(
            images, text_prompts, **kwargs
        )
        
        results = []
        for idx, (bboxes, scores) in enumerate(
            zip(bboxes_list, scores_list)
        ):
            if len(bboxes) == 0:
                results.append([])
                continue
            
            image_result = self._create_result_dicts(
                bboxes=bboxes,
                masks=None,
                scores=scores,
                oriented_bboxes=[],
                confidence_maps=[],
            )
            results.append(image_result)
        
        return results


            
        
        
        
        
        
        
        
        
        
        
        
        