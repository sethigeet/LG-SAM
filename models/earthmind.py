
from copy import deepcopy
from typing import Dict, List, Literal, Optional, Tuple, Union, overload

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model
from transformers import AutoModel, AutoTokenizer


CHECKPOINT = "checkpoints/Falcon-Single-Instruction-Large"

class EarthMindSegmenter:
    """EarthMind segmentation model wrapper."""

    def __init__(self, device: Optional[torch.device | str] = None):
        """
        Initialize EarthMind segmenter.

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
        self.model = AutoModel.from_pretrained(
            CHECKPOINT,
            torch_dtype="auto",
            trust_remote_code=True,
            use_flash_attn=True,
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            CHECKPOINT,
            trust_remote_code=True
        )
        
    def mask_to_oriented_bbox(self, mask, image_width, image_height):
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