from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.falcon import CoordinatesQuantizer, FalconModelWrapper
from pipelines.base import BasePipeline
from utils.image import load_image
from utils.bbox import M2B, corners_to_obb5


class FalconPipeline(BasePipeline):
    """Wrapper for Falcon visual grounding model."""

    def __init__(self, device: Optional[torch.device | str] = None):
        """
        Initialize SAM3 segmenter.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)
    
    def _initialize_models(self):
        self.quantizer = CoordinatesQuantizer("floor", (1000, 1000))
        self.model = FalconModelWrapper(device=self.device)
        
    def process_image(
        self,
        image: Union[str | Image.Image, np.ndarray],
        text_prompt: str,
        **kwargs,
    ) -> List[dict]:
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
            
        image = load_image(image)
        image_size = (image.width, image.height)
        # print("image size: ", image_size)
        
        
        text_prompt = f"Detect {text_prompt}\nUse oriented bounding boxes."
        # print("falcon text prompt: ", text_prompt)
        
        bboxes = self.model.infer(
            image,  # type: ignore
            text_prompt,
            self.quantizer,
        )

        results = []
        for bbox in bboxes:
            results.append(
                {
                    "oriented_bbox": corners_to_obb5(bbox),
                    "mask": None,
                    "score": 0,
                }
            )
        # print("falcon results: ", results)
        return results
        
        
        