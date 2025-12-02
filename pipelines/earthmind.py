from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.earthmind import EarthMindSegmenter
from pipelines.base import BasePipeline
from utils.image import load_image
from utils.bbox import M2B, corners_to_obb5

class EarthMindPipeline(BasePipeline):
    """Wrapper for EarthMind grounding model."""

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
        - self.earthmind: The EarthMindSegmenter instance
        """
        self.model = EarthMindSegmenter(device=self.device)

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
        
        image_width, image_height = image.size

        result = self.model.model.predict_forward(
            image=image,
            text=text_prompt,
            tokenizer=self.model.tokenizer
        )
        
        masks = []
        if result.get('prediction_masks') and len(result['prediction_masks']) > 0:
            for pred_mask in result['prediction_masks']:
                if isinstance(pred_mask, (list, np.ndarray)) and len(pred_mask) > 0:
                    mask = pred_mask[0]
                    masks.append(mask)
        print(f"\nNumber of masks generated: {len(masks)}")
    
        if not masks:
            print("No segmentation masks generated!")
            return [
                {
                    "oriented_bbox": [image_width / 2, image_height / 2, image_height, image_width, -90],
                    "mask": None,
                    "score": 0.0,
                }
            ]
        
        results = []
        for i, mask in enumerate(masks):
            bbox = self.model.mask_to_oriented_bbox(mask, image_width, image_height)
            results.append(
                {
                    "oriented_bbox": corners_to_obb5(bbox),
                    "mask": mask,
                    "score": 0.0,
                }
            )
            
        return results
        
        
        

