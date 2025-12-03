from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.falcon import CoordinatesQuantizer, FalconModelWrapper
from pipelines.base import BasePipeline
from utils.image import load_image
from utils.bbox import M2B, corners_to_obb5, obj_corners_iou, obb5_to_corners



class MajorityVoting(BasePipeline):
    """Class to perform majority voting on multiple model predictions."""

    def __init__(self, 
                 models: List[BasePipeline] = None, 
                 device: Optional[torch.device | str] = None
                 ):
        """
        Initialize SAM3 segmenter.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)
        self.models = []
        if models is not None:
            for model in models:
                print(model)
                self.models.append(model)
    
    def __call__(self, device=None, models=None):
        """Make the instance callable to create new instances."""
        return MajorityVoting(models=models, device=device)
    
    def _initialize_models(self):
        pass  # Models are initialized externally
        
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
        
        num_models = len(self.models)
        
        results_list = []
        bboxes_list = []
        for model in self.models:
            results = model.process_image(image, text_prompt)
            bboxes = []
            for result in results:
                bboxes.append(obb5_to_corners(result['oriented_bbox']))
            results_list.append(results)
            bboxes_list.append(bboxes)
        
        miou_matrix = []
        
        for i in range(num_models):
            miou_row = []
            for j in range(i + 1, num_models):
                miou = obj_corners_iou(
                    np.array(bboxes_list[i]), 
                    np.array(bboxes_list[j])
                )
                miou_row.append(miou)
            miou_matrix.append(miou_row)
        
        
        
        sum_miou = [sum(row) for row in miou_matrix]
        
        best_model_idx = sum_miou.index(max(sum_miou))
        
        return results_list[best_model_idx]





