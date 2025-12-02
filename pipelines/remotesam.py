from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image

from models.remotesam import RemoteSAM
from pipelines.base import BasePipeline
from utils.image import load_image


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
            if hasattr(self, "model") and hasattr(self.model, "load"):
                self.model.load()
            self._models_loaded = True

    def process_batch(
        self,
        images: List[Union[str | Image.Image, np.ndarray]],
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

        images = [load_image(img) for img in images]

        bboxes_list, scores_list = self.model.detect_batch(
            images,  # type: ignore
            text_prompts,
            bbox_type="obb",
        )
        print(bboxes_list, scores_list)

        results = []
        for idx, (bboxes, scores) in enumerate(zip(bboxes_list, scores_list)):
            image_results = []
            for bbox, score in zip(bboxes, scores):
                print(bbox, score)
                image_results.append(
                    {
                        "initial_bbox": None,
                        "oriented_bbox": bbox,
                        "mask": None,
                        "score": score,
                    }
                )
            results.append(image_results)
        return results
