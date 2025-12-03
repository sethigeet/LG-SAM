from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image

from pipelines.base import BasePipeline
from utils.bbox import greedy_obb_matching
from utils.image import load_image


class MajorityVoting(BasePipeline):
    """Class to perform majority voting on multiple model predictions."""

    def __init__(
        self, models: List[BasePipeline], device: Optional[torch.device | str] = None
    ):
        """
        Initialize majority voting pipeline.

        Args:
            models: List of pipelines to vote on
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)
        self.models = models

    def _initialize_models(self):
        """
        Initialize models.
        """
        pass  # Models are initialized externally

    def load_models(self):
        """
        Load models.
        """
        if not self._models_loaded:
            for model in self.models:
                model.load_models()
            self._models_loaded = True

    def process_image(
        self,
        image: Union[str | Image.Image, np.ndarray],
        text_prompt: str,
        **kwargs,
    ) -> List[dict]:
        """
        Process a batch of images and text prompts to detect objects using multiple models and perform majority voting.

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
        for model in self.models:
            results_list.append(model.process_image(image, text_prompt))

        miou_matrix = np.zeros((num_models, num_models))
        for i in range(num_models):
            for j in range(i + 1, num_models):
                obbs_i = np.array([res["oriented_bbox"] for res in results_list[i]])
                obbs_j = np.array([res["oriented_bbox"] for res in results_list[j]])
                matches = greedy_obb_matching(obbs_i, obbs_j)
                if len(matches) == 0:
                    miou = 0.0
                    miou_matrix[i, j] = miou
                    miou_matrix[j, i] = miou
                    continue
                miou = sum(match[2] for match in matches) / len(matches)
                miou_matrix[i, j] = miou
                miou_matrix[j, i] = miou
        for i in range(num_models):
            miou_matrix[i, i] = 1.0

        best_model_idx = np.argmax(np.sum(miou_matrix, axis=1))
        return results_list[best_model_idx]
