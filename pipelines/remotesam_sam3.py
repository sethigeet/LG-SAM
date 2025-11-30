from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from models.remotesam import RemoteSAM
from models.sam3 import SAM3Segmenter
from pipelines.base import BasePipeline
from utils.image import load_image


class RemoteSAMSAM3Pipeline(BasePipeline):
    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Initialize the detection pipeline.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)

    def _initialize_models(self):
        """Initialize RemoteSAM detector and SAM 3 segmenter."""
        self.detector = RemoteSAM(device=self.device)
        self.sam3 = SAM3Segmenter(device=self.device)

    def _detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
        **kwargs,
    ) -> Tuple[List[List[float]], List[float]]:
        """
        Detect objects in an image using RemoteSAM.

        Args:
            image: PIL Image in RGB format
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching
            **kwargs: Additional arguments (not used by RemoteSAM)

        Returns:
            Tuple of (bboxes, scores) where:
            - bboxes: List of bounding boxes, each as [x1, y1, x2, y2]
            - scores: List of confidence scores
        """
        bboxes, scores = self.detector.detect(
            image,
            text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )
        return bboxes, scores

    def process_batch(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        text_prompts: List[str],
        **kwargs,
    ) -> List[List[dict]]:
        """
        Process a batch of images using batched RemoteSAM detection.

        Args:
            images: List of image inputs (file path, PIL Image, or numpy array)
            text_prompts: List of text descriptions of objects to detect
            **kwargs: Additional arguments passed to _detect_objects

        Returns:
            List of lists of dictionaries, where each inner list contains results for one image.
        """
        if not self._models_loaded:
            self.load_models()

        if len(images) != len(text_prompts):
            raise ValueError("Number of images and text prompts must match.")

        # Load images as PIL Images
        pil_images = [load_image(img) for img in images]

        # Extract kwargs for detection
        box_threshold = kwargs.get("box_threshold", 0.4)
        text_threshold = kwargs.get("text_threshold", 0.3)

        # Run batched detection
        bboxes_list, scores_list = self.detector.detect_batch(
            images=pil_images,
            text_prompts=text_prompts,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        # Process each image's results (SAM3 segmentation is per-image)
        results = []
        for idx, (img, bboxes, scores) in enumerate(
            zip(pil_images, bboxes_list, scores_list)
        ):
            if len(bboxes) == 0:
                results.append([])
                continue

            # Get the corresponding text prompt
            prompt = text_prompts[idx]

            # Segment using SAM3
            segment_output = self.sam3.segment(
                img, bboxes, prompt, return_confidence=True
            )
            if isinstance(segment_output, tuple):
                masks, confidence_maps = segment_output
            else:
                masks = segment_output
                confidence_maps = None

            # Calculate oriented bboxes
            oriented_bboxes = self._calculate_oriented_bboxes(
                bboxes, masks, confidence_maps
            )

            # Create result dicts
            image_results = self._create_result_dicts(
                bboxes, masks, scores, oriented_bboxes, confidence_maps
            )
            results.append(image_results)

        return results
