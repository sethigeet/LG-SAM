from typing import List, Optional, Tuple, Union

import torch
from PIL import Image

from models.flux2 import Flux2Generator
from models.sam3 import SAM3Segmenter
from pipelines.base import BasePipeline
from utils.bbox_utils import mask_to_bbox


class Flux2SAM3Pipeline(BasePipeline):
    """
    Pipeline that uses FLUX.2-dev to draw rectangles around objects,
    then SAM3 to detect and segment them.
    """

    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Initialize the FLUX2-SAM3 detection pipeline.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)

    def _initialize_models(self):
        """Initialize FLUX.2-dev generator and SAM 3 segmenter."""
        self.flux2 = Flux2Generator(device=self.device)
        self.sam3 = SAM3Segmenter(device=self.device)

    def load_models(self):
        """Load all models."""
        if not self._models_loaded:
            if hasattr(self, "flux2") and hasattr(self.flux2, "load"):
                self.flux2.load()
            if hasattr(self, "sam3") and hasattr(self.sam3, "load"):
                self.sam3.load()
            self._models_loaded = True

    def _detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        generator_seed: Optional[int] = None,
        rectangle_prompt: str = "bright red rectangle",
        **kwargs,
    ) -> Tuple[List[List[float]], List[float]]:
        """
        Detect objects using FLUX2 and SAM3.

        Step 1: Use FLUX2 to generate an image with a rectangle drawn around the object.
        Step 2: Use SAM3 text-only segmentation to detect the rectangle in the generated image.

        Args:
            image: PIL Image in RGB format
            text_prompt: Text description of objects to detect
            num_inference_steps: Number of inference steps for FLUX2 (default: 50)
            guidance_scale: Guidance scale for FLUX2 generation (default: 4.0)
            generator_seed: Optional random seed for FLUX2 generation
            rectangle_prompt: Text prompt to use for detecting the rectangle in SAM3
                             (default: "bright red rectangle")
            **kwargs: Additional arguments (not used)

        Returns:
            Tuple of (bboxes, scores) where:
            - bboxes: List of bounding boxes, each as [x1, y1, x2, y2]
            - scores: List of confidence scores (set to 1.0 for detected rectangles)
        """
        # Step 1: Generate image with FLUX2 that has a rectangle drawn around the object
        generated_image = self.flux2.generate(
            image=image,
            prompt=text_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator_seed=generator_seed,
        )

        # Step 2: Use SAM3 text-only segmentation to detect the rectangle
        # The rectangle should be visible in the generated image
        rectangle_masks = self.sam3.segment_text_only(
            image=generated_image, text_prompt=rectangle_prompt
        )

        # Extract bounding boxes from the masks
        bboxes = []
        scores = []

        # Check if image sizes match (FLUX2 should maintain size, but verify)
        orig_size = image.size  # (width, height)
        gen_size = generated_image.size  # (width, height)
        scale_x = orig_size[0] / gen_size[0] if gen_size[0] > 0 else 1.0
        scale_y = orig_size[1] / gen_size[1] if gen_size[1] > 0 else 1.0

        for mask in rectangle_masks:
            # Convert mask to axis-aligned bounding boxes
            mask_bboxes = mask_to_bbox(mask)

            # Add each detected bounding box, scaling if necessary
            for bbox in mask_bboxes:
                x1, y1, x2, y2 = bbox
                # Scale bounding box coordinates to match original image size
                x1_scaled = x1 * scale_x
                y1_scaled = y1 * scale_y
                x2_scaled = x2 * scale_x
                y2_scaled = y2 * scale_y
                bboxes.append([x1_scaled, y1_scaled, x2_scaled, y2_scaled])
                # Use a default score of 1.0 for detected rectangles
                # (since we're detecting a visual element, not a confidence score)
                scores.append(1.0)

        # If no rectangles found, return empty lists
        if len(bboxes) == 0:
            return [], []

        return bboxes, scores
