"""SAM 3 segmenter using sam3 package."""

from copy import deepcopy
from typing import List, Optional, Union

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

# from .mysam.model.sam3_image_processor import Sam3Processor
# from .mysam.model_builder import build_sam3_image_model


class SAM3Segmenter:
    """Wrapper for SAM 3 segmentation model."""

    def __init__(self, device: Optional[torch.device | str] = None):
        """
        Initialize SAM 3 segmenter.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False

    def load(self):
        """Load the SAM 3 model and processor."""
        if self._loaded:
            return

        print("Loading SAM 3 model...")
        self.model = build_sam3_image_model()
        self.model = self.model.to(self.device)
        self.model.eval()
        self.processor = Sam3Processor(self.model)
        self._loaded = True
        print(f"SAM 3 model loaded on {self.device}")

    def segment(
        self,
        image: Union[Image.Image, np.ndarray],
        bboxes: List[List[float]],
        text_prompt: str,
    ) -> List[np.ndarray]:
        """
        Generate segmentation masks from bounding boxes.

        Args:
            image: PIL Image or numpy array
            bboxes: List of bounding boxes, each as [x1, y1, x2, y2] in pixel coordinates

        Returns:
            List of binary segmentation masks as numpy arrays (H, W) with values 0 or 1
        """
        if not self._loaded:
            self.load()

        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        # Set image in processor
        inference_state = self.processor.set_image(image)
        inference_state = self.processor.set_text_prompt(
            state=inference_state, prompt=text_prompt
        )

        masks = []

        # Process each bounding box
        for bbox in bboxes:
            # bbox format: [x1, y1, x2, y2]
            # Convert to format expected by SAM3: [cx, cy, w, h]
            box = [
                (bbox[0] + bbox[2]) / 2,
                (bbox[1] + bbox[3]) / 2,
                bbox[2] - bbox[0],
                bbox[3] - bbox[1],
            ]
            box = [
                box[0] / image.size[0],
                box[1] / image.size[1],
                box[2] / image.size[0],
                box[3] / image.size[1],
            ]

            # Set box prompt
            output = self.processor.add_geometric_prompt(
                state=deepcopy(inference_state), box=box, label=True
            )

            # Extract masks from output
            if "masks" in output and len(output["masks"]) > 0:
                # Get the first (best) mask
                mask = output["masks"][0]

                # Convert to numpy array if needed
                if isinstance(mask, torch.Tensor):
                    mask = mask.cpu().numpy()

                # Handle different mask formats and dimensions
                mask = np.squeeze(mask)  # Remove singleton dimensions

                # Ensure 2D mask
                if len(mask.shape) > 2:
                    mask = mask[0] if mask.shape[0] == 1 else mask

                # Normalize to [0, 1] range if needed
                if mask.dtype == bool:
                    mask = mask.astype(np.uint8)
                elif mask.max() > 1.0:
                    mask = (mask / 255.0).astype(np.float32)
                    mask = (mask > 0.5).astype(np.uint8)
                elif mask.dtype != np.uint8:
                    mask = (mask > 0.5).astype(np.uint8)
                else:
                    # Already uint8, just ensure binary
                    mask = (mask > 0).astype(np.uint8)

                masks.append(mask)
            else:
                # Return empty mask if no segmentation found
                h, w = image.size[1], image.size[0]
                masks.append(np.zeros((h, w), dtype=np.uint8))

        return masks

    def segment_text_only(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
    ) -> List[np.ndarray]:
        """
        Generate segmentation masks from text prompt only (without bounding boxes).

        Args:
            image: PIL Image or numpy array
            text_prompt: Text description of objects to segment

        Returns:
            List of binary segmentation masks as numpy arrays (H, W) with values 0 or 1
        """
        if not self._loaded:
            self.load()

        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        # Set image in processor
        inference_state = self.processor.set_image(image)
        output = self.processor.set_text_prompt(
            state=inference_state, prompt=text_prompt
        )

        masks = []

        # Extract masks from output
        if "masks" in output and len(output["masks"]) > 0:
            for mask in output["masks"]:
                # Convert to numpy array if needed
                if isinstance(mask, torch.Tensor):
                    mask = mask.cpu().numpy()

                # Handle different mask formats and dimensions
                mask = np.squeeze(mask)  # Remove singleton dimensions

                # Ensure 2D mask
                if len(mask.shape) > 2:
                    mask = mask[0] if mask.shape[0] == 1 else mask

                # Normalize to [0, 1] range if needed
                if mask.dtype == bool:
                    mask = mask.astype(np.uint8)
                elif mask.max() > 1.0:
                    mask = (mask / 255.0).astype(np.float32)
                    mask = (mask > 0.5).astype(np.uint8)
                elif mask.dtype != np.uint8:
                    mask = (mask > 0.5).astype(np.uint8)
                else:
                    # Already uint8, just ensure binary
                    mask = (mask > 0).astype(np.uint8)

                masks.append(mask)
        else:
            # Return empty mask if no segmentation found
            h, w = image.size[1], image.size[0]
            masks.append(np.zeros((h, w), dtype=np.uint8))

        return masks
