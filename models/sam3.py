"""SAM 3 segmenter using sam3 package."""

from copy import deepcopy
from typing import List, Literal, Optional, Tuple, Union, overload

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

    @staticmethod
    def _prepare_mask_output(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Produce both a binary mask and a confidence map normalized to [0, 1].
        """
        mask_array = np.squeeze(np.array(mask))
        if mask_array.ndim > 2 and mask_array.shape[0] == 1:
            mask_array = mask_array[0]

        confidence_map = mask_array.astype(np.float32)
        max_val = confidence_map.max() if confidence_map.size > 0 else 0.0
        if max_val > 1.0:
            confidence_map = confidence_map / 255.0
        confidence_map = np.nan_to_num(confidence_map, nan=0.0, posinf=1.0, neginf=0.0)
        confidence_map = np.clip(confidence_map, 0.0, 1.0)

        binary_mask = (confidence_map >= 0.5).astype(np.uint8)
        return binary_mask, confidence_map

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
        return_confidence: bool = False,
    ) -> Union[List[np.ndarray], Tuple[List[np.ndarray], List[np.ndarray]]]:
        """
        Generate segmentation masks from bounding boxes.

        Args:
            image: PIL Image or numpy array
            bboxes: List of bounding boxes, each as [x1, y1, x2, y2] in pixel coordinates
            return_confidence: When True, also return per-pixel confidence maps

        Returns:
            List of binary segmentation masks. When return_confidence is True, returns
            a tuple of (masks, confidence_maps).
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
        confidence_maps = []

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
                raw_mask = output["masks"][0]
                if isinstance(raw_mask, torch.Tensor):
                    raw_mask = raw_mask.cpu().numpy()

                binary_mask, confidence_map = self._prepare_mask_output(raw_mask)
                masks.append(binary_mask)
                confidence_maps.append(confidence_map)
            else:
                # Return empty mask if no segmentation found
                h, w = image.size[1], image.size[0]
                masks.append(np.zeros((h, w), dtype=np.uint8))
                confidence_maps.append(np.zeros((h, w), dtype=np.float32))

        if return_confidence:
            return masks, confidence_maps
        return masks

    @overload
    def segment_text_only(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        return_scores: Literal[False] = False,
    ) -> Tuple[np.ndarray, np.ndarray]: ...
    @overload
    def segment_text_only(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        return_scores: Literal[True],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def segment_text_only(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        return_scores: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """
        Generate segmentation masks from text prompt only (without bounding boxes).

        Args:
            image: PIL Image or numpy array
            text_prompt: Text description of objects to segment
            return_confidence: When True, also return per-pixel confidence maps

        Returns:
            List of binary segmentation masks. When return_confidence is True, returns
            a tuple of (masks, confidence_maps).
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
        probs = []
        scores = []

        # Extract masks from output
        for i in range(len(output["masks"])):
            masks.append(output["masks"][i].squeeze(0).cpu().numpy())
            probs.append(output["masks_logits"][i].squeeze(0).cpu().numpy())
            scores.append(output["scores"][i].squeeze(0).cpu().numpy())

        if return_scores:
            return np.array(masks), np.array(probs), np.array(scores)

        return np.array(masks), np.array(probs)

    def segment_with_points(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        points: List[Tuple[int, int]],
        labels: List[int],
    ):
        """Segment using text and geometric prompts (points). Not implemented yet."""

        if not self._loaded:
            self.load()

        inference_state = self.processor.set_image(image)
        inference_state = self.processor.set_text_prompt(
            prompt=text_prompt, state=inference_state
        )

        output = self.processor.add_point_prompt(
            points=points, labels=labels, state=inference_state
        )

        masks = output["masks"]
        confidence_maps = output["masks_logits"]

        return masks, confidence_maps
