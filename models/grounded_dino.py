"""Grounded DINO detector using transformers library."""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


class GroundedDINODetector:
    """Wrapper for Grounded DINO object detection model."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-base",
        device: Optional[str] = None,
    ):
        """
        Initialize Grounded DINO detector.

        Args:
            model_id: HuggingFace model identifier
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.model_id = model_id
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False

    def load(self):
        """Load the model and processor from HuggingFace."""
        if self._loaded:
            return

        print(f"Loading Grounded DINO model from {self.model_id}...")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        self.model = self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        print(f"Grounded DINO model loaded on {self.device}")

    def _prepare_text(self, text_prompt: str) -> str:
        """
        Prepare text prompt for Grounded DINO.
        Text queries need to be lowercased + end with a dot.

        Args:
            text_prompt: Original text prompt

        Returns:
            Formatted text prompt
        """
        text = text_prompt.lower().strip()
        if not text.endswith("."):
            text += "."
        return text

    def detect(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> Tuple[List[List[float]], List[float], List[str]]:
        """
        Detect objects in an image using text prompt.

        Args:
            image: PIL Image or numpy array
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching

        Returns:
            Tuple of (bounding_boxes, scores, labels)
            - bounding_boxes: List of [x1, y1, x2, y2] in pixel coordinates
            - scores: List of confidence scores
            - labels: List of detected labels
        """
        if not self._loaded:
            self.load()

        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        # Prepare text prompt
        formatted_text = self._prepare_text(text_prompt)

        # Process inputs
        inputs = self.processor(images=image, text=formatted_text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Post-process results
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]],  # (height, width) format
        )

        # Extract bounding boxes, scores, and labels
        if len(results) > 0 and len(results[0]["boxes"]) > 0:
            boxes = results[0]["boxes"].tolist()
            scores = results[0]["scores"].tolist()
            labels = results[0]["text_labels"]

            return boxes, scores, labels
        else:
            return [], [], []

    def detect_batch(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> List[Tuple[List[List[float]], List[float], List[str]]]:
        """
        Detect objects in a batch of images.

        Args:
            images: List of PIL Images or numpy arrays
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching

        Returns:
            List of tuples, each containing (bounding_boxes, scores, labels) for each image
        """
        if not self._loaded:
            self.load()

        results = []
        for image in images:
            boxes, scores, labels = self.detect(
                image, text_prompt, box_threshold, text_threshold
            )
            results.append((boxes, scores, labels))

        return results
