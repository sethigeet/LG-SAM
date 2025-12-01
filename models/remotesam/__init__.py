from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
import cv2

from .model import RemoteSAM as RemoteSAMWrapper
from .model import init_demo_model

CHECKPOINT = "./checkpoints/RemoteSAMv1.pth"


class RemoteSAM:
    def __init__(
        self,
        device: Optional[torch.device | str] = None,
    ):
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False

    def load(self):
        """Load the model."""
        if self._loaded:
            return

        print("Loading RemoteSAM model...")
        self.model = init_demo_model(CHECKPOINT, self.device)
        self.model.to(self.device)
        self.model.eval()

        self.remote_sam = RemoteSAMWrapper(self.model, self.device)

        self._loaded = True
        print(f"RemoteSAM model loaded on {self.device}")

    def detect(
        self,
        image: Union[Image.Image, np.ndarray],
        text_prompt: str,
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> Tuple[List[List[float]], List[float]]:
        """
        Detect objects in an image using text prompt.

        Args:
            image: PIL Image or numpy array
            text_prompt: Text description of objects to detect
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching

        Returns:
            Tuple of (bounding_boxes, scores)
            - bounding_boxes: List of [x1, y1, x2, y2] in pixel coordinates
            - scores: List of confidence scores
        """
        if not self._loaded:
            self.load()

        # Convert numpy array to PIL Image if needed
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image).convert("RGB")
        elif not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        # Run inference
        box = self.remote_sam.visual_grounding(image=image, sentence=text_prompt)
        if box is None:
            return [], []

        return [box], [1.0]

    def detect_batch(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        text_prompts: List[str],
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> Tuple[List[List[List[float]]], List[List[float]]]:
        """
        Detect objects in a batch of images using text prompts.

        Args:
            images: List of PIL Images or numpy arrays
            text_prompts: List of text descriptions of objects to detect
            box_threshold: Confidence threshold for bounding boxes (not used by RemoteSAM)
            text_threshold: Confidence threshold for text matching (not used by RemoteSAM)

        Returns:
            Tuple of (bounding_boxes_list, scores_list) where:
            - bounding_boxes_list: List of lists, each containing [x1, y1, x2, y2] boxes
            - scores_list: List of lists, each containing confidence scores
        """
        if not self._loaded:
            self.load()

        if len(images) != len(text_prompts):
            raise ValueError("Number of images and text prompts must match")

        # Convert numpy arrays to PIL Images if needed
        pil_images = []
        for img in images:
            if isinstance(img, np.ndarray):
                pil_img = Image.fromarray(img).convert("RGB")
            elif not isinstance(img, Image.Image):
                pil_img = Image.open(img).convert("RGB")
            else:
                pil_img = img
            pil_images.append(pil_img)

        # Run batched inference
        boxes = self.remote_sam.visual_grounding_batch(
            images=pil_images, sentences=text_prompts
        )

        # Format results
        bboxes_list = []
        scores_list = []
        for box in boxes:
            if box is None:
                bboxes_list.append([])
                scores_list.append([])
            else:
                bboxes_list.append([box])
                scores_list.append([1.0])

        return bboxes_list, scores_list
    
    def detect_batch_referring_seg(
        self,
        images: List[Union[Image.Image, np.ndarray]],
        text_prompts: List[str],
        box_threshold: float = 0.4,
        text_threshold: float = 0.3,
    ) -> Tuple[List[List[List[float]]], List[List[float]]]:
        """
        Detect objects in a batch of images using text prompts.

        Args:
            images: List of PIL Images or numpy arrays
            text_prompts: List of text descriptions of objects to detect
            box_threshold: Confidence threshold for bounding boxes (not used by RemoteSAM)
            text_threshold: Confidence threshold for text matching (not used by RemoteSAM)
        
        Returns:
            Tuple of (bounding_boxes_list, scores_list) where:
            - bounding_boxes_list: List of lists, each containing [x1, y1, x2, y2] boxes
            - scores_list: List of lists, each containing confidence scores
        """
        if not self._loaded:
            self.load()
            
        if len(images) != len(text_prompts):
            raise ValueError("Number of images and text prompts must match")
        
        # Convert numpy arrays to PIL Images if needed
        cv2_images = []
        for img in images:
            if isinstance(img, np.ndarray):
                cv2_img = img
            elif not isinstance(img, Image.Image):
                pil_img = Image.open(img).convert("RGB")
                cv2_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            else:
                cv2_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            cv2_images.append(cv2_img)
        
        # Run batched inference
        masks, probs = self.remote_sam.referring_seg(
            images=cv2_images, sentences=text_prompts
        )
        
        return masks, probs
    
