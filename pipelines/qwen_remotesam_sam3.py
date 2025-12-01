from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from models.qwen3_vl import Qwen3VL
from models.qwen_image_edit import QwenImageEditGenerator
from models.remotesam import RemoteSAM
from models.remotesam.utils import M2B
from models.sam3 import SAM3Segmenter
from pipelines.base import BasePipeline
from prompts import REWRITE_PROMPT
from utils.bbox import corners_to_obb5, mask_to_bbox
from utils.image import load_image


class QwenRemoteSAMSAM3Pipeline(BasePipeline):
    """
    Pipeline that uses Qwen-Image-Edit to draw rectangles around objects,
    SAM3 to detect the drawn rectangles, and RemoteSAM to refine the segmentation
    on the cropped regions to get oriented bounding boxes.
    """

    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
    ):
        """
        Initialize the Qwen-RemoteSAM-SAM3 detection pipeline.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        super().__init__(device=device)

    def _initialize_models(self):
        """Initialize Qwen-Image-Edit generator, Qwen3-VL, SAM 3 segmenter, and RemoteSAM."""
        self.qwen = QwenImageEditGenerator(device=self.device)
        self.sam3 = SAM3Segmenter(device=self.device)
        self.remotesam = RemoteSAM(device=self.device)
        self.qwen3vl = Qwen3VL(device=self.device)

    def load_models(self):
        """Load all models."""
        if not self._models_loaded:
            if hasattr(self, "qwen") and hasattr(self.qwen, "load"):
                self.qwen.load()
            if hasattr(self, "sam3") and hasattr(self.sam3, "load"):
                self.sam3.load()
            if hasattr(self, "remotesam") and hasattr(self.remotesam, "load"):
                self.remotesam.load()
            # Do not load Qwen3-VL eagerly as it is optional
            # if hasattr(self, "qwen3vl") and hasattr(self.qwen3vl, "load"):
            #     self.qwen3vl.load()
            self._models_loaded = True

    def _detect_objects(
        self,
        image: Image.Image,
        text_prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        generator_seed: Optional[int] = None,
        rectangle_prompt: str = "bright red rectangle",
        rewrite_prompt: bool = True,
        crop_padding: int = 0,
        **kwargs,
    ) -> Tuple[List[List[float]], List[float]]:
        """
        Detect objects using Qwen-Image-Edit, SAM3, and RemoteSAM.

        Step 0: Rewrite the prompt using Qwen3-VL (optional).
        Step 1: Use Qwen to generate an image with a rectangle drawn around the object.
        Step 2: Use SAM3 text-only segmentation to detect the rectangle in the generated image.
        Step 3: Crop the original image to the detected bounding box.
        Step 4: Use RemoteSAM to segment the object in the cropped image and get OBB.

        Args:
            image: PIL Image in RGB format
            text_prompt: Text description of objects to detect
            num_inference_steps: Number of inference steps for Qwen (default: 50)
            guidance_scale: Guidance scale for Qwen generation (default: 4.0)
            generator_seed: Optional random seed for Qwen generation
            rectangle_prompt: Text prompt to use for detecting the rectangle in SAM3
                             (default: "bright red rectangle")
            rewrite_prompt: Whether to rewrite the prompt using Qwen3-VL (default: True)
            crop_padding: Padding to add to the crop (default: 0)
            **kwargs: Additional arguments (not used)

        Returns:
            Tuple of (bboxes, scores) where:
            - bboxes: List of oriented bounding boxes, each as [x1, y1, x2, y2, x3, y3, x4, y4]
            - scores: List of confidence scores
        """
        # Step 0: Rewrite prompt using Qwen3-VL
        if rewrite_prompt:
            if "{prompt}" in REWRITE_PROMPT:
                final_prompt = REWRITE_PROMPT.format(prompt=text_prompt)
            else:
                final_prompt = f"{REWRITE_PROMPT}\nOriginal Prompt: {text_prompt}"

            # Generate refined prompt (can be slow, so careful)
            text_prompt = self.qwen3vl.generate(image, final_prompt)

        # Step 1: Generate image with Qwen that has a rectangle drawn around the object
        generated_image = self.qwen.generate(
            image=image,
            prompt=text_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator_seed=generator_seed,
        )

        # Step 2: Use SAM3 text-only segmentation to detect the rectangle
        rectangle_masks = self.sam3.segment_text_only(
            image=generated_image, text_prompt=rectangle_prompt
        )

        # Extract bounding boxes from the masks (ROI)
        roi_bboxes = []

        # Check if image sizes match (Qwen should maintain size, but verify)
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
                x1_scaled = int(x1 * scale_x)
                y1_scaled = int(y1 * scale_y)
                x2_scaled = int(x2 * scale_x)
                y2_scaled = int(y2 * scale_y)
                roi_bboxes.append([x1_scaled, y1_scaled, x2_scaled, y2_scaled])

        if not roi_bboxes:
            return [], []

        final_bboxes = []
        final_scores = []

        # Step 3 & 4: Crop and use RemoteSAM
        for roi in roi_bboxes:
            x1, y1, x2, y2 = roi

            # Add padding
            w, h = orig_size
            x1 = max(0, x1 - crop_padding)
            y1 = max(0, y1 - crop_padding)
            x2 = min(w, x2 + crop_padding)
            y2 = min(h, y2 + crop_padding)

            if x2 <= x1 or y2 <= y1:
                continue

            cropped_image = image.crop((x1, y1, x2, y2))

            # Use RemoteSAM on cropped image
            # Access internal model for referring_seg
            mask, prob = self.remotesam.remote_sam.referring_seg(
                image=cropped_image, sentence=text_prompt, return_prob=True
            )

            # Get OBB from mask
            # M2B returns [x1, y1, x2, y2, x3, y3, x4, y4, conf] for 'obb'
            obb_boxes = M2B(mask, prob, box_type="obb")

            for obb in obb_boxes:
                # Shift coordinates back to original image
                # obb is [x1, y1, ..., x4, y4, conf]
                shifted_obb = []
                for i in range(0, 8, 2):
                    shifted_obb.append(obb[i] + x1)
                    shifted_obb.append(obb[i + 1] + y1)

                final_bboxes.append(shifted_obb)
                final_scores.append(obb[8])

        return final_bboxes, final_scores

    def process_batch(
        self,
        images: List[Union[str, Image.Image, np.ndarray]],
        text_prompts: List[str],
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        generator_seed: Optional[int] = None,
        rectangle_prompt: str = "bright red rectangle",
        rewrite_prompt: bool = True,
        crop_padding: int = 0,
        **kwargs,
    ) -> List[List[Dict]]:
        """
        Process a batch of images using Qwen, SAM3, and RemoteSAM.

        Args:
            images: List of image inputs
            text_prompts: List of text descriptions
            num_inference_steps: Steps for Qwen
            guidance_scale: Guidance scale for Qwen
            generator_seed: Seed for Qwen
            rectangle_prompt: Prompt for detecting the rectangle
            rewrite_prompt: Whether to rewrite the prompt using Qwen3-VL
            crop_padding: Padding for crops
            **kwargs: Additional arguments

        Returns:
            List of lists of result dictionaries.
        """
        if not self._models_loaded:
            self.load_models()

        if len(images) != len(text_prompts):
            raise ValueError("Number of images and text prompts must match.")

        # Convert all images to PIL
        pil_images = [load_image(img) for img in images]

        # Step 0: Batch rewrite prompts
        if rewrite_prompt:
            rewriting_prompts = []
            for p in text_prompts:
                if "{prompt}" in REWRITE_PROMPT:
                    rewriting_prompts.append(REWRITE_PROMPT.format(prompt=p))
                else:
                    rewriting_prompts.append(f"{REWRITE_PROMPT}\nOriginal Prompt: {p}")

            text_prompts = self.qwen3vl.generate(pil_images, rewriting_prompts)
            if isinstance(text_prompts, str):
                text_prompts = [text_prompts]

        # Step 1: Generate images with Qwen
        generated_images = []
        for pil_image, text_prompt in zip(pil_images, text_prompts):
            generated_image = self.qwen.generate(
                image=pil_image,
                prompt=text_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator_seed=generator_seed,
            )
            generated_images.append(generated_image)

        if not isinstance(generated_images, list):
            generated_images = [generated_images]

        results_batch = []

        # Step 2-4: Process each image
        for pil_image, generated_image, prompt in zip(
            pil_images, generated_images, text_prompts
        ):
            # SAM3 detect rectangle
            rectangle_masks = self.sam3.segment_text_only(
                image=generated_image, text_prompt=rectangle_prompt
            )

            roi_bboxes = []
            orig_size = pil_image.size
            gen_size = generated_image.size
            scale_x = orig_size[0] / gen_size[0] if gen_size[0] > 0 else 1.0
            scale_y = orig_size[1] / gen_size[1] if gen_size[1] > 0 else 1.0

            for mask in rectangle_masks:
                mask_bboxes = mask_to_bbox(mask)
                for bbox in mask_bboxes:
                    x1, y1, x2, y2 = bbox
                    x1_scaled = int(x1 * scale_x)
                    y1_scaled = int(y1 * scale_y)
                    x2_scaled = int(x2 * scale_x)
                    y2_scaled = int(y2 * scale_y)
                    roi_bboxes.append([x1_scaled, y1_scaled, x2_scaled, y2_scaled])

            if not roi_bboxes:
                results_batch.append([])
                continue

            image_results = []

            for roi in roi_bboxes:
                x1, y1, x2, y2 = roi

                w, h = orig_size
                x1 = max(0, x1 - crop_padding)
                y1 = max(0, y1 - crop_padding)
                x2 = min(w, x2 + crop_padding)
                y2 = min(h, y2 + crop_padding)

                if x2 <= x1 or y2 <= y1:
                    continue

                cropped_image = pil_image.crop((x1, y1, x2, y2))

                masks, probs = self.remotesam.remote_sam.referring_seg_batch(
                    images=[cropped_image], sentences=[prompt], return_prob=True
                )
                mask = masks[0]
                prob = probs[0]

                obb_boxes = M2B(mask, prob, box_type="obb")

                for obb in obb_boxes:
                    # obb: [x1, y1, ..., x4, y4, conf]
                    shifted_points = []
                    for i in range(0, 8, 2):
                        shifted_points.append([obb[i] + x1, obb[i + 1] + y1])

                    conf = obb[8]

                    bbox5 = corners_to_obb5(shifted_points)
                    print(bbox5)

                    # Create result dict
                    res = {
                        "initial_bbox": [x1, y1, x2, y2],
                        "oriented_bbox": bbox5,
                        "score": conf,
                        "mask": None,  # We could map the mask back if needed
                        "generated_image": generated_image,
                    }

                    # Map mask back (optional, but good for visualization)
                    # This is a bit heavy as we need to create a full size mask
                    full_mask = np.zeros((orig_size[1], orig_size[0]), dtype=np.uint8)
                    # mask is numpy array
                    h_crop, w_crop = mask.shape
                    # Ensure dimensions match (RemoteSAM might resize, but referring_seg interpolates back to input size)
                    # Input size here is cropped_image.size which is (x2-x1, y2-y1)

                    # Paste mask into full mask
                    # Note: mask from RemoteSAM is 0 or 1 (or 255?)
                    # referring_seg returns np.uint8

                    y_end = min(y1 + h_crop, orig_size[1])
                    x_end = min(x1 + w_crop, orig_size[0])

                    full_mask[y1:y_end, x1:x_end] = mask[: (y_end - y1), : (x_end - x1)]
                    res["mask"] = full_mask

                    image_results.append(res)

            for res in image_results:
                res["generated_image"] = generated_image

            results_batch.append(image_results)

        return results_batch
