import os
import json
import argparse
import ast
import re
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, Union, List

CHECKPOINT = "checkpoints/Falcon-Single-Instruction-Large"

class CoordinatesQuantizer:
    """Quantize and dequantize coordinates between pixel space and token space."""

    def __init__(self, mode: str = "floor", bins: tuple = (1000, 1000)):
        self.mode = mode
        self.bins = bins

    def dequantize(self, coordinates: torch.Tensor, size: tuple) -> torch.Tensor:
        """Dequantize coordinates from bin space to pixel space."""
        bins_w, bins_h = self.bins
        size_w, size_h = size
        size_per_bin_w = size_w / bins_w
        size_per_bin_h = size_h / bins_h

        x, y = coordinates.split(1, dim=-1)
        dequantized_x = (x + 0.5) * size_per_bin_w
        dequantized_y = (y + 0.5) * size_per_bin_h

        return torch.cat((dequantized_x, dequantized_y), dim=-1)

class FalconModelWrapper:
    """Wrapper for Falcon model to handle visual grounding tasks."""

    def __init__(self, model_name: str = CHECKPOINT, device: Optional[torch.device | str] = None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    def extract_hbb_bboxes(self, text: str) -> list:
        """
        Extract horizontal bounding boxes (4 points) from generated text.
        Only matches exactly 4 consecutive coordinate tokens, not 8.
        """
        # First remove any 8-point sequences to avoid partial matches
        text_cleaned = re.sub(r"<\d+><\d+><\d+><\d+><\d+><\d+><\d+><\d+>", "", text)
        pattern = r"<(\d+)><(\d+)><(\d+)><(\d+)>"
        matches = re.findall(pattern, text_cleaned)
        return [list(map(int, match)) for match in matches]

    def extract_obb_bboxes(self, text: str) -> list:
        """
        Extract oriented bounding boxes (8 points) from generated text.
        Matches exactly 8 consecutive coordinate tokens.
        """
        pattern = r"<(\d+)><(\d+)><(\d+)><(\d+)><(\d+)><(\d+)><(\d+)><(\d+)>"
        matches = re.findall(pattern, text)
        return [list(map(int, match)) for match in matches]

    def hbb_to_corners(self, bbox: list, image_size: tuple, quantizer: CoordinatesQuantizer) -> list:
        """
        Convert HBB [x1, y1, x2, y2] to 8-point corner format.
        Returns: [x1, y1, x2, y1, x2, y2, x1, y2] (clockwise from top-left)
        """
        x1, y1, x2, y2 = bbox
        # Dequantize the coordinates
        coords = np.array([[x1, y1], [x2, y2]])
        dequantized = quantizer.dequantize(
            torch.tensor(coords), size=image_size
        ).numpy()
        
        dx1, dy1 = dequantized[0]
        dx2, dy2 = dequantized[1]
        
        # Convert to 8-point format (clockwise from top-left) as integers
        return [
            int(round(dx1)), int(round(dy1)),  # top-left
            int(round(dx2)), int(round(dy1)),  # top-right
            int(round(dx2)), int(round(dy2)),  # bottom-right
            int(round(dx1)), int(round(dy2))   # bottom-left
        ]

    def obb_to_corners(self, bbox: list, image_size: tuple, quantizer: CoordinatesQuantizer) -> list:
        """
        Convert OBB 8-point quantized to pixel coordinates.
        """
        coords = np.array(bbox).reshape(4, 2)
        dequantized = quantizer.dequantize(
            torch.tensor(coords), size=image_size
        ).reshape(-1).tolist()
        return [int(round(x)) for x in dequantized]

    def clean_output(self, text: str) -> str:
        """Clean special tokens from output."""
        return text.replace('</s>', '').replace('<s>', '').replace('<pad>', '').replace('</pad>', '').strip()




    def infer(self, image: Image.Image, prompt: str, coordinates_quantizer: CoordinatesQuantizer) -> torch.Tensor:
        """Run inference on a single image with the given prompt."""
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float32)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids = inputs["input_ids"],
                pixel_values = inputs["pixel_values"],
                max_new_tokens = 1024,
                num_beams=3,
                do_sample=False,
            )
        raw_output = self.processor.batch_decode(outputs, skip_special_tokens=False)[0]
        
        bounding_boxes = []
        
        image_size = (image.width, image.height)
        
        obb_boxes = self.extract_obb_bboxes(raw_output)
        if obb_boxes:
            for i, bbox in enumerate(obb_boxes):
                corners = self.obb_to_corners(bbox, image_size, coordinates_quantizer)
                bounding_boxes.append(corners)
        else:
            # Fall back to HBB (4-point) boxes and convert to 8-point
            hbb_boxes = self.extract_hbb_bboxes(raw_output)
            if hbb_boxes:
                for i, bbox in enumerate(hbb_boxes):
                    corners = self.hbb_to_corners(bbox, image_size, coordinates_quantizer)
                    bounding_boxes.append(corners)
            else:
                print("No bounding boxes found in output")
                
        return bounding_boxes
        

    def _extract_coordinates(self, text: str) -> torch.Tensor:
        """Extract coordinate tokens from the model's output text."""
        pattern = r"\[(\d+),\s*(\d+)\]"
        matches = re.findall(pattern, text)
        if not matches:
            return torch.empty((0, 2), dtype=torch.float32).to(self.device)
        coords = torch.tensor([[int(x), int(y)] for x, y in matches], dtype=torch.float32).to(self.device)
        return coords