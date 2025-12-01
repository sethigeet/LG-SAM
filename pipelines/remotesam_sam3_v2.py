from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from models.remotesam import RemoteSAM
from models.sam3 import SAM3Segmenter
from pipelines.base import BasePipeline
from utils.image import load_image
from sklearn.cluster import DBSCAN
import cv2
from shapely.geometry import Point
from shapely.geometry import Polygon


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
        pixel_threshold: int = 50,
        dbscan_eps: float = 20.0,
        dbscan_min_samples: int = 5,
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

        masks, probs = self.detector.detect_batch_referring_seg(
            images=pil_images,
            text_prompts=text_prompts
        )
        
        def get_original_coordinate(h, w, flat_idx):
            y = flat_idx // w
            x = flat_idx % w
            return x, y
        
        results = []
        for idx, (img, mask, prob) in enumerate(
            zip(pil_images, masks, probs)
        ):
            print("prob shape:", prob.shape)
            h, w = prob.shape
            flat_prob = prob.flatten()
            
            # thresholding
            i = 0
            coordinates = []
            while len(coordinates) < pixel_threshold:
                num_points = 0.99 * 0.9**i
                top_indices = np.where(flat_prob >= num_points)[0]
                top_values = flat_prob[top_indices]
                coordinates = [get_original_coordinate(h, w, idx) for idx in top_indices]
                i += 1

            clustering = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples).fit(coordinates)
            
            unique, counts = np.unique(clustering.labels_, return_counts=True)
            
            cluster_coords = {}
            for label, coord in zip(clustering.labels_, coordinates):
                if label == -1:
                    continue
                if label not in cluster_coords:
                    cluster_coords[label] = []
                cluster_coords[label].append([int(coord[0]), int(coord[1])])  
            
            cluster_avg_probs = {}
            for label, coords in cluster_coords.items():
                probs = [prob[y, x] for (x, y) in coords]
                cluster_avg_probs[label] = np.mean(probs)
                
            num_clusters = len(cluster_coords)
            
            
            image_boxes = []
            
            for cluster_idx in range(num_clusters):
                cluster_coords_idx = cluster_coords[cluster_idx]
                labels = [1] * len(cluster_coords_idx)
                
                masks, confidence_maps = self.sam3.segment_text_geometric(
                    image=img,
                    text_prompt=text_prompts[idx], # change this later
                    points=cluster_coords_idx,
                    labels=labels,
                )
                
                final_mask = torch.max(masks, axis=0).values
                final_mask_logits = torch.max(confidence_maps, axis=0).values
                
                final_mask_cpu = final_mask.cpu().numpy().reshape(h, w)
                final_mask_logits_cpu = final_mask_logits.cpu().numpy().reshape(h, w)
                
                mask_binary = (final_mask_cpu > 0.5).astype(np.uint8)
                probs_normalized = 1 / (1 + np.exp(-final_mask_logits_cpu))
                
                boxes = self.detector.utils.M2B(
                    mask_binary, probs_normalized, box_type='obb'
                )
                
                max_ctr = 0
                best_mask_idx = -1
                if len(boxes) == 0:
                    print(f"No boxes found for cluster {cluster_idx} in image {idx}")
                for j, box in enumerate(boxes):
                    ctr = 0
                    x1, y1, x2, y2, x3, y3, x4, y4, conf = box
                    for coordinate in cluster_coords:
                        x, y = coordinate
                        poly = Polygon([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])
                        point = Point(x, y)
                        if poly.contains(point):
                            ctr += 1
                    if ctr > max_ctr:
                        max_ctr = ctr
                        best_max_idx = j
                x1, y1, x2, y2, x3, y3, x4, y4, conf = boxes[best_max_idx]
            
                image_boxes.append([
                    float(x1), float(y1), float(x2), float(y2),
                    float(x3), float(y3), float(x4), float(y4),
                ])
            results.append({
                "initial_bbox": image_boxes,
                "mask": final_mask_cpu,
                "oriented_bbox": image_boxes,
                "score": float(conf),
            })
        return results
            
                    
                    

                    
                
                
                
                
            
        
