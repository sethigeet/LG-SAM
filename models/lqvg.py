"""LQVG model definition."""

from typing import Optional, Union
from argparse import Namespace

import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont

from models.lqvg_models import build_model

CHECKPOINT = "/home/panav/coding_stuff/InterIIT/LQVG/checkpoints/checkpoint.pth"

# Color list for visualization
color_list = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0)
]


def get_default_args(device='cuda'):
    """Create default args object for LQVG model."""
    args = Namespace()
    
    # Model parameters
    args.binary = True  # Binary classification for referring segmentation
    args.dataset_file = 'rsvg'
    args.device = device
    
    # Backbone
    args.backbone = 'resnet50'
    args.backbone_pretrained = None
    args.use_checkpoint = False
    args.dilation = False
    args.position_embedding = 'sine'
    args.num_feature_levels = 4
    
    # Transformer
    args.enc_layers = 4
    args.dec_layers = 4
    args.dim_feedforward = 2048
    args.hidden_dim = 256
    args.dropout = 0.1
    args.nheads = 8
    args.num_frames = 1  # Single image inference
    args.num_queries = 10  # Match checkpoint (was 5, changed to 10)
    args.dec_n_points = 4
    args.enc_n_points = 4
    args.pre_norm = False
    args.freeze_text_encoder = False
    
    # Segmentation
    args.masks = False  # We only need bounding boxes
    args.mask_dim = 256
    args.controller_layers = 3
    args.dynamic_mask_channels = 8
    args.rel_coord = True
    
    # Loss (not used during inference but required by build)
    args.aux_loss = True
    args.set_cost_class = 2
    args.set_cost_bbox = 5
    args.set_cost_giou = 2
    args.cls_loss_coef = 2
    args.bbox_loss_coef = 5
    args.giou_loss_coef = 2
    args.mask_loss_coef = 2
    args.dice_loss_coef = 5
    args.eos_coef = 0.1
    args.focal_alpha = 0.25
    
    # Model architecture
    args.with_box_refine = False
    args.two_stage = False
    
    # Inference parameters
    args.imsize = 640
    args.threshold = 0.5
    
    # Other parameters
    args.lr_backbone = 0.0  # Not training, so set to 0
    
    return args


class LQVGSegmenter:
    def __init__(self, device: Optional[torch.device | str] = None):
        """Initialize the LQVG segmenter model.

        Args:
            device (Optional[torch.device | str]): Device to load the model onto.
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False
    
    def load(self):
        """Load the LQVG model checkpoint."""
        # Create args object with default parameters
        args = get_default_args(device=self.device)
        
        self.model, _, _ = build_model(args)
        self.model.to(self.device)
        checkpoint = torch.load(CHECKPOINT, map_location=self.device)
        self.model.load_state_dict(checkpoint["model"], strict=False)
        self.model.eval()
        self._loaded = True
        
        # Store args for later use
        self.args = args
        
    def preprocess_image(self, image, target_size=640):
        """
        Preprocess a single image for inference
        """
        img = image.convert("RGB")
        w, h = img.size
        
        # Calculate scaling and padding
        scale = target_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        
        img_resized = img.resize((new_w, new_h), Image.BILINEAR)
        
        # Padding
        dw = (target_size - new_w) // 2
        dh = (target_size - new_h) // 2
        
        # Create padded image
        padded_img = Image.new('RGB', (target_size, target_size), (0, 0, 0))
        padded_img.paste(img_resized, (dw, dh))
        
        # Convert to tensor and normalize
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        img_tensor = transform(padded_img)
        # Return new_w, new_h as well for correct rescaling
        return img_tensor, img, scale, dw, dh, new_w, new_h
    
    def box_cxcywh_to_xyxy(self, x):
        x_c, y_c, w, h = x.unbind(0)
        b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
            (x_c + 0.5 * w), (y_c + 0.5 * h)]
        return torch.stack(b, dim=0)
    
    def rescale_bboxes(self, out_bbox, size):
        img_w, img_h = size
        b = self.box_cxcywh_to_xyxy(out_bbox)
        b = b.cpu() * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
        return b
        
    def inference_single_image(self, model, image, text_prompt, args, output_path=None):
        """
        Run inference on a single image with a text prompt
        Returns: bounding box coordinates [x1, y1, x2, y2]
        """
        device = args.device
        model.eval()
        
        print(f"\n{'='*60}")
        print(f"Starting inference on single image")
        print(f"Image path: {image}")
        print(f"Text prompt: {text_prompt}")
        print(f"Device: {device}")
        print(f"{'='*60}\n")
        
        # Preprocess image
        print("Step 1: Preprocessing image...")
        img_tensor, original_img, ratio, dw, dh, new_w, new_h = self.preprocess_image(image, target_size=args.imsize)
        print(f"  - Original image size: {original_img.size}")
        print(f"  - Image tensor shape after preprocessing: {img_tensor.shape}")
        print(f"  - Resize ratio: {ratio:.4f}")
        print(f"  - Padding (dw, dh): ({dw}, {dh})")
        
        h_resize, w_resize = img_tensor.shape[-2:]
        
        # Add temporal dimension: [C, H, W] -> [T, C, H, W]
        # For single image, T=1
        img_tensor = img_tensor.unsqueeze(0)  # [1, C, H, W] = [T, C, H, W]
        print(f"  - Image tensor shape for model (T, C, H, W): {img_tensor.shape}")
        
        img_tensor = img_tensor.to(device)
        captions = [text_prompt]
        
        print(f"\nStep 2: Preparing model inputs...")
        print(f"  - Caption: {captions}")
        
        size = torch.as_tensor([int(h_resize), int(w_resize)]).to(device)
        target = {"size": size}
        print(f"  - Target size: {size}")
        
        print(f"\nStep 3: Running model inference...")
        with torch.no_grad():
            # Pass as list for nested_tensor_from_videos_list
            outputs = model([img_tensor], captions, [target])
        
        print(f"  - Model output keys: {outputs.keys()}")
        print(f"  - pred_logits shape: {outputs['pred_logits'].shape}")
        print(f"  - pred_boxes shape: {outputs['pred_boxes'].shape}")
        
        print(f"\nStep 4: Selecting best prediction...")
        # Single level selection
        pred_logits = outputs["pred_logits"][0]
        pred_bbox = outputs["pred_boxes"][0]
        pred_score = pred_logits.sigmoid()  # [t, q, k]
        print(f"  - pred_score shape: {pred_score.shape}")
        
        pred_score = pred_score.squeeze(0)  # [q, k]
        print(f"  - pred_score after squeeze shape: {pred_score.shape}")
        
        max_score, _ = pred_score.max(-1)  # [q,]
        print(f"  - max_score per query: {max_score}")
        
        _, max_ind = max_score.max(-1)  # [1,] which query
        print(f"  - Selected query index: {max_ind}")
        print(f"  - Selected query score: {max_score[max_ind]:.4f}")
        
        pred_bbox = pred_bbox[0, max_ind]  # [xc,yc, w_b, h_b]
        print(f"  - Predicted bbox (normalized cxcywh): {pred_bbox}")
        
        print(f"\nStep 5: Converting bbox format and rescaling...")
        # Convert to xyxy format in resized image coordinates
        pred_bbox = self.rescale_bboxes(pred_bbox.detach(), (new_w, new_h)).numpy()
        print(f"  - Bbox in resized/padded image (xyxy): {pred_bbox}")
        
        # Get original image dimensions
        orig_w, orig_h = original_img.size
        print(f"  - Original image size: {orig_w}x{orig_h}")
        print(f"  - Resized image size: {new_w}x{new_h}")
        print(f"  - Padding: dw={dw}, dh={dh}")
        print(f"  - Scale ratio: {ratio}")
        
        # Remove padding offset (shift coordinates back)
        pred_bbox[0] = pred_bbox[0] - dw  # x1
        pred_bbox[1] = pred_bbox[1] - dh  # y1
        pred_bbox[2] = pred_bbox[2] - dw  # x2
        pred_bbox[3] = pred_bbox[3] - dh  # y2
        
        # Scale back to original image size
        # Since we scaled the original image by 'ratio' to fit in 640x640,
        # we need to divide by ratio to get back to original coordinates
        pred_bbox[0] = pred_bbox[0] / ratio  # x1
        pred_bbox[1] = pred_bbox[1] / ratio  # y1
        pred_bbox[2] = pred_bbox[2] / ratio  # x2
        pred_bbox[3] = pred_bbox[3] / ratio  # y2
        
        # Clip to image boundaries
        pred_bbox[0] = max(0, min(pred_bbox[0], orig_w))
        pred_bbox[1] = max(0, min(pred_bbox[1], orig_h))
        pred_bbox[2] = max(0, min(pred_bbox[2], orig_w))
        pred_bbox[3] = max(0, min(pred_bbox[3], orig_h))
        
        print(f"\n{'='*60}")
        print(f"FINAL RESULT:")
        print(f"Predicted bounding box (x1, y1, x2, y2): {pred_bbox}")
        print(f"  - Top-left corner: ({pred_bbox[0]:.2f}, {pred_bbox[1]:.2f})")
        print(f"  - Bottom-right corner: ({pred_bbox[2]:.2f}, {pred_bbox[3]:.2f})")
        print(f"  - Width: {pred_bbox[2] - pred_bbox[0]:.2f}")
        print(f"  - Height: {pred_bbox[3] - pred_bbox[1]:.2f}")
        print(f"{'='*60}\n")
        
        # Visualize if output path is provided
        if output_path:
            print(f"Step 6: Saving visualization...")
            draw = ImageDraw.Draw(original_img)
            xmin, ymin, xmax, ymax = pred_bbox.tolist()
            draw.rectangle(((xmin, ymin), (xmax, ymax)), outline=tuple(color_list[9]), width=3)
            
            # Add text
            try:
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
            except:
                font = ImageFont.load_default()
            draw.text((10, 10), text_prompt, fill=(255, 0, 0), font=font)
            
            # Save
            import os
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            original_img.save(output_path)
            print(f"  - Result saved to: {output_path}")
        
        return pred_bbox
    
    @torch.inference_mode()
    def get_bbox(
        self,
        image: Union[str, Image.Image] = None,
        image_path: Optional[str] = None,
        text_prompt: Optional[str] = None,
        args = None,
        output_path: Optional[str] = None,
    ):
        """Get bounding box for the given image and text prompt.
        
        Args:
            image: Either a path to image (str) or PIL Image object
            image_path: Alternative parameter name for image path (for backwards compatibility)
            text_prompt: Text description of the object to find
            args: Arguments object (uses self.args if not provided)
            output_path: Optional path to save visualization
            
        Returns:
            Bounding box coordinates [x1, y1, x2, y2]
        """
        # Handle both image and image_path parameters
        if image_path is not None:
            img_input = image_path
        elif image is not None:
            img_input = image
        else:
            raise ValueError("Either 'image' or 'image_path' must be provided")
        
        # Load image if it's a path
        if isinstance(img_input, str):
            img_obj = Image.open(img_input)
        else:
            img_obj = img_input
            
        # Use stored args if not provided
        if args is None:
            args = self.args
            
        bbox = self.inference_single_image(
            self.model,
            img_obj,
            text_prompt,
            args,
            output_path
        )
        
        return bbox
