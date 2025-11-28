"""FLUX.2-dev image generator using diffusers."""

from typing import Optional, Union

import torch
from diffusers import Flux2Pipeline
from PIL import Image


class Flux2Generator:
    """Wrapper for FLUX.2-dev image generation model."""

    def __init__(self, device: Optional[Union[torch.device, str]] = None):
        """
        Initialize FLUX.2-dev generator.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
        """
        self.device = (
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self._loaded = False

    def load(self):
        """Load the FLUX.2-dev model."""
        if self._loaded:
            return

        print("Loading FLUX.2-dev model...")
        repo_id = "black-forest-labs/FLUX.2-dev"

        # Initialize pipeline with bfloat16 for H100
        self.pipe = Flux2Pipeline.from_pretrained(repo_id, dtype=torch.bfloat16)

        # Enable CPU offload for memory management (needed even for H100)
        # This ensures text-encoder, transformer, and VAE are offloaded appropriately
        self.pipe.enable_model_cpu_offload()

        self._loaded = True
        print(f"FLUX.2-dev model loaded on {self.device}")

    def generate(
        self,
        image: Image.Image,
        prompt: str,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        generator_seed: Optional[int] = None,
    ) -> Image.Image:
        """
        Generate an image with a rectangle drawn around the object described in the prompt.

        Args:
            image: Input PIL Image in RGB format
            prompt: Text description of the object to draw a rectangle around
            num_inference_steps: Number of inference steps (default: 50)
            guidance_scale: Guidance scale for generation (default: 4.0)
            generator_seed: Optional random seed for reproducibility

        Returns:
            Generated PIL Image with rectangle drawn around the object
        """
        if not self._loaded:
            self.load()

        # Augment the prompt to ask FLUX2 to draw a rectangle around the object
        augmented_prompt = (
            f"Draw a bright red rectangle around the object described below: {prompt}."
        )

        # Create generator with seed if provided
        if generator_seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(generator_seed)
        else:
            generator = torch.Generator(device=self.device)

        # Generate image using image-to-image (inpainting/editing) mode
        # FLUX2Pipeline supports multi-image input, so we pass the image as a list
        generated_images = self.pipe(
            prompt=augmented_prompt,
            image=[image],
            generator=generator,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        ).images

        # Return the first generated image
        return generated_images[0]
