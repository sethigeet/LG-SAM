from typing import List, Optional, Union, overload

import torch
from peft import PeftModel
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
)

FINE_TUNED_CHECKPOINT_DIR = "checkpoints/qwen3vl_lora_finetune/checkpoint-167"


class Qwen3VL8B:
    """Generic wrapper for Qwen3-VL-8B model."""

    def __init__(
        self,
        device: Optional[Union[torch.device, str]] = None,
        #model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        model_id: str = "/home/eesel/panav.shah/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        load_finetuned: bool = False,
    ):
        """
        Initialize Qwen3-VL-8B.

        Args:
            device: Device to run on ('cuda', 'cpu', or None for auto-detection)
            model_id: Hugging Face model ID
        """
        self.device = (
            device
            if device
            else (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        )
        self.model_id = model_id
        self.load_finetuned = load_finetuned
        self._loaded = False

    def load(self):
        """Load the Qwen3-VL model."""
        if self._loaded:
            return

        print(f"Loading {self.model_id}...")

        # Try to import the specific class, otherwise use AutoModel
        try:
            from transformers import Qwen3VLForConditionalGeneration

            model_class = Qwen3VLForConditionalGeneration
        except ImportError:
            model_class = AutoModelForCausalLM

        self.base_model = model_class.from_pretrained(
            self.model_id,
            device_map=self.device,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )

        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self.processor.tokenizer.padding_side = "left"

        if self.load_finetuned:
            self.model = PeftModel.from_pretrained(
                self.base_model, FINE_TUNED_CHECKPOINT_DIR
            )
        else:
            self.model = self.base_model

        self._loaded = True
        print(f"{self.model_id} loaded on {self.device}")

    @overload
    def generate(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 256,
    ) -> str: ...
    @overload
    def generate(
        self,
        image: List[Image.Image],
        prompt: List[str],
        max_new_tokens: int = 256,
    ) -> List[str]: ...

    def generate(
        self,
        image: Union[Image.Image, List[Image.Image]],
        prompt: Union[str, List[str]],
        max_new_tokens: int = 256,
    ) -> Union[str, List[str]]:
        """
        Generate text based on image and prompt using Qwen3-VL.

        Args:
            image: Input PIL Image or list of PIL Images
            prompt: Text prompt or list of prompts
            max_new_tokens: Maximum number of new tokens to generate

        Returns:
            Generated text(s)
        """
        if not self._loaded:
            self.load()

        # Handle batch
        is_batch = isinstance(image, list)
        images = image if is_batch else [image]
        prompts = prompt if isinstance(prompt, list) else [prompt]

        # Broadcast prompts if necessary
        if len(images) != len(prompts) and len(prompts) != 1:
            if len(prompts) == 1:
                prompts = prompts * len(images)
            else:
                raise ValueError("Number of images and prompts must match.")
        elif len(images) != len(prompts) and len(images) == 1:
            images = images * len(prompts)

        # Prepare batch messages
        batch_messages = []
        for img, p in zip(images, prompts):
            batch_messages.append(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": p},
                        ],
                    }
                ]
            )

        # Prepare inputs
        inputs = self.processor.apply_chat_template(
            batch_messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
        ).to(self.model.device)

        # Generate
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )

        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_texts = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        if is_batch or (isinstance(prompt, list) and len(prompt) > 1):
            return output_texts
        return output_texts[0]
