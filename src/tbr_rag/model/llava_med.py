from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig


@dataclass(slots=True)
class LlavaMedRuntimeConfig:
    model_name_or_path: str
    processor_name_or_path: str | None = None
    tokenizer_name_or_path: str | None = None
    local_files_only: bool = True
    trust_remote_code: bool = True
    device_map: str = "auto"
    torch_dtype: str = "bfloat16"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    max_length: int = 2048


class LlavaMedInterface:
    """LLaVA-Med style wrapper with generation and training batch preparation."""

    def __init__(self, config: LlavaMedRuntimeConfig) -> None:
        self.config = config
        self.model = None
        self.tokenizer = None
        self.processor = None

    def load_base_model(self) -> "LlavaMedInterface":
        model_path = self.config.model_name_or_path
        if model_path == "":
            raise ValueError("`model_name_or_path` is empty. Set it before running training or evaluation.")

        quant_config = None
        if self.config.load_in_4bit or self.config.load_in_8bit:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=self.config.load_in_4bit,
                load_in_8bit=self.config.load_in_8bit,
            )
        dtype = getattr(torch, self.config.torch_dtype)

        model_cls = _resolve_llava_model_class()
        self.model = model_cls.from_pretrained(
            model_path,
            device_map=self.config.device_map,
            trust_remote_code=self.config.trust_remote_code,
            torch_dtype=dtype,
            quantization_config=quant_config,
            local_files_only=self.config.local_files_only,
        )

        processor_path = self.config.processor_name_or_path or model_path
        tokenizer_path = self.config.tokenizer_name_or_path or model_path
        self.processor = AutoProcessor.from_pretrained(
            processor_path,
            trust_remote_code=self.config.trust_remote_code,
            local_files_only=self.config.local_files_only,
        )
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                trust_remote_code=self.config.trust_remote_code,
                local_files_only=self.config.local_files_only,
            )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._configure_processor()
        return self

    def clone_as_reference(self) -> "LlavaMedInterface":
        ref = LlavaMedInterface(self.config)
        ref.load_base_model()
        return ref

    def attach_lora(self, lora_cfg: dict[str, Any]) -> "LlavaMedInterface":
        if self.model is None:
            raise RuntimeError("Base model must be loaded before attaching LoRA.")
        config = LoraConfig(
            r=int(lora_cfg["r"]),
            lora_alpha=int(lora_cfg["alpha"]),
            target_modules=lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
            lora_dropout=float(lora_cfg.get("dropout", 0.05)),
            bias=lora_cfg.get("bias", "none"),
            task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        )
        self.model = get_peft_model(self.model, config)
        return self

    def load_lora_checkpoint(self, adapter_path: str) -> "LlavaMedInterface":
        if self.model is None:
            raise RuntimeError("Base model must be loaded before loading LoRA checkpoint.")
        self.model = PeftModel.from_pretrained(self.model, adapter_path)
        return self

    def generate(
        self,
        image_path: str | None,
        prompt: str,
        generation_kwargs: dict[str, Any] | None = None,
    ) -> str:
        if self.model is None or self.processor is None:
            raise RuntimeError("Call load_base_model() before generation.")

        generation_kwargs = generation_kwargs or {}
        image = self._load_image(image_path) if image_path else None
        conversation = self.build_conversation(
            user_prompt=prompt,
            assistant_response=None,
            include_image=image is not None,
        )
        model_inputs, prompt_len = self.prepare_generation_inputs(
            conversations=[conversation],
            images=[image],
            max_length=int(generation_kwargs.get("max_length", self.config.max_length)),
        )

        self._set_padding_side("left")
        with torch.inference_mode():
            output_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=int(generation_kwargs.get("max_new_tokens", 256)),
                temperature=float(generation_kwargs.get("temperature", 0.2)),
                top_p=float(generation_kwargs.get("top_p", 0.9)),
                do_sample=bool(generation_kwargs.get("do_sample", True)),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated_only = output_ids[:, prompt_len:]
        return self.processor.batch_decode(generated_only, skip_special_tokens=True)[0].strip()

    def prepare_generation_inputs(
        self,
        conversations: list[list[dict[str, Any]]],
        images: list[Image.Image | None],
        max_length: int,
    ) -> tuple[dict[str, torch.Tensor], int]:
        prompt_texts = [self.apply_chat_template(conv, add_generation_prompt=True) for conv in conversations]
        batch = self._processor_call(prompt_texts, images, max_length=max_length, padding=True)
        prompt_len = int(batch["input_ids"].shape[1])
        return batch, prompt_len

    def prepare_supervised_batch(
        self,
        image_paths: list[str | None],
        prompts: list[str],
        responses: list[str],
        max_length: int,
    ) -> dict[str, torch.Tensor]:
        images = [self._load_image(path) if path else None for path in image_paths]
        prompt_convs = [
            self.build_conversation(prompt, None, image is not None)
            for prompt, image in zip(prompts, images)
        ]
        full_convs = [
            self.build_conversation(prompt, response, image is not None)
            for prompt, response, image in zip(prompts, responses, images)
        ]

        self._set_padding_side("right")
        prompt_texts = [self.apply_chat_template(conv, add_generation_prompt=True) for conv in prompt_convs]
        full_texts = [self.apply_chat_template(conv, add_generation_prompt=False) for conv in full_convs]

        prompt_inputs = self._processor_call(prompt_texts, images, max_length=max_length, padding=True)
        full_inputs = self._processor_call(full_texts, images, max_length=max_length, padding=True)

        labels = full_inputs["input_ids"].clone()
        labels[full_inputs["attention_mask"] == 0] = -100
        prompt_lengths = prompt_inputs["attention_mask"].sum(dim=1).tolist()
        for idx, prompt_len in enumerate(prompt_lengths):
            labels[idx, : int(prompt_len)] = -100

        batch = dict(full_inputs)
        batch["labels"] = labels
        return batch

    def build_conversation(
        self,
        user_prompt: str,
        assistant_response: str | None,
        include_image: bool,
    ) -> list[dict[str, Any]]:
        user_content: list[dict[str, Any]] = []
        if include_image:
            user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": user_prompt})
        conversation = [{"role": "user", "content": user_content}]
        if assistant_response is not None:
            conversation.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": assistant_response}],
                }
            )
        return conversation

    def apply_chat_template(self, conversation: list[dict[str, Any]], add_generation_prompt: bool) -> str:
        if hasattr(self.processor, "apply_chat_template"):
            return self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
            )

        user_text = next(
            item["text"] for item in conversation[0]["content"] if item["type"] == "text"
        )
        has_image = any(item["type"] == "image" for item in conversation[0]["content"])
        image_prefix = "<image>\n" if has_image else ""
        if add_generation_prompt:
            return f"USER: {image_prefix}{user_text} ASSISTANT:"
        assistant_text = conversation[1]["content"][0]["text"] if len(conversation) > 1 else ""
        return f"USER: {image_prefix}{user_text} ASSISTANT: {assistant_text}"

    def _processor_call(
        self,
        texts: list[str],
        images: list[Image.Image | None],
        max_length: int,
        padding: bool,
    ) -> dict[str, torch.Tensor]:
        if all(image is not None for image in images):
            encoded = self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=padding,
                truncation=True,
                max_length=max_length,
            )
        else:
            encoded = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=padding,
                truncation=True,
                max_length=max_length,
            )
        return {
            key: value.to(self.model.device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }

    def _configure_processor(self) -> None:
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = "right"
            if self.processor.tokenizer.pad_token is None and self.processor.tokenizer.eos_token is not None:
                self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token
        if not hasattr(self.processor, "patch_size") and hasattr(self.model.config, "vision_config"):
            self.processor.patch_size = getattr(self.model.config.vision_config, "patch_size", None)
        if not hasattr(self.processor, "vision_feature_select_strategy"):
            self.processor.vision_feature_select_strategy = getattr(
                self.model.config,
                "vision_feature_select_strategy",
                "default",
            )
        if not hasattr(self.processor, "num_additional_image_tokens"):
            self.processor.num_additional_image_tokens = 1

    def _set_padding_side(self, side: str) -> None:
        if hasattr(self.processor, "tokenizer") and self.processor.tokenizer is not None:
            self.processor.tokenizer.padding_side = side
        self.tokenizer.padding_side = side

    @staticmethod
    def _load_image(image_path: str | None) -> Image.Image | None:
        if image_path is None:
            return None
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return Image.open(path).convert("RGB")


def _resolve_llava_model_class():
    try:
        from transformers import LlavaForConditionalGeneration

        return LlavaForConditionalGeneration
    except Exception:
        return AutoModelForCausalLM
