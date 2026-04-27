"""
Inference module — run a single query against the fine-tuned model.
Used by the Gradio app and for quick manual testing.
"""

import torch
import logging
from pathlib import Path
from typing import Optional

from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from peft import PeftModel

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a biomedical expert. Answer the medical question based on your knowledge. "
    "Respond with 'yes', 'no', or 'maybe', followed by a concise explanation."
)


class ModelInference:
    """
    Wrapper for fine-tuned model inference.
    Supports both merged model and LoRA adapter loading.
    """

    def __init__(self, model_path: str, adapter_path: Optional[str] = None):
        logger.info(f"Loading model from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

        if adapter_path:
            logger.info(f"Loading LoRA adapter from {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()
        self.device = next(self.model.parameters()).device
        logger.info(f"Model loaded on device: {self.device}")

    def format_prompt(self, question: str, context: str = "") -> str:
        instruction = f"{question}\n\nContext: {context[:600]}" if context else question
        return (
            f"<s>[INST] <<SYS>>\n{SYSTEM_PROMPT}\n<</SYS>>\n\n"
            f"{instruction} [/INST]"
        )

    @torch.inference_mode()
    def generate(
        self,
        question: str,
        context: str = "",
        max_new_tokens: int = 200,
        temperature: float = 0.1,
        do_sample: bool = False,
    ) -> str:
        prompt = self.format_prompt(question, context)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def batch_generate(self, questions: list[str], **kwargs) -> list[str]:
        return [self.generate(q, **kwargs) for q in questions]
