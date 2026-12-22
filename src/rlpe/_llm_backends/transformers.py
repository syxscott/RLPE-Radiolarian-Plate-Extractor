"""Transformers Gemma backend adapter."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from . import _compat
from .protocol import BaseLLMBackend

logger = logging.getLogger("rlpe.llm_backends")


@dataclass(slots=True)
class TransformersGemmaBackend(BaseLLMBackend):
    model: Any
    processor: Any
    tokenizer: Any
    is_multimodal: bool
    backend_name: str = "transformers"
    max_new_tokens: int = 220
    temperature: float = (
        0.0  # 2026-10-24: deterministic-by-default (see SemanticEngine llm_temperature)
    )
    top_p: float = 0.9

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        import torch

        try:
            with torch.inference_mode():
                if self.is_multimodal and panel_image is not None:
                    messages = [
                        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": panel_image},
                                {"type": "text", "text": user_prompt},
                            ],
                        },
                    ]
                    inputs = self.processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
                    output = self.model.generate(
                        **inputs,
                        max_new_tokens=self.max_new_tokens,
                        # 2026-10-25 (round-6 P1): greedy decode when
                        # temperature is 0 — transformers >= 4.45 raises
                        # for do_sample=True with a non-positive
                        # temperature, which the except below swallowed
                        # into fallback_used (silent full-run degrade).
                        do_sample=self.temperature > 0,
                        temperature=self.temperature,
                        top_p=self.top_p,
                    )
                    generated = output[:, inputs["input_ids"].shape[-1] :]
                    text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
                else:
                    full_prompt = system_prompt + "\n\n" + user_prompt
                    tokens = self.tokenizer(
                        full_prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=4096,
                    ).to(self.model.device)
                    output = self.model.generate(
                        **tokens,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=self.temperature > 0,
                        temperature=self.temperature,
                        top_p=self.top_p,
                    )
                    gen = output[0][tokens["input_ids"].shape[-1] :]
                    text = self.tokenizer.decode(gen, skip_special_tokens=True)
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            return parsed
        except Exception as exc:
            # Log at error level so operators can distinguish hardware failures
            # (CUDA OOM, model crash) from semantic parse failures.  Without
            # this log, a CUDA OOM surfaces only as ``fallback_used=True`` with
            # no other trace — making debugging very difficult.
            logger.error(
                "TransformersGemmaBackend inference failed (fallback_used=True): %s: %s",
                type(exc).__name__,
                _compat.redact_api_keys(str(exc)),
            )
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"Transformers inference error: {type(exc).__name__}",
                "fallback_used": True,
                # M11b: redact API keys that may appear in exception text.
                "error": _compat.redact_api_keys(str(exc)),
            }

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        # 文本关系抽取可以复用 panel 推理逻辑（不传图像）。
        return self.infer_panel(None, "", [], system_prompt, user_prompt)
