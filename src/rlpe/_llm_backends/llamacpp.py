"""llama.cpp server backend adapter."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import requests

from . import _compat
from .errors import LLMAuthenticationError, LLMNotFoundError, LLMRateLimitError
from .images import _encode_image_base64
from .json_tools import _last_balanced_json_object
from .protocol import BaseLLMBackend

logger = logging.getLogger("rlpe.llm_backends")


@dataclass(slots=True)
class LlamaCppLLMBackend(BaseLLMBackend):
    """llama.cpp server backend.

    Prefer OpenAI-compatible /v1/chat/completions, and fallback to /completion.
    The default local server address in this project is http://127.0.0.1:8080.
    """

    host: str = "http://127.0.0.1:8080"
    model: str | None = None
    timeout_sec: int = 120
    max_tokens: int = 2048
    enable_thinking: bool = False
    reasoning_effort: str | None = None
    temperature: float = (
        0.0  # 2026-10-24: deterministic-by-default (see SemanticEngine llm_temperature)
    )
    top_p: float = 0.9
    backend_name: str = "llamacpp"

    def __post_init__(self) -> None:
        # SSRF guard — see ``_validate_llm_host`` for the policy.
        self.host = _compat.validate_llm_host(self.host)

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
        extra_image: Any = None,
    ) -> dict[str, Any]:
        """Run the llama.cpp backend on a vision request.

        Parameters
        ----------
        panel_image : PIL.Image.Image | None
            Primary image (e.g. SEM plate). ``None`` means text-only.
        caption_text : str
            Optional caption text (unused by llama.cpp but kept for
            backend signature parity with ``AnthropicCompatBackend``).
        ocr_labels : list[str]
            Optional OCR-detected panel labels (also kept for parity).
        system_prompt : str
            System prompt.
        user_prompt : str
            User prompt.
        extra_image : PIL.Image.Image | None, default ``None``
            Audit M-14: optional SECOND image. llama.cpp's
            ``/v1/chat/completions`` endpoint accepts only ONE image
            per request (OpenAI-compatible single-image contract), so
            we cannot pass both. We therefore inject a clear prompt
            note that the second image is NOT used by this backend and
            the caller must rely on the strat-column caption text. The
            primary image is still passed to the multimodal endpoint
            so the model sees at least ONE image.
        """
        try:
            text, multimodal_degraded = self._chat_completion(
                panel_image, system_prompt, user_prompt, extra_image=extra_image
            )
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            # Audit M7: propagate the multimodal-degraded flag so the
            # caller knows the model only saw text, not the image.
            # This is critical for radiolarian species ID: if the
            # multimodal path failed and we degraded to text-only,
            # the model's confidence is necessarily lower and the
            # caller may want to mark the result as "vision-fallback".
            parsed["multimodal_degraded"] = multimodal_degraded
            # Audit M-14: flag when a second image was supplied but
            # could not be forwarded (single-image backend) so the
            # caller knows the strat column visual signal is missing.
            if extra_image is not None:
                parsed["extra_image_unsupported"] = True
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"llama.cpp inference error: {type(exc).__name__}",
                "fallback_used": True,
                # M11b: redact API keys that may appear in exception text.
                "error": _compat.redact_api_keys(str(exc)),
            }

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        try:
            text, _ = self._chat_completion(None, system_prompt, user_prompt)
            parsed = _compat.parse_json_from_text(text)
            parsed["raw_text"] = text
            parsed["fallback_used"] = False
            # text-only call — multimodal was never attempted.
            parsed["multimodal_degraded"] = False
            return parsed
        except Exception as exc:
            return {
                "label": None,
                "species": None,
                "confidence": 0.0,
                "reasoning": f"llama.cpp text inference error: {type(exc).__name__}",
                "fallback_used": True,
                # M11b: redact API keys that may appear in exception text.
                "error": _compat.redact_api_keys(str(exc)),
            }

    def _chat_completion(
        self,
        panel_image,
        system_prompt: str,
        user_prompt: str,
        extra_image: Any = None,
    ) -> tuple[str, bool]:
        """Return ``(text, multimodal_degraded)``.

        Audit M7: ``multimodal_degraded`` is True when the multimodal
        path failed and we degraded to text-only via the
        ``/completion`` endpoint. False in every other case (text-only
        call, successful multimodal call, fallback when no image was
        provided). The caller can use this to flag the result so
        downstream code knows the model only saw text.

        Audit B-4: only TRANSIENT errors (5xx, connection failures,
        schema mismatches) are allowed to fall back to the text-only
        ``/completion`` endpoint. NON-TRANSIENT 4xx errors (401/403
        auth, 402 quota, 404 wrong model, 413 payload too large, etc.)
        are RE-RAISED so the caller sees the real failure instead of
        silently swapping to a degraded path. Silently degrading on
        auth failure hides a misconfigured API key for the lifetime of
        the session.

        Audit M-14: when ``extra_image`` is provided, llama.cpp's
        single-image multimodal contract means we cannot send BOTH
        images. We inject a clear note in the user prompt that the
        second image is not used by this backend — the caller is then
        responsible for relying on the strat-column caption text.
        """
        # Audit M-14: if a secondary image is supplied, inject a clear
        # note into the user prompt so the model knows the strat
        # column image is NOT being forwarded. We do this BEFORE the
        # text-only short-circuit because text-only callers also
        # benefit from the explicit note (so the model's response can
        # mention it in ``reasoning`` for downstream observability).
        if (
            extra_image is not None
            and "strat column image not used by this backend" not in user_prompt
        ):
            user_prompt = (
                "[Note: strat column image not used by this backend — caption-only path]\n\n"
                + user_prompt
            )

        # Text-only calls never attempt the multimodal path.
        if panel_image is None:
            prompt = self._build_text_prompt(system_prompt, user_prompt)
            completion_payload = {
                "prompt": prompt,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "n_predict": self.max_tokens,
                "stream": False,
            }
            if self.model:
                completion_payload["model"] = self.model
            resp = requests.post(
                self.host.rstrip("/") + "/completion",
                json=completion_payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            raw = str(data.get("content") or data.get("response") or "")
            return self._clean_response_text(raw), False
        # 1) 优先尝试 OpenAI-compatible chat/completions
        template_kwargs = {"enable_thinking": self.enable_thinking}
        if self.reasoning_effort:
            template_kwargs["reasoning_effort"] = self.reasoning_effort
        payload = {
            "model": self.model or "default",
            "messages": [
                self._system_message(system_prompt),
                self._user_message(user_prompt, panel_image),
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": template_kwargs,
            "stream": False,
        }
        url = self.host.rstrip("/") + "/v1/chat/completions"
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            return self._clean_response_text(self._extract_chat_text(data)), False
        except Exception as exc:
            # Audit B-4: NON-TRANSIENT 4xx errors (401/403 auth,
            # 402 quota, 404 wrong model, 413 payload too large, etc.)
            # are NOT a sign of "multimodal degraded" — they're real
            # client / configuration failures. Re-raise so the
            # caller's ``infer_panel`` exception path surfaces the
            # real reason instead of silently swapping to text-only.
            # Only network / 5xx / parse failures are treated as
            # transient and eligible for the ``/completion`` fallback.
            #
            # Audit 2026-08-19 Phase 4B M-23: distinguish the
            # *category* of 4xx so the caller can route the error
            # correctly. 401/403 → ``LLMAuthenticationError``
            # (refresh the API key); 404 → ``LLMNotFoundError``
            # (fix the model name); 429 → ``LLMRateLimitError``
            # (back off and retry); all other 4xx → re-raise the
            # raw ``HTTPError`` (caller sees the real status code).
            status_code = self._extract_status_code(exc)
            if status_code is not None and 400 <= status_code < 500:
                if status_code in (401, 403):
                    logger.debug(
                        "llama.cpp /v1/chat/completions %d auth error; "
                        "raising LLMAuthenticationError",
                        status_code,
                    )
                    raise LLMAuthenticationError(
                        f"HTTP {status_code} from llama.cpp; check credentials",
                        status_code=status_code,
                    ) from exc
                if status_code == 404:
                    logger.debug("llama.cpp /v1/chat/completions 404; raising LLMNotFoundError")
                    raise LLMNotFoundError(
                        "HTTP 404 from llama.cpp; check model name or endpoint",
                        status_code=status_code,
                    ) from exc
                if status_code == 429:
                    logger.debug(
                        "llama.cpp /v1/chat/completions 429 rate-limited; raising LLMRateLimitError"
                    )
                    raise LLMRateLimitError(
                        "HTTP 429 from llama.cpp; rate-limited",
                        status_code=status_code,
                    ) from exc
                logger.debug(
                    "llama.cpp /v1/chat/completions 4xx (status=%d); not degrading to /completion",
                    status_code,
                )
                raise
            # 2) 回退到 llama.cpp /completion 接口（纯文本）
            # Audit M7: signal the degraded mode so callers can tell
            # "model saw the image" apart from "image was dropped
            # silently".
            logger.debug(
                "llama.cpp /v1/chat/completions failed; falling back to /completion (text-only): %s",
                type(exc).__name__,
            )
            prompt = self._build_text_prompt(system_prompt, user_prompt)
            completion_payload = {
                "prompt": prompt,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "n_predict": self.max_tokens,
                "stream": False,
            }
            if self.model:
                completion_payload["model"] = self.model
            resp = requests.post(
                self.host.rstrip("/") + "/completion",
                json=completion_payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            raw = str(data.get("content") or data.get("response") or "")
            return self._clean_response_text(raw), True

    @staticmethod
    def _extract_status_code(exc: BaseException) -> int | None:
        """Extract an HTTP status code from a ``requests`` /
        ``HTTPError`` exception if present.

        Returns ``None`` when the exception has no recognizable
        status code (connection errors, schema mismatches, etc.) so
        the caller treats the failure as transient and eligible for
        the ``/completion`` fallback.

        Audit B-4: this helper exists so the 4xx-not-degrade logic
        works for both ``requests.exceptions.HTTPError`` (which
        attaches ``response.status_code``) and exceptions that expose
        a top-level ``status_code`` attribute (some SDKs do).
        """
        # requests.HTTPError path: ``exc.response.status_code``.
        resp = getattr(exc, "response", None)
        if resp is not None:
            code = getattr(resp, "status_code", None)
            if isinstance(code, int):
                return code
        # Top-level ``status_code`` (some custom error wrappers).
        code = getattr(exc, "status_code", None)
        if isinstance(code, int):
            return code
        return None

    def _system_message(self, system_prompt: str) -> dict[str, Any]:
        return {"role": "system", "content": system_prompt}

    def _user_message(self, user_prompt: str, panel_image) -> dict[str, Any]:
        if panel_image is None:
            return {"role": "user", "content": user_prompt}
        data_uri = "data:image/png;base64," + _encode_image_base64(panel_image)
        # OpenAI-compatible multimodal format
        return {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": user_prompt},
            ],
        }

    def _build_text_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """Build the /completion prompt.

        Audit 2026-08-17 (live llama.cpp + Qwen3.8-27B): the previous
        implementation worked for Gemma-era backends; for Qwen3 the
        chat template injects a <think>...</think> block whenever the
        prompt ends with ``assistant\\n<think>\\n`` — which we used to
        pre-pend — so the model copied the template back verbatim and
        emitted the real JSON only AFTER the closing ``</think>``.
        ``parse_json_from_text`` then loaded the FIRST JSON object
        (a placeholder / template residue) instead of the real answer.
        Live probe returned ``{"species": "species name"}`` instead of
        ``{"species": "Ceratartia"}``.

        Fix: do NOT prepend the Gemma-style template. /completion has
        no chat-template auto-injection; Qwen3 emits a thinking block
        only when its chat template asks for one (gated by the request's
        ``enable_thinking`` field, which we don't set).
        """
        return f"{system_prompt}\n\n{user_prompt}\n\nPlease output strict JSON only."

    @staticmethod
    def _clean_response_text(text: str) -> str:
        """Strip thinking blocks + fences + whitespace.

        Audit 2026-08-17 (live llama.cpp + Qwen3.8-27B): even with the
        fixed ``_build_text_prompt``, real backends occasionally emit a
        ``<think>...</think>`` segment (especially when the chat
        template auto-injects one). Leaving it in causes
        ``parse_json_from_text`` to load the FIRST JSON object — which
        inside a thinking block is usually a placeholder example like
        ``{"species": "species name"}`` — instead of the real answer
        that comes after the closing ``</think>``.

        Strategy:
        1. Strip ``<think>...</think>`` (non-greedy, case-insensitive)
        2. Strip ``<answer>...</answer>`` (Qwen alternative tag)
        3. Strip ``` fences
        4. Return the LAST non-empty JSON object if more than one
           survived the fence strip (the model occasionally emits a
           "draft" object first and the real answer second). We pick
           last because the real answer typically comes after the draft
           in Qwen3 output streams.
        5. Fallback to the raw stripped text if no JSON object is found
           (so callers see the model's prose instead of an empty string)
        """
        if not text:
            return text
        # Strip think/answer segments
        cleaned = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        # <answer> is a wrapper (Qwen uses it to delimit the final
        # answer); KEEP the contents, drop the tags only.
        cleaned = re.sub(
            r"</?answer>",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        # Strip ``` fences (markdown code blocks)
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned, flags=re.MULTILINE).strip()
        # If we still see multiple JSON objects, keep the LAST one.
        # We scan balanced braces so we don't get tripped up by braces
        # inside strings.
        last_obj = _last_balanced_json_object(cleaned)
        if last_obj is not None:
            return last_obj
        return cleaned

    def _extract_chat_text(self, data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("No choices in llama.cpp response")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if content is None:
            content = choice.get("text")
        return str(content or "")
