"""Anthropic request payload construction, caching, and outbound policy."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from .errors import ImageRedactionError
from .images import _encode_image_anthropic_block

logger = logging.getLogger("rlpe.llm_backends")


# stable head of a user prompt cached (e.g. the caption-pair candidate
# list, which is identical for every panel of one figure) inserts this
# marker between the stable prefix and the per-call suffix.
_CACHE_PREFIX_MARKER = "\n<<<RLPE_CACHE_PREFIX>>>\n"


def _split_cache_prefix(user_prompt: str) -> tuple[str | None, str]:
    """Split *user_prompt* at the explicit cache-prefix marker.

    Returns ``(prefix, rest)`` when the marker is present, else
    ``(None, user_prompt)``. Only the prefix is marked cacheable, so a
    per-call suffix (panel hint, instruction) never invalidates the
    cached candidate list.
    """
    if _CACHE_PREFIX_MARKER not in user_prompt:
        return None, user_prompt
    prefix, _, rest = user_prompt.partition(_CACHE_PREFIX_MARKER)
    return prefix, rest


def _looks_like_cache_control_error(text: str) -> bool:
    """Whether a 400 body looks like the provider rejected the cached form.

    Deliberately narrow: an unrelated 400 (bad image, malformed JSON) must
    keep the historical fail-fast behaviour and must NOT cost a retry.
    """
    low = (text or "").lower()
    if any(
        marker in low
        for marker in ("cache_control", "cache control", "unknown field", "extra inputs")
    ):
        return True
    # "system must be a string" / "invalid type for system" /
    # "system: expected str, got list" — the block form rejected as a type.
    return bool(re.search(r"\bsystem\b", low)) and any(
        word in low for word in ("must", "invalid", "expected", "type", "string", "array", "list")
    )


def _strip_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deep-copy *messages* with every ``cache_control`` marker removed.

    Used when a provider rejects the cached request with a 400: the retry
    must not carry the marker in the user content either, or it 400s
    again and the downgrade never takes effect.
    """
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        new_msg = dict(msg)
        content = new_msg.get("content")
        if isinstance(content, list):
            blocks: list[Any] = []
            for block in content:
                if isinstance(block, dict) and "cache_control" in block:
                    block = {k: v for k, v in block.items() if k != "cache_control"}
                blocks.append(block)
            new_msg["content"] = blocks
        cleaned.append(new_msg)
    return cleaned


class AnthropicPayloadMixin:
    """Build Anthropic messages and apply outbound data policy."""

    if TYPE_CHECKING:
        _thread_local: Any
        data_outbound_policy: Any
        enable_thinking: Any
        max_output_tokens: Any
        model: Any
        temperature: Any
        thinking_budget_tokens: Any
        top_p: Any
    __slots__ = ()

    def _build_user_content(
        self,
        panel_image,
        user_prompt: str,
        extra_image: Any = None,
    ) -> list[dict[str, Any]]:
        """Build the Anthropic multimodal user-content block.

        Parameters
        ----------
        panel_image : PIL.Image.Image | None
            The primary image (e.g. SEM plate). When ``None``, no image
            block is emitted.
        user_prompt : str
            Text prompt from the caller.
        extra_image : PIL.Image.Image | None, default ``None``
            Optional secondary image (e.g. strat column /
            paleogeographic map). When provided AND ``panel_image`` is
            not ``None``, the secondary image is appended as a SECOND
            image block so the model sees BOTH images together. Used
            by ``cross_figure_visual_inference`` for plate ↔ strat
            column cross-modal grounding (Phase C.1 / audit M-14).

        Notes
        -----
        * If ``extra_image`` is provided but ``panel_image`` is None,
          ``extra_image`` is still passed as the single image — this
          keeps the contract symmetric.
        """
        content: list[dict[str, Any]] = []
        if panel_image is not None:
            content.append(_encode_image_anthropic_block(panel_image))
        # audit M-14: support dual-image vision calls. When ``extra_image``
        # is provided we append a SECOND image block so the model can
        # reason over BOTH images (e.g. SEM plate + strat column) in a
        # single API request.
        if extra_image is not None:
            content.append(_encode_image_anthropic_block(extra_image))
        # P2-9 fix (Plan B): prepend OCR-detected panel labels and figure
        # caption to the user prompt when available. This enriches the LLM's
        # context with text that was detected independently of the user_prompt
        # (which is constructed by semantic_engine with its own caption parsing).
        # Only prepend if not already embedded in user_prompt to avoid duplication.
        extra_parts: list[str] = []
        ocr_labels = getattr(self._thread_local, "ocr_labels", None) or []
        if ocr_labels:
            labels_str = ", ".join(sorted(set(ocr_labels)))
            extra_parts.append(f"[Panel labels (OCR): {labels_str}]")
        caption_text = getattr(self._thread_local, "caption_text", None) or ""
        if caption_text and caption_text not in user_prompt:
            extra_parts.append(f"[Figure caption: {caption_text}]")
        if extra_parts:
            user_prompt = "\n".join(extra_parts) + "\n" + user_prompt
        # 2026-12-19 (P1): split an explicit cache prefix out of the user
        # prompt so the stable head (candidate list / caption block) is
        # cached once per figure instead of once per panel.
        prefix, rest = _split_cache_prefix(user_prompt)
        if prefix and getattr(self, "prompt_caching", False):
            content.append(
                {
                    "type": "text",
                    "text": prefix,
                    "cache_control": {"type": "ephemeral"},
                }
            )
            content.append({"type": "text", "text": rest})
        else:
            content.append({"type": "text", "text": user_prompt})
        return content

    def _build_messages(
        self,
        panel_image,
        user_prompt: str,
        extra_image: Any = None,
    ) -> list[dict[str, Any]]:
        """Build messages list for the Anthropic Messages API.

        Parameters
        ----------
        panel_image : PIL.Image.Image | None
            Primary image (e.g. SEM plate).
        user_prompt : str
            User text prompt.
        extra_image : PIL.Image.Image | None, default ``None``
            Optional secondary image (e.g. strat column). When
            provided, BOTH images are included as content blocks so
            the model can reason across them — see audit M-14.
        """
        return [
            {
                "role": "user",
                "content": self._build_user_content(panel_image, user_prompt, extra_image),
            }
        ]

    def _build_text_messages(self, user_prompt: str) -> list[dict[str, Any]]:
        return [{"role": "user", "content": user_prompt}]

    def _build_request_kwargs(
        self, system_prompt: str, messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        # Audit M2: per the Anthropic protocol, thinking tokens count
        # toward the ``max_tokens`` budget. The previous code only took
        # the max of (max_output_tokens, thinking_budget + 256) which
        # ignored thinking cost when ``max_output_tokens`` was already
        # large. Now we explicitly add the thinking budget when
        # thinking is enabled, so the budget covers BOTH the thinking
        # tokens AND the final output tokens the caller requested.
        max_out = self.max_output_tokens + (
            self.thinking_budget_tokens if self.enable_thinking else 0
        )
        # 2026-12-19 (P1): mark the system prompt as a cacheable prefix.
        # Every stage re-sends the same 1.4k-2.1k-token system prompt on
        # every call; with an ephemeral breakpoint the provider caches it
        # after the first call and bills the rest as cache reads.
        system_value: Any = system_prompt
        if getattr(self, "prompt_caching", False) and system_prompt:
            system_value = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_out,
            "system": system_value,
            "messages": messages,
        }
        if self.enable_thinking:
            # 2026-09-17 (IO review): the Messages API rejects
            # temperature/top_p alongside thinking.enabled (they must be
            # unset or 1) — every thinking call 400'd and the
            # retry-without-thinking path silently masked it.
            kwargs["thinking"] = {
                "type": "enabled",
                "budget_tokens": self.thinking_budget_tokens,
            }
        else:
            kwargs["temperature"] = self.temperature
            kwargs["top_p"] = self.top_p
        return kwargs

    def _redact_image(self, panel_image) -> Any:
        """Replace a panel image with a 768-px thumbnail.

        Preserves enough visual context for species cues (shape,
        symmetry) while discarding enough pixel detail to make the
        payload non-identifying for sensitive papers. Always returns
        a PIL Image (not raw bytes) so the downstream
        ``_encode_image_anthropic_block`` can reliably call
        ``Image.fromarray`` / ``image.save(format='PNG')`` without
        a type error.

        2026-10-24 (live validation, Afanasieva 2021): the previous
        256-px cap made printed plate labels UNREADABLE, which pushed
        the model toward world-knowledge guessing (the exact hallucination
        vector the prompts forbid) and collapsed extraction yield
        (58 panels -> 1 species row on the sampled paper). 768 px keeps
        printed labels legible while still downsampling full plates;
        ``api_full`` remains the option for maximum fidelity.

        Raises
        ------
        ImageRedactionError
            When a NON-None ``panel_image`` cannot be converted /
            downscaled (Pillow or numpy missing, unsupported array
            shape, thumbnail failure). 2026-12-14 (P1): this used to
            ``return None`` and the caller kept going without an image
            block, producing a silent "success" that had no vision
            input at all. Returns ``None`` ONLY for a None input.
        """
        if panel_image is None:
            # Legitimate text-only request (``infer_text``, or a caller
            # that genuinely has no image). NOT a degradation: there is
            # nothing to redact and nothing was dropped.
            return None
        try:
            import numpy as np
            from PIL import Image  # local import: PaddleOCR/EasyOCR users

            # may not have PIL in the path.
        except ImportError as exc:
            # 2026-12-14 (P1): was ``except Exception: pass`` + ``return
            # None`` — a missing Pillow silently produced an image-less
            # request that still "succeeded". Raise instead;
            # ``infer_panel`` turns this into ``_make_error_result``.
            raise ImageRedactionError(
                "Pillow/numpy unavailable ("
                f"{type(exc).__name__}: {exc}); cannot build a redacted image for "
                "data_outbound_policy=api_redacted"
            ) from exc

        resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", None)

        def _thumbnail(img):
            if resample is None:
                raise ImageRedactionError("Pillow exposes no LANCZOS resampling filter")
            try:
                img.thumbnail((768, 768), resample)
            except Exception as exc:  # noqa: BLE001
                raise ImageRedactionError(
                    f"thumbnail() failed ({type(exc).__name__}: {exc})"
                ) from exc
            return img

        try:
            if isinstance(panel_image, Image.Image):
                return _thumbnail(panel_image.copy())
            # Numpy / cv2 path: convert to PIL Image, resize, return PIL.
            # The previous version returned raw JPEG bytes here, which
            # broke ``_encode_image_anthropic_block`` (it only accepts
            # PIL Image or numpy ndarray -- neither of which is a
            # ``bytes`` object). Returning a PIL Image keeps the type
            # contract consistent across all call sites.
            arr = np.asarray(panel_image)
            if arr.ndim == 3 and arr.shape[-1] == 3:
                img = Image.fromarray(arr[..., ::-1])  # BGR -> RGB
            elif arr.ndim in (2, 3):
                img = Image.fromarray(arr)
            else:
                raise ImageRedactionError(
                    f"unsupported panel array shape {arr.shape}; expected HxW or HxWx3/4"
                )
        except ImageRedactionError:
            raise
        except Exception as exc:  # noqa: BLE001
            # 2026-12-14 (P1): was ``except Exception: return None``.
            raise ImageRedactionError(
                f"panel image could not be converted to PIL ({type(exc).__name__}: {exc})"
            ) from exc
        return _thumbnail(img)

    def _redact_text(self, text: str, limit: int = 200) -> str:
        """Truncate long text payloads to a hard length cap.

        The first N characters usually contain the species
        enumeration, which is what the model needs; the rest is
        supporting prose that may include location/formation
        context the operator wants to keep private.
        """
        if not text or limit <= 0:
            return ""
        s = str(text)
        if len(s) <= limit:
            return s
        marker = " ...[truncated by api_redacted policy]"
        if len(marker) >= limit:
            return s[:limit]
        return s[: limit - len(marker)] + marker

    def _apply_outbound_policy(
        self, panel_image, caption_text: str, ocr_labels: list[str], user_prompt: str
    ) -> tuple[Any, str, str, list[str]]:
        """Return the redacted (panel_image, user_prompt, caption_text,
        ocr_labels) tuple based on ``self.data_outbound_policy``.

        Audit 2026-09-04 llm-2: the previous signature returned only
        ``(panel_image, user_prompt)``. caption_text and ocr_labels
        were silently ignored in the function body, then re-attached
        to the outgoing request via a thread-local side channel
        (``_build_user_content`` prepends ``[Figure caption: ...]``
        from ``self._thread_local.caption_text``). So even when the
        user opted into ``api_redacted``, the full paper caption
        still left the machine. Fix: redact caption_text /
        ocr_labels HERE and return them in the tuple so the
        thread-local stores the redacted version, not the original.

        Raises
        ------
        ImageRedactionError
            Propagated from ``_redact_image`` when a supplied image
            cannot be downscaled. Callers (``infer_panel``) convert it
            into an error result instead of sending an image-less
            request.
        """
        if self.data_outbound_policy == "api_full":
            return panel_image, user_prompt, caption_text, ocr_labels
        if self.data_outbound_policy == "local_only":
            # Both branches return the same shape; the caller checks
            # policy and short-circuits before this is even invoked,
            # so this is just defensive in case the policy is changed
            # at runtime.
            return (
                self._redact_image(panel_image),
                self._redact_text(user_prompt, limit=0),
                "",  # caption dropped
                [],  # ocr_labels dropped
            )
        # api_redacted: outbound text is strictly capped at 200 characters,
        # including the truncation marker. The separate caption field stays
        # dropped; any caption embedded in user_prompt is bounded here too.
        # 2026-10-24 (live validation): ocr_labels are the OCR OF THE SAME
        # panel image this policy already transmits — passing their text
        # leaks nothing the image does not, but they arrive machine-readable
        # instead of being lost to thumbnail blur. Bounded to 20 labels ×
        # 60 chars so the payload stays small.
        return (
            self._redact_image(panel_image),
            self._redact_text(user_prompt, limit=200),
            "",  # caption dropped — paper-private caption text
            [str(l)[:60] for l in (ocr_labels or [])[:20]],
        )
