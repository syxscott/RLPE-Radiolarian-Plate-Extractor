from __future__ import annotations

import random
import threading
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional local LLM dependency
    torch = None  # type: ignore[assignment]
from PIL import Image
from tqdm import tqdm

from .grobid import PipelineCancelledError
from .llm_backends import (
    BaseLLMBackend,
    LlamaCppLLMBackend,
    OllamaLLMBackend,
    TransformersLLMBackend,
)
from .types import MatchResult


def _safe_bool(v: Any, default: bool = False) -> bool:
    """Parse a JSON boolean that the LLM may have emitted as a STRING.

    2026-10-21 (audit M3): the ``is_radiolarian`` verdict was checked
    with the strict identity test ``out.get("is_radiolarian") is False``.
    A model that answers ``"is_radiolarian": "false"`` (a quoted JSON
    boolean — the prompt asks for ``true/false`` and providers quote
    them often) therefore NEVER triggered the refusal contract: the
    verdict text was written verbatim into the ``species`` field, the
    confidence was bumped to the model's value and ``llm_used`` was
    set to True.

    Measured before the fix (real ``apply_llm_to_matches`` with
    ``is_radiolarian="false"``):
        species                = 'not a radiolarian specimen'
        confidence             = 0.95
        metadata[llm_used]   = True
        llm_rejected_non_radiolarian present = False
    With a real boolean ``False`` the same call correctly nulls the
    species and sets the rejection flag.

    ``semantic_engine._safe_bool`` already implements exactly this
    coercion and is used for the same field on the engine side
    (``semantic_engine.py:4238``); this local copy keeps
    ``llm_postprocess`` importable in environments where
    ``semantic_engine`` is unavailable (see the guarded import below).
    """
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    s = str(v).strip().lower()
    if s in {"true", "yes", "1", "y", "t"}:
        return True
    if s in {"false", "no", "0", "n", "f", ""}:
        return False
    return default


# Audit 2026-08-19 Phase 4C (Bug M-10): historically LLM hard-coded its
# own copy of the per-panel system prompt here. When LLM's prompt was
# updated upstream, this copy drifted — silently invalidating the LLM
# fallback path. The canonical prompts now live in ``semantic_engine`` and
# LLM pulls them via ``get_prompt_registry()``.
try:
    from .semantic_engine import get_prompt_registry
except Exception:  # pragma: no cover - tolerate missing semantic_engine in envs

    def get_prompt_registry() -> tuple[dict[str, str], str]:  # type: ignore[no-redef]
        """Stub fallback so this module imports without semantic_engine.

        In normal install paths, ``rlpe.semantic_engine`` is always available;
        the stub exists only for sparse test/dev environments that
        exclude the LLM module. Phase 4E: mirrors the real signature
        ``(dict, version_str)`` so callers that unpack the tuple
        don't break in offline test environments.
        """
        return {}, "v0.0.0-stub"


# Cache the LLM prompts at import time. Stale once per process is fine
# because the prompts are constants — re-reading on every call would
# just re-import the dict.
_PROMPTS_CACHE: dict[str, str] | None = None
_PROMPTS_VERSION: str | None = None


def _get_llm_prompts() -> dict[str, str]:
    """Lazily load (and cache) the LLM prompt registry.

    Returns the dict from ``semantic_engine.get_prompt_registry()``. If LLM
    is unavailable (stub used above), returns an empty dict; the
    helpers below detect that and fall back to legacy inline prompts.

    Phase 4E (audit 2026-08-19): ``get_prompt_registry()`` now returns
    a 2-tuple ``(dict, version)``; this helper unpacks and caches only
    the dict side. ``_get_llm_prompt_version()`` exposes the version.
    """
    global _PROMPTS_CACHE, _PROMPTS_VERSION
    if _PROMPTS_CACHE is None:
        try:
            result = get_prompt_registry()
        except Exception:
            _PROMPTS_CACHE = {}
            _PROMPTS_VERSION = "v0.0.0-stub"
        else:
            # Phase 4E: handle both old (dict) and new (tuple) shapes
            # for forward / backward compatibility during the migration.
            if isinstance(result, tuple) and len(result) == 2:
                _PROMPTS_CACHE, _PROMPTS_VERSION = result
            elif isinstance(result, dict):
                _PROMPTS_CACHE = result
                _PROMPTS_VERSION = "v0.0.0-unknown"
            else:
                _PROMPTS_CACHE = {}
                _PROMPTS_VERSION = "v0.0.0-unknown"
    return _PROMPTS_CACHE


def _get_llm_prompt_version() -> str:
    """Return the cached prompt-registry version string.

    Audit 2026-08-19 Phase 4E: complements ``_get_llm_prompts()`` so
    callers can stamp a result with the prompt revision used to
    produce it. Returns ``"v0.0.0-unknown"`` if the registry was
    never loaded (e.g. semantic_engine unavailable).
    """
    if _PROMPTS_VERSION is None:
        # Trigger the lazy load (may set _PROMPTS_VERSION or leave it
        # as a stub string).
        _get_llm_prompts()
    return _PROMPTS_VERSION or "v0.0.0-unknown"


# Convenience accessors. Each ``_get_system_prompt(stage)`` returns the
# canonical LLM prompt for ``stage`` so the API surface matches what
# the tests expect (``llm_postprocess._get_system_prompt(stage)``).
_STAGE_ALIASES = {
    "match_panel": "match_panel",
    "match_panel_visual_only": "match_panel_visual_only",
    "match": "match_panel",
    "zh": "match_panel",
    "en": "match_panel_visual_only",
}


def _get_system_prompt(stage: str = "match_panel") -> str | None:
    """Return the LLM system prompt for ``stage``, or None if missing.

    ``stage`` is one of the keys in ``semantic_engine.get_prompt_registry()``
    (``match_panel``, ``match_panel_visual_only``,
    ``classify_plate``, etc.). Aliases ``zh`` / ``en`` / ``match``
    resolve to ``match_panel`` / ``match_panel_visual_only`` /
    ``match_panel`` respectively for legacy call sites.
    """
    prompts = _get_llm_prompts()
    if not prompts:
        return None
    resolved = _STAGE_ALIASES.get(stage, stage)
    return prompts.get(resolved)


def _resolve_match_panel_prompt(prompt_lang: str, *, context: str) -> str:
    """Resolve the canonical per-panel prompt for prompt_lang.

    Audit 2026-08-19 Phase 4C (Bug M-10): both LLM match writers
    (per-match and batch) share the same LLM-registry resolution so
    they cannot drift. Raises RuntimeError when the registry has no
    prompt for the resolved stage.
    """
    stage = "match_panel" if prompt_lang.lower().startswith("zh") else "match_panel_visual_only"
    llm_prompt = _get_system_prompt(stage)
    if not llm_prompt:
        raise RuntimeError(
            f"{stage} prompt not available from semantic_engine registry — "
            f"cannot run {context} for prompt_lang={prompt_lang!r}."
        )
    return llm_prompt


# Audit 2026-08-19 Phase 4C (Bug M-12): LLM emits different field-name
# variants across stages and migration cycles. ``confidence`` was
# renamed to ``conf_score`` in some prompts and to ``c_score`` in
# downstream layout/YOLO paths; ``verbatim_name`` is a recent
# schema (2026-08-19) that replaced ``raw_name`` / ``name`` / ``taxon``
# in earlier prompts. LLM post-processing used to assume the LLM
# names directly, leading to silent zero-confidence fallbacks when
# the names drifted.
_CONFIDENCE_FIELD_FALLBACK = (
    "confidence",
    "conf_score",
    "c_score",
    "score",
)
_NAME_FIELD_FALLBACK = (
    "verbatim_name",
    "raw_name",
    "name",
    "taxon",
)


def _pick_field(payload: dict[str, Any], candidates: tuple[str, ...]) -> Any:
    """Return the first present key from ``candidates`` in ``payload``.

    Used for forward-compatibility when LLM renames a field across
    prompt updates: ``_pick_field(out, _CONFIDENCE_FIELD_FALLBACK)``
    returns ``payload.get("conf_score")`` if the LLM prompt emits
    ``conf_score`` and only that name.

    Audit 2026-09-01 CR-19: previously a ``payload[key]`` whose value
    was itself a ``dict`` (or any non-string / non-number type) was
    returned as-is. The downstream ``PanelMatch.species = value``
    then attempted Pydantic validation (``str | None``) and raised
    ``ValidationError`` on the whole match call. Now we explicitly
    reject non-primitive values and fall through to the next
    candidate — except ``bool`` (which is technically primitive but
    never valid for a species name).
    """
    if not isinstance(payload, dict):
        return None
    for key in candidates:
        if key in payload and payload[key] is not None:
            value = payload[key]
            # 2026-10-25 (round-6 P2): the bool check must come FIRST —
            # bool subclasses int, so the primitive return below fired
            # before it and ``"verbatim_name": true`` became the
            # literal species ``True`` (the CR-19 promise was dead
            # code).
            if isinstance(value, bool):
                continue
            if isinstance(value, (str, int, float)):
                return value
            # Dict / list / None are invalid — fall through to the
            # next candidate so the caller has a chance to find a
            # usable field elsewhere.
            continue
    return None


# 2026-12-26 (rename): the row-metadata keys used to be prefixed
# ``gemma_*``. The legacy names are still written alongside the new ones
# so existing analysis / export scripts that read
# ``metadata["gemma_used"]`` keep working; they will be dropped in a
# future release.
LEGACY_META_KEYS = {
    "llm_used": "gemma_used",
    "llm_confidence": "gemma_confidence",
    "llm_fallback": "gemma_fallback",
    "llm_verdict_missing": "gemma_verdict_missing",
}


def set_llm_meta(metadata: dict, key: str, value) -> None:
    """Write an LLM row-metadata key plus its legacy alias.

    ``metadata`` is the per-row metadata dict. The legacy alias is only
    written for the four keys listed in :data:`LEGACY_META_KEYS`.
    """
    metadata[key] = value
    legacy = LEGACY_META_KEYS.get(key)
    if legacy is not None:
        metadata[legacy] = value


@dataclass(slots=True)
class LLMRuntime:
    backend: BaseLLMBackend
    backend_name: str
    cancel_event: threading.Event | None = None


def _raise_if_cancelled(runtime: LLMRuntime, phase: str) -> None:
    """Cooperatively cancel before/after a real LLM backend call."""
    event = getattr(runtime, "cancel_event", None)
    if event is not None and event.is_set() is True:
        raise PipelineCancelledError(f"cancelled during {phase}")


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def load_local_model(
    model_path: str,
    use_4bit: bool = True,
    bfloat16: bool = True,
    device_map: str = "auto",
) -> LLMRuntime:
    """Load a local model, preferring the multimodal variant."""
    set_global_seed(42)
    try:
        import transformers
        from transformers import BitsAndBytesConfig
    except Exception as exc:
        raise RuntimeError(f"Transformers import failed: {exc}")

    if torch is None:
        raise RuntimeError("PyTorch is required for the transformers LLM backend")
    dtype = torch.bfloat16 if bfloat16 else torch.float16
    quant_cfg = None
    if use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    # Try multimodal path first.
    try:
        processor = transformers.AutoProcessor.from_pretrained(  # nosec B615
            model_path, trust_remote_code=True
        )  # nosec B615 - model id from operator config; unpinned on purpose
        mm_cls = getattr(transformers, "AutoModelForImageTextToText", None)
        if mm_cls is None:
            raise RuntimeError("AutoModelForImageTextToText not available in current Transformers.")
        model = mm_cls.from_pretrained(  # nosec B615 - see above
            model_path,
            device_map=device_map,
            torch_dtype=dtype,
            quantization_config=quant_cfg,
            trust_remote_code=True,
        )
        model.eval()
        backend = TransformersLLMBackend(
            model=model, processor=processor, tokenizer=None, is_multimodal=True
        )
        return LLMRuntime(backend=backend, backend_name="transformers")
    except Exception as exc:
        mm_error = exc

    # Fallback: text-only model
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(  # nosec B615 - see above
            model_path, trust_remote_code=True
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(  # nosec B615 - see above
            model_path,
            device_map=device_map,
            torch_dtype=dtype,
            quantization_config=quant_cfg,
            trust_remote_code=True,
        )
        model.eval()
        backend = TransformersLLMBackend(
            model=model, processor=None, tokenizer=tokenizer, is_multimodal=False
        )
        return LLMRuntime(backend=backend, backend_name="transformers")
    except Exception as lm_exc:
        raise RuntimeError(f"LLM load failed. multimodal_error={mm_error}; text_error={lm_exc}")


def load_ollama_llm(
    model_name: str,
    host: str = "http://127.0.0.1:11434",
    timeout_sec: int = 120,
    temperature: float = 0.10,
    top_p: float = 0.90,
) -> LLMRuntime:
    backend = OllamaLLMBackend(
        model=model_name,
        host=host,
        timeout_sec=timeout_sec,
        temperature=temperature,
        top_p=top_p,
    )
    return LLMRuntime(backend=backend, backend_name="ollama")


def load_llamacpp_llm(
    host: str = "http://127.0.0.1:8080",
    model_name: str | None = None,
    timeout_sec: int = 120,
    max_tokens: int = 2048,
    enable_thinking: bool = False,
    temperature: float = 0.10,
    top_p: float = 0.90,
    reasoning_effort: str | None = None,
) -> LLMRuntime:
    backend = LlamaCppLLMBackend(
        host=host,
        model=model_name,
        timeout_sec=timeout_sec,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        temperature=temperature,
        top_p=top_p,
    )
    return LLMRuntime(backend=backend, backend_name="llamacpp")


def build_llm_backend_from_config(extra: dict[str, Any]) -> LLMRuntime:
    backend = str(extra.get("llm_backend", "transformers")).lower()
    if backend in {"anthropic", "minimax", "minimax-m3", "minimax_api"}:
        from .llm_backends import build_anthropic_compat_backend

        runtime_backend = build_anthropic_compat_backend(extra)
        return LLMRuntime(backend=runtime_backend, backend_name="anthropic")
    if backend == "openai":
        from .llm_backends import build_openai_compat_backend

        runtime_backend = build_openai_compat_backend(extra)
        return LLMRuntime(backend=runtime_backend, backend_name="openai")
    if backend in {"llama.cpp", "llamacpp", "llama_cpp"}:
        host = str(extra.get("llama_host", "http://127.0.0.1:8080"))
        model_name = (
            extra.get("llama_model") or extra.get("ollama_model") or extra.get("local_model_path")
        )
        timeout_sec = int(extra.get("llama_timeout_sec", 120))
        return load_llamacpp_llm(
            host=host,
            model_name=str(model_name) if model_name else None,
            timeout_sec=timeout_sec,
            max_tokens=int(extra.get("llm_max_output_tokens", 2048)),
            enable_thinking=bool(extra.get("llm_enable_thinking", False)),
            reasoning_effort=extra.get("llm_reasoning_effort"),
        )
    if backend == "ollama":
        model_name = str(extra.get("ollama_model") or extra.get("local_model_path") or "").strip()
        if not model_name:
            raise ValueError(
                "Ollama backend needs a model tag: set 'ollama_model' "
                "(--ollama-model) to the tag of a locally pulled model, or use "
                "the transformers backend with 'local_model_path' "
                "(--local-model-path)."
            )
        host = str(extra.get("ollama_host", "http://127.0.0.1:11434"))
        timeout_sec = int(extra.get("local_model_timeout_sec", 120))
        return load_ollama_llm(model_name=model_name, host=host, timeout_sec=timeout_sec)
    return load_local_model(
        model_path=str(extra.get("local_model_path")),
        use_4bit=bool(extra.get("local_model_use_4bit", True)),
        bfloat16=bool(extra.get("local_model_bfloat16", True)),
        device_map=str(extra.get("local_model_device_map", "auto")),
    )


def llm_match_panel(
    runtime: LLMRuntime,
    panel_image: Image.Image,
    caption_text: str,
    ocr_labels: list[str],
    system_prompt: str | None = None,
    max_new_tokens: int = 220,
    temperature: float = 0.10,
    top_p: float = 0.90,
) -> dict[str, Any]:
    _raise_if_cancelled(runtime, "LLM panel inference")
    # Audit 2026-08-19 Phase 4C (Bug M-10): prefer the LLM ``match_panel``
    # prompt over the legacy ``LLM_SYSTEM_PROMPT_ZH`` so the LLM
    # fallback after an LLM failure uses the SAME JSON contract LLM was
    # emitting. We still honour an explicit ``system_prompt`` arg so
    # callers that need a custom instruction (e.g. tests, ablations)
    # retain the override. Audit guard: when LLM is unavailable we fall
    # back to the legacy hard-coded ZH prompt so existing single-env
    # installs without ``semantic_engine`` keep working.
    if system_prompt is None:
        llm_prompt = _get_system_prompt("match_panel")
        if not llm_prompt:
            # Audit 2026-08-19 Phase 4C (Bug M-10) used to fall back to
            # a hardcoded ``LLM_SYSTEM_PROMPT_ZH`` constant here, but
            # that constant was intentionally removed when the prompt
            # registry moved to ``semantic_engine`` (single source of truth).
            # A missing match_panel prompt means LLM is not installed /
            # the registry is empty; surface that as a configuration
            # error instead of running LLM with an empty system
            # prompt and silently producing garbage.
            raise RuntimeError(
                "match_panel prompt not available from semantic_engine "
                "registry — cannot run LLM fallback. Install rlpe "
                "with the LLM extras or pass an explicit system_prompt."
            )
        prompt = llm_prompt
    else:
        prompt = system_prompt
    user_prompt = (
        "[Caption]\n"
        f"{caption_text}\n\n"
        "[OCR labels]\n"
        f"{ocr_labels}\n\n"
        "请判断该panel最可能对应的label与拉丁学名。严格输出JSON，不要输出其他文本。"
    )

    try:
        return runtime.backend.infer_panel(
            panel_image=panel_image,
            caption_text=caption_text,
            ocr_labels=ocr_labels,
            system_prompt=prompt,
            user_prompt=user_prompt,
        )
    finally:
        _raise_if_cancelled(runtime, "LLM panel inference")


def llm_extract_text_json(
    runtime: LLMRuntime, system_prompt: str, user_prompt: str
) -> dict[str, Any]:
    _raise_if_cancelled(runtime, "LLM text inference")
    try:
        return runtime.backend.infer_text(system_prompt=system_prompt, user_prompt=user_prompt)
    finally:
        _raise_if_cancelled(runtime, "LLM text inference")


def apply_llm_to_matches(
    runtime: LLMRuntime,
    matches: list[MatchResult],
    caption_text: str,
    ocr_labels: list[str],
    conf_threshold: float = 0.70,
    prompt_lang: str = "zh",
) -> list[MatchResult]:
    # Audit 2026-08-19 Phase 4C (Bug M-10): prefer LLM's ``match_panel``
    # prompt so the fallback path uses the SAME JSON contract LLM was
    # emitting (single source of truth for prompts). The two legacy
    # ZH / EN inline prompts remain as a last-resort fallback only
    # when LLM is unavailable.
    prompt = _resolve_match_panel_prompt(prompt_lang, context="LLM fallback")
    for match in matches:
        _raise_if_cancelled(runtime, "LLM match postprocess")
        if not match.panel_path:
            continue
        panel_path = Path(match.panel_path)
        if not panel_path.exists():
            set_llm_meta(match.metadata, "llm_used", False)
            match.metadata["llm_error"] = "panel_not_found"
            continue

        try:
            with Image.open(panel_path) as im:
                panel_image = im.convert("RGB")
                out = llm_match_panel(
                    runtime=runtime,
                    panel_image=panel_image,
                    caption_text=caption_text,
                    ocr_labels=ocr_labels,
                    system_prompt=prompt,
                )
        except PipelineCancelledError:
            raise
        except Exception as exc:
            set_llm_meta(match.metadata, "llm_used", False)
            match.metadata["llm_error"] = str(exc)
            continue

        # Audit 2026-08-19 Phase 4C (Bug M-11): field-name fallback for
        # confidence / species. LLM emits ``confidence`` today but
        # earlier prompts shipped ``conf_score`` / ``c_score``; the
        # verbatim/raw-name field was renamed ``verbatim_name`` (2026-
        # 08-19 schema) but older payloads carried ``raw_name`` /
        # ``name`` / ``taxon``. Without the fallback a successful LLM
        # call that emitted ``conf_score`` would have been silently
        # mapped to ``llm_conf = 0.0`` and the row marked fallback.
        conf_raw = _pick_field(out, _CONFIDENCE_FIELD_FALLBACK)
        try:
            llm_conf = float(conf_raw) if conf_raw is not None else 0.0
        except (TypeError, ValueError):
            llm_conf = 0.0
        species_raw = _pick_field(out, _NAME_FIELD_FALLBACK)
        set_llm_meta(match.metadata, "llm_confidence", llm_conf)
        # Always provide a reasoning string. Empty reasoning leaves the
        # frontend's "why was this overridden?" tooltip blank, which
        # operators have reported as confusing — they couldn't tell
        # whether the LLM was silent or the metadata field was lost.
        match.metadata["llm_reasoning"] = (
            out.get("reasoning") or "No reasoning provided by LLM backend"
        )
        # Bug #3 fix: only propagate error info when the call genuinely
        # failed. A successful call may still carry an "error" key from a
        # previous raw_text echo, and stamping it would cause
        # ``RadiolarianPipeline._matches_have_fallback_error`` to misclassify
        # a successful call as failed, triggering unnecessary fallback.
        actually_failed = bool(out.get("fallback_used")) or llm_conf < conf_threshold
        # Telemetry (cost / request id / model version / token usage) MUST be
        # propagated on every call that returns them, success or failure.
        # The previous version only stamped them inside the failure branch,
        # which silently hid LLM usage in successful runs and made
        # /system/llm-status report zero cost on the default LLM path.
        # error / error_type remain gated by ``actually_failed`` (Bug #3
        # regression guard).
        if out.get("request_id"):
            match.metadata["llm_request_id"] = str(out.get("request_id"))
        if out.get("model_version"):
            match.metadata["llm_model_version"] = str(out.get("model_version"))
        if isinstance(out.get("usage"), dict):
            match.metadata["llm_usage"] = dict(out.get("usage"))
        if actually_failed:
            if out.get("error"):
                match.metadata["llm_error"] = str(out.get("error"))
            if out.get("error_type"):
                match.metadata["llm_error_type"] = str(out.get("error_type"))

        if llm_conf >= conf_threshold and not out.get("fallback_used"):
            # 2026-09-26 (production audit P1): the is_radiolarian
            # contract ("若 false 则 species 设为 null",
            # semantic_engine prompt) was only honored in the failure
            # branch — a high-confidence refusal still wrote the
            # model's verdict text ("not a radiolarian", ...) verbatim
            # into the species field.  Honor the verdict here too, but
            # keep the panel geometry updates.
            # 2026-10-24 (audit): a MISSING verdict is not an acceptance.
            # Schema drift (an older local prompt without the field)
            # silently disabled the refusal contract and let the species
            # write through — stamp the absence and skip the overwrite.
            if "is_radiolarian" not in out:
                set_llm_meta(match.metadata, "llm_verdict_missing", True)
            elif not _safe_bool(out.get("is_radiolarian"), default=True):
                match.metadata["llm_rejected_non_radiolarian"] = True
                match.metadata["llm_reasoning"] = (
                    out.get("reasoning") or "LLM: not a radiolarian specimen"
                )
                match.species = None
                match.confidence = max(match.confidence, llm_conf)
                set_llm_meta(match.metadata, "llm_used", True)
            else:
                match.panel_id = out.get("label") or match.panel_id
                # Prefer the resolved species (confidence-aware fallback);
                # only fall back to ``label`` if the new code path somehow
                # produced nothing.
                match.species = species_raw or out.get("species") or match.species
                match.label_text = out.get("label") or match.label_text
                match.confidence = max(match.confidence, llm_conf)
                set_llm_meta(match.metadata, "llm_used", True)
                # Round-6 P1: this fallback writer previously shipped
                # species with NO hallucination gate at all — attest the
                # epithet against the caption the match carries.
                from .semantic_engine import stamp_epithet_attestation

                stamp_epithet_attestation(
                    match.metadata,
                    match.species,
                    getattr(match, "caption_text", None) or getattr(match, "caption_snippet", None),
                )
        else:
            set_llm_meta(match.metadata, "llm_used", False)
            # Distinguish "LLM said this is not a radiolarian specimen" from a
            # real low-confidence verdict.  A "not a specimen" answer is a
            # normal pipeline outcome (the panel was just a page header /
            # placeholder), not a fallback error to surface to the user.
            if not _safe_bool(out.get("is_radiolarian"), default=True):
                match.metadata["llm_rejected_non_radiolarian"] = True
                match.metadata["llm_reasoning"] = (
                    out.get("reasoning") or "LLM: not a radiolarian specimen"
                )
            else:
                set_llm_meta(match.metadata, "llm_fallback", True)
    return matches


def batch_llm_postprocess_rows(
    runtime: LLMRuntime,
    rows: list[dict[str, Any]],
    conf_threshold: float = 0.70,
    prompt_lang: str = "zh",
) -> list[dict[str, Any]]:
    """Apply LLM to exported rows (dict mode), with progress bar.

    Returns a new list of dicts; the input *rows* are not modified.
    """
    # Audit 2026-08-19 Phase 4C (Bug M-10): prefer LLM ``match_panel``
    # prompt so the batch fallback uses the same JSON contract LLM was
    # emitting.
    prompt = _resolve_match_panel_prompt(prompt_lang, context="batch LLM fallback")
    out_rows: list[dict[str, Any]] = []
    for row in tqdm(rows, desc="LLM postprocess"):
        _raise_if_cancelled(runtime, "LLM batch postprocess")
        new_row = deepcopy(row)
        panel_path = new_row.get("panel_path")
        if not panel_path or not Path(panel_path).exists():
            set_llm_meta(new_row, "llm_used", False)
            set_llm_meta(new_row, "llm_confidence", 0.0)
            out_rows.append(new_row)
            continue

        try:
            with Image.open(panel_path) as im:
                result = llm_match_panel(
                    runtime=runtime,
                    panel_image=im.convert("RGB"),
                    caption_text=(
                        new_row.get("caption_text") or new_row.get("caption_snippet") or ""
                    ),
                    ocr_labels=new_row.get("ocr_labels", []),
                    system_prompt=prompt,
                )
        except PipelineCancelledError:
            raise
        except Exception as exc:
            set_llm_meta(new_row, "llm_used", False)
            new_row["llm_error"] = str(exc)
            out_rows.append(new_row)
            continue

        # Audit 2026-08-19 Phase 4C (Bug M-11): field-name fallback for
        # confidence (same rationale as ``apply_llm_to_matches``).
        conf_raw = _pick_field(result, _CONFIDENCE_FIELD_FALLBACK)
        try:
            set_llm_meta(
                new_row, "llm_confidence", float(conf_raw) if conf_raw is not None else 0.0
            )
        except (TypeError, ValueError):
            set_llm_meta(new_row, "llm_confidence", 0.0)
        species_raw = _pick_field(result, _NAME_FIELD_FALLBACK)
        llm_conf = new_row["llm_confidence"]
        new_row["llm_reasoning"] = result.get("reasoning") or "No reasoning provided by LLM backend"
        # Bug #3 regression guard (same as apply_llm_to_matches): only
        # propagate error info when the call genuinely failed. A successful
        # call may echo an "error" key from raw_text; stamping it would make
        # _matches_have_fallback_error misclassify the row.
        actually_failed = bool(result.get("fallback_used")) or llm_conf < conf_threshold
        if actually_failed:
            if result.get("error"):
                new_row["llm_error"] = str(result.get("error"))
            if result.get("error_type"):
                new_row["llm_error_type"] = str(result.get("error_type"))
        if result.get("request_id"):
            new_row["llm_request_id"] = str(result.get("request_id"))
        if result.get("model_version"):
            new_row["llm_model_version"] = str(result.get("model_version"))
        # M22: propagate per-call ``usage`` token accounting into the
        # row. The non-batch path already pipes it through via
        # ``_telemetry_subset``; the batch path below was silently
        # dropping it, so /system/llm-status under-counted tokens
        # for any row processed by ``llm_batch_enrich``.
        if isinstance(result.get("usage"), dict):
            new_row["llm_usage"] = dict(result["usage"])
        # Round-6 (P2, same site): the per-match writer refuses degraded
        # fallback verdicts — the batch writer must honour the same
        # contract instead of promoting a fallback_used payload.
        if llm_conf >= conf_threshold and not result.get("fallback_used"):
            # 2026-09-26 (production audit P1): same is_radiolarian
            # contract as the per-match writer — a high-confidence
            # refusal must not write the verdict text into the species.
            if "is_radiolarian" not in result:
                # Missing verdict is not consent. Preserve the caller's
                # species and make the schema drift visible.
                set_llm_meta(new_row, "llm_verdict_missing", True)
            elif not _safe_bool(result.get("is_radiolarian"), default=True):
                new_row["species"] = None
                new_row["llm_rejected_non_radiolarian"] = True
                new_row["llm_reasoning"] = (
                    result.get("reasoning") or "LLM: not a radiolarian specimen"
                )
                new_row["label_text"] = result.get("label") or new_row.get("label_text")
                set_llm_meta(new_row, "llm_used", True)
            else:
                new_row["panel_id"] = result.get("label") or new_row.get("panel_id")
                # Audit 2026-08-19 Phase 4C (Bug M-11): prefer the
                # fallback-aware species resolution (verbatim_name /
                # raw_name / name / taxon) before the bare ``species`` key.
                new_row["species"] = species_raw or result.get("species") or new_row.get("species")
                new_row["label_text"] = result.get("label") or new_row.get("label_text")
                set_llm_meta(new_row, "llm_used", True)
                # Round-6 P1: batch-path epithet attestation, mirroring the
                # per-match writer above.
                from .semantic_engine import stamp_epithet_attestation

                stamp_epithet_attestation(
                    new_row.get("metadata"),
                    new_row.get("species"),
                    new_row.get("caption_text") or new_row.get("caption_snippet"),
                )
        else:
            set_llm_meta(new_row, "llm_used", False)
            if not _safe_bool(result.get("is_radiolarian"), default=True):
                new_row["llm_rejected_non_radiolarian"] = True
                new_row["llm_reasoning"] = (
                    result.get("reasoning") or "LLM: not a radiolarian specimen"
                )
            else:
                set_llm_meta(new_row, "llm_fallback", True)
        out_rows.append(new_row)
    return out_rows
