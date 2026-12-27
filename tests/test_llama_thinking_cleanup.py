"""Regression tests for live llama.cpp + Qwen3.8-27B integration.

Audit 2026-08-17: a live probe against
``/home/user/ollama-models/Qwen3.8-27B-Q4_K_M.gguf`` running on
``http://127.0.0.1:8080`` exposed two real bugs in
``LlamaCppLLMBackend._chat_completion``:

BUG-A: ``_build_text_prompt`` prepended a Gemma-era chat-template
prefix ``assistant\n<think>\n`` that Qwen3's chat template echoed back
verbatim. The real JSON answer came AFTER the closing ``</think>``,
but ``parse_json_from_text`` loaded the FIRST JSON object — a
placeholder / template residue like ``{"species": "species name"}`` —
instead of the real answer.

BUG-B: when Qwen3's chat template auto-injects a ``<think>...</think>``
segment, the response blob contains a placeholder JSON inside the
thinking block + the real JSON after it. The same "first JSON wins"
problem reappeared.

Fix: ``LlamaCppLLMBackend._clean_response_text`` strips
``<think>`` / ``<answer>`` / ``` fences and returns the LAST balanced
JSON object (the real answer comes after the draft in Qwen3 output
streams). ``_build_text_prompt`` no longer prepends the LLM template.

These tests guard the helper so a future refactor doesn't reintroduce
either bug.
"""

from __future__ import annotations

import json

import pytest

from rlpe.llm_backends import (
    LlamaCppLLMBackend,
    _last_balanced_json_object,
)

# ---------------------------------------------------------------------------
# _last_balanced_json_object — pure helper
# ---------------------------------------------------------------------------


def test_last_balanced_json_returns_only_object():
    text = 'noise {"a": 1} more noise {"b": 2}'
    assert _last_balanced_json_object(text) == '{"b": 2}'


def test_last_balanced_json_handles_braces_in_strings():
    """Braces inside JSON string values must not throw the counter off."""
    text = 'placeholder {"a": "}"}  real {"species": "Ceratartia"}'
    assert _last_balanced_json_object(text) == '{"species": "Ceratartia"}'


def test_last_balanced_json_handles_escaped_quotes():
    text = r'{"a": "say \"hi\"", "b": 2} {"c": 3}'
    assert _last_balanced_json_object(text) == '{"c": 3}'


def test_last_balanced_json_returns_none_for_empty():
    assert _last_balanced_json_object("") is None
    assert _last_balanced_json_object("no json here") is None


def test_last_balanced_json_ignores_python_set_literals():
    """``{}`` with no colon is NOT a JSON object (e.g. ``{}``, ``{1,2}``)."""
    text = '{} not json {"a": 1}'
    assert _last_balanced_json_object(text) == '{"a": 1}'


def test_last_balanced_json_nested_objects():
    text = 'wrap {"outer": {"inner": 1}, "tail": 2} end'
    out = _last_balanced_json_object(text)
    assert out is not None
    parsed = json.loads(out)
    assert parsed["outer"]["inner"] == 1
    assert parsed["tail"] == 2


# ---------------------------------------------------------------------------
# LlamaCppLLMBackend._clean_response_text — wrapper
# ---------------------------------------------------------------------------


def test_clean_strips_think_block_and_picks_real_answer():
    """BUG-B live capture from /completion on Qwen3.8-27B."""
    response = '\n\n{\n  "species": "species name"\n}\n\n{\n  "species": "Ceratartia"\n}'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = json.loads(cleaned)
    assert parsed["species"] == "Ceratartia"


def test_clean_strips_explicit_think_tags():
    response = (
        "<think>The user asked for a species. The plate shows...</think>"
        '{"species": "Tricolocapsa", "confidence": 0.7}'
    )
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = json.loads(cleaned)
    assert parsed["species"] == "Tricolocapsa"


def test_clean_strips_answer_tags():
    response = '<answer>{"species": "Pessagno", "confidence": 0.9}</answer>'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = json.loads(cleaned)
    assert parsed["species"] == "Pessagno"


def test_clean_strips_code_fences():
    response = '```json\n{"species": "Nassellaria", "confidence": 0.5}\n```'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = json.loads(cleaned)
    assert parsed["species"] == "Nassellaria"


def test_clean_falls_back_to_raw_text_when_no_json():
    """If the response has no JSON at all (e.g. plain prose), return the
    cleaned prose so callers see the model's reasoning instead of an
    empty string."""
    response = "<think>...</think>I cannot identify this species."
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    assert "cannot identify" in cleaned


def test_clean_handles_empty_string():
    assert LlamaCppLLMBackend._clean_response_text("") == ""


def test_clean_preserves_only_json_when_no_think():
    """A clean JSON-only response must pass through untouched."""
    response = '{"species": "Spongodiscus", "confidence": 0.8}'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    assert json.loads(cleaned) == {"species": "Spongodiscus", "confidence": 0.8}


def test_clean_case_insensitive_think_tag():
    response = '<THINK>thoughts</THINK>{"species": "Archaeodictyomitra"}'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = json.loads(cleaned)
    assert parsed["species"] == "Archaeodictyomitra"


# ---------------------------------------------------------------------------
# _build_text_prompt — must NOT prepend LLM chat-template prefix
# ---------------------------------------------------------------------------


def test_build_text_prompt_does_not_prepend_assistant_think():
    """BUG-A: prepending ``assistant\\n<think>\\n`` made Qwen3 copy the
    template back and emit its real answer AFTER the closing </think>.
    Live probe demonstrated parse_json_from_text then loaded the
    FIRST JSON (a placeholder), not the real answer.
    """
    be = LlamaCppLLMBackend(host="http://127.0.0.1:1")  # never used
    prompt = be._build_text_prompt(
        system_prompt="You are a radiolarian assistant.",
        user_prompt="What species?",
    )
    assert "<think>" not in prompt, (
        "Prompt must not include <think> — Qwen3 chat template copies "
        "it back verbatim, polluting the response."
    )
    # Check for the Gemma-era chat-template prefix specifically
    # (``assistant\n`` followed by anything), not the word "assistant"
    # which can legitimately appear in a system prompt sentence.
    assert "assistant\n" not in prompt, (
        "Prompt must not include a chat-template assistant tag "
        "(``assistant\\n...``) — /completion has no chat template, the "
        "role tag confuses the model into thinking it's supposed to "
        "start emitting an assistant turn."
    )


def test_build_text_prompt_ends_with_json_instruction():
    """The trailing "Please output strict JSON only" cue is essential —
    without it the model sometimes returns prose."""
    be = LlamaCppLLMBackend(host="http://127.0.0.1:1")
    prompt = be._build_text_prompt("sys", "user")
    assert "JSON" in prompt
    assert prompt.endswith("Please output strict JSON only.")


# ---------------------------------------------------------------------------
# End-to-end: parse_json_from_text integration with _clean_response_text
# ---------------------------------------------------------------------------


def test_clean_then_parse_yields_real_species_not_placeholder():
    """End-to-end: take the exact Qwen3.8-27B live response blob and
    confirm the cleaned-then-parsed species is the real one, not the
    template placeholder."""
    from rlpe.llm_backends import parse_json_from_text

    # Exact response from live probe (2026-08-17):
    response = '\n\n{\n  "species": "species name"\n}\n\n{\n  "species": "Ceratartia"\n}'
    cleaned = LlamaCppLLMBackend._clean_response_text(response)
    parsed = parse_json_from_text(cleaned)
    assert parsed["species"] == "Ceratartia"
    assert parsed.get("confidence") is None or parsed.get("confidence") == 0.0


# ---------------------------------------------------------------------------
# parse_json_from_text brace-balanced fallback (Audit 2026-08-17, BUG-C)
# ---------------------------------------------------------------------------


def test_parse_recovers_json_after_prose_with_braces():
    """Audit 2026-08-17 BUG-C: LLM / Qwen3 sometimes emit prose with
    inline ``{key: value}`` placeholders BEFORE the real JSON.
    ``_JSON_RE = r\"{.*?}\"`` matched the FIRST prose block (which is
    not valid JSON — missing quotes around keys) and json.loads raised.
    After the fix, ``_last_balanced_json_object`` scans for the LAST
    balanced JSON object, which is the real answer.
    """
    from rlpe.llm_backends import parse_json_from_text

    prose_with_braces_then_json = (
        "The relevant context is {locality: Tunisia, age: Late Cretaceous}. "
        "Based on this I identify the species as:\n"
        "```json\n"
        '{"species": "Patellula euessieei", "confidence": 0.3, "reasoning": "..."}'
        "\n```"
    )
    parsed = parse_json_from_text(prose_with_braces_then_json)
    assert parsed["species"] == "Patellula euessieei"
    assert parsed["confidence"] == 0.3


def test_parse_recovers_json_without_closing_fence():
    """Audit 2026-08-17: LLM truncated output (max_tokens hit) often
    lacks the closing ```json``` fence. The previous fence-strip regex
    ``re.sub(r\"\\s*```\\s*$\", \"\", cleaned)`` then leaves the
    unclosed-fence marker at the start of the text, which makes
    ``json.loads(cleaned)`` fail on the truncated body."""
    from rlpe.llm_backends import parse_json_from_text

    truncated = (
        "```json\n"
        "{\n"
        '  "species": "Patellula euessieei",\n'
        '  "confidence": 0.3,\n'
        '  "reasoning": "Tunisia Late Cretaceous"\n'
        "}"
    )
    parsed = parse_json_from_text(truncated)
    assert parsed["species"] == "Patellula euessieei"
    assert parsed["confidence"] == 0.3


def test_parse_handles_nested_json_after_prose():
    """Nested JSON inside prose preamble + the real answer at the end.

    Note: ``_normalize_panel_dict`` only keeps
    ``label/species/confidence/reasoning`` keys (audit M12 contract),
    so we assert on those, not on the dropped nested ``details`` key.
    """
    from rlpe.llm_backends import parse_json_from_text

    text = (
        'I see context like {"foo": "bar"} in the prompt. '
        'My answer: {"species": "Tricolocapsa", "confidence": 0.7, '
        '"reasoning": "based on Tunisian Late Cretaceous", '
        '"details": {"strat": "Scaglia Fm"}}'
    )
    parsed = parse_json_from_text(text)
    assert parsed["species"] == "Tricolocapsa"
    assert parsed["confidence"] == 0.7
    assert "Late Cretaceous" in parsed["reasoning"]


# ---------------------------------------------------------------------------
# _normalize_panel_dict — preserve species_list / structural extras
# (Audit 2026-08-17, BUG-E)
# ---------------------------------------------------------------------------


def test_normalize_preserves_species_list():
    """BUG-E: LLM multimodal call on Boughdiri 2007 (live probe) returned
    ``{"species_list": [...29 entries...]}`` and the caller asked for
    that key explicitly. ``_normalize_panel_dict`` returned only the
    4 canonical keys (label/species/confidence/reasoning), silently
    dropping the species_list — the caller thought LLM returned 0
    species. Live re-verify after fix shows 29/28 species preserved."""
    from rlpe.llm_backends import _normalize_panel_dict

    obj = {
        "species_list": [
            {"species": "Emiluvia orea", "confidence": 0.92},
            {"species": "Stichocapsa robusta", "confidence": 0.92},
        ],
        "notes": "Cretaceous assemblage",
    }
    out = _normalize_panel_dict(obj)
    assert "species_list" in out, "species_list must be preserved"
    assert len(out["species_list"]) == 2
    assert out["species_list"][0]["species"] == "Emiluvia orea"


def test_normalize_preserves_arbitrary_dict_extras():
    from rlpe.llm_backends import _normalize_panel_dict

    obj = {
        "species": "X",
        "confidence": 0.5,
        "reasoning": "r",
        "morphology": {"shell": "conical", "segments": 5},
        "stratigraphy": {"age": "Late Cretaceous", "formation": "Scaglia Fm"},
    }
    out = _normalize_panel_dict(obj)
    assert out["morphology"]["segments"] == 5
    assert out["stratigraphy"]["formation"] == "Scaglia Fm"


def test_normalize_drops_scalar_extras():
    """Scalar extras (str/int) are NOT preserved — only list/dict
    structural fields make it through. This keeps the result shape
    stable for downstream consumers that expect exactly 4 keys."""
    from rlpe.llm_backends import _normalize_panel_dict

    obj = {
        "species": "X",
        "confidence": 0.5,
        "reasoning": "r",
        "label": "1",
        "stray_field": "should be dropped",
    }
    out = _normalize_panel_dict(obj)
    assert "stray_field" not in out


def test_normalize_does_not_override_canonical_keys():
    from rlpe.llm_backends import _normalize_panel_dict

    obj = {
        "species": "Original",
        "species_list": [{"species": "Other"}],
        "confidence": 0.7,
        "reasoning": "...",
    }
    out = _normalize_panel_dict(obj)
    assert out["species"] == "Original"
    assert out["species_list"][0]["species"] == "Other"


# ---------------------------------------------------------------------------
# Qwen4 live-run regression: bounded output + thinking disabled
# ---------------------------------------------------------------------------


def test_text_completion_sets_token_cap(monkeypatch):
    """The /completion fallback must not inherit an unbounded n_predict."""

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"content": '{"species": "Ceratartia"}'}

    def _fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return _Resp()

    monkeypatch.setattr("rlpe.llm_backends.requests.post", _fake_post)
    backend = LlamaCppLLMBackend(host="http://127.0.0.1:8080", model="qwen4")

    text, degraded = backend._chat_completion(None, "sys", "user")

    assert degraded is False
    assert json.loads(text)["species"] == "Ceratartia"
    assert captured["json"].get("n_predict") == 2048


def test_chat_completion_disables_thinking_and_caps_tokens(monkeypatch):
    """Qwen4 must answer directly instead of generating an unbounded think block."""

    from PIL import Image

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"species": "Ceratartia"}'}}]}

    def _fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        return _Resp()

    monkeypatch.setattr("rlpe.llm_backends.requests.post", _fake_post)
    backend = LlamaCppLLMBackend(host="http://127.0.0.1:8080", model="qwen4")

    text, degraded = backend._chat_completion(
        Image.new("RGB", (8, 8), "white"), "sys", "user"
    )

    assert degraded is False
    assert json.loads(text)["species"] == "Ceratartia"
    assert captured["json"].get("max_tokens") == 2048
    assert captured["json"].get("chat_template_kwargs", {}).get("enable_thinking") is False


def test_llamacpp_builder_forwards_generation_controls():
    from rlpe.llm_postprocess import build_llm_backend_from_config

    runtime = build_llm_backend_from_config(
        {
            "llm_backend": "llamacpp",
            "llama_host": "http://127.0.0.1:8080",
            "llama_model": "qwen4",
            "llm_max_output_tokens": 4096,
            "llm_enable_thinking": True,
        }
    )

    assert getattr(runtime.backend, "max_tokens", None) == 4096
    assert getattr(runtime.backend, "enable_thinking", None) is True


def test_llamacpp_builder_forwards_reasoning_effort(monkeypatch):
    from PIL import Image

    from rlpe.llm_postprocess import build_llm_backend_from_config

    runtime = build_llm_backend_from_config(
        {
            "llm_backend": "llamacpp",
            "llama_host": "http://127.0.0.1:8080",
            "llama_model": "qwen4",
            "llm_enable_thinking": True,
            "llm_reasoning_effort": "xhigh",
        }
    )

    assert getattr(runtime.backend, "reasoning_effort", None) == "xhigh"

    captured = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"species": "Ceratartia"}'}}]}

    def _fake_post(url, json, timeout):
        captured["json"] = json
        return _Resp()

    monkeypatch.setattr("rlpe.llm_backends.requests.post", _fake_post)
    runtime.backend._chat_completion(Image.new("RGB", (8, 8), "white"), "sys", "user")

    assert captured["json"]["chat_template_kwargs"]["enable_thinking"] is True
    assert captured["json"]["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
