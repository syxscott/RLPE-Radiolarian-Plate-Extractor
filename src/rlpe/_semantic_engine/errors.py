from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")




def _classify_llm_error(exc: BaseException) -> str:
    """Map an LLM exception instance to a short string code.

    Returns one of: ``"auth"``, ``"rate_limit"``, ``"timeout"``,
    ``"parse"``, ``"other"``. Order matters — more specific
    exception types must be checked before ``Exception`` /
    ``ValueError`` so a custom subclass of ``ValueError`` for
    schema validation isn't silently swallowed by the JSON path.
    """
    if isinstance(exc, _compat.LLMAuthenticationError):
        return "auth"
    if isinstance(exc, _compat.LLMRateLimitError):
        return "rate_limit"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, (_compat.LLMSchemaError, _compat.json.JSONDecodeError)):
        return "parse"
    if isinstance(exc, ValueError):
        # ``_safe_json_loads`` raises ValueError when no JSON object
        # can be found in the LLM's output; group with the parse
        # failures so callers can treat the whole parse-class
        # together.
        return "parse"
    return "other"
