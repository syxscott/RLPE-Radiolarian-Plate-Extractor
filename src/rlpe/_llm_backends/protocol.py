"""LLM backend protocol and deterministic decoding helpers."""

from __future__ import annotations

from typing import Any

# Phase 61 Plan 4 (Bug 4.3): deterministic run knob. When a caller passes
# ``deterministic=True`` to ``resolve_deterministic_kwargs`` the resulting
# sampling params drive every LLM backend to temperature=0 + greedy
# decode + a fixed Python / numpy / torch seed. The default is the
# stochastic behaviour from before Phase 61 (do_sample=True, temperature
# = 0.1) so production runs are unchanged unless ``--deterministic`` is
# passed.
DEFAULT_DETERMINISTIC_SEED: int = 42


def resolve_deterministic_kwargs(
    base: dict[str, Any] | None = None,
    *,
    deterministic: bool = False,
    seed: int = DEFAULT_DETERMINISTIC_SEED,
    seed_python: bool = True,
) -> dict[str, Any]:
    """Return a copy of ``base`` overwritten for deterministic decode.

    When ``deterministic`` is True, sets ``temperature=0.0``,
    ``do_sample=False``, and ``seed=<int>``. Also seeds the standard
    library ``random`` + ``numpy.random`` modules so any non-LLM
    randomness (random choice for NMS tie-breaks, etc.) is reproducible
    across runs. ``torch`` is seeded lazily (only if torch is imported).

    Returns the merged dict. Returns ``base`` unchanged when
    ``deterministic`` is False.
    """
    out: dict[str, Any] = dict(base or {})
    if not deterministic:
        return out
    out["temperature"] = 0.0
    out["do_sample"] = False
    out["seed"] = int(seed)
    if seed_python:
        try:
            import random as _random

            _random.seed(int(seed))
        except Exception:
            pass
        try:
            import numpy as _np

            _np.random.seed(int(seed))
        except Exception:
            pass
        try:
            import torch as _torch

            _torch.manual_seed(int(seed))
        except Exception:
            pass
    return out


class BaseLLMBackend:
    backend_name = "base"

    def __init__(self) -> None:
        # Audit 2026-09-01 (PERF-18): shared HTTP session per backend
        # instance. The previous implementation called
        # ``requests.post(...)`` directly, so every LLM / Anthropic /
        # Ollama inference rebuilt a fresh TCP connection (DNS +
        # TLS + HTTP handshake) — typically 80-200 ms per call. A
        # typical paper issues 200+ LLM calls; that's 16-40 seconds
        # of pure connection overhead per paper. The session is
        # pool-backed via ``HTTPAdapter`` so concurrent workers can
        # share connections without serialization.
        import requests as _requests
        from requests.adapters import HTTPAdapter as _HTTPAdapter

        self._session = _requests.Session()
        _adapter = _HTTPAdapter(
            pool_connections=10,
            pool_maxsize=20,
            max_retries=0,  # backend classes handle retry policy themselves
        )
        self._session.mount("http://", _adapter)
        self._session.mount("https://", _adapter)

    def close(self) -> None:
        """Release the HTTP session's connection pool.

        Audit 2026-09-01 (systemic #2 follow-up): called from
        :meth:`RadiolarianPipeline.close` so the connection pool's
        sockets are returned to the OS on ``run()`` exit (otherwise
        the pool keeps the file descriptors alive until process
        exit).
        """
        if hasattr(self, "_session") and self._session is not None:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None

    def infer_panel(
        self,
        panel_image,
        caption_text: str,
        ocr_labels: list[str],
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raise NotImplementedError

    def infer_panels(
        self,
        panel_images,
        system_prompt: str,
        user_prompt: str,
        caption_text: str = "",
        ocr_labels: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Default: sequential fallback (one request per image)."""
        return [
            self.infer_panel(img, caption_text, ocr_labels or [], system_prompt, user_prompt)
            for img in panel_images
        ]
