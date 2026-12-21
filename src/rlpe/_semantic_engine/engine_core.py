from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

from typing import Any

from PIL import Image


class EngineCoreMixin:


    @property
    def backend(self) -> Any:
        return self._backend


    @backend.setter
    def backend(self, value: Any) -> None:
        self._backend = value
        # pipeline._switch_to_fallback_backend() replaces this attribute;
        # replay the configured sampling knobs on the new backend.
        if hasattr(self, "_sampling_lock"):
            self._apply_config_sampling_params()


    def __init__(
        self,
        backend: Any,
        config: dict[str, Any] | None = None,
        cancel_event: _compat.threading.Event | None = None,
    ) -> None:
        self.backend = backend
        self.config = dict(config or {})
        # audit 2026-08-01 (M16): cooperative cancellation hook.
        # The pipeline's ``pool.shutdown(wait=False, cancel_futures=True)``
        # only drops QUEUED futures — in-flight LLM calls keep running
        # and rack up token spend. By accepting a shared ``threading.Event``
        # here, the engine can short-circuit its own retry-loop sleeps
        # and the "retry without thinking" path: when the pipeline
        # detects user cancellation it ``.set()``s the event, and the
        # engine's ``_call_api`` (and ``_wait_or_cancel`` helper) return
        # immediately rather than waiting out a 30s+ retry. ``None``
        # preserves the legacy behaviour (plain ``time.sleep``) so this
        # is purely additive.
        self._cancel_event = cancel_event
        # Audit 2026-09-01 CR-21: per-engine lock for the
        # read-modify-write of the backend's sampling attributes
        # (temperature / max_output_tokens / thinking_budget_tokens).
        # Multiple worker threads may call ``_apply_config_sampling_params``
        # concurrently; without this lock, two threads can stomp on
        # each other's temperature setting mid-flight, producing
        # nondeterministic output. See ``_apply_config_sampling_params``.
        self._sampling_lock = _compat.threading.Lock()
        # Stage toggles. Default: all on.
        for i in range(1, 6):
            self.config.setdefault(f"llm_stage_{i}", True)
        # Temperature overrides for stages that need more creative reasoning.
        # 2026-10-24 (audit): default 0.1 → 0.0. Taxon transcription is a
        # verbatim-reading task, not a creative one; sampling at 0.1 made
        # rows unreproducible (self-consistency voting papers over drift,
        # but two runs could still disagree on a label). Greedy decoding
        # by default; operators who want creative behaviour can still set
        # llm_temperature explicitly.
        self.config.setdefault("llm_temperature", 0.0)
        # Self-consistency: re-sample stage 4 N times and majority-vote.
        self.config.setdefault("llm_match_samples", 1)
        # Thinking budget for vision stages (more thinking for harder visual reasoning).
        self.config.setdefault("llm_thinking_budget", 1024)
        # audit 2026-07-31: the llm_temperature / llm_thinking_budget
        # keys were setdefault'd here but never READ anywhere — the
        # user's knobs were dead. Push both onto the backend so the
        # sampling parameters actually reach the API call.
        self._apply_config_sampling_params()


    def _apply_config_sampling_params(self) -> None:
        """Forward ``llm_temperature`` / ``llm_thinking_budget`` from
        the config dict onto the backend's sampling attributes.

        The backend classes (llm_backends) expose ``temperature``,
        ``max_output_tokens`` and ``thinking_budget_tokens`` fields;
        setting them here is the only place the config knobs are
        consumed (audit 2026-07-31: previously dead keys).

        Audit 2026-09-01 CR-21: the previous implementation wrote
        ``self.backend.temperature = ...`` / ``max_output_tokens = ...``
        directly on the shared backend instance. The SemanticEngine is
        invoked concurrently from per-panel worker threads (the
        ``_apply_llm_per_panel_species_id`` enrichment loop), so two
        panels running side-by-side could each set ``temperature`` to
        different values — the result was nondeterministic sampling
        (one panel would see temperature=0.4, the next would see
        temperature=0.7 mid-flight). Wrap each setter in
        ``self._sampling_lock`` so the read-modify-write of the
        backend's sampling attributes is atomic per-call.
        """
        with self._sampling_lock:
            temp = self.config.get("llm_temperature")
            if temp is not None and hasattr(self.backend, "temperature"):
                try:
                    self.backend.temperature = float(temp)
                except (TypeError, ValueError):
                    pass
            thinking = self.config.get("llm_thinking_budget")
            if thinking is not None and hasattr(self.backend, "thinking_budget_tokens"):
                try:
                    self.backend.thinking_budget_tokens = int(thinking)
                except (TypeError, ValueError):
                    pass
            max_out = self.config.get("llm_max_output_tokens")
            if max_out is not None and hasattr(self.backend, "max_output_tokens"):
                try:
                    self.backend.max_output_tokens = int(max_out)
                except (TypeError, ValueError):
                    pass
        # Skip stage-4 per-panel matching if caption parser found zero pairs.
        # Default True: when no caption pairs were extracted, LLM stage 4 has
        # no candidate species list to choose from, so its visual-only mode
        # tends to hallucinate. Skipping is safer. Set this to False to
        # enable visual-only morphology identification (lower confidence).
        # NOTE: this default MUST stay in sync with the read in
        # ``pipeline._apply_llm_stage4`` (which also defaults to True).
        self.config.setdefault("llm_skip_match_on_empty_caption", True)
        # Diagnostic dump: also save LLM raw output to this directory (None = off).
        self.config.setdefault("llm_diagnostic_dir", None)
        self._diagnostic_counter = 0
        # Lock for the "retry without thinking" path in _infer_text /
        # _infer_vision. The retry mutates ``backend.enable_thinking``
        # (a LLM-specific attribute) before the second call and
        # restores it afterwards. When multiple pipeline workers call
        # LLM concurrently, one thread's toggle can race another's
        # save/restore, leaving ``enable_thinking`` in the wrong state
        # for the first thread's original call.
        #
        # Round 9 (Bug-LLM): use ``RLock`` (reentrant) instead of ``Lock``
        # so the save→flip→call→restore sequence can be held inside a
        # single critical section. The previous code released the lock
        # around ``infer_panel()`` (claiming a deadlock risk with
        # backends that re-enter _infer_vision), but that opened a
        # race window: another thread could flip ``enable_thinking``
        # in between, and the first thread's restore would overwrite
        # the other thread's setup. RLock sidesteps the deadlock
        # concern entirely (re-entry by the same thread is fine) and
        # the entire retry+call+restore now happens atomically.
        self._thinking_retry_lock = _compat.RLock()
        # audit 2026-08-01 (D2): ``_thinking_retry_lock`` only excludes
        # other *retries*; first attempts still read ``enable_thinking``
        # (inside the backend) with no synchronisation at all. The gate
        # below lets concurrent first calls run together but keeps them
        # out of the window where a retry has the flag flipped off.
        self._thinking_gate = _compat._ThinkingFlagGate()


    # ------------------------------------------------------------------ helpers
    def _wait_or_cancel(self, seconds: float) -> bool:
        """Sleep ``seconds`` (or until ``self._cancel_event`` is set).

        audit 2026-08-01 (M16): thin wrapper used by the engine's retry
        loop so user cancellation can short-circuit a multi-second
        ``time.sleep``. Returns ``True`` if the event was set (caller
        should bail), ``False`` if the wait timed out normally.

        With no event (``self._cancel_event is None``) the behaviour
        is identical to the previous ``time.sleep(seconds)`` — backward
        compatible.
        """
        evt = self._cancel_event
        if evt is None:
            _compat.time.sleep(max(0.0, float(seconds)))
            return False
        # ``Event.wait(timeout=...)`` returns True iff the event was
        # set during the wait, False on timeout. ``max(0.0, ...)``
        # guards against a stray negative arg from upstream.
        return evt.wait(timeout=max(0.0, float(seconds)))


    def _raise_if_cancelled(self, phase: str) -> None:
        """Abort before/after real inference when cancellation is requested."""
        evt = self._cancel_event
        if evt is not None and evt.is_set():
            raise _compat.PipelineCancelledError(f"cancelled during {phase}")


    def _call_api(
        self,
        kind: str,
        *args: Any,
        max_retries: int = 1,
        retry_wait: float = 1.0,
        **kwargs: Any,
    ) -> Any:
        """Wrapper around the backend API call with a cancel-aware retry loop.

        audit 2026-08-01 (M16): centralises the engine-side retry path
        so cancellation (via ``self._cancel_event``) can short-circuit
        the back-off between attempts. The first attempt always runs;
        any retry sleep uses ``_wait_or_cancel`` and aborts early when
        the event is set. ``kind`` is one of ``"text"`` / ``"vision"``
        and selects which backend method to invoke.

        This method exists so the engine owns a hook that the
        ``test_cancel_event_set_short_circuits_retry`` test can
        monkeypatch and observe. The concrete retry semantics for the
        LLM backends (status-code routing, jitter, etc.) live in
        ``llm_backends._call_api``; here we just want a place where
        ``self._cancel_event`` is honoured on every retry back-off.
        """
        if self.backend is None:
            return {"fallback_used": True, "error": "no backend"}
        if kind == "text":
            invoke = getattr(self.backend, "infer_text", None)
        elif kind == "vision":
            invoke = getattr(self.backend, "infer_panel", None)
        else:
            raise ValueError(f"SemanticEngine._call_api: unknown kind={kind!r}")
        if invoke is None:
            return {"fallback_used": True, "error": f"backend has no {kind} method"}
        attempt = 0
        last_exc: Exception | None = None
        while attempt < max(1, int(max_retries)):
            try:
                result = invoke(*args, **kwargs)
                self._raise_if_cancelled(f"{kind} inference")
                return result
            except _compat.PipelineCancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — surface to caller
                self._raise_if_cancelled(f"{kind} inference")
                last_exc = exc
                # Don't sleep before the last attempt: a cancel that
                # arrives after the final try should propagate via
                # the exception, not be masked by an extra wait.
                if attempt + 1 >= max(1, int(max_retries)):
                    break
                if self._wait_or_cancel(retry_wait):
                    # Event set during the back-off — re-raise the
                    # last exception but with a clearer message so
                    # callers can distinguish cancel vs. genuine error.
                    raise _compat.PipelineCancelledError(
                        f"cancelled during {kind} retry (attempt {attempt + 1})"
                    ) from exc
                attempt += 1
        # Exhausted retries — surface the last exception.
        if last_exc is not None:
            raise last_exc
        return None


    def _make_telemetry(
        self,
        *,
        start: float,
        llm_error: str | None = None,
    ) -> dict[str, Any]:
        """Build the ``_telemetry`` dict for an LLM call result.

        Phase 4E Task 2 (audit 2026-08-19): every LLM result now carries
        a ``_telemetry`` sub-dict with:

        * ``model``         - ``backend.model`` string (the model that
                              produced the response).
        * ``prompt_version``- the ``PROMPT_REGISTRY_VERSION`` string
                              so audit can correlate output drift with
                              a known prompt revision.
        * ``latency_ms``    - wall-clock milliseconds since ``start``
                              was sampled, rounded to int.
        * ``timestamp``     - ISO-8601 UTC time the call completed.
        * ``llm_error``     - OPTIONAL short code for the failure
                              reason (``"auth"`` / ``"rate_limit"`` /
                              ``"timeout"`` / ``"parse"`` / ``"other"``);
                              only present when the call did NOT
                              return a usable response.

        This helper centralises the field shape so success and failure
        paths in ``_infer_text`` / ``_infer_vision`` always stamp the
        same keys — including the ones downstream consumers expect
        (e.g. ``/system/llm-status`` dashboards).
        """
        tel: dict[str, Any] = {
            "model": getattr(self.backend, "model", None) if self.backend is not None else None,
            "prompt_version": _compat.get_prompt_registry_version(),
            "latency_ms": int(max(0, (_compat.time.time() - float(start)) * 1000)),
            "timestamp": _compat.datetime.now(_compat.UTC).isoformat(),
        }
        if llm_error is not None:
            tel["llm_error"] = llm_error
        return tel


    def _mark_llm_stage(self, stage: str | None = None) -> None:
        """2026-12-20 (A1): stamp the calling stage on the backend so
        ``errors_by_stage`` in llm_usage.json can attribute failures."""
        if stage is None:
            try:
                stage = _compat.sys._getframe(1).f_code.co_name
            except Exception:
                stage = "unknown"
        tl = getattr(self.backend, "_thread_local", None)
        if tl is not None and stage:
            try:
                tl.stage = str(stage)
            except Exception:
                pass


    def _backend_error_result(
        self,
        exc: BaseException,
        *,
        start: float,
        context: str,
    ) -> dict[str, Any]:
        """Map a backend exception to the shared fallback-result contract.

        _infer_text / _infer_vision / _infer_vision_multi used to duplicate
        the same exception-to-telemetry chain three times. Keeping the
        mapping in one place means a new typed backend error only needs to
        be classified once (_classify_llm_error) instead of three copies
        staying in sync. Cancellation and fallback recommendations are
        re-raised by the callers before reaching this helper.
        """
        error_kind = _compat._classify_llm_error(exc)
        if error_kind == "auth":
            _compat.logger.error("LLM auth failed: %s", exc)
        elif error_kind == "rate_limit":
            _compat.logger.warning("LLM rate limited: %s", exc)
        elif error_kind == "timeout":
            _compat.logger.warning("LLM timeout: %s", exc)
        elif error_kind == "parse":
            _compat.logger.warning("LLM parse error: %s", exc)
        else:
            _compat.logger.exception("LLM %s failed", context)
        return {
            "fallback_used": True,
            "error": str(exc),
            "_telemetry": self._make_telemetry(start=start, llm_error=error_kind),
        }


    def _infer_text(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self._mark_llm_stage()
        self._raise_if_cancelled("text inference")
        if self.backend is None:
            return {
                "fallback_used": True,
                "error": "no backend",
                "_telemetry": self._make_telemetry(
                    start=_compat.time.time(),
                    llm_error="other",
                ),
            }
        # Phase 55 audit CRITICAL-1 fix: snapshot enable_thinking BEFORE any
        # concurrent worker can mutate it. The previous code read
        # ``self.backend.enable_thinking`` inside the retry condition below,
        # which races with another thread's retry path that flips the flag
        # to False. By capturing it now (single-threaded entry point) and
        # using the snapshot in both the first-call and the retry decision,
        # each call consistently uses the value that was active when the
        # call started — no more silent quality degradation or doubled cost
        # from a race mid-flight.
        #
        # audit 2026-08-01 (D2): the snapshot alone wasn't enough — the
        # backend re-reads ``enable_thinking`` itself when it builds the
        # request, so the read gate keeps this first attempt out of any
        # concurrent retry's flip window.
        with self._thinking_gate.read():
            enable_thinking_snapshot = getattr(self.backend, "enable_thinking", False)
            start = _compat.time.time()
            try:
                res = self.backend.infer_text(system_prompt=system_prompt, user_prompt=user_prompt)
            except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
                # Cancellation and fallback recommendations must propagate;
                # telemetry-mapped backend failures go through the shared helper.
                raise
            except Exception as exc:
                return self._backend_error_result(exc, start=start, context="text inference")
            finally:
                self._raise_if_cancelled("text inference")
        self._raise_if_cancelled("text inference")
        # Stamp telemetry on the successful first-attempt response so
        # downstream code can see model / prompt_version / latency /
        # timestamp without re-walking the raw dict.
        res = dict(res)  # copy so we don't mutate the backend's dict
        res["_telemetry"] = self._make_telemetry(start=start)
        # Retry without thinking if the response is empty.
        if (
            self.config.get("llm_retry_without_thinking", True)
            and (res.get("fallback_used") or not (res.get("raw_text") or "").strip())
            and enable_thinking_snapshot
        ):
            _compat.logger.info("LLM text returned empty; retrying with thinking disabled")
            with self._thinking_retry_lock, self._thinking_gate.write():
                saved = self.backend.enable_thinking
                try:
                    self._raise_if_cancelled("text retry")
                    self.backend.enable_thinking = False
                    res2 = self.backend.infer_text(
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except _compat.PipelineCancelledError:
                    raise
                except Exception as exc:
                    _compat.logger.warning("LLM text retry failed: %s", exc)
                    res2 = res
                finally:
                    self.backend.enable_thinking = saved
                    self._raise_if_cancelled("text retry")
            if (res2.get("raw_text") or "").strip():
                res = dict(res2)
                # Phase 4E: re-stamp telemetry to reflect the total
                # wall-clock (first attempt + retry sleep + retry).
                res["_telemetry"] = self._make_telemetry(start=start)
        return res


    def _infer_vision(
        self,
        system_prompt: str,
        user_prompt: str,
        image: Image.Image,
        extra_image: Image.Image | None = None,
    ) -> dict[str, Any]:
        """Vision inference helper with retry-without-thinking.

        Parameters
        ----------
        system_prompt : str
        user_prompt : str
        image : PIL.Image.Image
            The primary image (e.g. SEM plate).
        extra_image : PIL.Image.Image | None, default ``None``
            Audit M-14: optional SECOND image (e.g. strat column /
            paleogeographic map). Forwarded to ``backend.infer_panel``
            via the ``extra_image`` keyword argument. Backends that
            support multi-image (e.g. ``AnthropicCompatBackend``) receive
            BOTH images as separate content blocks; single-image
            backends (e.g. ``LlamaCppGemmaBackend``) silently drop the
            second image after recording an explanatory prompt note.
        """
        self._mark_llm_stage()
        self._raise_if_cancelled("vision inference")
        if self.backend is None:
            return {
                "fallback_used": True,
                "error": "no backend",
                "_telemetry": self._make_telemetry(
                    start=_compat.time.time(),
                    llm_error="other",
                ),
            }
        # Phase 55 audit CRITICAL-1 fix: snapshot enable_thinking BEFORE any
        # concurrent worker can mutate it (same pattern as _infer_text).
        # The snapshot is used for both the first-call decision (pass to
        # backend) and the retry condition — ensuring consistent behaviour
        # throughout the lifetime of this call regardless of other workers.
        #
        # audit 2026-08-01 (D2): hold the gate's read side across the call
        # so this (paid) first attempt cannot land inside another worker's
        # retry window, where ``enable_thinking`` is flipped off.
        with self._thinking_gate.read():
            enable_thinking_snapshot = getattr(self.backend, "enable_thinking", False)
            start = _compat.time.time()
            # First attempt — with thinking enabled (the default).
            try:
                res = self.backend.infer_panel(
                    panel_image=image,
                    caption_text="",  # we put context in user_prompt
                    ocr_labels=[],
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    extra_image=extra_image,
                )
            except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
                # Cancellation and fallback recommendations must propagate;
                # telemetry-mapped backend failures go through the shared helper.
                raise
            except Exception as exc:
                return self._backend_error_result(exc, start=start, context="vision inference")
            finally:
                self._raise_if_cancelled("vision inference")
        self._raise_if_cancelled("vision inference")
        # Stamp telemetry on the first-attempt success path so callers
        # see model / prompt_version / latency / timestamp without
        # re-walking the raw dict. Phase 4E Task 2.
        res = dict(res)  # don't mutate the backend's returned dict
        res["_telemetry"] = self._make_telemetry(start=start)
        self._maybe_dump_diagnostic(image, system_prompt, user_prompt, res)
        # Retry without thinking if the first attempt produced no text
        # (known LLM issue when thinking exhausts the output budget).
        # P2-10 fix: skip retry if thinking block has content — the valid
        # structured output may be in the thinking block and should not be
        # discarded by retrying without thinking.
        if (
            self.config.get("llm_retry_without_thinking", True)
            and (res.get("fallback_used") or not (res.get("raw_text") or "").strip())
            and enable_thinking_snapshot
            and not (res.get("thinking") or "").strip()
        ):
            _compat.logger.info("LLM returned empty text; retrying with thinking disabled")
            # Round 9 (Bug-LLM): hold the RLock for the entire
            # save → flip → call → restore sequence. RLock is reentrant
            # so a backend that re-enters ``_infer_vision`` (e.g. a
            # custom subclass that calls LLM again inside its handler)
            # won't deadlock — the same thread can re-acquire the
            # lock cleanly. The whole retry is now atomic from the
            # perspective of other workers: no other thread can flip
            # ``enable_thinking`` in between our save and restore.
            #
            # audit 2026-08-01 (D2): the gate's write side additionally
            # keeps *first* attempts on other workers out of this window.
            with self._thinking_retry_lock, self._thinking_gate.write():
                saved = self.backend.enable_thinking
                try:
                    self._raise_if_cancelled("vision retry")
                    self.backend.enable_thinking = False
                    res2 = self.backend.infer_panel(
                        panel_image=image,
                        caption_text="",
                        ocr_labels=[],
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        extra_image=extra_image,
                    )
                except _compat.PipelineCancelledError:
                    raise
                except Exception as exc:
                    _compat.logger.warning("LLM retry without thinking failed: %s", exc)
                    res2 = res
                finally:
                    self.backend.enable_thinking = saved
                    self._raise_if_cancelled("vision retry")
            if (res2.get("raw_text") or "").strip():
                res = dict(res2)
                # Phase 4E: re-stamp telemetry to reflect the total
                # wall-clock (first attempt + retry sleep + retry).
                res["_telemetry"] = self._make_telemetry(start=start)
        return res


    def _infer_vision_multi(
        self,
        system_prompt: str,
        user_prompt: str,
        panel_images: list[Image.Image],
    ) -> dict[str, Any]:
        """Multi-image vision inference helper (batch panels).

        Sibling of :meth:`_infer_vision` for the batch path: sends ONE
        request carrying every panel image via ``backend.infer_panels``
        and returns the FIRST result dict (the batch response). The
        exception mapping mirrors ``_infer_vision`` so callers see the
        same ``fallback_used`` / ``_telemetry.llm_error`` contract.
        """
        self._mark_llm_stage()
        self._raise_if_cancelled("vision inference")
        if self.backend is None:
            return {
                "fallback_used": True,
                "error": "no backend",
                "_telemetry": self._make_telemetry(
                    start=_compat.time.time(),
                    llm_error="other",
                ),
            }
        with self._thinking_gate.read():
            enable_thinking_snapshot = getattr(self.backend, "enable_thinking", False)
            start = _compat.time.time()
            try:
                results = self.backend.infer_panels(
                    panel_images,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
            except (_compat.PipelineCancelledError, _compat.FallbackRecommendedError):
                # Cancellation and fallback recommendations must propagate;
                # telemetry-mapped backend failures go through the shared helper.
                raise
            except Exception as exc:
                return self._backend_error_result(
                    exc, start=start, context="batch vision inference"
                )
            finally:
                self._raise_if_cancelled("vision inference")
        self._raise_if_cancelled("vision inference")
        if not results:
            return {
                "fallback_used": True,
                "error": "empty batch response",
                "_telemetry": self._make_telemetry(start=start, llm_error="other"),
            }
        res = dict(results[0])
        res["_telemetry"] = self._make_telemetry(start=start)
        # Retry without thinking if the first attempt produced no text
        # (same known failure mode as the single-image path).
        if (
            self.config.get("llm_retry_without_thinking", True)
            and (res.get("fallback_used") or not (res.get("raw_text") or "").strip())
            and enable_thinking_snapshot
            and not (res.get("thinking") or "").strip()
        ):
            _compat.logger.info("LLM batch returned empty text; retrying with thinking disabled")
            with self._thinking_retry_lock, self._thinking_gate.write():
                saved = self.backend.enable_thinking
                try:
                    self._raise_if_cancelled("vision retry")
                    self.backend.enable_thinking = False
                    results2 = self.backend.infer_panels(
                        panel_images,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                except _compat.PipelineCancelledError:
                    raise
                except Exception as exc:
                    _compat.logger.warning("LLM batch retry without thinking failed: %s", exc)
                    results2 = results
                finally:
                    self.backend.enable_thinking = saved
                    self._raise_if_cancelled("vision retry")
            if results2 and (results2[0].get("raw_text") or "").strip():
                res = dict(results2[0])
                res["_telemetry"] = self._make_telemetry(start=start)
        return res


    def _maybe_dump_diagnostic(
        self,
        image: Image.Image,
        system_prompt: str,
        user_prompt: str,
        result: dict[str, Any],
    ) -> None:
        out_dir = self.config.get("llm_diagnostic_dir")
        if not out_dir:
            return
        try:
            from pathlib import Path

            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            self._diagnostic_counter += 1
            idx = self._diagnostic_counter
            image.save(p / f"img_{idx:04d}.png")
            with (p / f"call_{idx:04d}.json").open("w", encoding="utf-8") as f:
                _compat.json.dump(
                    {
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                        "result": result,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
        except Exception as exc:
            _compat.logger.debug("Diagnostic dump failed: %s", exc)
