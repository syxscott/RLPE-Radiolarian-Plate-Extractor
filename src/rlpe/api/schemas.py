from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("rlpe.api")

try:
    from pydantic import (
        AliasChoices,
        BaseModel,
        ConfigDict,
        Field,
        field_validator,
        model_validator,
    )
except Exception as exc:  # pragma: no cover
    raise RuntimeError(f"FastAPI dependencies not available: {exc}")


# audit 2026-08-01 W1 / M19: result-row deletes now persist back to
# ``matches.jsonl`` using the same atomic-tmp + fsync + os.replace
# helper the exporters use. ``DELIBERATELY`` not importing at module
# top of test fixtures — if pydantic changes the export path, this
# fails loudly here rather than at first request.

import importlib as _importlib

_compat = _importlib.import_module("rlpe.api._compat")


# Fallback actions offered when the LLM API errors. "llm" switches to
# the local model backend; "gemma4" is the legacy spelling of "llm".
_FALLBACK_ACTIONS = frozenset({"llm", "rules", "stop", "retry"})
_LEGACY_FALLBACK_ACTIONS = {"gemma4": "llm"}


class JobStatus(BaseModel):
    job_id: str
    status: str
    detail: str | None = None
    created_at: str | None = None
    filename: str | None = None
    progress: int = 0
    stage: str | None = None  # human-readable "what is the pipeline doing right now"
    elapsed_sec: int | None = None  # how long the job has been running
    # 2026-12-14 (audit api P1-2): ``queued_timeout`` means the job never
    # started because no concurrency slot freed up in time. Say so in a
    # machine-readable way so a client can re-submit without string
    # matching ``detail``.
    retryable: bool = False


class ReviewCorrection(BaseModel):
    # ``extra="forbid"`` makes the API surface honest: if the
    # frontend sends a typo (``panelpath`` instead of ``panel_path``),
    # the user gets a 400 instead of a silently-dropped field that
    # would have produced a no-op review entry. Pydantic v2's default
    # is ``extra="ignore"`` which silently dropped reviewer notes.
    model_config = ConfigDict(extra="forbid")
    paper_id: str
    figure_id: str
    panel_path: str | None = None
    corrected_species: str | None = None
    corrected_label: str | None = None
    reviewer: str | None = None
    notes: str | None = None
    # audit 2026-08-05 (Fill Gaps): the v1.1.0 ``image_verified``
    # flag on PanelRecord is a HUMAN-controlled bit (it records
    # "a human has looked at the panel image and confirmed the
    # species assignment"). The pipeline can never set it to True
    # on its own. We extend the existing POST /review/correction
    # endpoint to flip it instead of standing up a parallel
    # PATCH endpoint — keeps the API surface small and reuses the
    # existing JSONL rotation behaviour.
    image_verified: bool | None = None
    # 2026-12-13: the web UI sends the row's panel_id so a correction can
    # address one panel even when the row has no panel image/path. The
    # replay prefers it over the (URL-rewritten) panel_path.
    panel_id: str | None = None
    # 2026-12-14: the row's job. Without it a correction for a panel that
    # appears in two jobs (the same PDF uploaded twice, or two papers
    # whose captions both read "Fig. 1 / 1") mutated - and now persisted -
    # the human verification bit into both matches.jsonl files.
    job_id: str | None = None


class ResultRecord(BaseModel):
    # ``extra="ignore"`` means callers can extend the pipeline output
    # without breaking the public results endpoint. The earlier
    # ``extra="forbid"`` was good in theory (surfaces unknown fields
    # as 422) but in practice the pipeline accumulated several rows
    # the schema didn't yet declare (``panel_local_path``, custom
    # corrections, fallback metadata) and ``ResultRecord(**row)``
    # crashed the whole /results endpoint with a 500. Silent ignore
    # keeps the API surface honest (every declared field is what
    # we promise) without taking the whole endpoint down for a new
    # internal field. The /system/info endpoint logs the JobOptions
    # drop list so frontend typos are still observable.
    model_config = ConfigDict(extra="ignore")
    # ``row_id`` is the stable identity used by /results/batch DELETE.
    # Computed in get_results() as ``f"{job_id}:{paper_id}:{figure_id}:{panel_id}"``.
    row_id: str | None = None
    job_id: str | None = None
    paper_id: str
    figure_id: str
    panel_id: str | None = None
    species: str | None = None
    confidence: float
    panel_path: str | None = None
    panel_local_path: str | None = None
    label_text: str | None = None
    bbox: list[int] | None = None
    caption_snippet: str | None = None
    ocr_text: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    paper_metadata: dict[str, Any] | None = None


class JobOptions(BaseModel):
    """Per-job overrides for the pipeline configuration.

    Validated server-side; invalid values are rejected with HTTP 400.
    """

    # 2026-12-26 (rename): the feature used to be called "gemma4". The
    # legacy field name is still accepted on the wire.
    use_llm: bool = Field(default=False, validation_alias=AliasChoices("use_llm", "use_gemma4"))
    llm_backend: str | None = None  # "transformers" | "ollama" | "llamacpp" | "anthropic"
    local_model_conf_threshold: float = Field(
        default=0.70,
        validation_alias=AliasChoices("local_model_conf_threshold", "gemma_conf_threshold"),
    )
    # Local LLM backends (llamacpp / ollama). Optional host overrides
    # for when the LLM server runs on a different machine.
    llama_host: str | None = None
    llama_model: str | None = None
    llama_timeout_sec: int | None = None
    ollama_host: str | None = None
    ollama_model: str | None = None
    local_model_timeout_sec: int | None = Field(
        default=None,
        validation_alias=AliasChoices("local_model_timeout_sec", "gemma_timeout_sec"),
    )
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    batch_isolation: str | None = None  # "subprocess" | "inprocess" (F19)
    llm_enable_thinking: bool = False  # default OFF to avoid surprise API cost
    llm_thinking_budget_tokens: int = 1024
    llm_max_output_tokens: int | None = None
    llm_max_concurrent: int | None = None
    llm_timeout_sec: int | None = None
    llm_max_retries: int | None = None
    llm_fallback_default: str = "rules"  # llm | rules | stop | retry
    # Audit 2026-09-01 (P0 A3 / architectural P1 #21): LLM prompt
    # language selector. Default ``"auto"`` so the pipeline picks the
    # right prompt template based on caption-language detection
    # (Phase 27's ``semantic_engine._detect_caption_lang``). The CLI has
    # had ``--llm-prompt-lang`` for a year (Phase 27 JA caption
    # routing) — the API field was missing, so a Japanese paper
    # uploaded via the web UI silently fell through to the
    # Chinese-prompt template and F1 dropped by 10-15 pp on
    # beccaro/takahashi. Field added to fix the silent default.
    llm_prompt_lang: str = "auto"  # auto | en | zh | ja | fr | de | ru
    data_outbound_policy: str = "api_redacted"  # api_full | api_redacted | local_only
    # Audit 2026-09-06 (B1): the web form sends this field on every LLM
    # upload; declaring it stops the "dropped unknown fields" warning
    # noise (the extra builder already setdefaults it to False for web
    # jobs — web mode never blocks on stdin).
    llm_interactive: bool | None = None
    # Audit 2026-09-06 (B11): parity with the CLI's --deterministic /
    # --deterministic-seed (previously web jobs could not opt into
    # reproducible decode; the pipeline now honours these keys).
    deterministic: bool | None = None
    deterministic_seed: int | None = None
    # Default to api_redacted (caption text + plate region; sensitive
    # fields stripped before sending) so the web UI does not
    # silently send the full PDF text to the LLM backend. Operators
    # who want the previous behaviour can set api_full explicitly.
    # ---- PDF figure extractor (GROBID vs OpenDataLoader) ----
    # Default to OpenDataLoader: it runs in-process and doesn't need a
    # separate GROBID server. Override to False to use GROBID explicitly.
    use_opendataloader: bool = True
    # 2026-12-14: disk-footprint knob. ``_run_job`` used to hardcode
    # ``save_intermediate=True`` for EVERY server job, which turns on the
    # per-region / per-figure JSON dump that ``config.py`` documents as
    # ~9000 files / ~117 GB on a 5-paper 200-page run. Nothing in the API
    # reads those files: the review UI, the exporters and ``--resume`` all
    # consume ``manifests/matches.jsonl`` + ``run_output.json``. The
    # default is therefore OFF, and a caller that really wants the
    # per-figure dump opts in through the ``options`` JSON.
    save_intermediate: bool | None = None
    # ---- LLM 5-stage engine overrides ----
    llm_enhanced_mode: bool | None = None
    llm_stage_1: bool | None = None
    llm_stage_2: bool | None = None
    llm_stage_3: bool | None = None
    llm_stage_4: bool | None = None
    llm_stage_5: bool | None = None
    llm_match_samples: int | None = None
    # Task 1.3 (2026-12-19): Stage-4 batch size. None = pipeline default
    # (1 = one match_panel call per panel; >1 batches panels per call).
    llm_match_batch_size: int | None = None
    # 2026-12-19 (review fix): Stage-4.5 batch size, decode-cache cap, and
    # OpenDataLoader full-page OCR zoom. Without these JobOptions fields
    # (pydantic extra="ignore"), API callers' values were silently dropped.
    llm_per_panel_batch_size: int | None = None
    image_decode_cache_mb: int | None = None
    od_ocr_zoom: float | None = None
    # 2026-12-19 (P0/P1): batch caption parsing and provider prompt caching.
    # None = pipeline default (both ON).
    llm_batch_caption_parse: bool | None = None
    llm_prompt_caching: bool | None = None
    # ---- Audit 2026-08-02: LLM morphology Stage-6 (opt-in) ----
    # When True, the pipeline asks LLM for one MorphologyRecord per
    # unique (paper, species) pair with an anchorable Description /
    # Diagnosis section. Privacy: api_redacted → caption-only;
    # local_only → skip entirely.
    llm_stage_6: bool | None = None
    llm_morphology_max_species_per_paper: int | None = None
    llm_morphology_max_context_chars: int | None = None
    llm_morphology_min_caption_chars: int | None = None
    # ---- Paleobiology Database (opt-in) ----
    use_paleodb: bool = False
    paleodb_max_occurrences: int = 25
    paleodb_endpoint: str | None = None
    paleodb_cache_dir: str | None = None
    paleodb_offline: bool = False
    # ---- GBDB offline reference index (opt-in; 2026-10-25) ----
    # Complements PBDB with Chinese-literature occurrence data. Purely
    # local SQLite — no network. See rlpe.gbdb module docstring.
    use_gbdb: bool = False
    gbdb_db_path: str | None = None
    gbdb_max_occurrences: int = 25
    # ---- Round 18 multi-modal geology vision ----
    # When True, SemanticEngine.extract_geology() reads each figure image +
    # caption and emits a structured GeologyLinkRecord. Default ON so
    # web-UI users get all 25 published geology fields populated
    # without having to flip an obscure flag. Operators who don't
    # want the per-figure API cost can pass use_geo_vision=False.
    use_geo_vision: bool = True
    geo_vision_figure_types: list[str] | None = None
    # ---- Core pipeline overrides (previously rendered in the web form but
    # silently dropped by the API) ----
    grobid_url: str | None = None
    ocr_backend: str | None = None  # "paddleocr" | "easyocr"
    num_workers: int | None = None  # 1..32
    hardware_profile: str | None = None
    gpu_workers: int | None = None
    workers_per_gpu: int | None = None
    torch_threads: int | None = None
    cv2_threads: int | None = None
    min_panel_score: float | None = None  # 0.0..1.0
    # ---- Phase 28 caption-pairing page-distance windows ----
    # caption_window: GROBID path lookup window (default 2). Increase
    # when figure numbers in body text are far from the figure.
    # od_caption_window: OpenDataLoader path cross-page limit
    # (default 5). Increase when plates are clustered at the end of
    # the paper or captions sit on the page adjacent to the figure.
    caption_window: int | None = None  # 1..50
    od_caption_window: int | None = None  # 1..200
    # ---- YOLO figure detection ----
    use_yolo_figures: bool = False
    yolo_model_path: str = ""
    yolo_conf_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45
    yolo_device: str = "auto"
    # ---- Phase 29 GROBID retry + OD-fallback knobs ----
    # ``grobid_max_retries`` is the total HTTP attempts; ``grobid_timeout``
    # is the per-attempt request timeout. ``disable_od_fallback`` is the
    # escape hatch for operators who want strict legacy behaviour (visual
    # stub on GROBID failure, no OD retry). Defaults match CLI defaults.
    grobid_max_retries: int | None = None  # 1..10
    grobid_timeout: int | None = None  # 10..3600
    disable_od_fallback: bool = False
    # Task 2.2 (2026-12-19): opt in to incremental row streaming. When
    # True, ``_run_job`` consumes ``RadiolarianPipeline.run_streaming()``
    # and persists each row to the job's result cache as it arrives; the
    # final result is the merged aggregate on ``pipe._last_run_rows``.
    stream_rows: bool = False

    @field_validator("llm_backend")
    @classmethod
    def _validate_backend(cls, v: str | None) -> str | None:
        if v is None:
            return v
        allowed = {
            "transformers",
            "ollama",
            "llamacpp",
            "anthropic",
            # legacy vendor aliases (F17) — accepted and treated as
            # "anthropic" by the pipeline heuristic.
            "MiniMax",
            "MiniMax-m3",
            "minimax",
            "minimax_api",
        }
        if v not in allowed:
            raise ValueError(f"llm_backend must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("llm_fallback_default")
    @classmethod
    def _validate_fallback(cls, v: str) -> str:
        allowed = {"llm", "rules", "stop", "retry"}
        # Legacy spelling accepted and normalised.
        if v in _LEGACY_FALLBACK_ACTIONS:
            return _LEGACY_FALLBACK_ACTIONS[v]
        if v not in allowed:
            raise ValueError(f"llm_fallback_default must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("data_outbound_policy")
    @classmethod
    def _validate_policy(cls, v: str) -> str:
        allowed = {"api_full", "api_redacted", "local_only"}
        if v not in allowed:
            raise ValueError(f"data_outbound_policy must be one of {sorted(allowed)}, got {v!r}")
        return v

    @field_validator("local_model_conf_threshold")
    @classmethod
    def _validate_threshold(cls, v: float) -> float:
        # 0.0 means "always trust LLM"; 1.0 means "never trust LLM"
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"local_model_conf_threshold must be in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("batch_isolation")
    @classmethod
    def _validate_batch_isolation(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if v not in {"subprocess", "inprocess"}:
            raise ValueError(f"batch_isolation must be 'subprocess' or 'inprocess', got {v!r}")
        return v

    @field_validator("hardware_profile")
    @classmethod
    def _validate_hardware_profile(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if v not in {"auto", "gpu", "cpu", "off"}:
            raise ValueError("hardware_profile must be auto, gpu, cpu, or off")
        return v

    # 2026-12-26 (review fix): the thread knobs also have an upper bound
    # (64) in ``rlpe.hardware._validate_override``. The API boundary only
    # checked the lower bound, so ``torch_threads=999`` was accepted here
    # and only blew up inside the running job
    # ("torch_threads must be <= 64") - after a job slot had been spent,
    # with the client seeing a generic pipeline failure. Reject it at the
    # boundary instead.
    # ``gpu_workers`` keeps its lower-bound-only check: its ceiling
    # depends on how many GPUs the host actually has, so that one stays a
    # run-time check.
    @field_validator("gpu_workers", "workers_per_gpu")
    @classmethod
    def _validate_positive_hardware_int(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("hardware worker/thread values must be >= 1")
        return v

    @field_validator("torch_threads")
    @classmethod
    def _validate_torch_threads(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1:
            raise ValueError("hardware worker/thread values must be >= 1")
        if v > 64:
            raise ValueError(f"torch_threads must be <= 64, got {v!r}")
        return v

    @field_validator("cv2_threads")
    @classmethod
    def _validate_cv2_threads(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1:
            raise ValueError("hardware worker/thread values must be >= 1")
        if v > 64:
            raise ValueError(f"cv2_threads must be <= 64, got {v!r}")
        return v

    @field_validator("llm_thinking_budget_tokens")
    @classmethod
    def _validate_thinking_budget(cls, v: int) -> int:
        if v < 0:
            raise ValueError(f"llm_thinking_budget_tokens must be >= 0, got {v!r}")
        if v > 131_072:
            raise ValueError(f"llm_thinking_budget_tokens must be <= 131072 (128K), got {v!r}")
        return v

    @field_validator(
        "llm_max_output_tokens",
        "llm_max_concurrent",
        "llm_timeout_sec",
        "llm_max_retries",
    )
    @classmethod
    def _validate_positive_int(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v <= 0:
            raise ValueError(f"must be a positive integer, got {v!r}")
        return v

    @field_validator("num_workers")
    @classmethod
    def _validate_num_workers(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 32:
            raise ValueError(f"num_workers must be 1..32, got {v!r}")
        return v

    # Phase 28: caption-window validators. Both default to None which
    # lets the pipeline fall back to its own field defaults (caption_window=2
    # for GROBID, od_caption_window=5 for OpenDataLoader).
    @field_validator("caption_window")
    @classmethod
    def _validate_caption_window(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 50:
            raise ValueError(f"caption_window must be 1..50, got {v!r}")
        return v

    @field_validator("od_caption_window")
    @classmethod
    def _validate_od_caption_window(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 200:
            raise ValueError(f"od_caption_window must be 1..200, got {v!r}")
        return v

    @field_validator("min_panel_score")
    @classmethod
    def _validate_min_panel_score(cls, v: float | None) -> float | None:
        if v is None:
            return v
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"min_panel_score must be in [0.0, 1.0], got {v!r}")
        return v

    @field_validator("ocr_backend")
    @classmethod
    def _validate_ocr_backend(cls, v: str | None) -> str | None:
        if v is None:
            return v
        allowed = {"paddleocr", "easyocr"}
        if v not in allowed:
            raise ValueError(f"ocr_backend must be one of {sorted(allowed)}, got {v!r}")
        return v

    # Phase 29: GROBID retry + timeout validators
    @field_validator("grobid_max_retries")
    @classmethod
    def _validate_grobid_max_retries(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 1 or v > 10:
            raise ValueError(f"grobid_max_retries must be 1..10, got {v!r}")
        return v

    @field_validator("grobid_timeout")
    @classmethod
    def _validate_grobid_timeout(cls, v: int | None) -> int | None:
        if v is None:
            return v
        if v < 10 or v > 3600:
            raise ValueError(f"grobid_timeout must be 10..3600, got {v!r}")
        return v

    # Audit 2026-10-21 (B3): the GROBID URL is supplied by the API
    # caller and the server then makes outbound HTTP requests to it.
    # It is therefore validated on EVERY request (never once at
    # start-up): non-http(s) schemes and credential-bearing URLs are
    # always refused, and any host that resolves to a link-local /
    # unspecified / multicast / reserved address is refused too (the
    # classic SSRF payload: the cloud metadata endpoint at
    # 169.254.169.254).
    #
    # Loopback and RFC1918 are ALLOWED by default: GROBID is a local
    # service and the web form pre-fills http://localhost:8070, so
    # blocking them would silently disable the whole GROBID path.
    # RLPE_STRICT_GROBID_SSRF=1 enables the hardened policy (blocks
    # loopback / private as well); RLPE_ALLOW_ANY_GROBID_URL=1 waives
    # the address check entirely. See _validate_outbound_url().
    @field_validator("grobid_url")
    @classmethod
    def _validate_grobid_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        _compat._validate_outbound_url(v, what="grobid_url")
        return v

    # Audit 2026-10-22: the PBDB endpoint is supplied by the API
    # caller and the server then makes outbound HTTP requests to it
    # (``rlpe.paleodb`` builds ``{endpoint}/taxa/list.json`` URLs and
    # calls ``urllib.request.urlopen``). It therefore gets the SAME
    # guard as ``grobid_url`` — it was previously UNVALIDATED, so the
    # endpoint doubled as an internal-network prober (the cloud
    # metadata address 169.254.169.254, RFC1918 hosts, localhost
    # services, ...). Reusing ``_validate_outbound_url`` keeps a
    # single SSRF policy for every caller-supplied URL.
    #
    # An empty / whitespace-only value means "use the default PBDB
    # endpoint" (``rlpe.paleodb.DEFAULT_ENDPOINT``) — it is
    # normalised to ``None`` so the field is dropped from the
    # ``model_dump(exclude_none=True)`` payload exactly as before.
    @field_validator("paleodb_endpoint")
    @classmethod
    def _validate_paleodb_endpoint(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.strip()
        if not v:
            return None
        _compat._validate_outbound_url(v, what="paleodb_endpoint")
        return v

    @field_validator("paleodb_cache_dir")
    @classmethod
    def _validate_paleodb_cache_dir(cls, v: str | None) -> str | None:
        return _compat._safe_paleodb_cache_dir(v)

    @model_validator(mode="before")
    @classmethod
    def _log_unknown_fields(cls, values: Any) -> Any:
        # Pydantic v2 defaults to ``extra="ignore"`` which silently
        # drops unknown keys — a frontend typo (e.g. ``llm_api_kay``
        # instead of ``llm_api_key``) would run the pipeline without
        # the API key with no visible failure. Surface the dropped
        # keys at warning level so the typo is at least visible in
        # the server logs. (We don't use ``extra="forbid"`` because
        # the public API surface is allowed to grow over time, and
        # breaking every consumer on each new field is worse than
        # the silent-drop risk once the warning is in place.)
        if isinstance(values, dict):
            known = set(cls.model_fields.keys())
            # Fields may accept legacy wire names through
            # ``validation_alias``; those are known too, otherwise the
            # legacy spelling would be reported as an unknown field.
            for _f in cls.model_fields.values():
                _alias = _f.validation_alias
                if _alias is None:
                    continue
                _choices = getattr(_alias, "choices", None) or [_alias]
                known.update(str(_c) for _c in _choices)
            unknown = sorted(set(values.keys()) - known)
            if unknown:
                logger.warning(
                    "JobOptions dropped unknown fields: %s (check the frontend / caller for typos)",
                    unknown,
                )
        return values


class FallbackDecisionRequest(BaseModel):
    """User response when the LLM API errors and the pipeline is paused."""

    job_id: str
    action: str  # "llm" | "rules" | "stop" | "retry"

    @field_validator("action")
    @classmethod
    def _validate_action(cls, v: str) -> str:
        # Legacy "gemma4" spelling accepted and normalised.
        if v == "gemma4":
            return "llm"
        if v not in _FALLBACK_ACTIONS:
            raise ValueError(f"action must be one of {sorted(_FALLBACK_ACTIONS)}, got {v!r}")
        return v


class BatchDeleteRequest(BaseModel):
    # Phase 54 audit: M16 — cap per-id length and validate the shape.
    # A previous version accepted up to 200 ids of any length, so a
    # single 800 KB payload (200 × 4 KB strings) could trigger 200
    # concurrent ``root.rglob("*")`` walks. 64 chars matches the
    # hex/UUID lengths RLPE actually generates; the regex keeps typos
    # from accidentally matching valid jobs in subsequent operations.
    model_config = ConfigDict(extra="forbid")
    job_ids: list[str] = Field(..., max_length=200)
    delete_files: bool = True

    @field_validator("job_ids")
    @classmethod
    def _validate_job_ids(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        for jid in v:
            if not isinstance(jid, str) or len(jid) > 64 or len(jid) == 0:
                raise ValueError(f"job_id must be a non-empty string ≤ 64 chars, got {jid!r}")
            # Phase 55 audit MEDIUM-2 fix: reject duplicate job_ids.
            # Previously duplicates passed validation, causing _purge_job to be
            # called twice with the same id — the second call would return
            # 'not_found', making aggregate metrics misleading and the per-id
            # results list show inconsistent states for the same job_id.
            if jid in seen:
                raise ValueError(f"duplicate job_id: {jid!r}")
            seen.add(jid)
        return v


class DeleteRowsRequest(BaseModel):
    # Phase 54 audit: M15 — typed Pydantic request model. The previous
    # raw ``dict[str, list[str]]`` accepted ``{"row_ids": "abc"}`` (a
    # single string) and silently bypassed ``payload.get("row_ids") or
    # []`` — the string flowed straight into ``set(...)`` and then
    # ``if rid in row_ids`` did substring-style membership, producing
    # nonsense "not_found" counts. Pydantic v2 raises 422 on type
    # mismatch and a missing ``row_ids`` becomes a clear validation
    # error rather than a silent no-op.
    model_config = ConfigDict(extra="forbid")
    row_ids: list[str] = Field(default_factory=list)


class LLMConfigRequest(BaseModel):
    """Body for POST /system/llm-config (F17).

    All fields optional:
      - ``base_url`` / ``model``: ``None`` = leave unchanged; a string
        (possibly empty) overwrites.
      - ``api_key``: ``None`` = leave the saved key untouched (so the
        frontend can edit the model without re-typing the key);
        ``""`` = explicitly clear the saved key; a non-empty string
        replaces it.
    """

    model_config = ConfigDict(extra="forbid")
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None


class LLMProviderRequest(BaseModel):
    """Body for POST /system/llm-providers (F18 multi-provider presets).

    - With ``id``: update that preset in place. Without: create one.
    - ``api_key``: ``None`` = keep the stored key on update (required on
      create); ``""`` = explicitly clear it; non-empty = replace.
    - ``name`` / ``base_url`` / ``model`` overwrite when provided.
    - audit 2026-10-22: a missing / empty ``api_key`` on CREATE is
      refused with ``400`` (it used to raise an AttributeError and
      surface as a bare ``500``).
    """

    model_config = ConfigDict(extra="forbid")
    id: str | None = None
    name: str = ""
    base_url: str = ""
    api_key: str | None = None
    model: str = ""


class TestLLMRequest(BaseModel):
    """Body for /system/test-llm — all fields optional, falls back to env.

    Phase F-3 NIT: was ``extra="ignore"`` which silently accepted
    typos like ``api_kye`` (rather than ``api_key``) — the test would
    then proceed with the typo'd field ignored, making the request
    fall back to the env var and pass even when the operator thought
    they had entered a custom key. Aligned with the project's
    general ``extra="forbid"`` convention (e.g. ``BatchDeleteRequest``
    declared further above) so typos surface as a 422 instead.
    """

    model_config = ConfigDict(extra="forbid")
    api_key: str | None = None
    endpoint: str | None = None
    model: str | None = None
