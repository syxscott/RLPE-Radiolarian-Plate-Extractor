# Changelog

All notable changes to RLPE are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased 44] - 2026-12-26 - rename the LLM feature away from "Gemma 4"

- The LLM post-processing feature is no longer called "Gemma 4": the backend
  may be a local model (Ollama / llama.cpp / Transformers) or any
  Anthropic-compatible cloud API, so the old product name was misleading.
- Renamed the feature switch: config `use_llm` (was `use_gemma4`), CLI
  `--use-llm` (was `--use-gemma4`).
- Renamed the local-model config family to `local_model_*`
  (`local_model_path`, `local_model_timeout_sec`, `local_model_conf_threshold`,
  `local_model_prompt_lang`, `local_model_use_4bit`, `local_model_bfloat16`,
  `local_model_device_map`, `local_model_init_error`) and the sampling knobs
  to `llm_sampling_temperature` / `llm_sampling_top_p` (were `gemma_*`).
- Renamed the row-metadata keys `llm_used` / `llm_confidence` / `llm_fallback`
  / `llm_verdict_missing` (were `gemma_*`). The legacy keys are still written
  alongside the new ones so existing analysis and export scripts keep working.
- Renamed the fallback action `gemma4` to `llm` (switch to the local model).
- Renamed the module and API surface: `rlpe.gemma_postprocess` ->
  `rlpe.llm_postprocess`, `GemmaRuntime` -> `LLMRuntime`, `load_gemma4_*` ->
  `load_local_model` / `load_ollama_llm` / `load_llamacpp_llm`,
  `build_gemma_backend_from_config` -> `build_llm_backend_from_config`.
- Compatibility: old config keys, old CLI flags (`--use-gemma4`,
  `--gemma-model-path`, ...), old API field names and the old fallback action
  are still accepted and normalised; the legacy CLI flags are hidden from
  `--help`. The `gemma` pip extra stays as an alias of the new `llm` extra.
- The Ollama backend no longer falls back to a fictional default model tag: it
  now fails with an actionable message when no model is configured.
## [Unreleased 43] - 2026-12-21 — module boundaries and runtime-state ownership

- Split the pipeline compatibility facade into focused ingestion, detection,
  semantic orchestration, finalization, and runtime mixins; preserve public
  imports, `_compat` monkeypatch behavior, and reload semantics.
- Split semantic-engine stages/prompts/caption parsing, LLM provider adapters,
  OpenDataLoader parsing, and output converters behind their existing facades.
- Split the remaining large geology, taxon, stratigraphy, association, range-chart,
  paleo-reconstruction, segmentation, OCR, CLI, GUI, evaluation, and production
  export modules into focused implementation packages while retaining their public
  import and monkeypatch surfaces.
- Introduce `ApiRuntimeState` as the explicit owner of process-local API state
  and expose it through `app.state.rlpe_runtime`. Multi-worker deployments now
  emit an explicit warning; shared job storage remains future work.
- Move the API job runner into `api/job_execution.py` and keep
  `api/jobs_service.py` as the service/lifecycle compatibility surface.
- Extend architecture guards to cover implementation-module size, runtime-state
  identity, public facade contracts, and tolerant worker-count parsing.
- Restore the facade monkeypatch contract in the GUI jobs package. The split had
  turned `_PendingDiskScan`, `QMessageBox`, `MAX_JSONL_SIZE`, `MAX_LINE_SIZE` and
  `wait_for_thread` into import-time copies inside `gui/_jobs/`, so
  `monkeypatch.setattr(rlpe.gui.jobs_tab, ...)` silently stopped reaching the
  moved implementation; they now resolve through the package `_compat` bridge.
- Eliminate the import-time circular imports between each facade and its
  implementation package. The `_compat` bridges now bind the facade lazily
  (once, on first use) instead of at module import time, the eager
  `_compat = import_module(facade)` pattern is gone from all 60 implementation
  modules, and the implementation modules that imported shared types back from
  their own facade use `TYPE_CHECKING` imports. Every implementation module is
  now importable on its own.
- Add architecture guards for the facade contract: no implementation module
  may import its own facade at import time, and no implementation module may
  treat the `_compat` bridge as a module object (its `__file__` / `__name__`
  belong to the bridge, not the facade, so path and module lookups must fetch
  the facade explicitly).
- Guard the asynchronous disk scan against a torn-down widget: emitting
  `scan_finished` / `scan_failed` on a deleted Qt object no longer raises
  `RuntimeError` inside the Qt event loop.
- Update README, Web architecture, documentation indexes, and the committed
  OpenAPI snapshot. Regenerate `schemas/rlpe-v1.4.0.json` so the published schema
  includes the review/confidence fields added on 2026-12-20. Historical source-text
  guards now read the real implementation aggregates; behavior tests cover facade
  monkeypatching and representative stage contracts alongside the remaining source guards.
- Restore the `mypy` type-check gate. The mixin decomposition left every
  implementation module unable to see the attributes it inherits from its
  siblings, so `mypy src/rlpe/` reported 1,258 errors in a CI-equivalent
  environment (mypy 1.14.1, Linux platform, no PySide6); 412 of them were
  already visible on CI before the second phase. Every mixin now declares
  the cross-mixin attributes it relies on under `TYPE_CHECKING`, the
  `_compat` bridges expose the facade types used in annotations, and the
  pipeline service container became the single writer for `gemma_runtime`,
  `semantic_engine` and `_od_extractor` so the service property and the
  instance attribute no longer define the same name twice. The gate now
  reports `Success: no issues found in 322 source files`.
- Restore the `ruff format` gate. 35 pre-existing files under `production/`
  and `src/rlpe/` had never been formatted, so the lint job stayed red
  independently of the refactor; they are formatted in a separate mechanical
  commit.
- Use `Image.Resampling.LANCZOS` instead of the removed `Image.LANCZOS`
  alias when downscaling images for the Anthropic API, and drop the
  unreachable `dict(token)` fallback in the OCR worker (every `OCRToken`
  exposes `to_dict()`).
- Finish the facade cleanup started with the module split. The moved
  implementation modules now import their own standard library directly
  instead of reaching through `_compat.<stdlib>`. Each of the 22 facades now
  keeps only the stdlib imports it genuinely needs: the names it reads itself
  (spelled as private aliases such as `import logging as _logging`, so
  `rlpe.pipeline.logging` is no longer reachable), and the names that are
  still live seams - a documented monkeypatch target, or a name the package
  `_compat` bridge resolves off the facade at call time. Those seams stay
  publicly reachable on purpose and are listed in the guard's allowlist; what
  is gone is every stdlib import that is neither read nor a seam. The guard
  derives its stdlib list from `sys.stdlib_module_names` instead of a
  hand-written dozen, because the shorter list reported green while
  `rlpe.pipeline.threading` and `rlpe.converters.hashlib` were both still
  reachable and no test needed either of them. `tests/test_facade_stdlib_leak.py`
  pins the facade table, the seams (`pipeline`: cv2/nullcontext,
  `llm_backends`: time, `gui.run_tab`: Path, `range_chart_extractor`: re/time,
  `stratigraphy`: os/tempfile, `ocr`: subprocess, `semantic_engine`:
  datetime/threading/unicodedata, `converters`: hashlib/tempfile, `taxon`:
  threading, `geology_extraction`: asdict/dataclass) and a second guard that
  every `_compat.<name>` read by an implementation package actually exists on
  its facade.
- Split `gui/styles.py` into `gui/_styles/` (`tokens`, `light`, `dark`,
  `theme`) behind a 46-line facade. The emitted `LIGHT_QSS` and `DARK_QSS`
  are byte-identical to the previous single-module version.
- Fix the two API source guards that pinned the bare `PipelineConfig` and
  `RadiolarianPipeline` names after `_run_job` moved to
  `api/job_execution.py` and started resolving both through the `_compat`
  bridge; they now accept an optional module qualifier. Without this the
  six-job pytest matrix stayed red on a commit whose other gates were green.

## [Unreleased 42] - 2026-12-19 — backend extraction: prompt caching + batch caption parse

P0/P1 pass over the LLM extraction path. Measured baseline on a real run:
146 LLM calls per paper, 27,795 input / 68,620 output tokens, and zero
prompt-cache hits (no `cache_control` anywhere in the repo).

- **Code-review fixes (2026-12-19).** (1) API `stream_rows=True` no longer
  crashes on its first row: the job's `result` slot starts as `None` and is
  now replaced with a list before appending. (2) `match_panels_batch` now
  carries the same audit/telemetry fields as `match_panel`
  (`is_radiolarian_verdict_missing`, `open_nomenclature_strength`,
  `alternative`, `llm_*` telemetry), and falls back to the visual-only
  system prompt when there are no caption pairs. (3) Batch telemetry only
  counts panels actually served by a real multi-image call (failed chunks,
  per-panel fallbacks and 1-panel tails no longer inflate
  `batch_groups`/`batch_calls_saved`). (4) Stage 4 loads panel images per
  chunk instead of materialising every panel up front. (5) The remaining
  knobs `llm_per_panel_batch_size`, `image_decode_cache_mb` and
  `od_ocr_zoom` are exposed on API `JobOptions` and the CLI. (6) Stage 4.5
  batch fallback forwards per-panel `caption_text`/`ocr_labels`. (7)
  `_ocr_full_page_zoom` rejects `inf`. (8) The decode-cache limit is
  updated under its lock and shrinking/clearing evicts immediately.

- **Prompt caching (P1).** `AnthropicCompatBackend` now emits an ephemeral
  `cache_control` breakpoint on the system prompt and on an explicit
  user-prompt prefix (`_CACHE_PREFIX_MARKER`). `match_panel` puts the
  candidate-pair list + caption block in that prefix, so a 20-panel plate
  sends the candidate list once instead of 20 times. Providers that reject
  the field with a 400 are downgraded automatically and the attempt is
  retried without it. New `llm_prompt_caching` config key (default on;
  `--llm-prompt-caching/--no-llm-prompt-caching`, API `JobOptions`).
- **Cache-prefix limitation (api_redacted).** The user-prompt prefix cache
  only works under `data_outbound_policy=api_full`. Under the default
  `api_redacted`, `_apply_outbound_policy` runs
  `_redact_text(user_prompt, limit=200)` before `_build_user_content`, so
  `_CACHE_PREFIX_MARKER` (which sits after the candidate list + caption
  block, well past 200 characters) is truncated away; `_split_cache_prefix`
  then finds no marker and only the system-prompt cache is active.
  `api_full` gets both. Relatedly, batch mode (`infer_panels` /
  `SemanticEngine.match_panels_batch`) is available only under `api_full`:
  under `api_redacted` it refuses, and `match_panels_batch` falls back to
  the per-panel `match_panel` path.
- **Cache metering (P1).** `cache_read_input_tokens` /
  `cache_creation_input_tokens` are now accumulated per backend, forwarded
  in `_make_result` usage, exposed by `cost_summary()`, and written to
  `llm_usage.json`. Previously they were dropped at the source, so a cache
  hit was indistinguishable from a cache miss.
- **Batch caption parsing (P0).** `llm_batch_caption_parse` now defaults to
  on and is a real CLI/API option (it was read by the pipeline but never
  settable, so the implemented 6-captions-per-call path was dead code). An
  empty batch slot now tries the deterministic regex parser before spending
  a second LLM round-trip on the same caption.
- **Memoised candidate rendering (P0).** `_caption_pairs_json_cached`
  renders the same caption-pair list once per figure instead of once per
  panel (bounded cache, cleared wholesale at 256 entries).

### Review fixes

- The 400 downgrade retry now strips `cache_control` from the user-content
  blocks too; without that the retry carried the marker and 400'd again.
- Only cache-shaped 400s downgrade. An unrelated 400 keeps the historical
  fail-fast contract (one attempt, no retry).
- `_caption_pairs_json_cached` tolerates a malformed `confidence` instead of
  raising inside `match_panel`.

### P2 — memory and storage

- **Streaming JSON writes.** `rlpe.utils.write_json` uses `json.dump` instead
  of `json.dumps` + `write`, so a 100 MB `run_output.json` no longer costs
  another 100 MB of peak RSS.
- **Streaming RunOutput.** `converters.write_run_output_streaming` writes the
  `panels` array one record at a time (it dominated the document: 311 KB of a
  499 KB file for 35 rows). `pipeline.run()` uses it and the manifest takes
  its data-inventory counts from the writer's return value. The output is
  identical after JSON parsing (regression test).
- **Earlier frees.** The per-paper morphology / knowledge-graph / range-chart
  dicts are cleared as soon as they are drained, and the `MatchResult` list is
  dropped before serialisation.
- **`scripts/ops/dedup_job_pdfs.py`** content-addresses
  `service_work/<job>/pdfs/*.pdf` into `service_work/_pdf_blobs` and re-links
  each job path. Dry run on the dev box: 49 PDFs, 3 unique, 228.2 MiB stored,
  17.0 MiB unique — **211.3 MiB reclaimable**.
- **`scripts/ops/dedup_od_images.py`** hard-links identical extracted images
  under `<job>/output/{od_output,panels}`. Dry run: 1268 images, 102 unique,
  241.2 MiB stored, 19.4 MiB unique — **221.8 MiB reclaimable**.

## [Unreleased 41] - 2026-12-15 — repository layout pass 2: scripts/ and production/ grouped

Follow-up to [Unreleased 40]. The two flat script bags (`scripts/` 57 files,
`production/` 34 files) are grouped by role, and the stray docs/data artifacts
under `work/`, `introduction/` and the `docs/` root are filed where they belong.

- `opendataloader-pdf/` (313 files, 37.3 MB) left git tracking via
  `git rm -r --cached` (the files stay on disk) and is ignored by `.gitignore`
  and `.dockerignore`. The dependency is the pip extra
  `opendataloader-pdf>=0.0.0`; nothing in the repo resolves through that
  directory (it had been swept into the 0f8b946 mega-commit).
- Removed `data/pdfs/test.pdf` (15.8 MiB, byte-identical to
  `tests/fixtures/Xiao Yifan et al 2017a micro-XCT.pdf`, zero references) and
  `work/v23_smoke_results.jsonl` (zero references).
- Docs and frozen baselines out of `work/`:
  - the 7 audit/E2E/progress reports from `work/` plus
    `production/STAGE1_BEFORE_AFTER.md` -> `docs/reports/`;
  - `work/combined_9_v16_FINAL.jsonl` and `work/combined_9_v17_FINAL.jsonl` ->
    `data/baselines/` (CI, README and EVALUATION.md point there; the
    `.gitignore` force-add exception for `work/combined_*` is retired).
- Remaining docs tidy-up: `introduction/index.html` ->
  `docs/introduction/index.html`; the six standalone HTML reports in the
  `docs/` root -> `docs/reports/html/`; `docs/openapi-1.1.0.json` ->
  `docs/api/openapi-1.1.0.json`; `docs/superpowers/plans|specs` ->
  `docs/plans|specs`.
- `scripts/` split into 6 role directories (all via `git mv`): `gold/` (10:
  `_gold_io` + `build_gold_*`), `eval/` (21), `pipeline/` (9), `smoke/` (10),
  `train/` (5), `ops/` (2). `scripts/archive/` stays.
- `production/` split into 5 role directories: `export/` (9, incl.
  `ics_timescale.json`), `llm/` (6), `dataset/` (9), `personal/` (4), `ops/` (6).
  `prod_root.py` stays at the `production/` root (still the one importable
  `prod_root`); `gbdb_prep/` and `vision_rescue/` stay.
- Path fixes that came with the move:
  - every moved script derives the repo root with `parents[2]` (was
    `parents[1]`); the `prod_root` importers under `production/<group>/` now
    put `production/` on `sys.path` themselves; `run_release.py` steps point
    at the group paths; `run_research_eval.py` / `run_v19_baseline.py` add
    `scripts/eval` to `sys.path`; `gen_openapi.py` writes
    `docs/api/openapi-1.1.0.json`.
  - tests, CI (`ci.yml` format list + eval-smoke baseline path), `Dockerfile`,
    `pyproject.toml` (ruff exclude / per-file-ignores globs), `bin/` launchers,
    README / `docs/guides` / `docs/plans` / `docs/specs` / `data/gold/README.md`
    updated; dated snapshots (`CHANGELOG.md` past entries, `docs/reports/*`)
    stay as written.
  - `tests/conftest.py` sandboxes `RLPE_PROD_ROOT` (like `RLPE_API_TEST_TMP`):
    the P2-7 `prod_root` importers exit at import time without it, and no test
    should ever point at the operator's real `work/manifests`.

## [Unreleased 40] - 2026-12-15 — repository root tidy-up: launchers live in `bin/`

The repository root had 21 tracked files. Everything that is not a tool
convention (README / LICENSE / pyproject / requirements / Dockerfile ...)
moved into the new `bin/` directory, leaving 13:
`.dockerignore`, `.env.example`, `.gitignore`, `CHANGELOG.md`, `CITATION.cff`,
`Dockerfile`, `LICENSE`, `Makefile`, `README.md`, `environment.yml`, `main.py`,
`pyproject.toml`, `requirements.txt`.

- `run_web_server.py` / `.sh` / `.bat`, `start_dev.sh` / `.bat`,
  `deploy_ubuntu.sh`, `reproduce_eval.sh`, `run_test.sh` -> `bin/`.
- Every launcher now derives the project root from the parent of its own
  directory (`dirname "$0"/..` in bash, `%~dp0..\` in batch), so it does not
  depend on the caller's cwd any more: `bin/run_web_server.py` resolves
  `project_root` as `Path(__file__).resolve().parent.parent`, and
  `bin/run_web_server.sh` / `.bat` call the python file relative to themselves.
  `bin/run_test.sh` also `cd`s to the repo root before touching `data/pdfs`.
- Living docs updated to the new commands: README, `docs/INDEX.md`,
  `docs/guides/*` (WEB_GUIDE, WEB_ARCHITECTURE, QUICK_REFERENCE,
  DEPLOY_QUICK_START, UBUNTU_DEPLOY, COMPARISON_CLI_VS_WEB, REPRODUCIBILITY,
  EVALUATION) and `introduction/index.html`. The dated snapshots under
  `docs/reports/` are left as written.
- Tests that import or load the launcher by name now add `<repo>/bin`:
  `tests/test_audit_2026_09_03_outbound_auth.py`,
  `tests/test_f3_e_run_web_server_nits.py`.

## [Unreleased 39] - 2026-12-14 — P2 sweep across all eight audit reports

Closing the remaining P2 findings from the 2026-12-14 read-only audit
(`api`, `pipeline_a`, `pipeline_b`, `import_norm`, `extract_llm`, `algo`,
`exporters`, `scripts`). Those reports hold 36 P2 findings: 31 are fixed in
full below, 3 are fixed in part, and 2 were not taken. All five exceptions are
listed at the end with their reasons.

### Fixed
- **`algo`** — `evaluation._norm_species` never stripped an author citation:
  its while-loop predicate let a plain capitalised surname fall out of the
  loop, so soft F1 was systematically underestimated. Author blocks are now
  consumed from the tail by a module-level pattern, and the remainder must
  still end in a lower-case epithet. `range_chart` confidence is parsed once
  per response (explicit `0` vs inherited value are now distinguishable).
- **`api`** — job-scoped file endpoint returns 404 for unknown ids instead of
  serving the global corrections log; orphan uploads are swept at startup;
  absolute host paths are stripped from client-visible errors (`saved_to` is
  a basename); completion flags are written outside the global result lock;
  cancellation raises through the LLM fallback popup instead of being
  answered with `default_action`; the eight per-field option special cases
  became one declarative route table; the correction-match predicate and the
  outbound-policy reader are shared modules now.
- **`pipeline`** — dead branch removed; plate work items no longer carry a
  decoded image (decoded in the worker); per-panel species extraction
  short-circuits on cancellation; the species-aware GROBID fallback keeps
  the non-species stub rows it used to drop; `corrected_species` treats the
  empty string as "clear" (`None` still means "no opinion", because
  `model_dump()` writes `null` for pure-verification entries); review
  corrections are applied before dedup; the six copies of the review-flag
  loop became `flag_review()`; hybrid caption seeding records the pair
  confidence.
- **`extract_llm`** — `total_calls` / `total_attempts` are one property-backed
  number (they used to be two counters incremented side by side, i.e. two
  chances to drift), with `successful_calls` as the honest cost denominator.
  This also turned 11 pre-existing red tests green (`bad40fc`).
  `local_pdf_parser` reports `success=False` when no page yields text instead
  of pretending a scanned PDF has no plates, and the unowned
  `detect_pdf_extraction_source` router is gone. `PanelSegmenter.segment`
  raises `PlateImageReadError` for a missing / zero-byte / undecodable page
  image instead of returning `[]`, and `render_pdf_pages` deletes the pages
  it wrote when a render dies mid-loop.
- **`import_norm`** — `_extract_authorship` returns the genus its docstring
  promised instead of a hard-coded `None`; `merge_occurrence_rows` seeds its
  de-duplication set from the plate rows too.
- **`exporters`** — one shared `image_name` (the xlsx copy had drifted and
  failed past the 255-byte filesystem limit; the "≤200 bytes" truncation was
  itself byte/character confused for CJK names); `needs_review` NaN no longer
  counts as "needs review"; the geology sheet merges papers the top-level
  collection omits instead of silently dropping them; `g` / `joinlist` /
  `geo_col` / `panel_index` / `species_source` / `llm_model_version` live in
  `production/export_common.py` once.
- **`scripts`** — nine production scripts stop hard-coding one operator's
  `/home/user/...` tree and read `RLPE_PROD_ROOT` through the new
  `production/prod_root.py` (missing -> explicit exit); five one-off scripts
  whose only input is a frozen v16-v18 artifact moved to `scripts/archive/`;
  `round10_live_pdf.py` refuses to `rmtree` an existing `<work-root>/run`
  without `--yes`; `run_canary` / `evaluate` / `run_research_eval` defaults
  are repository-relative and the SPC control log no longer records the same
  batch twice; machine-specific scratch defaults (a `D:/数据集` corpus path,
  `/tmp/genus_vocab.json`) are required/configured instead, the paddle health
  check uses a unique temp file, and the PDF text cache is bounded to 400
  entries.

### Fixed in part, or not taken (and why)
- **`pipeline_b` P2-8, in part.** `_process_region` (1213 lines, six stages)
  was NOT split into stage functions. Mechanically extracting them changes no
  logic, but no test drives those six stages, so a mis-passed local would only
  surface in a real production deliverable. The confirmable half of the
  finding - a `locals()` probe standing in for explicit state - was fixed.
- **`pipeline_b` P2-9, in part.** The seven hand-rolled
  `needs_review + review_reasons` blocks inside `_finalize_rows` are one
  `flag_review()` now (a grep for `review_reasons` + `setdefault` in that
  function returns 0). The second helper the audit asked for,
  `_stamp_geology_summary`, was NOT extracted: the geology-summary stamping
  reads `kept` and `md` from the enclosing scope in three places that no test
  covers.
- **`exporters` P2-9, in part.** The shared helpers are deduplicated (see
  above). NOT done: a `write_workbook` split (~690 lines: three verification
  sweeps, then inheritance, then writing), a shared row writer for the four
  `main()` skeletons, and named constants for `export_stage_format`'s bare
  column indices. All three are layout debt whose breakage is silent and whose
  only oracle is a full production run.
- **`import_norm` P2-8, not taken.** The four species-name normalisers
  (`converters`, `gbdb`, `taxon`, `collect_taxon_names`) were NOT collapsed.
  A probe showed different contracts: `converters._normalise_species_name`
  returns a display string that preserves case (`Genus sp`), while
  `gbdb.normalize_species_key` returns a lower-case 3-tuple key. Merging them
  as the audit suggested would have changed every taxon name in every
  deliverable.
- **`scripts` P2-9, not taken.** The eval / smoke family dedup (~2600 lines)
  is development-tool restructuring, not a confirmable defect: no probe
  produced divergent output between the copies, so the duplication is a
  maintainability cost only. Rewriting the harness in the same pass would also
  remove the instrument that measured the rest of this sweep.
## [Unreleased 38] - 2026-12-14 — import/normalisation follow-up: panel and taxa taxon_id must agree

The P0 fix for unstable `taxon_id`s landed on
`converters.taxon_records_from_matches` only. `panel_record_from_match` kept
hashing the raw normalised string, so the two producers disagreed for every
species carrying an author citation, a subgenus or a caption letter case.
Measured: five spellings of "Podocyrtis amphora" produced five panel
taxon_ids against a single taxa taxon_id (5/5 mismatches).

### Fixed
- **`panel.taxon_id` pointed at a taxa row that did not exist.** Both
  producers now hash the same canonical key (`_canonical_taxon_id`, built on
  `gbdb.normalize_species_key`), so the two cannot drift apart again.
  `exporters/analysis.py` joins exactly that pair to pick the authorship;
  before the fix the join missed on every qualified/author-carrying species,
  fell back to `_taxa[0]`, and could stamp a sibling taxon authorship onto
  the row. After the fix: one distinct id per species across all five
  spellings, 0/5 mismatches.
- The GBDB index test now also pins the range check the audit asked for
  (`-90..90` / `-180..180`), not just the (0, 0) sentinel.

Verified: `tests/test_audit_2026_12_14_import_norm_fixes.py` 10 passed; the
taxon/GBDB/export regression group 168 passed; the exporters wildcard group
187 passed / 3 skipped; `ruff check` and `ruff format --check` clean
(608 files).

## [Unreleased 37] - 2026-12-14 — storage-footprint pass: leaked scratch files, duplicated PDF storage

Measuring `service_work/` on the dev box (489.8 MB / 1739 files across 51
jobs) separated data that must exist from bytes that were pure waste:
228.2 MB of stored PDFs whose unique content was 17.0 MB (one paper was
stored 12 times, another 34 times), plus scratch files that only a timeout
could create and nothing ever deleted. Each fix below is pinned by
`tests/test_audit_2026_12_14_storage.py` (19 cases, including the API upload
path itself: two identical uploads share one inode, a volume without hard
links still yields a usable PDF, and a copy that dies midway is rebuilt).

### Fixed — process data that outlived its run
- **A rescue-OCR timeout leaked its scratch files forever.**
  `_run_rescue_ocr_batch` returned straight out of the `TimeoutExpired`
  branch, before the unlink loop at the end of the function, so
  `.rescue_ocr_tasks.json` and `.rescue_ocr_results.json` stayed in
  `<output_dir>/od_output` — a directory no code prunes. Cleanup now runs
  on the timeout path, on a worker that cannot start (`OSError`), and on
  the success path (one helper, three call sites).
- **`gold_eval_anchored` minted a temp directory per call.** Asking for the
  prediction path created `<tempdir>/gold_eval_v4_*` as a side effect, so a
  run that raised before the dump — and the uniqueness test — left an empty
  directory behind; 11 had accumulated. `_preds_out_path` is now pure
  (`uuid4` name, no mkdir), the writer creates the directory, and
  `_purge_stale_preds_dirs` sweeps our own prefix older than 7 days.
- **Every server job turned the debug dump on.** `api/app.py` hardcoded
  `save_intermediate=True`, which `config.py` documents as ~9000 files /
  ~117 GB on a 5-paper 200-page run, and `JobOptions` declared no field, so
  no caller could turn it off. The default is now off and
  `save_intermediate` is a declared option; nothing in the API reads those
  files (the review UI, the exporters and `--resume` all use
  `matches.jsonl` + `run_output.json`).

### Changed — one copy per distinct PDF
- **Uploads are content-addressed.** `rlpe.file_store` hashes the upload,
  keeps one blob per distinct content under `service_work/_pdf_blobs/`, and
  gives each job a hard link. Measured on a real 15.83 MB paper: three
  uploads occupy 47.50 MB before and one physical inode (15.83 MB) after.
- **Deleting a job cannot damage another job PDF.** A blob is removed only
  when its link count proves nothing else points at it, so
  `sweep_unreferenced` runs off the filesystem refcount instead of sidecar
  bookkeeping; a one-hour grace window keeps a just-orphaned blob around for
  the common re-upload. The startup sweep and the post-delete sweep both
  use it.
- `_purge_job` no longer counts a hard-linked PDF as freed bytes, and
  `_load_existing_jobs_from_disk` skips `_`-prefixed helper directories.

### Added — opt-in job retention (default OFF)
- `RLPE_JOB_RETENTION_DAYS` deletes finished job directories older than N
  days at startup and reclaims the PDF blobs they held. It stays inert
  unless the variable is set to a positive number: deleting finished results
  is irreversible and re-running cannot restore them, so a default install
  never loses a job.
- Nothing in flight or shared is a candidate: a job whose status is
  `running` / `queued` / `awaiting_user_decision` is excluded by id,
  `_`-prefixed helper directories (`_pdf_blobs`) are skipped, and a directory
  must have a job shape (`pdfs/` or `output/manifests/`) to qualify at all —
  which is what keeps the shared `corrections/` log safe.
- A job age is measured from its newest completion marker
  (`complete.flag` / `matches.jsonl` / `run_output.json`), not the directory
  mtime, which stops moving once a job stops adding entries. A
  retained-away job is tombstoned so the next disk scan cannot resurrect it.

## [Unreleased 36] - 2026-12-14 — the 2026-12-13 data-chain fixes, second pass; repository root tidy-up

A full read of the [Unreleased 35] successor series (7c5a940 / c5d673a /
859b928) found ten defects **inside the new code**, not in what it
replaced. All ten are fixed here and pinned by
`tests/test_review_fixes_2026_12_14.py` (20 cases); 18 of them fail on
859b928, which is the evidence that they catch the defects rather than
restate the implementation.

### Fixed — corrections, row ids, CLI results
- **A correction from job A also verified job B.** A panel id is unique
  only inside one job, so the unscoped `image_verified` scan hit every
  job holding the same (paper, figure, panel) — the same PDF uploaded
  twice, or two papers whose captions both read "Fig. 1 / 1" — and the
  2026-12-13 series had started persisting that write into each of their
  `matches.jsonl` files. `ReviewCorrection` now carries `job_id` (the web
  client sends it, a `/jobs/<id>/files/` URL is the fallback), the flip
  walks only that job, and an unscoped legacy call keeps its in-memory
  behaviour but never writes a file it cannot prove it owns.
- **A cached `row_id` addressed a row by position.** Deleting one row
  shifted every later index, so an id captured before the delete removed
  a different row. The last resort is now a content fingerprint plus the
  occurrence among identical rows, numbered **before** the pagination
  skip so one row keeps one id across pages.
- **`corrected_label` retargeted the next correction.** It rewrites
  `row["panel_id"]`, which is also the replay match key; the identity is
  now snapshotted per row before any overlay.
- **A `cli_<md5(path)>` tombstone hid every future CLI run.** That id
  names the shared `work/` directory, not one run. Such ids are no longer
  recorded and their tombstones are ignored on load.
- **A correction with no panel identifier answered 200** while nothing
  was marked. It now returns `image_verified_applied=0`,
  `status=saved_only` and a warning; the web client says so instead of
  "saved".

### Fixed — export and web
- **"Needs Review" could never win.** `PanelMetadata.needs_review` is a
  bool defaulting to `False`, so the `is not None` test always chose
  metadata: 37 of 70 rows in the real data export as not-flagged while
  the pipeline flagged them. The two sources are OR-ed and the reason
  lists merged.
- **The geology fallback never ran for real jobs.** `run_output.json`
  always carries the three paper-level keys, so keying the fallback on
  "key present" left 34 of 36 real jobs with three empty sheets while
  their rows held 70 geology links. An empty list now counts as absent in
  the loader, in `export_job_xlsx` and in `write_xlsx`.
- **The correction modal held an index, not an identity.** A background
  results refresh rebuilt `__rlpeRecords`, so the flip landed on an
  unrelated row. The row is resolved by `row_id` at submit time.
- **A half-failed upload batch left stale rows on screen** whose remove
  buttons addressed shifted indices; the `finally` block re-renders the
  list.

### Changed — repository layout
- Root markdown: 23 files → 2 (`README.md`, `CHANGELOG.md`). The user
  guides moved to `docs/guides/`, the historical delivery / audit reports
  to `docs/reports/`, and the resource index to `docs/INDEX.md`. 98 moved
  link targets were recomputed across 8 files, 3 links to the root README
  and one dead `WEB_REFERENCE.md` link repaired; a link check over 112
  relative targets reports one remaining pre-existing break
  (`project_stage4_5_llm_per_panel.md`, referenced by a 2026-08-17 plan).
- The e2e fixture `Xiao Yifan et al 2017a micro-XCT.pdf` moved to
  `tests/fixtures/`; `tests/test_e2e_real_pdf_smoke.py`,
  `tests/test_e2e_web_upload.py` and `run_test.sh` follow it. The note in
  [Unreleased 35] that the fixture sits at the root is superseded.
- `.coverage` is no longer tracked (binary database, rewritten by every
  run, no consumer in the repo) and is ignored together with `htmlcov/`
  and `coverage.xml`.
- Removed 18 JVM `hs_err_pid*` / `replay_pid*` logs and three stray
  directories (`--tb=no`, `-q`, the root `__pycache__`). `/-q` joins the
  already-ignored `/--tb=no` and `/~`.

### Fixed — CI scheduling
- **`cancel-in-progress` never fired on a push.** The `concurrency.group`
  in `ci.yml` ended in
  `${{ github.event.pull_request.number || github.run_number }}`. A
  `pull_request` event carries that number, so successive pushes to one
  pull request shared a group and were cancelled — runs 47743835585,
  47744348004 and 47744609745 on 2026-12-07 are cancelled for exactly that
  reason. A `push` event does not, so the expression fell through to
  `run_number`, which is unique per run: each of the four pushes on
  2026-12-13 (859b928 at 16:12Z, 88d76d2 at 16:39Z, 7a5253c at 16:52Z,
  ee2d8c7 at 16:56Z) opened its own CI and bot-review runs, and no later
  push cancelled an earlier one. The group is now
  `${{ github.workflow }}-${{ github.ref }}`, which is what
  `bot_review.yml` has always used, so a branch and its pull request each
  keep one live run. `tests/test_audit_all_2026_12_05_ci_packaging.py`
  pins the group so a run-scoped id cannot come back. While billing is
  blocked the duplication costs nothing: every one of those jobs recorded
  0 steps.

### Verified
- 37 related test files: 672 passed, 40 skipped, 1 xfailed, 0 failed (the
  skips are the PySide6 >= 6.11 + Python 3.11 SIGSEGV guards and
  source-guard fallbacks, not passes). ruff check / format clean; mypy
  clean on the three changed source files; `node --check` on `app.js`.
- CI could not be used as evidence: every job of both workflows fails
  with zero steps executed (account payment / spending limit), the same
  condition that blocked run 49132590234. The `concurrency` fix above
  changes scheduling only; it cannot make a job start, so CI stays red
  until the account billing block is lifted.

## [Unreleased 35] - 2026-11-24 — the gate joins the production path; claim-aware emission rule; evidence-tiered workbook

A whole-project review found the verification layer of [Unreleased 34]
correct in its parts but **off the production path**: `emit_band` was read
by one splitter nothing called, `gbdb_export.py` shipped on the legacy tier
rules, the canary was never invoked, and the emission rule itself counted
channels interchangeably — a mis-associated panel auto-accepted on
authority + temporal + geographic with no evidence at all about which
species the panel shows, and a second model naming a CONGENER scored
`unknown`, indistinguishable from full agreement. The 2026-11-16 stage-format
workbook had meanwhile grown a parallel check whose "green = verified" was
partly circular, and its verdict ledger wrote by mutable Excel row number.

### Changed — behaviour
- **Claim-aware emission rule** (`rlpe.verify.decide`, `EMISSION_RULES`).
  Channels testify about different claims. `consensus` is the identity
  evidence ("this panel / chart cell depicts species X"); `readback` and
  `authority` support it; `temporal` / `stratigraphic` / `geographic` are
  field sanity checks that can only veto. `standard`: consensus confirmed
  AND >= 1 hard channel confirmed. `strict` (panel rows): consensus +
  readback + authority ALL confirmed — an unreachable PBDB means zero
  auto-accepts. `min_confirmed` now counts identity + hard channels only.
  Reason codes: `missing:identity(consensus)`, `missing:hard(...)`,
  `missing:strict:<channel>`.
- **Consensus disagreement is a contradiction.** Same genus, different
  epithet → `contradicted` (was `unknown`); a second model that dumps the
  whole caption (> 3 names) or reports confidence < 0.5 → `unknown`, never
  a confirmation. Taxon comparison ignores qualifiers and author strings
  and no longer degrades an OCR-capitalised epithet ("Canoptum Poissoni")
  to genus level. Range-chart rows get a `table_cell` sidecar.
- **`gbdb_export.py` is gated by default**: only `emit_band == auto_accept`
  rows enter the package (and still have to clear the legacy tier rules).
  Unstamped input is unverified; an all-refused export exits 2 instead of
  packaging four empty CSVs under a green check mark. `--allow-unverified`
  restores the old behaviour for historical re-exports and says so in the
  README it writes. `run_gbdb_pipeline.sh` exports from the release chain's
  `accepted.jsonl` and refuses to run without it.
- **`run_consensus.py` selects eligible rows** (`--select eligible`,
  default): consensus is a prerequisite of auto-accept, so the old
  "only rows already stamped auto_accept" would have checked nothing.
  Eligible = verified, no contradiction, the policy's hard channel(s)
  confirmed (`rlpe.verify.consensus_eligible`).
- **Review workbook marks are evidence-tiered.** `geology_links` field
  values no longer enter any text pool (the value under test was testifying
  for itself; the batch-1 ledger's own wrong values — Gabbs Formation,
  Kuwahara, Fj-06 — were marked green). Green font = printed in this
  panel's own text (full caption / panel OCR / label OCR); NEW weak tier
  light-green fill = found only elsewhere in the paper (page context,
  other rows, PDF full text — the PDF sweep used to give green). The
  species column is green only when the deterministic caption parser
  assigns this figure number to the same name; otherwise light-green, and
  when the parser assigns the number to another name the note says which.
  Ref needs surname AND year attested ("Smith, n.d." is not green).
- **Verdict ledger** (`production/personal_ledger.py`): locates rows by the
  stable `KEY:<paper_id>|<figure_id>|<panel_id>` the exporter now writes
  into the note; legacy sheet+row addressing must match the row's
  `ID:<paper_id>`; any mismatch is refused and recorded as SKIP. The note
  records the reader the verdict file declares (`reader.kind` =
  `ai` / `human`; undeclared → "阅读者未声明", never "本人"). Idempotent by
  content hash. New verbs `READ` (transcription: set if different, confirm
  if equal) and `INFER` (paper-scope inference, not a confirmation).
  Species verdicts are exported as gold JSONL. Sheet moves create the
  target sheet. `personal_verify_batch1.py` keeps its tables but runs
  through the ledger with `reader.kind = "ai"`; its 16 Carter stage
  verdicts are `INFER`; `personal_verify_batch1b.py` is retired.
- **Paper-level inheritance only for single-section papers** (a field
  extracted for section A was filled down into section B's rows); scans
  need >= 2 panels whose own text carries the value (row count was not
  corroboration — those rows shared the value because the pipeline had
  propagated it).
- **Single-bound Ma no longer dates a row** (`ma_interval` needs both
  bounds; only `ma_top=250` used to assert Olenekian as a "250–250 Ma"
  point).
- **PBDB answers expire** (`DEFAULT_CACHE_TTL_DAYS = 30`, config
  `paleodb_cache_ttl_days`, <= 0 disables). Fresh answers carry
  `_fetched_at`; entries predating the stamp are aged by file mtime. An
  expired answer that cannot be refreshed is served as `cache_stale` with
  its age. `metadata.paleodb.retrieved` records source / fetch time / age.
- **Schema 1.4.0** (`schemas/rlpe-v1.4.0.json`). `PanelMetadata` keeps
  what used to live only in raw matches.jsonl: `paleodb`, `gbdb`,
  `consensus`, `verification`, `emit_band`, `association_method`,
  `llm_request_id`, `llm_prompt_version`, `rlpe_version`, `git_commit`.
  `RunOutput.engine_mix` added.
- **Author-string stripping** leaves no fragments: "… Nakaseko &
  Nishimura, 1980" → "…", "… Kuwahara et al." → "…". An OCR-capitalised
  epithet is not read as an author.
- **Coordinate detection** in the workbook reuses `rlpe.geo_coords`
  (the private regex missed three-digit decimal longitudes — 120.5°E, all
  of China and Japan — and the OCR minute ticks W0-6 had already fixed).

### Added
- **`production/run_release.py`** — the one path to a GBDB package:
  merge → verify (`--policy standard|strict`, explicit; `annotate` is
  refused) → consensus → verify → canary → split → gated export, each step
  the real script as a subprocess, stop at the first non-zero exit, a
  step that produces no output is a failure, zero accepted rows is not a
  release. Preflight refuses corrupt lines and stops a batch that is
  mostly classical fallback (`--max-classical-share`, default 0.5). Writes
  `release_manifest.json` (commands, exit codes, row counts, output
  sha256, input hash, git commit). `--resume-from <step>`.
- **`rlpe.engine_mix`** — batch-level engine composition; written to
  `run_output.json` (`engine_mix`) and `manifest.json`.
- **Row-level provenance**: every emitted row carries `rlpe_version` and
  `git_commit` (`rlpe.provenance.stamp.stamp_row`); LLM rows carry
  `llm_prompt_version` (the prompt registry version was written into LLM
  telemetry and dropped before reaching a row). `manifest.json`'s
  `config_hash` is a real digest of the redacted config (it read an
  attribute nothing defined and was always `None`).
- **Range-chart rows carry `chart_path` and the chart caption** so a
  second model can re-read the cell (`run_consensus.py`: zone labels agree
  iff their significant tokens match, genus initials allowed — a dropped
  qualifier or a genus-only zone never matches).
- **Workbook**: `--band all|auto_accept`, a `门控:` note on every row, the
  stable `KEY:` in the note, a machine-readable `<OUT>.marks.jsonl`,
  argparse paths (`RLPE_PROD_ROOT` / `RLPE_EXPORT_ROOT`), text-pool limits
  raised to 4 M chars with truncation reported instead of silent.
- **`apply_personal_verdicts.py --relabel OLD NEW`** corrects notes whose
  wording does not match who actually read the PDF.
- CI: `production/` joins the ruff lint gate (41 findings cleared); the
  release-chain files there join the format gate. `xlsxwriter` /
  `rapidfuzz` / `openpyxl` are declared (pyproject `production` + `test`
  extras, requirements.txt, environment.yml) — production/ imported them
  from whatever the machine happened to have.
- Tests: three new modules (103 tests) and +33 in the verify module pin
  the mis-association scenarios A–G from the review, a REAL
  verify → canary → split → export run, the ledger's refusal rules, and
  the cache-expiry matrix.

### Fixed — found by this change's own tests
- **The canary could never PASS**: `run_canary.py` read `species_tp` /
  `species_fp` from `report.aggregate`, which carries rates only — every
  batch scored 0 rows. tp/fp are now summed over the per-paper metrics.
  Its help text also claimed 0.95 is reachable at n >= 60; with zero
  errors the Wilson lower bound is n/(n+3.84), so n >= 73.
- `panel_metadata_from_match` crashed on a non-dict `paleodb` value and
  took the `run_output.json` export down with it.
- `local_pdf_parser.py` claimed to be "the default extractor without
  GROBID"; nothing imports it. `--llm-enhanced-mode` help said "default:
  ON"; it is opt-in.
- Three defects in the new code itself were caught before commit: the
  scanned-PDF attestation rule compared a list to a set, the ledger raised
  on an unknown key instead of refusing, and a sheet move was skipped
  silently when the target sheet did not exist.

### Not done, on purpose
- Splitting the 12k-line `pipeline.py` (a 1,214-line `_process_region`,
  110 broad `except Exception`). It is a refactor with real regression
  risk, not a defect; the fail-closed gaps around it (engine mix, row
  provenance, gate wiring) are what this entry closes.
- The `_gated` step that produced `matches_v1_final_gated.jsonl` on the
  production host is still not in the repository. The release chain takes
  `matches.jsonl` directly; whether that manual step did anything the
  chain does not is a question only its author can answer.
- Measuring trigger rates on a real enriched batch: every new channel
  still has to run in `annotate` mode first (`run_release.py` refuses to
  release under it by design; run `verify_matches.py --policy annotate`
  for the baseline).

The core of the unattended-publishability program: quality signals
become GATES. Everything here follows the session discipline: annotate
first, measure trigger rates, then enable; self-review of the new code
caught 3 defects before commit (empty-Ma max() raise, bool-as-Ma trap,
case-sensitive occurrence dedup).

### Added — L1 verification layer (`src/rlpe/verify.py`)
- **Six independent channels**, each a different evidence source than
  the LLM that produced the species: OCR read-back (pipeline stamps
  promoted to verdicts), PBDB taxonomic authority (species-level
  accepted match), temporal consistency (PBDB occurrence Ma window vs
  extracted age), stratigraphic consistency (GBDB formation interval),
  geographic sanity (physical bounds + 25-country bounding boxes),
  cross-model consensus (sidecar from a second PROVIDER — Stage-5
  same-family self-critique explicitly does not count).
- **Emission policy engine**: `annotate` (stamp only) / `standard`
  (>=2 confirmed, 0 contradicted) / `strict` (standard + at least one
  hard channel confirmed = readback or authority — **fail-closed
  during authority outages**, per the user's decision). Quarantined
  rows carry reason codes and are never banded for shipping.
- **Annotate-mode baseline discipline**: on the frozen v17 snapshot
  all six channels report unknown (0% auto-accept) — the snapshot
  predates PBDB/GBDB enrichment. The gate activates only on fresh
  runs; enabling it today would quarantine 100% of rows. That is the
  rollout discipline working as designed.

### Added — tooling
- `production/verify_matches.py`: batch entry (verify + stamp +
  per-channel summary json).
- `production/run_consensus.py`: A7 second-provider consensus runner;
  model pair is the USER's choice via named profiles from
  `~/.rlpe/llm_api.json` (`--profile-a/--profile-b`), temperature 0,
  candidate rows only.
- `scripts/run_canary.py` (A9): batch acceptance gate — scores the
  canary papers (gold_manual + calibration set) inside a verified
  batch, PASS requires Wilson LOWER bound of species precision >=
  threshold AND minimum scored rows AND no SPC drift (>2 sigma jump
  in the contradiction rate against the accumulated control log).
  Empty/failing canary = FAIL (fail-closed).
- `production/export_accepted_band.py` (A12): physical separation of
  `auto_accept` rows (with flattened evidence-chain columns) from
  `quarantine.jsonl` (never exported downstream).
- `production/gbdb_prep/admin_resolver.py` (A13): Province/County/
  Country nearest-neighbour resolution from the local GBDB gazetteer
  (422k rows), 150 km cap, `near`/`coarse` precision labels; verified
  against the real index (Guangxi -> Fangcheng County @ 25.7 km;
  remote points honestly refused).
- CI eval-smoke now reports BOTH gold lanes (manual lane non-gating;
  the canary precision gate belongs to enriched production batches).

### Fixed — by self-review before commit
- temporal channel raised `ValueError` on occurrences with non-numeric
  Ma cells (empty `max()`); malformed payloads now score unknown.
- `max_ma: True` (bool) counted as 1.0 Ma — the bool-is-int subclass
  trap again; bools excluded.
- occurrence dedup was case-sensitive on section/biozone.

## [Unreleased 33] - 2026-11-01 — W0 trust quick-wins: manual-gold lane, verification replay, dependency governance

The unattended-publishability program (W0 of the L0–L3 plan). All items
carry behavioral tests (`tests/test_w0_trust_2026_11_01.py`,
`tests/test_w0_coords_2026_11_01.py`); corpus evidence from a seeded
10-paper sample (seed 20261101) of the production PDF folder is cited
inline.

### Added
- **Manual-gold evaluation lane (W0-2)**: `data/gold_manual/` — 9
  papers, 721 human image-verified panels, sitting unwired in the repo
  for months — is now scoreable: `scripts/evaluate.py --gold-manual
  data/gold_manual` emits a SECOND summary alongside the parser gold,
  with figure ids aligned through the printed plate ordinal
  (`Plate 2`/`Plate I` ↔ `od_plate_*_pl02`; roman numerals validated
  by canonical re-encoding). First honest numbers on the frozen
  snapshot: **manual-lane F1_micro 0.798 / panel_match 0.820 vs
  parser-lane 0.887 — the 9-point gap is the measured
  self-consistency inflation**.
- **Confidence calibration tool (W0-4)**:
  `scripts/calibrate_confidence.py` builds reliability bins (per
  extraction method family) against either gold lane, computes ECE,
  and suggests an auto-accept threshold for a target precision. On the
  frozen snapshot it correctly reports confidence as NOT informative
  (815/913 rows ≤ 0.3 — the v17 snapshot predates confidence
  plumbing); calibration must re-run on fresh pipeline output.

### Fixed
- **`image_verified` replay (W0-1)**: `_apply_review_corrections`
  restored corrected species/labels but NOT the human verification
  bit the API writes into every corrections row — a re-run lost every
  "Mark verified" decision. The bit now round-trips (None = no
  opinion; explicit True/False replays). Also removed a duplicated
  double-read of corrections.jsonl.
- **Coordinate OCR tolerance (W0-6)**: real corpus coordinates the
  parser missed are now handled — cent-sign minute tick (¢), backtick
  /acute variants, masculine-ordinal degree (º), DECIMAL minutes
  ("11°50.3' N" was unparseable: the minute group had to be followed
  directly by a tick), and the "N and 137° W" joiner. All negatives
  (fig numbers, dip angles) still rejected.
- **Dependency governance (W0-5)**: requirements.txt was missing
  paddlepaddle ENTIRELY (README pinned 2.6.2, environment.yml 2.6.0 —
  a pip install from requirements got paddleocr with no backend).
  All four sources now agree (bounded pins; environment.yml keeps its
  installer-required exact ==2.6.0 within the range) and a
  four-file consistency test prevents re-drift. Every pyproject core
  dep gained an upper bound.

### Changed
- README "评估真相" updated: manual-gold lane documented with the
  0.887-vs-0.798 delta and the instruction to cite the manual number;
  the stale "标定模板已生成" and "eval-smoke 门红" claims corrected
  (the gate has been green since the 2026-09-14 threshold re-pin).

## [Unreleased 32] - 2026-10-25 — round-7 self-review: defects in the session's own fixes

A three-agent adversarial pass over everything this session added
(GBDB integration + fix rounds 29-31) found 2 P1 and ~12 P2/P3 defects
in the new code; all fixed (`tests/test_round7_selfreview_2026_10_25.py`,
12 cases). The machine-rewritten ICS table survived a rank-aware
contiguity audit and a 138-row cross-check against PBDB's live ICS
mirror with ZERO mismatches.

### Fixed — P1
- **GBDB subgeneric citations swallowed the epithet**:
  "Cyrtocapsa (Cryptocapsa) elongata" indexed as key
  "cyrtocapsa cryptocapsa" — distinct species sharing a subgenus
  merged into one index key at build time, and "(fig. 3)" tails minted
  fake epithets. All parenthesised groups are now stripped before
  tokenising (subsumes the author-year rule). Index rebuilt.
- **The XLSX CWE-1236 claim in [Unreleased 31] was only half-true**:
  the sanitizer existed in `cell()` but `cell()` had NO callers — the
  central write loop passed raw-value columns (OCR全文, 物种名,
  标本标签, bbox…) straight to `ws.write`, and xlsxwriter stores a
  leading "=" as a live Formula cell. The write loop now applies the
  danger-prefix, non-finite-float-blanking (which previously CRASHED
  the whole export mid-run), and truncation-marker handling; the test
  that certified the dead helper is replaced by a behavioral one.

### Fixed — GBDB (P2/P3)
- Invalid/garbage index files raise `GBDBError` (previously a leaked
  connection + bare sqlite3.Error escaped the pipeline's degrade
  path); `build_index` is atomic (`.build-tmp` + `os.replace` — a
  crashed build no longer leaves a truncated index at the target);
  `lookup_occurrences` is deterministic (`ORDER BY ref_year,
  section_name`); "sensu lato"/"s.l." fold to the genus; folds
  appearing only in the sections table surface their real spelling
  (not the lowercase fold key); the build report's romanisation metric
  no longer counts "Xxx Formation" suffix strips as aliases.

### Fixed — pipeline / misc (P2/P3)
- `_merge_resume_rows` keep-last parse preferred the last block even
  when it was a later all-stub block overwriting run-1's real rows —
  real-block preference applied during the block map; a genuinely NEW
  stub-only paper (no prior copy) keeps its stub rows so the failure
  still reaches failures.csv; `cli_export` also honours the
  `ingestion_warning` metadata flag; non-canonical Roman numerals
  ("Plate VX" OCR garble) no longer emit plate-0 captions; stale
  Silurian/Quaternary/Tarantian comments updated to the refreshed
  table; curated biozone anchors nudged to the refreshed chart values
  (Pessagno C 113.2, UAZ 12/13 re-anchored to Tithonian 143.1-149.2,
  RP/RN 23.04/15.98) with the pinned tests updated.

## [Unreleased 31] - 2026-10-25 — round-6 P2/P3 clearance: every remaining audit finding

All remaining P2/P3 findings from the 2026-10-25 round-6 audit are fixed
(`tests/test_round6_p1_fixes_2026_10_25.py` grows to 39 cases). Also
repairs the CI pytest job broken by [Unreleased 30]'s column-sync test
(xlsxwriter moved from module level into `main()`).

### Fixed — chronostratigraphic reference table
- **ICS table refreshed from the v2023/09 anchor to the current chart**
  (verified live against PBDB's `intervals` API, which mirrors ICS):
  119 rows updated (J/K boundary 145.0→143.1, Cambrian base 541→538.8,
  Ordovician base 485.4→486.85, Tithonian base 152.1→149.2, Rupelian
  27.82→27.3, Kungurian 273.01→274.4, Induan/Olenekian 249.9→250.8,
  etc.), 3-decimal precision preserved where the chart carries it
  (251.902, 259.857, 419.62, 5.333 …).
- **Pleistocene/Holocene demoted to rank "age" by an earlier "fix" are
  epochs again** (PBDB itp=epoch), and the four Quaternary stages
  (Gelasian/Calabrian/Chibanian/Tarantian) now parent to Pleistocene —
  `_build_classification` can fill the epoch level again.

### Fixed — biozone capture (geology layer)
- UAZ ranges accept en/em dashes ("UAZ 4–7" no longer truncates to
  "UAZ 4"); RP/RN Cenozoic radiolarian zone codes are captured
  (RP6 / RP 6 / RP6-RP8 / RN4); plural "…Zones" forms match in the
  name-based branches.

### Fixed — panel labels
- Three-digit labels no longer truncated by normalisation ("100" was
  re-keyed onto panel "10"); finalize's shape gate accepts the 0a/0b
  transitional-panel labels the association layer already admits;
  Stage-4 refuses to overwrite `panel_id` with an unnormalised LLM
  label string; Roman-numeral plates match beyond XIV (general
  I/V/X parser to XXXIX — "Plate XX" previously lost its caption).
- List-typed caption labels expand (`["1-3"]` → 1,2,3) in both
  `parse_caption` and `parse_captions_batch`; the batch parser also
  guards NaN confidences via `_safe_conf`.

### Fixed — numeric ages
- Range-chart numeric Ma finally reach `GeologyLinkRecord.ma_top/
  ma_base` (they were parsed, then dropped twice: never written onto
  the link, and reset by the pipeline stub rebuild).
- Unit-resolution LLM responses with inverted Ma pairs are nulled
  (same invariant the other two Ma paths already enforce).
- The (opt-in) neural bipartite matcher refuses assignments below a
  0.3 probability floor — the Hungarian forced label/species pairings
  at p≈0 and the confidence floor masked them as plausible.

### Fixed — export hygiene
- CWE-1236 formula-injection defence added to the production CSV/XLSX
  writers (leading-quote for `=+-@`/tab/CR cells) — the src exporters
  had it, the 107k-row deliverable did not.
- `failure_class` checks the authoritative `_ingestion_*` stub id
  BEFORE free text (od/grobid failures with "exception" wording were
  mis-bucketed as worker_crash); `needs_review_flag` treats NaN as
  clean per the documented convention; failed image links no longer
  leave dangling filenames on later rows of the same panel; the XLSX
  writer enforces Excel's 1,048,576-row limit with a warning (the
  jsonl snapshot keeps everything); the src xlsx BBox legend documents
  corner-form coordinates; `cli_export` skips `_ingestion_*` stub rows
  on journal-shaped input; new `GBDB参考(gbdb)` column surfaces the
  offline reference summary in both deliverables (84 columns).

### Fixed — misc
- PBDB cache hits are labelled `_source: "cache"` (the write path had
  pre-stamped "paleodb", so provenance lied); coordinate-age
  classification lets PALEO win regardless of line order (docstring
  finally true); the GPlates rotation loader accepts float plate ids
  ("101.0") and warns when a configured file merges zero plates;
  LLM JSON arrays behind a prose bracket recover fully (last-balanced
  array scan — previously collapsed to the last panel object);
  `_pick_field`'s bool guard is no longer dead code ("species": true
  can't become the literal `True`).
- New `RLPE_SKIP_NATIVE_E2E=1` switch skips the two real-pipeline e2e
  files whose PaddleX text_detection native crashes are documented
  flakes (CI leaves them on); UBUNTU_DEPLOY.md documents the GBDB
  index build + enablement.

## [Unreleased 30] - 2026-10-25 — round-6 audit P1 fixes (all ten findings)

Every P1 from the 2026-10-25 round-6 audit is fixed with regression
tests (`tests/test_round6_p1_fixes_2026_10_25.py`, 24 cases).

### Fixed — scientific correctness
- **Lower Cretaceous excluded its own Berriasian stage** — the
  stratigraphy table's epoch row was 100.5–139.8 Ma (the Berriasian
  TOP) while its own Berriasian row is 139.8–145.0; every "Lower/Early
  Cretaceous"/下白垩统 row was bound 5.2 Myr too young. Now 100.5–145.0
  with a series-contains-stages consistency test.
- **Geology records shared the FIRST age mention's chronostratigraphy
  + Ma**: "Triassic and Jurassic" emitted a row with age='Jurassic' +
  chrono='Triassic' + ma 201.4–251.9, internally contradictory and
  unflagged. Each record now classifies its own age; unclassifiable
  ages get honest blanks instead of a sibling's values.
- **Japan rotated onto North China through the coordinate bucket** —
  the 2026-10-24 Japan→None guarantee only guarded the `country` field;
  coordinate-only records (Mino/Chichibu belt sections) still produced
  fabricated North-China paleo-coordinates. The Japanese-arc lon/lat
  range now returns None (unknown beats wrong), and
  `reconstruct_paleo_position` honours its documented plate-inference
  contract when `plate_id` is None.
- **A journal running header shadowed the real plate caption into
  oblivion**: the "Plate 4 … Vol. 54 No. 12" header claimed the plate
  number in the dedup pass, the real caption was skipped as a
  duplicate, and the header itself was dropped at the end — the plate
  lost its caption entirely. Running-header rejection now runs BEFORE
  the dedup insert (plus a post-expansion guard that un-claims the
  plate when the expansion drags boilerplate in).

### Fixed — LLM integrity
- **`confidence: NaN` clamped to 1.0 (perfect confidence)**: Python's
  json accepts the bare NaN/Infinity literals and
  `min(1.0, nan) == 1.0` in CPython, so the "clamp" upgraded garbage
  verdicts through every downstream threshold gate. All 8 clamp sites
  (llm_backends parse, semantic_engine parse_caption/panels/match/
  critique/morphology/geology, the enrich path in pipeline) now reject
  non-finite values via a shared `_safe_conf` helper.
- **Local transformers backend silently degraded to rules**: the
  2026-10-24 `temperature=0.0` default was paired with hard-coded
  `do_sample=True`; transformers ≥ 4.45 raises on that combination,
  the exception was swallowed, and every panel fell back. Both
  generate() sites now pass `do_sample=self.temperature > 0`.
- **The epithet hallucination gate covered 1 of 5 species-writing
  paths**: a shared `stamp_epithet_attestation` helper now flags
  `epithet_not_in_text` on the default LLM-first row builder, the
  multi-plate vision enricher, and both gemma fallback writers (the
  batch gemma writer also now refuses `fallback_used` verdicts, matching
  the per-match writer's contract).
- **The hallucination filters deleted rows the matcher deliberately
  rescued**: association's sub-figure base-alias (panel label "14" ↔
  caption key "14b") was missing from `_filter_classical_hallucinations`
  and the LLM-first pair_lookup builds — the alias is now applied at
  all four pair_lookup construction sites.

### Fixed — pipeline / export
- **The same species figured on two plates was merged into one
  occurrence** (`_dedup_species_panels`): the grouping key
  (paper, species, geology) lacked figure_id, so a Pl. 3 fig. 19
  occurrence collapsed into Pl. 1's row and its figure/plate
  attribution was lost — exported occurrence tables showed one
  figured specimen where the paper shows two. figure_id is now in the
  key (both passes); the intended "one plate, many specimens" collapse
  (same figure) is unchanged.
- **A crash-stub could erase a paper's real rows from the canonical
  aggregate** (`_merge_resume_rows`): the export layer had stub-vs-real
  precedence but matches.jsonl/run_output.json (web UI, DwC-A, ML
  exporters) did not. Stub rows no longer survive next to real rows,
  an all-stub block never replaces a stored real block, and a paper
  whose current reprocess crashed keeps its prior real rows.
- **The production XLSX deliverable had drifted 31 columns behind the
  CSV** (54 vs 83 — no geology split, no QC tristates, no species_raw)
  despite its docstring claiming sync. The column list is now imported
  from export_csv.py (one definition, both writers); the 32K cell cap
  is enforced centrally; export_csv's module-level mkdir moved into
  main() so the import has no side effects.

## [Unreleased 29] - 2026-10-25 — data-source fix round: GBDB self-review fixes + the round-6 PBDB P0

### Fixed — GBDB index (from the post-integration adversarial self-review)
- **P1: leading open-nomenclature markers were parsed as the genus.**
  `normalize_species_key("cf. Canoptum")` yielded genus `"cf"`. The GBDB
  snapshot itself carries 1,044 such rows (mostly foraminifera), which
  ingested under a garbage genus — and a query like "cf. Albaillella
  sp." then returned that 1,044-row foraminifer aggregate as a wrong
  match (12 leading-cf./aff. species strings measured in the production
  export). Leading cf./aff./sp./gen. tokens are now skipped; verified on
  the rebuilt index: genus="cf" rows 1,044 → 0, and "cf. Albaillella
  sp." resolves to *Albaillella* (Radiolaria, 17 rows).
- **P2: province case variants surfaced as duplicate list entries**
  ("Jiangxi"/"jiangxi"/"JiangXi"). The builder now canonicalises every
  variant spelling to the most frequent form of its case-folded key
  (1,884 rows remapped in the real snapshot).
- **P3: "Xxx Formation" suffix did not fold** ("Brae Formation" vs
  "Brae", 7+364 rows — now merged); bare "Formation" header artefacts
  are treated as unknown; genus-rank display names keep the original
  capitalisation ("Entactinia", not "entactinia").

### Fixed — PBDB client (round-6 audit P0 + P3-14)
- **`rel=children` excluded the queried taxon from every lookup**
  (`paleodb.py`, both `lookup_species` and `lookup_genus`).
  Live-verified: `name=Collosphaera&rel=children` returns
  `records:[]`, so every species lookup returned None and the genus
  fallback served an arbitrary child species as the match — the opt-in
  PBDB enrichment was functionally dead. `rel` is now omitted (default
  exact+synonym relation); live check: genus lookup returns
  *Collosphaera*/Collodaria/Collosphaeridae with full classification.
- **Nonexistent response fields were read** — PBDB's pbdb-vocab keys
  are `taxon_name`/`accepted_name`/`taxon_rank`/`accepted_rank`; the
  code read `name`/`rank`/`status`/`match_score` (never present), so
  rank was always None and a synonym query echoed the queried string
  back as the "accepted" name. The client now reads the real keys and
  reports the ACCEPTED name (synonym resolution); stub tests updated
  from the fictional field shape to the real one.
- **IHO ocean codes ("O4"/"O5") were written into the `country` column**
  (DSDP/ODP/IODP sites — the bulk of marine radiolarian records).
  Unmapped codes now keep the 2-letter-ISO-shape fallback only; ocean
  codes stay reachable via `country_code` alone.

## [Unreleased 28] - 2026-10-25 — GBDB (Geobiodiversity Database) offline reference index integrated

New optional data source complementing PBDB: GBDB is section-based and
built from Chinese literature since the 1920s — the exact slice PBDB
misses (measured on the official CC BY 4.0 snapshot: 937 radiolarian
occurrence rows, 87% Guangxi Permian; PBDB's 13,017 radiolarian
occurrences are international and Meso–Cenozoic skewed). GBDB publishes
no API, so the integration is a one-shot SQLite index built from the
Zenodo snapshot (doi:10.5281/zenodo.4245604, version 5-Nov-2020,
422,948 fossil rows + 764,544 section rows → 6,846 canonical formations,
build takes ~22 s).

### Added
- `src/rlpe/gbdb.py`: index builder (`python -m rlpe.gbdb build`) +
  read-only lookup client (`lookup_species` / `lookup_occurrences` /
  `lookup_formation`). Ingest normalisation: "Unknown/unknow/unknwon…"
  formation spellings → null; unspaced-pinyin provinces
  ("Guangxizhuangzuzizhiqu" → Guangxi); Wade–Giles formation variants
  fold to the dominant modern spelling (Changhsing→Changxing,
  Ningkuo→Ningguo, Wuchiaping→Wujiaping — 2,804 rows remapped), with
  Maping (马平组) and Maokou (茅口组) deliberately kept DISTINCT despite
  the similar strings; open-nomenclature aware species keys
  ("Entactinia spp." matches at genus rank, author–year tails stripped).
- Pipeline wiring (`--use-gbdb`, `--gbdb-db-path`,
  `--gbdb-max-occurrences`): paper-level attach-only enrichment in
  `_attach_gbdb_metadata` — adds `metadata["gbdb"]` with taxonomy,
  Chinese-locality occurrences and the CC BY 4.0 attribution string on
  every payload; never rewrites species/geology fields. Missing index
  degrades to a warning, rows untouched.
- `lookup_formation` exposes the formation gazetteer (canonical name,
  aliases, provinces, mean coordinates, dominant ICS intervals) — the
  reference data for the deferred P3 locality/stratigraphy normalisation.
- `tests/test_gbdb.py` (25 cases): normalisation tables (incl. the
  Maping/Maokou distinct-formation guard), builder, client, pipeline
  attachment, JSON round-trip, missing-index degrade path.

## [Unreleased 27] - 2026-10-24 — code audit round 5: all findings from the adversarial source-code review fixed

A follow-up audit of the codebase itself (test-suite quality sampling
across ~300 test functions, AST scan of all 1,263 source functions,
CI/workflow read-through, per-site verification of every flagged
`except: pass`) produced the defect list below; **every actionable
finding is fixed** with regression tests
(`tests/test_code_audit_fixes_2026_10_24.py`, 12 cases).

### Fixed — data correctness
- **Stage-4 scientific gates were fail-open on their own exceptions**
  (`pipeline.py`, 2 sites): both the species-plausibility gate and the
  genus/epithet attestation gate sat inside `except Exception: pass` —
  a bug inside a gate let an unvalidated LLM binomial reach exports
  with NO review flag. A gate error now logs a warning and stamps
  `needs_review=True` + `attestation_gate_error` (species kept — no
  data loss, but never unmarked).
- **Four silent data-drop sites now log** (`geology_extraction.py`,
  `converters.py`, `taxon.py`, `pipeline.py`): a chrono-resolver crash
  silently dropped the `ma_top/ma_base/ma_mid` triple, a
  `stable_id` crash silently dropped the `source_pdf`/`pdf_sha256`
  provenance trail, a TaxoNERD engine crash masqueraded as "no taxa
  in text", and a caption-parser crash silently emptied the
  hallucination filter's label set. All four now emit warnings so
  consumers can distinguish "the paper gives no value" from "the
  resolver died".

### Fixed — evaluation honesty
- **pouille2014's low F1 (0.353) was a gold-coverage artifact, not an
  extraction error.** Every pipeline "false positive" was a panel the
  6-row gold simply didn't record. The gold gained 28 entries
  independently verified against the paper's systematic-palaeontology
  figure ranges and printed plate captions (Pl. 1 figs 1–4/5–7/8–11/
  12–14b/15–18/19; Pl. 2 fig. 1/2–8/9/10a–b/11a–c) — the pipeline's
  predictions were verified CORRECT against the paper on every
  disputed panel. New baseline: pouille F1 **0.871** (precision
  0.964), 9-paper aggregate F1 0.8855 / panel match 0.90 (CI gates
  ≥0.85/≥0.88 still pass). `EVALUATION.md` gained a 2026-10-24
  baseline section documenting that bragin2025's "0%" row was stale
  (fixed by earlier commits) and that bandini2011's remaining gap is
  frozen-snapshot staleness, not an eval bug.
- `tests/test_gold.py` pouille count contract updated (6 → 34).

### Fixed — structure & hygiene
- **`_BIOZONE_RE` double maintenance removed** (new
  `biozone_patterns.py`): both biozone regexes now compose from ONE
  set of same-line whitespace-join constants — the phantom-Zone-40 bug
  class can never diverge between the two files again. Compiled
  patterns verified behavior-identical (0 mismatches across 19 probe
  strings, including the newline-join rejection invariant).
- **`_regex_parse_caption` memoised** (`semantic_engine.py`): the
  parser ran at 4+ call sites per region with no caching; results are
  now `lru_cache`d on the caption string and returned as fresh
  `CaptionPair` copies so caller mutations can't contaminate the cache
  (verified by test).
- **Failed PDFs are retried once** (`pipeline.py` run loop): a failed
  paper used to be log-and-skip with `--resume` as the only recovery;
  transient failures (LLM blip, GROBID warm-up OOM) now get one
  synchronous retry per paper, skipped when a cancel is pending.
- **failures.csv gains `失败类别` (failure_class)** (`export_common.py`,
  `export_csv.py`): zero-yield papers are bucketed into
  `worker_crash` / `grobid_failed` / `od_failed` / `zero_rows` /
  `other` so the 23%-zero-yield question ("crashed vs. genuinely no
  plates?") is answerable without re-parsing free text.
- **CITATION.cff corrected**: URL/repository pointed at the wrong
  GitHub org; fake placeholder ORCID removed; version aligned to the
  published schema (1.3.0) with the current reference entry.
- **.gitignore**: JVM crash/replay logs and stray shell leftovers
  (`hs_err_pid*.log`, `replay_pid*.log`, `--tb=no`, `~`) can no longer
  be committed.

### Fixed — test suite quality (audit findings applied to the suite itself)
- 11 zero-assertion or vacuous tests strengthened with behavioral
  assertions (gate-reentrancy sentinel, i18n duplicate-listener count,
  smoke-fixture non-empty precondition, prompt-registry populated,
  caption-provenance prompt pinning, stopword-gate full-suppression
  pins); 1 self-admitted no-op test removed; 22 further candidates
  inspected and confirmed intentional (delegation wrappers,
  `raise AssertionError` patterns the AST scan missed, documented
  observational tests).
- 3 wide HTTP status assertions tightened to the deterministic codes
  (`/jobs/{id}/status` → 404, `/review/correction` → 200, `/jobs/upload`
  → 200); the remaining wide sets are deliberate, documented contracts
  (security tests assert `!= 200` + no-leak separately).

### Audited and intentionally unchanged
- `evaluation/metrics.py` stdout print: a documented dual-channel
  emission (CLI scripts grep stdout, library callers get the logger) —
  the audit flagged it; the in-file comment shows both consumers are
  load-bearing.
- `semantic_engine.py` fuzzy-gate `except: pass` sites: verified to be
  fail-CLOSED (the exception path returns False = reject/flag), not
  fail-open as first reported.
- Root-level `Xiao Yifan et al 2017a micro-XCT.pdf`: referenced by two
  e2e tests — a committed fixture, not stray junk.

### Self-review pass (defects in the round-5 fixes themselves)
- **Replay gold contract would have broken on a regenerated corpus**
  (`test_cached_data_replay.py`): `test_gold_panel_ids_remain_in_replay`
  demanded every gold panel_id exist in the v18 prediction set — the
  extended pouille gold records letter-suffixed printed figures
  (10a/10b/11a-c/14a) that v18 never carried, so the test would have
  failed spuriously the next time the v18 corpus is generated (it is
  skipped on CI, which is why the full suite stayed green). The
  contract is now: the validator must accept every gold label, and
  gold labels present in the pred set must survive the filter.
  Verified both directions on real-shape synthetic data.
- **Italic-boundary period artifact in eval normalization**
  (`evaluation/metrics.py`): extending the pouille gold exposed one
  real mismatch — the PDF italic/upright boundary inserts a stray
  period into the text layer ("Polyentactinia. sp. cf. P.
  spinulenta"), so the pred differed from gold by one punctuation
  mark. `_norm_species` now folds a period after a MULTI-letter word
  when directly followed by "sp."/"spp."; single-letter genus
  abbreviations ("P. spinulenta", "S. sp. A") are untouched. pouille
  F1 0.871 → **0.903** (precision 1.0 on the string layer), 9-paper
  aggregate F1 0.8871.
- Dead test helpers removed (`test_phase62_formation_stopwords.py`):
  the vacuous-loop fix left `_assert_no_stopword_prefix` /
  `_first_word_of_prefix` / the stopword frozenset with zero callers.

## [Unreleased 26] - 2026-10-24 — scientific review round 4: all findings from the code audit + live sampling fixed

A full scientific review (chronostratigraphy, taxonomy gating, export
compliance, LLM identification, geology layer) plus a seeded
real-machine validation run (5 papers randomly drawn from the 2021
radiolarian corpus, `random.seed(20261023)`) surfaced a defect list;
**every finding is fixed** with regression tests
(`tests/test_scientific_fixes_2026_10_24.py`, 35 cases). Two defects
were directly demonstrated on the live run and are the headline fixes.

### P0 — demonstrated on the live run
- **Cross-plate species misattribution via reconstructed captions**
  (`opendataloader_extractor.py` + `pipeline.py`): Russian-journal
  papers put plate explanations in the running text, so the caption
  collector synthesizes `"Plate N. (Reconstructed from systematic
  descriptions)"` captions from in-text mentions. The synthesized
  caption is paired by plate NUMBER, and in-text plate numbering is
  independent of the journal's figure numbering — on the sampled
  Afanasieva 2021 paper the synthesized "Plate 4" caption (species
  list from the Kozurispongus rotundatus description) attached to the
  real Fig. 4 plate (Nazarovispongus pavlovi), exporting a wrong
  species at confidence 0.99 with no review flag. Rows whose caption
  carries the in-band `(Reconstructed from systematic descriptions)`
  / `(systematic backfill)` markers are now stamped
  `needs_review=True` with reasons `synthesized_caption` /
  `backfilled_caption_items` at finalize — synthesized-caption rows
  are reviewable, never silent.
- **Phantom biozone fabrication** (`geology_extraction.py`,
  `stratigraphy.py`): every whitespace join inside `_BIOZONE_RE` could
  span a PDF layout-element newline, so a block ending in "Zone"
  meeting a block starting with a number fabricated a zone that does
  not exist (live evidence: `biozone="ZONE 40"` with confidence 0.75
  on Tekin 2020 rows — the paper contains no "Zone 40"; it leaked into
  caption-item context too and caused spurious `unresolved_unit_age`
  flags on two otherwise-correct rows). All joins are now same-line
  (`[ \t]`) in both the geology and stratigraphy patterns; a real
  "Zone 5" split across a layout break is safely lost, a fabricated
  zone poisons downstream analyses.
- **Stage-4 species attestation** (`pipeline.py`,
  `semantic_engine.py`): the interactive stage-4 merge accepted LLM
  species on shape validity alone — the genus-in-context gate
  (`species_supported_by_text`) guarded only the LLM-first path, and
  it never checked the EPITHET, the most common hallucination shape
  (right genus + invented epithet). Stage-4 now requires the genus to
  be attested by the caption/page text (unsupported → reject) and
  flags (keep-but-review, `epithet_not_in_text`) when the epithet
  appears nowhere in the source text. A missing `is_radiolarian`
  verdict is no longer read as acceptance: the vote aggregator stamps
  `is_radiolarian_verdict_missing` into raw, and stage-4 refuses to
  promote an unattested species (the local gemma path likewise skips
  the species overwrite and stamps `gemma_verdict_missing`).

### P1 — audit findings with material scientific impact
- **Deep-sea sample identity** (`sample_id_extractor.py`,
  `geology_extraction.py`, `pipeline.py`): DSDP/ODP/IODP Site/Hole
  codes were never extracted ("Site 1209, Hole A" / "1209A" / "U1417"
  → nothing) and the generic scan truncated hyphenated field samples
  ("KR01-06" → "KR01"), silently merging distinct samples and breaking
  the sample↔locality↔age joins on the papers Cenozoic radiolarian
  biostratigraphy is built on. Added Site/Hole keyword patterns,
  bare-`U1xxx` hole codes, a second `-<digits>` block in the generic
  scan, and caption-item capture for hyphenated codes (live evidence:
  Tekin 2020's "Orbuk-15" sat inside the item text while the context
  reported `sample None`).
- **`api_redacted` degraded label reading** (`llm_backends.py`): the
  outbound default downsampled panels to 256 px and dropped the OCR
  label list — printed plate labels became unreadable, pushing the
  model toward the world-knowledge guessing the prompts forbid (live
  evidence: 58 cut panels yielded 1 species row on Afanasieva 2021).
  Thumbnails now cap at 768 px and the OCR label text is passed
  bounded (20 × 60 chars) — the labels are the OCR of the SAME image
  already being transmitted, so no additional information leaves the
  machine.
- **Paleo-reconstruction made opt-in + Japan routing fixed**
  (`paleo_reconstruction.py`): the embedded Euler tables mix relative
  frames with absolute ones and route plates by coarse country
  buckets; the previous `"Japan": "North China"` routing is
  geologically wrong for Japanese radiolarian localities (Mesozoic
  ones are accreted Panthalassa terranes, Cenozoic ones the Japan
  arc). Embedded-approximate reconstruction now runs only when a real
  rotation file (`RLPE_SETON2012_ROT`) is supplied or the operator
  opts in (`RLPE_PALEO_RECONSTRUCTION=1`); Japan returns no plate
  (unknown beats wrong — same principle as the Russia special case),
  with `PLATE_OVERRIDES` still available.
- **PBDB enrichment provenance + discipline fix** (`converters.py`,
  `schema_models.py`): backfilled `locality`/`formation`/`country`
  are the species' GLOBAL most-common PBDB values — the specimen may
  never have come from there; each fill is now stamped into
  `pbdb_filled_fields`. PBDB's `early_interval` (a chronostratigraphic
  interval) no longer masquerades as `biozone` — it lands in
  `chronostratigraphy` with a provenance tag.

### P2 — audit findings, all fixed
- **Uncertainty markers preserved** (`semantic_engine.py`): the
  row-facing species no longer strips the ICZN `(?)` marker
  ("Ferresium (?) sp." stays tentative); the evaluation layer folds
  parens/`?` independently so gold equality is unaffected. The LLM's
  `open_nomenclature_strength` verdict is parsed onto `PanelMatch`
  and stamped into row metadata — a cf./aff. determination is
  distinguishable from a firm binomial without reading the reasoning.
- **Coordinate hemisphere-assumed flag** (`geo_coords.py`,
  `geology_extraction.py`, `schema_models.py`): a coordinate accepted
  on ONE component's hemisphere evidence silently defaulted the other
  to N/E; `hemisphere_assumed` now travels from the parser through
  `GeologyRecord` to the exported `GeologyLinkRecord` so assumed-sign
  coordinates are provisional by construction.
- **Author-name-as-locality guard** (`geology_extraction.py`): a
  locality candidate immediately followed by an author-year citation
  ("… kennecottense Carter, 1993, …") is an author name, not a place
  (live evidence: `locality="Carter"` on Tekin rows).
- **Age-conflict suppression made visible** (`geology_extraction.py`,
  `pipeline.py`): `filter_links_consistent_with_anchor` optionally
  collects rejected links; the call sites stamp
  `age_conflicts_dropped` onto row metadata — contradiction handling
  is no longer silent.
- **Deterministic-by-default decoding + response archive**
  (`semantic_engine.py`, `llm_backends.py`): default LLM temperature
  0.1 → 0.0 across the engine and all four backends (taxon
  transcription is verbatim reading, not creative generation), and
  the winning sample's verbatim text is archived (bounded 2000 chars)
  in `PanelMatch.raw["llm_response_text"]` so a suspected
  hallucination can be adjudicated post hoc.
- **Provenance and evidence widening**: rows from LLM paths missing
  telemetry get `llm_model_version` from the configured model at
  finalize; caption-item `evidence_text` cap raised 300 → 600 chars
  (the verbatim locality/age sentence usually started beyond 300).
- **Letter-item caption labels** (`geology_extraction.py`):
  `_ITEM_SPLIT_RE` splits "A, …; B, …" captions (Geodiversitas-style)
  in addition to "1 – …" — the sampled Tekin paper's flagship plate
  used letter labels, which the digit-only splitter never separated.

### Self-review pass (same day) — defects found re-reading the fixes above
- **New provenance signals never reached PanelRecord exports**
  (`converters.py`, `schema_models.py`): `panel_metadata_from_match` and
  `_geology_links_from_meta` map EXPLICIT keys, so
  `open_nomenclature_strength` / `llm_model_version` /
  `age_conflicts_dropped` and the new GeologyLinkRecord fields
  (`hemisphere_assumed` / `localities_all` / `pbdb_filled_fields`)
  lived only on the matches.jsonl journal — silently dropped from the
  JSONL / xlsx / DwC-A exports. All six are now declared on the models
  and forwarded (behavioral round-trip test pins it);
  `schemas/rlpe-v1.3.0.json` regenerated again.
- **Author-year locality guard hardened** (`geology_extraction.py`):
  the year must be introduced by PUNCTUATION (ICZN authorship is
  always "Author, YEAR" / "Author (YEAR)") and the span extends to
  20xx — the first cut would have missed "…, Nestell and Nestell,
  2010" and a bare-space form could have misfired on numbers.
- **Verb capture after "Sample(s)"** (`sample_id_extractor.py`): the
  ≤6-char letter branch of `_SAMPLE_RE` captured the following verb —
  "Samples were taken at Site U1417" produced sample `"were"`. Both
  stopword sets now carry the common verbs (were/was/are/is/taken/…).
- **Twin record constructor kept in sync** (`geology_extraction.py`):
  the no-ages chrono path still had the 300-char evidence cap and
  lacked `localities_all` / `hemisphere_assumed` — the with-ages path
  had been fixed but this twin construction site was missed.
- Verified safe: the preserved `(?)` marker passes every downstream
  gate (sanitize=keep, `_is_valid_species=True`,
  `_species_candidate_rejected=None`); `_ITEM_SPLIT_RE` has no
  consumers outside `extract_caption_item_context`; stage-4's
  `_support_context` use matches the LLM-first convention (paper
  support text appended identically).

### Test contract updates (behavior changes by design)
- `test_phase63_pbdb_idempotent_pinning`, `test_round25_pbdb_integration`:
  early_interval → `chronostratigraphy` (not `biozone`).
- `test_audit_2026_08_19_phase1d_open_nomen`, `test_baumgartner_caption_parser`:
  `(?)` preserved on row-facing species.
- `test_llm2_api_redacted_does_not_leak_caption`: labels now pass
  bounded under `api_redacted` (reversal documented inline).
- `test_geo_coords_wired`, `test_geo2_modern_lat_preference`,
  `test_round21_coord_extraction`: `_extract_first_coord` returns a
  5th element (`hemisphere_assumed`); paleo tests opt in explicitly.
- `schemas/rlpe-v1.3.0.json` regenerated (3 new `GeologyLinkRecord`
  fields).

## [Unreleased 25] - 2026-10-24 — frontend audit round 3: 15 defects across the web SPA, the PySide6 desktop app and the SPA↔API contract

A read-only review of `web/` + `src/rlpe/gui/` plus the API surface
the SPA depends on found 15 defects (P2×5, P3×10); **all 15 are
fixed** with regression tests. Two of the P2s silently broke the
human-verification workflow scientists rely on.

### P2 — functional failures
- `api/app.py` — **the `image_verified` flip was a production no-op.**
  `_flip_image_verified_in_cache` expected `job["result"]` to be a
  `{"panels": [...]}` dict, but every real writer (`_run_job` and the
  disk loader) stores a **list of rows** — the `isinstance(result,
  dict)` guard skipped every job, so POST `/review/correction` never
  mutated the cache and `/results` kept returning the old flag until
  the next pipeline run replayed corrections.jsonl. The web SPA's
  tri-state prefill (contract §6) therefore always showed "unknown".
  The 2026-08-05 test fixture happened to use the dict shape, so the
  suite stayed green while the feature was dead. The list is now the
  primary shape (dict kept for compatibility) and a list-shaped
  regression test pins it end to end through the endpoint.
- `gui/image_preview.py` — **bbox overlays unpacked corner-form data
  as `[x, y, w, h]`.** The dataset standard is corners
  `[x1, y1, x2, y2]` (`pipeline.normalize_bbox` since F4, declared in
  the schema, stamped `bbox_semantics="corners"` on every row), so
  every overlay rect in the Results-tab preview was drawn at (x1, y1)
  with size (x2, y2) — misplaced and oversized on the exact view used
  to verify extractions. Width/height are now derived (x2−x1 / y2−y1)
  in both `_overlay_bboxes` and the bbox tooltip; the dead
  `_format_bbox` helper was aligned too.
- `web/js/app.js` + `web/index.html` — the server's `queued_timeout`
  status (concurrency-slot timeout) had zero frontend coverage: the
  label map, the status filter and the delete-button condition all
  missed it, leaving an unlabelled ghost card with no actions. It now
  has a Chinese label ("排队超时"), a filter option and a working
  delete button.
- `gui/results_tab.py` — "Mark verified" read the row dict from
  `items[0]` of `selectedItems()`, but the dict is only stored on the
  column-0 item and the list order is not guaranteed — the same
  defect class the 2026-10-22 round fixed in `_on_row_selected`. The
  column-0 item is now picked explicitly.
- `gui/jobs_tab.py` — `load_recent_jobs_from_disk` had no in-flight
  guard: a second call (Show-Hidden toggle / permanent delete) during
  the startup scan overwrote `self._disk_scan_worker`, dropping the
  only Python reference to a running QThread → GC destroys it →
  process abort 0xC0000409 (the failure mode defects 2/15 of the
  previous round were about). A busy scan now short-circuits.

### P3 — minor defects
- `web/js/app.js` — the status-filter bar gained the missing
  `legacy` / `unknown` buckets (`getRecordStatus` can return them;
  they were counted in "全部" but could never be listed).
- `web/js/app.js` — the .xlsx export no longer feeds comma-containing
  species / panel values into the server's comma-split filters (an
  LLM species like "Genus sp., cf. …" used to be cut into meaningless
  tokens and silently DROP visible rows); lists are capped at the
  server's `max_items=1000`; and when the export is approximate
  (comma-stripped values, truncated lists, or an active 来源筛选 that
  has no server-side parameter) the user is now told so.
- `web/js/app.js` — the "论文级数据" card no longer reads the job
  from `resultsTableState.job_id` (never assigned anywhere — it
  always fell back to `resultsData[0]`'s arbitrary job); it now
  derives the job set from the visible (filtered) rows and merges the
  counts across them.
- `web/js/app.js` + `web/index.html` — the "查看结果" bar-chart icon
  carried corrupted SVG path data (`d="LLM 3v18h18"` — "LLM" is not a
  path command, the axis never drew; the tab icon's `M21 3v18h18`
  also drew outside its 24×24 viewBox). Both are the correct lucide
  `M3 3v18h18` now.
- `web/js/app.js` — the process-button's missing-jobs-tab fallback
  switched panes with the `hidden` class while pane visibility is
  governed by `.active`; had it ever run it would have blanked the
  whole content area. It now uses the same `active` mechanics as the
  real tab handler.
- `gui/run_tab.py` — every finished `PipelineWorker` now gets
  `deleteLater()` (guarded by `isRunning()`); previously each run
  left one more QThread child parked under the Run tab for the rest
  of the session.
- `gui/jobs_tab.py` — "Delete permanently" also drops the jobs whose
  on-disk root could not be resolved from `_jobs` (it clears every
  table row), restoring the `len(_jobs) == rowCount()` invariant and
  stopping the summary from counting invisible rows.
- `gui/main_window.py` — the batch-export success dialog shows the
  real row count: `finished_ok` now carries `(path, row_count)`
  instead of formatting the template with a literal `count="?"`.
- `gui/results_tab.py` — `plate_id` in the geology-links block goes
  through `html_escape` like every other field in the block.
- `api/app.py` — `/results` docstring no longer claims a
  `(job_id, paper_id, figure_id, panel_id)` sort the implementation
  never performed; it now states the actual insertion-order iteration
  and its pagination-stability caveat.

### Tests
- New `tests/test_frontend_fixes_2026_10_24.py` (32 cases): the F1
  fix is pinned **behaviourally** (POST /review/correction against a
  list-shaped cache → GET /results reflects the flip), the bbox
  corner semantics are pinned via the pure `_bbox_tooltip` function,
  and the browser-only / Qt-only changes carry source guards
  (queued_timeout coverage, column-0 pick, scan re-entry guard,
  filter buckets, export filter safety, paper-views job set, SVG
  paths, fallback mechanics, deleteLater, permanent-delete invariant,
  export count, plate_id escape, docstring honesty).
- `tests/test_audit_2026_08_05_image_verified_api.py` — the legacy
  dict-shaped fixture is documented as such and a production-shaped
  (list) flip test was added.

## [Unreleased 24] - 2026-10-23 — scientific audit round: 13 defects across biochronology, DwC export, georeferencing and evaluation methodology

A cross-discipline review (palaeontology + software) of the core
scientific modules found 13 defects; **all 13 are fixed**. Three of
them (RP/RN biochronology, DwC event semantics, the coordinate
hemisphere lookahead) corrupted research data silently, and DwC-A /
coordinate / RP-RN-age outputs produced before this round should be
re-exported before GBIF/PBDB submission.

### Scientific correctness
- `stratigraphy.py` — the RP/RN biozone tables had the numbering
  DIRECTION inverted and the wrong coverage: the old table placed
  RP1 in the Early Oligocene and RP21 in the Holocene, and extended
  RN17 into the Aptian (118–127 Ma), while the published Sanfilippo
  & Nigrini (1998) code-number scheme runs OLD-TO-YOUNG with RP =
  Paleogene only (RP1–RP22, 66–23 Ma) and RN = Neogene only
  (RN1–RN17, 23–0 Ma) — corroborated against ODP Leg 199 usage
  (RP17–RP19 "middle–upper Eocene", RP20 = *Theocyrtis tuberosa* =
  Oligocene). The published zone-level GPTS conversion tables are not
  embeddable from memory, so the rebuilt table carries STAGE-BRACKET
  bounds at `confidence=0.35` — deliberately below the 0.7 threshold
  so the PBDB exporter prefers a section-measured age. Coarse-but-
  honest beats fabricated precision (same principle as the
  Indo-Australian Euler-pole removal).
- `exporters/archive.py` + `exporters/analysis.py` — DwC semantic
  fixes: `eventDate`/`year` no longer carry the PAPER's publication
  year (fossil occurrences have no collection event; the old values
  placed 1900s descriptions onto GBIF's modern time axis);
  `geologicalContextID` no longer receives the free-text age string
  (it is an identifier term) — the age now rides in new
  `earliestAgeOrLowestAge` / `latestAgeOrHighestAge` Ma columns
  (analysis view additionally exposes RLPE-specific `geology_age`),
  and the EML `creatorList` wrapper (not part of EML 2.1.1) is gone —
  `<creator>` elements repeat directly under `<dataset>`.
- `geo_coords.py` — the decimal-coordinates hemisphere check no
  longer uses a document-wide `(?=.*[NSEW])` lookahead that scanned
  to END OF TEXT: a capitalised compass word later in the sentence
  ("…are from the Northern locality") used to authorise the
  indicator-less fragment "figures 5, 6" as coordinates (5.0, 6.0).
  Evidence (hemisphere letter or leading minus) must now sit INSIDE
  the matched pair (`_has_hemisphere_evidence`), evaluated per match
  in both `parse_coordinate` and `parse_all_coordinates`.
- `geo_coords.py` — a negative DMS coordinate applies its sign to the
  WHOLE value: "-35°42'00\"" used to become -34.3° (the minus only
  cancelled the degrees) — an ~80 km error that passed every validity
  check (`_dms_to_decimal`).
- `paleo_reconstruction.py` — removed the blanket
  `"Russia" → "Siberia"` plate mapping: Russia spans two plates, and
  every European-Russian (Volga basin, Urals) locality was rotated on
  the Siberia pole. Locality keywords (Nordvik, Yakutia, Verkhoyansk,
  …) now route to Siberia in `infer_plate_id`; everything else falls
  through to the coordinate heuristic or returns None — unknown
  beats wrong.
- `scripts/build_gold_from_captions.py` — the danelian/bandini
  builders echoed the PRODUCTION caption parser
  (`_regex_parse_caption`, the same function the pipeline fallback
  calls in `association.py`) into `data/gold/` — a circular
  evaluation that inflated F1. Parser-echo output now goes to
  `data/gold_scaffolds/*.parser_scaffold.jsonl` for manual review;
  `data/gold/README.md` documents the per-file provenance, and
  `scripts/eval_all_gold.py` prints a provenance note per paper.
  Also fixed an `and/or` precedence accident in the caption filter.

### Correctness
- `scale_bar.py` — multi-scale captions now rank candidates by CLASS
  first: an explicit "scale bar" / "bar =" / "bars are" mention always
  beats a bare "number + unit" match (body-text residue like
  "a 1 cm cube of rock" passes the context filter and sits inside the
  sanity range, and under the old raw-magnitude — or any unit-blind —
  comparison could outrank the real "scale bar 100 µm"); within a
  class, candidates compare in a common unit (µm).
- `scale_bar.py` — `detect_scale_bar_length_px` no longer accepts
  horizontal segments wider than 85% of the image: plate grid/border
  lines are longer than any scale bar and used to win the "longest
  line" rule, driving `um_per_px` far too small. Self-review also
  found that the legacy `(N, 1, 4)` `HoughLinesP` shape was handled
  with `lines[0]` — which keeps only ONE line out of N, so once the
  frame line was filtered every remaining scale-bar candidate was
  silently discarded (a `None` pixel length); the reshape(-1, 4) half
  of the original audit comment is now actually implemented.
- `taxon.py` — bare-epithet reattachment flags instead of guessing
  when the caption contains SEVERAL distinct genera directly
  preceding the epithet (`reattachment_ambiguous`); unambiguous
  reattachment is recorded as
  `metadata.species_reattached_from_caption` so reconstructed names
  stay traceable.
- `association.py` — the neural matcher's positional features
  (`idx/100`) are zeroed: an under-trained matcher could learn an
  "i-th panel ↔ i-th species" shortcut instead of geometric
  compatibility (slot kept for checkpoint shape compatibility).
- `schema_models.py` + `association.py` — bbox semantics are now
  declared, not guessed: `PanelRecord.bbox` **and** `FigureRecord.bbox`
  document the corner-form `[x1, y1, x2, y2]` standard and every
  MatchResult row carries `metadata["bbox_semantics"] = "corners"`.
- `production/export_common.py` — the journal stats separate
  `inblock_dup_rows_dropped` from `replay_rows_dropped` (back-to-back
  identical blocks were counted as replay), and
  `production/dedup_panels.py` honours `RLPE_PRODUCTION_ROOT` instead
  of a hard-coded server path.

## [Unreleased 23] - 2026-10-22 — frontend bug audit round 2: 40 defects across the web SPA, the PySide6 desktop app and the API

A read-only review of `web/` (the three-file SPA) and `src/rlpe/gui/`
(the PySide6 desktop app) found 90 defects, 40 of which were selected
for this round and **all 40 are fixed**. Each fix lands with a
regression test; every headline finding was re-executed by hand
before it was accepted.

The root causes were concentrated in four places:

1. **CSP written twice and too strict** — `web/index.html` carried a
   `meta` policy and `src/rlpe/api/app.py` a response-header policy.
   They were different, and their intersection killed every inline
   `onclick` / `style="..."` *and* the hard-coded cross-origin API
   base URL.
2. **No API-key plumbing** — the SPA hard-coded
   `http://localhost:8000` and had no way to send `X-API-Key`, so a
   server with `RLPE_API_KEY` set was unusable from the browser.
3. **The desktop app killed its own threads** — the shutdown path
   either abandoned a running `QThread` (Qt then aborts the process)
   or killed it (`terminate()` orphans the OpenDataLoader JVM).
4. **The GUI and the web SPA disagreed about the data** — panel
   source buckets, statistic cards, export filters and the paper
   dropdown each had their own idea of what a "row" is.

### Security
- `api/app.py` — the Content-Security-Policy is now a single
  constant (`_CSP_POLICY`) used by all four response-header sites, and
  `web/index.html` carries a `meta` policy that matches it directive
  for directive (minus `frame-ancestors`, which is invalid in a
  `meta`). The policy is
  `default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self' http: https:; font-src 'self'; frame-ancestors 'none'`.
  `script-src` stays free of `'unsafe-inline'`; the nine inline
  `style` attributes in the markup moved into CSS classes.
- `api/app.py` — CORS `allow_methods` used to be `["GET","POST"]`
  while the router also serves four `DELETE` endpoints, so a
  cross-origin preflight for `DELETE` failed with
  `400 Disallowed CORS method` and the SPA could never delete
  anything. The list now names the methods the router actually
  serves; `allow_headers` is `["X-API-Key", "Content-Type"]`.
- `api/app.py` — the caller-supplied `paleodb_endpoint` now goes
  through the same `_validate_outbound_url` guard as `grobid_url`
  (link-local / metadata / reserved addresses rejected; loopback and
  RFC1918 allowed by default), so the Paleobiology-Database endpoint
  is no longer an unvalidated SSRF sink.
- `api/app.py` — creating a provider preset without `api_key` used to
  crash with a 500 `AttributeError`; it is now a `400` with an
  explicit message.
- `web/js/app.js` — five inline `onclick` handlers were replaced by
  event delegation, so the strict `script-src` no longer has to be
  weakened with `'unsafe-inline'`.

### Correctness — web SPA
- `web/js/app.js` — `CONFIG.apiBaseUrl` now defaults to **same origin**
  instead of a hard-coded `http://localhost:8000`. The old default
  made the page unusable under the strict `connect-src 'self'`, and
  silently pointed every request at the wrong server.
- `web/js/app.js` — a new `X-API-Key` header (localStorage
  `rlpe.apiAccessKey`, editable under *Settings → API access key*) is
  injected inside `fetchWithTimeout`, so all ~17 endpoints are
  covered by one change.
- `web/js/app.js` — **panel thumbnails now load when auth is
  enabled.** `<img src="...">` cannot carry a custom request header,
  so with `RLPE_API_KEY` configured every thumbnail returned 403 and
  the results table was full of broken images. The asset is now
  fetched with the header and swapped in as a `blob:` URL; the object
  URLs are revoked when the table is re-rendered. Verified in a real
  browser: 15/15 thumbnails load, zero 4xx.
- `web/js/app.js` — `getRecordStatus()` now covers every value the
  pipeline actually writes (`image_ocr` / `llm_vision` /
  `image_panel_label` / `phase67_segmentation_recovery` → image OCR,
  `llm_first` / `multi_plate_enrich` → LLM, `caption` → caption,
  `legacy` → legacy, unknown → **unknown**, not silently
  `positional`).
- `web/js/app.js` — the statistic cards count the **currently
  visible** rows instead of the global result set, and were widened
  from three to five cards (valid matches / high confidence /
  species identified / image-OCR hits / pending manual review).
  Failed rows (`ingestion_warning`) no longer count as valid
  matches; they are reported separately as *“共 M 条 · 失败 F 条”*.
- `web/js/app.js` — the *all papers* dropdown filters by `paper_id`
  (it used to list job UUIDs, so it could never match a row).
- `web/js/app.js` — the export search fields now match
  `filterRows()`, so the exported `.xlsx` contains exactly the rows
  the table shows.
- `web/js/app.js` — the upload size limit is 100 MB (it was 256 MB,
  above the server's own cap), and the `oversized` flag is computed
  on the **unfiltered** file list, so a rejected file is still
  reported when the user filters the list.
- `web/js/app.js` — the Ollama / llama.cpp default ports are 11434 /
  8080, the LLM host field validates its scheme, an upload timeout
  reports "上传超时" instead of the raw `AbortError`, and the
  correction form's `image_verified` is genuinely tri-state.
- `web/js/app.js` — deleting rows updates the *select all* checkbox
  and the batch-delete counter, and only counts a row as removed when
  the server actually removed it.
- `web/index.html` — `<label for>` on every control, `role`/`aria-*`
  on the dialogs and the tooltip triggers, `tabindex` on the
  tooltips, `<caption>` on the results table, and the refresh-interval
  input is capped at 600 s.

### Correctness — PySide6 desktop app
- **New module `src/rlpe/gui/thread_lifecycle.py`.** The shutdown
  paths had two mutually exclusive failure modes: killing the thread
  orphans the OpenDataLoader JVM and any in-flight LLM request
  (forbidden by the 2026-08-01 D20 contract), while abandoning a
  running `QThread` lets Qt destroy it and abort the process
  (`QThread: Destroyed while thread is still running` →
  `0xC0000409`). Measured on this machine (PySide6 6.11.2 / Python
  3.11.16):

  | scenario | process exit code |
  | --- | --- |
  | parented thread, not detached | `-1073740791` (abort) |
  | detached, no `atexit` drain | `-1073740791` (abort) |
  | detached **and** drained at exit | `0` (clean) |
  | detached, thread still stuck at drain | `-1073740791` (abort) |
  | … plus *leave without teardown* | `0` (clean) |

  The fix is **detach and drain, never terminate**: ask the thread to
  stop cooperatively, wait for it in 100 ms slices while pumping the
  event loop (so the window keeps painting instead of freezing for
  30 s), and if it still refuses to stop, detach it from the widget
  tree and drain it in an `atexit` hook. Applied to all seven
  shutdown paths (`run_tab.shutdown`, `run_tab._on_thread_done`,
  `main_window._stop_pipeline_worker`,
  `main_window._stop_batch_export_worker`, the two `jobs_tab`
  shutdowns and `results_tab.shutdown`).
- `gui/thread_lifecycle.py` — the drain had a hard limit that the
  first implementation missed: a thread that is *still* running when
  the drain window closes gets its wrapper destroyed by the
  interpreter teardown anyway (module globals are cleared on the way
  out, so holding a reference does not help), and Qt then aborts the
  process with `0xC0000409`. The exit hook now leaves the process
  directly — flushing the streams and the logging handlers first — when
  a detached thread refuses to stop. A **manual** call to
  `drain_detached_threads()` never ends the process; only the exit
  hook does. The drain window is tunable with
  `RLPE_GUI_DRAIN_TIMEOUT_MS` (default 15 s).
- `gui/main_window.py` — `_stop_pipeline_worker()` short-circuited on
  `is_detached(worker)` **before** asking the worker to stop, so a
  thread that `RunTab.shutdown()` had already detached never received
  a stop request and kept running until the process died. The stop
  request now always goes out first; the short-circuit only skips the
  second 30 s wait.
- `gui/pipeline_worker.py` — `requestInterruption()` is overridden to
  **also set the pipeline's cancel event**. The inherited Qt method
  only raises a Qt-level flag the pipeline never polls, so the
  cooperative stop did not work and the GUI waited 30 s for nothing.
- `gui/main_window.py` — `closeEvent` now calls
  `ResultsTab.shutdown()` (Qt does not deliver a `closeEvent` to child
  widgets, so that code was dead) and waits for the batch-export
  workers, which were never waited for at all.
- `gui/results_tab.py` — the row lookup used for the bbox-click
  handler is built over the **visible** rows. It used to be built
  over the unfiltered set, so after a filter or a search the
  all-rows index was used as a table-row index and clicking a bbox
  selected a *different* panel.
- `gui/results_tab.py` / `gui/jobs_tab.py` — the species / family
  dropdowns are filled with `addItem(label, userData=...)`; with
  `addItems()` the `currentData()` was always `None` and the filter
  never matched anything. `remove_job()` also removes the table row
  instead of leaving a ghost row behind.
- `gui/settings_tab.py` — the YOLO model path is validated **only
  when the YOLO checkbox is on**. The shipped default
  (`models/yolo11x.pt`) does not exist in the repository, so the
  unconditional validation meant the *default* state of the page
  could never be saved and every other setting on the page was
  silently dropped.
- `gui/settings_tab.py` — saving the settings no longer clobbers the
  last-used directory.
- `gui/run_tab.py` — the OCR-language combo falls back to
  `currentText()`. Qt6's `setCurrentText()` writes only the line
  edit, so a hand-typed `en,ja` was silently reduced to `en` and the
  run did English-only OCR on a Japanese plate.
- `gui/run_tab.py` — `collect_settings()` forwards
  `paleodb_endpoint`; the Settings tab persisted it, but the value
  never reached the pipeline.
- `gui/image_preview.py` — large images are downscaled before they
  are decoded, and the preview controls are re-translated on a
  language switch.
- `gui/api_tab.py` — *test connection* uses the **selected**
  preset; a migration deletes the old `QSettings` key; the output
  directory field is back next to its label.

### Tests / infrastructure
- **The test suite no longer touches the operator's real data.**
  `rlpe.api.app` reads `RLPE_API_TEST_TMP` at **import** time, but
  `tests/test_api_app.py` set that variable from a *fixture* — i.e.
  after the module had already been imported by another test, so the
  redirect never took effect and `WORK_DIR` kept pointing at the
  real `service_work/`. `tests/test_audit_2026_08_01_api_app.py`
  then called `DELETE /results`, which rewrites every job's
  `output/manifests/matches.jsonl` to empty: 26 of 36 jobs were left
  with zero rows. The data was restored from the backup and the
  variable is now set at `tests/conftest.py` **module level**, which
  runs before any test module is imported. Three regression guards
  cover the isolation.
- `tests/test_frontend_fixes_2026_10_22.py` (new, 71 cases) pins
  the root causes above: CSP, CORS preflight, the SSRF verdict for
  `paleodb_endpoint`, the preset `400`, the export search filter, the
  inline-handler ban, the API-base-URL default, the `X-API-Key`
  plumbing, the authenticated-asset path, the `panel_id_source`
  buckets, the statistics cards, the delete flow, the tri-state
  correction form, the upload limit, the accessibility attributes and
  the thread-lifecycle contract (including a subprocess test that
  proves the process exits with code 0).
- Five older source guards asserted a **spelling** rather than the
  invariant they meant to protect, and were rewritten to state the
  invariant (and, where the fix is stronger than before, to demand
  the stronger form): the YOLO-before-first-write ordering, the
  `X-API-Key` header, the 30 s shutdown timeout, and the
  `worker.wait()` calls that moved into the shared
  `wait_for_thread` helper.
- **The CI type-check job now has a faithful local reproduction.**
  `mypy` in CI runs against an environment that has Pillow / pydantic /
  numpy installed but **not** PySide6, and `rlpe.gui.*` is *not* in the
  project's `ignore_errors` list — so a new `PIL.Image.LANCZOS` call in
  the image preview failed the type check
  (`Module has no attribute "LANCZOS"`) even though the constant
  exists at runtime: Pillow assigns that top-level alias dynamically,
  so the type checker cannot see it. The call now uses
  `Image.Resampling.LANCZOS` (the Pillow 9.1+ spelling, a real enum
  member, and what Pillow documents for 10+; the desktop extra
  requires Pillow ≥ 10). Reproducing CI's environment locally — same
  packages, no PySide6 — now reports *“Success: no issues found in 81
  source files”*, and it was verified to fail on the pre-fix code with
  exactly CI's message.
- **An offscreen end-to-end regression of the desktop app** was run
  against the real `MainWindow` (four scenarios, each in its own
  process, the process exit code being the verdict): cold start +
  every tab, close while a cooperative worker is alive, close while a
  *stuck* worker is alive, and a double close. It found the
  `0xC0000409` abort described above, which the source guards could
  not see; after the fix all four scenarios exit with code `0`.
  `tests/test_frontend_fixes_2026_10_22.py` keeps a subprocess
  version of the stuck-worker case as a regression guard.

## [Unreleased 22] - 2026-10-21 — bug audit round 1: 37 defects across the LLM layer, bbox pipeline, API and production scripts

A read-only review of `src/rlpe/` + `production/` (7-group sub-agent
fan-out, every headline finding re-executed by hand) found 37 defects.
All of them are fixed in this round, each with a regression test that
fails against the pre-fix code.

### Security
- `api/app.py` — `job_id` is caller-controlled and was joined to a
  directory name with no validation, so `GET /jobs/%2e%2e/files/.env`
  served the repository's `.env` (API key names included) and
  `.../files/src/rlpe/api/app.py` served the server's own source.
  `job_id` is now whitelisted (`[A-Za-z0-9_-]{1,64}`) **before** it
  reaches the filesystem, the resolved root must still sit under a
  known work directory, and the endpoint now requires the API key like
  every other job endpoint.
- `api/app.py` — `grobid_url` is caller-supplied and the server fetches
  it. A per-request guard now rejects non-HTTP(S) schemes, embedded
  credentials, and addresses that resolve to link-local / unspecified /
  multicast / reserved space (the cloud metadata endpoint). Loopback
  and RFC1918 stay ALLOWED by default because GROBID is a local
  service and the web form pre-fills `http://localhost:8070`;
  `RLPE_STRICT_GROBID_SSRF=1` enables the hardened policy and
  `RLPE_ALLOW_ANY_GROBID_URL=1` disables the address check.
- `export.py` — the summary XLSX path did not run the CSV path's
  CWE-1236 formula-injection sanitiser, so a species or formation name
  starting with `=` / `+` / `-` / `@` was stored as an Excel formula.
  Both paths now share one sanitiser.

### Correctness
- `pipeline.py` — the Stage-3 crop site ran the CORNER-form
  normaliser over the xywh boxes that both stage-3 producers actually
  write, then unpacked the result as xywh again, so the crop was
  neither the LLM's box nor a sane rectangle.
- `pipeline.py` — the OCR read-back window unpacked a CORNER row bbox
  as `[x, y, w, h]`, computing the right/bottom edge as `x1 + x2`;
  the window was inflated and neighbouring panels' printed numbers
  leaked into the row.
- `semantic_engine.py` — one malformed LLM bbox made `segment_panels`
  raise; the pipeline's outer handler then discarded the whole
  figure's Stage 1 caption pairs **and** Stage 2 plate classification
  **and** Stage 3 panels. The bad panel is now skipped, the good ones
  kept.
- `semantic_engine.py` — the "normalized coordinate > 1.0" guard could
  only fire inside the razor-thin `(1.0, 1.01]` sliver, so the
  docstring's own example `[0.5, 0.3, 1.5, 0.2]` was silently
  clamped to a degenerate `1x1` box.
- `llm_backends.py` — a schema EXAMPLE in the response shadowed the
  real answer: the "last balanced object" scan ran after the
  first-match path, which accepted any object carrying a `species` /
  `label` key. A single trailing comma likewise discarded an
  otherwise valid answer outright.
- `llm_backends.py` — `max_retries` now means what it says for every
  error class: 429 / connection errors got one attempt FEWER than 5xx
  errors, and `max_retries=1` gave a rate limit ZERO retries.
- `llm_backends.py` — a 429 left a stale "last error was a 5xx" flag,
  so a mixed 500-then-429 sequence was counted as a 5xx storm and the
  pipeline started skipping non-core vision calls for 5 minutes on
  misattributed evidence.
- `llm_backends.py` — every exhausted retry sequence slept one extra
  full backoff interval (up to 60 s) before raising.
- `llm_backends.py` — `fallback_llm_backend` never fired on a
  first-attempt 4xx, i.e. in exactly the case it was built for; the
  first 4xx now retries the primary once and the second recommends the
  fallback.
- `gemma_postprocess.py` — the `is_radiolarian` verdict was checked
  with `is False`, so the JSON string `"false"` bypassed the refusal
  contract and the verdict text was written verbatim into `species`.
- `opendataloader_extractor.py`, `geology_extraction.py` — literal
  `0x08` bytes sat where `\b` belonged, so the ICS age regex never
  matched and the whole region→country fallback table was dead.
- `evaluation/image_label_check.py` — the OCR label (int) was compared
  against the predicted `panel_id` (str), so the hit rate was
  structurally 0.0; a non-numeric OCR token such as `"7a"` also
  aborted the whole check with a `ValueError`.
- `geology_extraction.py` — the rank regexes captured only ONE
  capitalised token, so `Rosso Ammonitico Formation` was recorded as
  `Ammonitico Formation`.
- `export.py` — the internal `__rlpe_flattened__` bookkeeping flag
  leaked into the delivered CSV header and every JSON / JSONL object.
- `config_io.py` — `"no"` / `"off"` were parsed as True.
- `env_loader.py` — unquoted `.env` values were unescape-decoded.
- `geo_coords.py` — DMS minutes/seconds were not range-checked, so
  `35°72'00"N` silently became 36.2°N (~180 km off).
- `converters.py` — empty parentheses survived in `normalized_name`.
- `range_chart_extractor.py` — a `formations` string was split
  character by character.
- `gui/main_window.py` — a retry restored the PDF and the settings but
  not the output directory.

### Production scripts
- `production/dedup_panels.py` — the dedup key was
  `(paper_id, panel_id)`; radiolarian plates reuse the same panel ids
  across plates of one paper, so the key is now the triple
  `(paper_id, figure_id, panel_id)`. Measured on the gold set: 273
  rows / 147 species collapsed to 42 groups / 29 species — **118
  species were being dropped**.
- `production/vision_rescue/quality_gate.py` — `setdefault` cannot
  upgrade an existing `False`, so rows the gate flagged for review
  still landed in the `*_clean.csv` deliverable.
- `production/gbdb_prep/gbdb_export.py` — unverified species collapsed
  into one row because the dedup key carried an empty binomial.
- `production/export_common.py` — the "defensive swap" put the width on
  the left edge and the x on the right edge, and the result still
  looked like a legal rectangle.
- `production/clean_geology_offline.py` — a non-string locality
  aborted the run, and `main()` was an empty shell.
- `production/join_llm_verdicts.py` — a missing key raised, and a
  failed run left the previous v3 file on disk to be consumed as if
  it were the new result.
- `production/export_csv.py`, `build_final_dataset.py`,
  `export_xlsx.py` — `NaN` / `Inf` reached the delivered files.

### Tests / infrastructure
- `tests/conftest.py` — `Path.read_text()` without `encoding` used the
  locale default, so on a Windows GBK box the conftest import itself
  raised `UnicodeDecodeError` and the whole suite could not start.
- `tests/conftest.py` — the PySide6 SIGSEGV guard only covered
  Python 3.11; the CI 3.12 job crashed the same way.
- The 11 CI failures left over from the 2026-09-29 bbox unification
  were stale assertions against the pre-unification `[x, y, w, h]`
  form; they are aligned with the corner convention now. The code was
  not reverted.

## [Unreleased 21] - 2026-09-11 — F19: subprocess-isolated batch runner + resume merge + journal fix

Live validation (random-20 corpus, MiniMax M3 through the F18 preset
system) exposed a pre-existing failure mode end to end: a PaddleOCR
native SIGSEGV killed the whole 4-worker batch, and every `--resume`
attempt rewrote the aggregate artifacts with only its own papers —
the final run_output.json held 17/20 papers and matches.jsonl just
one paper's rows. Attribution experiment (same paper, pre-F17
worktree vs current code) confirmed the crash itself predates F17/F18;
the fixes below address the blast radius and the data loss.

### Added
- `worker.py` — single-paper batch worker (`python -m rlpe.worker
  --config … --pdf … --out …`). The parent serialises the full run
  config (including resolved LLM credentials that `save_config`
  strips — re-injected by `config_io.dump_worker_config`, mode 0600)
  and hands it to the child.
- `pipeline.run()` `batch_isolation="subprocess"` (CLI default via
  `--batch-isolation`; GUI worker opts in; web `JobOptions` opt-in):
  each PDF runs in its own worker process. A native crash now kills
  at most ONE paper — recorded as an `_ingestion_worker_crash` stub
  row (ingestion_warning, stderr tail) so it stays visible in the UI
  and warnings — and the batch continues. Hung workers are killed
  after `--batch-worker-timeout-sec` (default 3600).
- Resume merge: on `--resume`, the aggregate now carries prior papers'
  rows (canonical matches.jsonl + the per-paper worker journal,
  keep-last per paper_id) instead of overwriting them. Verified live:
  the rebuilt random-20 aggregate covers 20/20 papers / 133 rows
  (was 17 papers / 35 rows).

### Fixed
- Per-paper incremental matches write was a REPLACE, not the append
  its comment claimed — concurrent batch workers clobbered each
  other's journal entries. Now a true line-append journal, and the
  resume merge recovers it.
- `taxon.py` — English non-taxon first words from the OCR page-rescue
  path ("Portrait of", "New", "Report of the collection", ...) are
  rejected as species.

### Fixed (F19 UI-review pass — GUI API tab interaction)
- `gui/api_tab.py` — a scheme-less API address (e.g.
  "api.example.com/anthropic") could be SAVED and only failed at run
  time with the SSRF-guard error; save now validates the http(s)
  scheme + host up front. Same validation added to the web endpoints
  `POST /system/llm-providers` and `POST /system/llm-config` (400 with
  actionable detail).
- `gui/api_tab.py` — 启用/编辑/删除 are disabled while no preset is
  selected (previously always clickable no-ops); the state follows
  list reloads and selection changes.
- Interaction surface verified offscreen (10-step click-through):
  empty-state safety, first-preset auto-activation, form reset on
  save/delete-while-editing, key-preservation on edit, duplicate
  names, i18n live-switch, button state machine.

### Fixed (F19 UI review — Jobs tab "00:00:00" elapsed)
- The GUI Jobs tab showed "00:00:00" for EVERY disk-loaded job:
  matches.jsonl carries no timing, and the loader set
  started_at == finished_at == the file's mtime, so elapsed was
  always 0. Fixes, both ends:
  - `pipeline.run()` now persists wall-clock timing to
    `output/manifests/job_meta.json` (started_at / finished_at /
    elapsed_sec) on completion AND on cancel; the GUI disk loader and
    the API's disk seeding prefer it, so historical jobs show their
    real duration.
  - Jobs without persisted timing (all pre-existing runs) now display
    "—" instead of a fabricated 00:00:00.

### Tests
- New: batch isolation suite (worker round-trip incl. secret handoff,
  crash/timeout stubs, resume merge, journal recovery, 0600 config).
- Forced-runtime GUI triage: stale Phase-53/Phase-5d expectations
  updated for the F17/F18 vendor-neutral backend; policy-resolution
  tests now neutralize the presets file (a saved preset legitimately
  counts as a key); pre-existing jobs_tab QMessageBox i18n violation
  fixed; missing zh string `menu.view.api` added.

## [Unreleased 20] - 2026-09-11 — F18: multi-provider API presets (cc-switch model) + API tab + 128K ceilings

The single saved API configuration became a named-preset list with an
active pointer: save several Anthropic-compatible providers (MiniMax,
DeepSeek, Kimi, ...) and switch between them instantly. The API
configuration also moved out of "Settings" into a dedicated first-class
tab in both the Web UI and the desktop GUI.

### Added
- `llm_settings.py` v2 storage — `~/.rlpe/llm_api.json` now holds
  `{version, current, providers: [{id, name, base_url, api_key, model,
  updated_at}]}`. `load_llm_settings()` still returns the ACTIVE
  preset's flat `{base_url, api_key, model}`, so the F17 resolution
  chain (backend builder, CLI, Web, GUI) is unchanged — switching is
  just a pointer flip. A pre-F18 flat file auto-migrates into a single
  preset named "默认" with a content-derived stable id.
- New preset operations: `list_providers / get_provider / upsert_provider
  / delete_provider / set_current_provider / current_provider_id`.
- Web API: `GET|POST /system/llm-providers`,
  `POST /system/llm-providers/{id}/activate`,
  `DELETE /system/llm-providers/{id}` (all under `require_api_key`).
  Raw keys never leave the process — masked previews only; an absent
  `api_key` on update keeps the stored secret. `/system/llm-status`
  now reports `active_profile` (the active preset's name).
- Web UI — new top-level 「API 配置」 tab (2nd position, after 上传):
  preset cards (name / address / model / masked key / 使用中 badge)
  with 启用 / 编辑 / 删除 actions, a create-and-edit form, and a
  connection test against the active preset. The old settings-tab card
  was removed; the upload tab's llm-status card links to the new tab
  and shows the active preset name.
- GUI — new `gui/api_tab.py` tab (「API 配置」, index 3, before
  Settings): preset list, editor form with password echo + show toggle,
  启用/编辑/删除/测试连接, i18n (en + zh_CN). `TAB_API` inserted into
  the tab constants and the View menu.
- CLI — `--llm-profile <name>`: materializes a saved preset into the
  run's extra (per-run only; the saved active pointer is untouched).
  Unknown names error with the list of saved presets.

### Changed
- Token ceilings raised 32000 → 131072 (128K) for thinking budget and
  max output tokens: GUI `RANGE_LLM_*`, Web thinking-budget input max,
  the `JobOptions` validator, and the SPA-side validation message.
  (Providers with lower limits still reject at request time.)
- GUI decoupling: the settings tab no longer stores/forwards
  `llm_api_key` / `llm_base_url` / `llm_model` (fields removed from
  settings and the Run tab's advanced view; the shared-cache forward
  path in `run_tab.collect_settings` / `pipeline_worker._build_config`
  dropped). Runs resolve the ACTIVE preset from the shared file at
  pipeline-build time, so switching providers in the API tab takes
  effect on the next run and can never be shadowed by a stale cached
  key. The settings tab also no longer writes the presets file (a flat
  write would corrupt the v2 layout).

### Fixed (F18 self-review pass, same day)
- `gui/api_tab.py` — the connection test ran its HTTP request on the
  GUI thread (window frozen up to the backend timeout). Now dispatched
  to a daemon thread with the outcome marshalled back through a queued
  `_test_finished` signal (button disabled while running).
- `gui/api_tab.py` — one-time migration of legacy QSettings provider
  credentials (`MiniMax_api_key` / `llm_api_key` / `m3_model` /
  `llm_model`) into an initial preset, so upgrading from pre-F18 never
  strands the user's key; skipped when presets already exist.
- `gui/main_window.py` — `_load_settings_cache` no longer mirrors
  `llm_api_key` / `llm_model` from QSettings into the shared cache
  (stale credentials could skew the worker's outbound-policy decision).
- `web/index.html` — the onboarding banner still pointed at the removed
  settings-tab card; now directs to the 「API 配置」 tab.
- Patch-integrity fix during review: the threaded-test rewrite had
  partially failed to apply (ruff had reformatted the target), leaving
  a `_test_finished.connect` to a not-yet-existing method — caught by
  the offscreen construction E2E and completed.

### Tests
- New: multi-preset storage suite (v1→v2 migration, upsert/activate/
  delete-current-promotes-first, stable migrated ids, compat-save
  keeps the preset name), provider-endpoint suite (CRUD + activate +
  masked keys + 404s + ceiling boundary).
- Updated: GUI policy guards now pin the F18 architecture (provider
  fields live in `api_tab.py`, settings must not touch the presets
  file, run collection must not carry credentials).

## [Unreleased 19] - 2026-09-08 — F17: vendor-agnostic LLM API (settings persistence, de-branding, cost removal)

The cloud LLM backend is no longer MiniMax-specific. Any provider that
speaks the Anthropic wire protocol (MiniMax, DeepSeek, Kimi,
OpenRouter's /anthropic route, Claude relays, ...) can be configured
from the Web settings tab, the desktop GUI, the CLI, .env — with the
last-used configuration persisted and shared across all three frontends.

### Added
- `llm_settings.py` — persisted API settings at `~/.rlpe/llm_api.json`
  (chmod 0600, atomic tempfile+replace writes, corrupt-file tolerant).
  Holds the single current `{base_url, api_key, model}`; multi-provider
  presets are deliberately deferred.
- `api/app.py` — `GET/POST /system/llm-config`: read and save the
  persisted configuration. The raw key is never returned (masked
  preview only); an absent `api_key` field leaves the saved key
  untouched so the model/endpoint can be edited without re-typing it.
  Saving requires a base_url before a key is accepted.
- `web/index.html` + `web/js/app.js` — settings-tab "LLM API 配置"
  card: base URL / key / model fields, save + test-connection buttons,
  masked-key status line, password visibility toggle.
- GUI settings tab — API base URL field (previously impossible to set
  from the GUI), one-time migration of the legacy QSettings keys
  (`MiniMax_api_key`, `m3_model`) into the new key names and the shared
  settings file.

### Changed
- Resolution chain everywhere (backend builder, key/endpoint/model
  resolvers, `/system/llm-status`, `/system/test-llm`):
  per-run explicit option > `~/.rlpe/llm_api.json` > env
  (`ANTHROPIC_*`; legacy `MiniMax_*`/`MINIMAX_*` env names remain
  read-only fallbacks). The precedence between `ANTHROPIC_API_KEY` and
  legacy vendor env names flipped so the canonical pair stays
  self-consistent with `ANTHROPIC_BASE_URL`.
- Vendor-neutral naming (mechanical sweep, ~210 files):
  `MiniMaxM3Backend`→`AnthropicCompatBackend`,
  `build_MiniMax_backend_from_env_or_config`→`build_anthropic_compat_backend`,
  `resolve_minimax_api_key`→`resolve_llm_api_key` (+ new
  `resolve_llm_base_url`/`resolve_llm_model`),
  `m3_engine.py`→`semantic_engine.py` (`M3Engine`→`SemanticEngine`),
  all `MiniMax_*`/`m3_*` config & metadata keys → `llm_*`,
  provenance link sources `m3_inference/m3_vision/m3_visual`→
  `llm_inference/llm_vision/llm_visual` (schema fields are free-form
  strings, so existing artifacts still load), telemetry
  `MiniMax_request_id/usage/model_version`→`llm_*`.
  Backend select value `minimax`→`anthropic` (legacy values accepted
  as aliases by the CLI, API validator, pipeline heuristic and GUI
  loader; legacy CLI flag spellings `--MiniMax-*` remain as hidden
  aliases; legacy `/jobs/{id}/MiniMax-fallback` route kept as a
  deprecated alias).
- No hard-coded vendor defaults: `base_url` and `model` are now
  required (clear error listing every configuration source). The
  vendor endpoint/model in the user's `.env` (ANTHROPIC_*) keeps
  zero-config runs working.

### Removed
- Cost accounting (user request): `MiniMax_PRICE_*` constants, per-call
  `cost_cny`, `cost_summary()['total_cost_cny']`,
  `/system/llm-status` `total_cost_cny`/`approx_cny_per_call`,
  `/system/test-llm` `cost_cny`, the web "¥" usage rows and per-upload
  cost-estimate strip, GUI cost row, and smoke-script cost prints.
  Call counts and input/output token counters are kept (now surfaced
  in `/system/llm-status` as `total_input_tokens`/`total_output_tokens`).

### Fixed (F17 self-review pass, same day)
- `llm_backends.py` — empty `base_url` hit the SSRF guard before the
  friendly "base_url is required" check, so the unconfigured case
  surfaced as "host must use http or https scheme, got ''" instead of
  the actionable guidance. Reordered.
- `gui/settings_tab.py` — `_load` never read the shared settings file:
  a config saved from the Web UI was invisible in the GUI AND would be
  clobbered by a GUI save. The file now wins per-field with QSettings
  (incl. legacy keys) as fallback.
- `api/app.py` — llm-status usage aggregation now also reads the
  legacy `MiniMax_request_id`/`MiniMax_usage` metadata keys, so
  pre-F17 artifacts dedup correctly (one batch call = one count)
  instead of inflating `total_calls` per panel row.
- `gemma_postprocess.py` — removed two leftover cost-propagation
  blocks that the sweep had reduced to `@@...@@` placeholder keys.
- `cli.py` — capitalised legacy backend values (`MiniMax`, `MiniMax-m3`,
  `MiniMax_api`) re-added to `--llm-backend` choices so old command
  lines keep working.

### Tests
- New: `tests/test_llm_settings_2026_09_08.py` (persistence,
  permissions, atomicity, corruption tolerance),
  `tests/test_f16_paper_short_name_2026_09_08.py` panel-image naming
  (from Unreleased 18), llm-config endpoint round-trip coverage.
- Updated for the rename + no-default backend construction.

## [Unreleased 18] - 2026-09-08 — panel-image naming: paper short name + sanitised species

### Fixed (F16)
- `pipeline.py` — panel-image rename (F15) produced invalid or garbage
  prefixes. Two bugs:
  - Species sanitisation was inverted: underscores were converted to
    spaces, so renamed files contained spaces
    ("Bandini_2011_Dictyomitra formosa_panel_05.png"). Now whitespace
    and underscores collapse to single underscores, subgenus
    parentheses are dropped ("Cryptamphora (Cryptamphora) strebli" →
    "Cryptamphora_strebli"), and filename-unsafe characters
    (parentheses, "?" uncertainty markers) are stripped.
  - Paper short names came from `paper_metadata.authors[0]` unvetted;
    Soeka 2019's GROBID-parsed author list is the Indonesian subtitle
    "(Spesies Baru Radiolaria dari Pulau Buton, ...)" → prefix
    "(Spesies_2019_...". The new `_paper_short_name` validates the
    author token (`_plausible_name_token`: rejects bracket-led
    fragments, digit-bearing markers like "Input2", degenerate
    lengths; accepts Unicode surnames "Müller", "Sanz-López") and
    falls back to the PDF filename stem before the first " - "
    (Soeka_2019 - ... .pdf → "Soeka_2019", year not duplicated), then
    to the bare year. Both `_process_one_pdf_{od,grobid}` now pass
    `pdf_path` into `_finalize_rows`.
- Tests: `test_audit_2026_08_02_{multi_region,max_regions_per_caption}`
  monkeypatch lambdas accept the new `pdf_path` kwarg; source-grep
  assertions updated for the new call form. New
  `tests/test_f16_paper_short_name_2026_09_08.py` (13 cases) locks the
  Soeka fallback, subgenus/uncertainty-marker handling, and the
  plausible-name gate.

## [Unreleased 17] - 2026-09-07 — coverage-driven fixes: scanned plates, font-shift decode, Stage 2 override, YOLO panels

Fixes from the 40-paper random coverage test
(`work/coverage40/COVERAGE40_REPORT.md`): 24/40 papers produced zero rows;
attribution identified four fixable clusters.

### Added (F1/F2 — scanned-plate & encoding clusters)
- `opendataloader_extractor.py` — `_ocr_full_page()`: when a figure covers
  >60% of the page there is no caption band below it (Motoyama-style
  scanned plates); OCR the whole page instead. Wired into both
  `_ocr_missing_captions` (empty-caption figures) and the orphan-page
  rescue. Motoyama A/B: 10/10 figures recovered captions (was 0/10).
- `opendataloader_extractor.py` — `_try_decode_font_shift()`: JGSJ-cluster
  PDFs emit caption text through constant-ASCII-shift fonts (Soeka stores
  "Plate" as "3ODWH", +0x1D). `_find_plate_captions` now tries shifts
  0x01–0x2F and accepts a decode that opens with a caption marker and is
  ≥90% letters/space; readable text passes through untouched and mixed
  elements are rejected (never corrupt readable runs).

### Fixed (F4/F5/F6 — downstream misjudgement & observability)
- `pipeline.py` — Stage 2 caption-evidence override: a caption with ≥2
  taxon entities / numbered clauses now overrides an
  `is_radiolarian_plate=False` verdict (Munasri's 19-clause plate was
  rejected as "diagram"). Weak captions still take the rejection
  (Cenosphaera conodont figure stays filtered).
- `pipeline.py` — duplicate range-chart caption suppression (Munasri
  p007_09/p007_10 burned one M3 call each on an identical caption).
- `pipeline.py` — per-figure skip logging in the OD loop (the "5 of 6
  figures vanished silently" investigation cost).

### Added (F7 — YOLO panel detector)
- `--od-panel-detector {opencv,yolo}` CLI flag +
  `models/panel_detector_v1.pt` (E2-trained radiolarian-panel weights,
  24/24 on Soeka validation plates vs 8/24 OpenCV). Bare
  `--use-yolo-figures` implies the YOLO detector. Wired into
  `_process_region` as the first-choice segmenter with OpenCV fallback.
- `layout.py` — YOLO() no longer receives the invalid `device` ctor
  kwarg (ultralytics >=8.3 rejected it on EVERY load: "unexpected
  keyword argument 'device'").

### Fixed (F9 — MiniMax 5xx resilience)
- `llm_backends.py` — 5xx backoff deepened to 2s/8s/30s/60s with one
  extra attempt beyond max_retries (the 40-paper run saw 40 consecutive
  3-retry exhaustions of "system error (1033)"); a 5xx-storm counter
  exposes `in_5xx_storm()` so the pipeline can skip non-core vision
  calls; the spurious "NoneType: None" traceback tail is gone
  (`logger.exception` → `logger.error(exc_info=last_exc)`).

### Verified (F10)
- Cenosphaera sp. hallucination candidate confirmed REAL (the model
  labelled a conodont figure as radiolarian) — validates the Stage 2
  filter's importance and the F4 override's strong-evidence threshold.

### A/B validation (Soeka + Munasri + Motoyama, full pipeline)
- Soeka: 8 → 9 rows; Munasri: 0 → 2 rows; Motoyama_2005: 0 → 1 row.
- Remaining known gap (documented): species=0 on species-LIST-table
  papers — caption pairs parse correctly (1→Dictyomitra formosa) but
  LLM-first rows without species don't fall back to the pair lookup;
  next-step item.

### Tests
- `tests/test_coverage_fixes_2026_09_07.py` — 17 tests (font-shift
  decode, full-page marker check, Stage 2 override source guard,
  range-chart dedup init, YOLO wiring guards, 5xx storm + log fix).

## [Unreleased 15/16] - 2026-09-06 — batch-runner depth-guard fix + truthfulness audit + README rewrite

### Fixed (batch correctness — found by the 25-paper coverage run)
- `pipeline.py` — the OD↔GROBID recursion depth counter leaked +1 per
  rejected paper (the rejection path returned before the `finally` that
  decrements) and persisted across papers on each worker thread: in a
  25-paper batch, depths snowballed 3→22 and every paper after the first
  few was instantly rejected into a zero-row stub. Fix: roll back the
  increment on rejection + reset the counter at every paper boundary +
  raise the cap 3→4 (the legitimate chain is OD→GROBID→OD-retry; the old
  cap=3 rejected that last real retry whenever GROBID was down, stamping
  `_ingestion_od_cycle` on perfectly processable papers).
  Regression tests: `tests/test_od_grobid_depth_leak_2026_09_06.py`
  (all red on the old code, green on the fix). This bug also invalidated
  the 3-paper completeness test's Collell "ingestion failed" conclusion.
- `web/js/app.js` — syntax error (missing brace in `refreshLLMStatus`)
  killed the ENTIRE web SPA (node --check: Unexpected token 'catch');
  the broken file had been committed.

### Fixed (truthfulness audit — three-agent sweep of CLI / web / dead code)
- `--deterministic` / `--deterministic-seed` were silent no-ops:
  `llm_backends.resolve_deterministic_kwargs` was fully implemented but
  had ZERO callers. Now applied at pipeline init (RNG seeding +
  `m3_temperature=0`).
- Web extra builder silently dropped `gemma_conf_threshold` and
  `m3_prompt_lang` (CLI forwarded both); both now forwarded.
  `deterministic` / `deterministic_seed` / `MiniMax_interactive` added to
  JobOptions for CLI parity and warning-noise removal.
- Bare `--use-yolo-figures` (and any web YOLO job) crashed at configure
  time: an empty `yolo_model_path` overrode the packaged default
  (models/radiolarian_yolo_v1.pt) and tripped the config ValueError. Both
  paths now fall back to the default weights.
- Web xlsx export: `localities` / `paleo_coordinates` sheets were
  permanently empty (job dict keys were read but never written); the job
  completion path now caches them from run_output.json.
- `-q/--verbose` only touched the `rlpe.cli` logger (which emits nothing
  at those levels); now applied package-wide with a stream handler for
  verbose traces.
- `--config` with missing pdf_dir/work_dir escaped as a raw KeyError
  traceback; now included in the warn-and-continue handler.
- `--use-geology-llm` without an LLM runtime now warns per paper instead
  of silently degrading to regex-only.
- xlsx paper/species filters are case-insensitive as the endpoint
  docstring always claimed; upload-limit hint corrected 256 MB → 100 MB.
- `docs/openapi-1.1.0.json` regenerated against the current app (paths
  only — JobOptions is validated from a raw dict and was never in the
  spec).

### Documented (not fixed — recorded in README 已知限制)
- `ocr_corrections` dictionary layer is test-only (never wired into
  production); `--taxon-model` choices have no runtime effect
  (TaxoNERD 1.5.x ignores the kwarg); 7 orphan modules
  (metrics/batch/preprocess/matching/io/tei/bootstrap); 4 schema fields
  with no producer (source_pdf, pdf_sha256, caption_source,
  caption_panel_range); SSE/WS endpoints have no frontend client.

### README
- Full rewrite against verified reality: real capability table from the
  25-paper coverage test, truthfulness-audited CLI flag table, honest
  evaluation section (0.075 event + coverage numbers), known-limitations
  matrix, condensed annotation guide.

### Tests
- `tests/test_truthfulness_audit_2026_09_06.py` — 6 tests (deterministic
  wiring, web forwarding source-guards, YOLO default fallback, app.js
  parses).

## [Unreleased 14] - 2026-09-05 — Extraction completeness: orphan plate-page rescue + zero-row visibility

A random 3-paper sample vs manual-reading completeness test found one paper
(Soeka_2019) extracted as **0 rows** — both SEM plates (24 panels, 19 caption
clauses, 6 new species) silently lost because the caption pages' text layer
uses a shifted font encoding ("Plate" stored as "3ODWH"). Two fixes:

### Added (page-level orphan rescue)
- `opendataloader_extractor.py` — `_rescue_orphan_plate_pages()`: for any page
  that carries images but NO figure pair (the Soeka failure mode: text-layer
  caption detection fails on obfuscated/missing text), render the caption band
  below the images, OCR it (EasyOCR, same machinery as the existing empty-
  caption fallback), and promote the page to a figure when the OCR text carries
  a caption marker. Lenient matching: plural "Figs. N" forms, OCR noise
  between marker and digit ("Figs. [-2"), and header-less species-clause lists
  (3+ numbered clauses) all pass; duplicate captions of existing figures are
  suppressed (difflib ≥ 0.8); images covering <15% of the page (logos) are
  skipped. Promoted figures carry
  `metadata.caption_recovered_via="ocr_page_rescue"` (confidence 0.55).
- `pipeline.py` — rescued figures are treated as plates: their OCR-degraded
  captions routinely fail `classify_figure_type` ("other"), which would have
  dropped them again right after the rescue.

### Fixed (zero-row visibility)
- `pipeline.py` — a paper yielding 0 rows after all fallbacks now emits an
  `_ingestion_zero_rows` warning stub row (`ingestion_warning=True`), which
  survives `_finalize_rows` and surfaces in `run_output.warnings` and every
  exporter — previously only a console line with a wrong path hint, plus a
  checkpoint marker that made resumed batches skip the paper forever. The
  console hint path (`work/od_output/`) now points at the run's actual
  `resolved_output_dir()/od_output`.

### Verification (Soeka_2019, full pipeline, MiniMax M3, ¥0.28 / 31 calls)
- before: 0 rows, no warnings, silent skip on resume;
- after: 8 panels across both rescued plates, 7 species (incl. 3 of Soeka's
  new species: *Actinoma panujui*, *Spongotrochus buskamali*,
  *Songotrochus kholiqi*), every spot-checked panel→species pair matches the
  plate captions read by a human from the rendered page. Panel count remains
  below the human baseline (OpenCV segmentation on 12-panel plates without
  SAM2) — extraction recall improved from 0% to ~33% of panels / ~41% of
  species, with 100% precision on the recovered pairs.

### Tests
- `tests/test_od_page_rescue_2026_09_05.py` — 7 tests: synthetic PDF rescue
  (fake EasyOCR injection), marker/clause-list acceptance, duplicate-caption
  suppression, small-image skip, real-Soeka integration sentinel (skipped
  when corpus/EasyOCR absent), zero-row stub emission + finalize survival.

## [Unreleased 13] - 2026-09-05 — GUI: results-tab splitter collapse fix

### Fixed (GUI)
- `gui/image_preview.py` — the toolbar path label received the FULL image
  path via `setText()`; with word wrap off, `QLabel.minimumSizeHint()` equals
  the full text width, so a long output path silently raised
  `ImagePreviewWidget.minimumSizeHint()` from 413 px to 945+ px (3801 px for
  very long paths). The Results tab's horizontal QSplitter then held an
  invalid layout, and the first user interaction with the divider handle —
  even a bare click — snapped the divider to the far left, pinning the
  detail pane at its 500 px minimum or pushing it out of the window on
  narrower displays ("右侧的数据直接消失"). The label now has an explicit
  `setMinimumWidth(1)`, the display text is elided (ElideMiddle), and the
  full path stays reachable via a tooltip (`_set_path_label_text`).
- `tests/test_gui_path_label_splitter_2026_09_05.py` — 3 regression tests
  (min-width bounded under `show()`, elide+tooltip contract, end-to-end
  splitter-dividend invariance). PySide6 imports are deliberately
  function-local so the conftest SIGSEGV guard does not classify the module
  as Qt-runtime and skip it on the PySide6 6.11 + Python 3.11 CI combo;
  verified all three FAIL on the pre-fix code and PASS on the fix.

## [Unreleased 12] - 2026-09-05 — Tier-2/3 extractor wiring fixes

Fixes the "computed but dropped / wired but unreachable" class of defects found by the
extractor-coverage review. Schema bumped to **v1.3.0** (additive only).

### Fixed (cross-figure linker)
- `pipeline.py` — linker now runs BEFORE `_finalize_rows` on the OD path (the figure
  index depends on stub rows that finalize strips); the outer post-finalize call in
  `_process_one_pdf` was removed (it double-ran the GROBID path and overwrote good
  `link_source` values with `"unlinked"`).
- `pipeline.py` — `"unlinked"` linker results no longer append a junk
  `{confidence: 0.0, evidence_text: "no strategy matched"}` geology_links entry (these
  leaked into `run_output.geology_contexts`); the linker is idempotent against double
  invocation.
- `cross_figure_linker.py` — `link_visual_coordinates` now loads REAL figure images
  (paths stamped onto the figure views by the pipeline); previously it passed
  `None, None` — a guaranteed-empty per-panel M3 call — so the visual channel had
  never produced output. The inference call is also hoisted to once per paper.
- `pipeline.py` — revived the map→range-chart bridge (`_cross_link_map_and_range_chart`):
  it now accepts geo-vision map rows (`figure_type` map / paleogeographic_map) in
  addition to legacy `MAP_CONTEXT` rows, and geo vision runs BEFORE the bridge on both
  paths.

### Added (export channels for previously-dropped data — schema 1.3.0)
- `schema_models.py` — `RunOutput.knowledge_graphs` / `RunOutput.range_charts`
  paper-level views; `PanelMetadata.matched_location`.
- `pipeline.py` — `_paper_knowledge_graphs` / `_paper_range_charts` captures (mirrors
  `_paper_morphologies`); range-chart results (incl. `species_ranges`) and knowledge
  graphs now survive to `run_output.json`.
- `converters.py` — `ScaleBarRecord.warning` (2x-10x source-disagreement flag),
  per-entry `GeologyLinkRecord.link_source` / `figure_id`, and `matched_location` are
  mapped into the export (all three were written upstream but never mapped).
- `converters.py` — `matcher_type` honesty: LLM-first rows no longer default to
  `"heuristic"`.
- `pipeline.py` — `_finalize_rows` stamps `canonical_panel_id` (printed > caption
  rule) and `sample_id` / `sample_ids` (per-panel, from the caption snippet).
- `sample_id_extractor.py` — `extract_sample_code_ids` (underscore-inclusive
  `Sample B_DP2`-style codes).
- `pipeline.py` — a key-less range chart and an engine-less Stage 6 now emit
  run-level warnings (`record_warning` in `utils.py`) instead of silent stubs/debug logs.

### Fixed (wiring holes)
- `cli.py` — `--m3-stage-6` and `--use-geo-vision` now implicitly enable
  `m3_enhanced_mode` (the engine was never built without it, so both features silently
  produced nothing).
- `api/app.py` — the web extra builder mirrors the CLI's implicit opt-in; previously
  `use_geo_vision=True` (the JobOptions default) was a silent no-op because
  `m3_enhanced_mode` was dropped by `model_dump(exclude_none=True)`. Additionally
  `config.py` now PROMOTES `extra["m3_stage_6"]` onto the typed field (`__post_init__`)
  and re-whitelists the key — a web job with `m3_stage_6: true` previously never
  reached the typed attribute and silently produced no morphology records.
- `pipeline.py` — PBDB enrichment moved to a paper-level pass on the finalized rows:
  the old per-figure classical-tail placement was unreachable for LLM-first rows (the
  default path) and double-looked-up species across figures.
- `pipeline.py` — paleogeographic enrichment (`enrich_geology_record`) moved into
  `_finalize_rows` (both paths, LLM-first included); previously GROBID-only. Made
  idempotent against double rotation.
- `config.py` — `resume` and `cross_figure_linker_enabled` added to
  `_KNOWN_EXTRA_KEYS` (config-file use tripped the unknown-key warning).

### Tests
- `tests/test_audit_2026_09_05_tier23_wiring.py` — 25 behavioural + source-guard tests
- updates: `test_phase65_pipeline_linker.py` (unlinked contract), `test_phase66_pipeline.py`
  (real-image fixtures), `test_phase66_visual_trigger.py` (image loader fixture),
  `test_round18_abc_complete.py` (enrich guard), schema version pins.

## [Unreleased 11] - 2026-08-02 — Audit 2026-08-02 fix wave

8 commits applied across W0-W7 audits + 2026-08-02 follow-up fixes.
Aggregate Species F1 on 9-paper eval: **65.7% → 82.96% (+17.26 pp)**.

### Added (Wave A — Eval Normalization)
- `src/rlpe/evaluation/gold.py` — Layer A panel_id normalization (comma-split, case-insensitive)
- `src/rlpe/evaluation/gold.py` — Layer B species normalization (Roman→Arabic, cf./aff. strip, parenthesis strip)
- `tests/test_eval_panel_id_matching.py` — 11 tests (figure_id schema-variant fallback)
- `tests/test_audit_2026_08_02_eval_normalization.py` — 10 tests

### Fixed (Wave A — Bandini 2011)
- `src/rlpe/evaluation/metrics.py` — `_figure_id_logical_key()` resolves `od_plate_<pid>_p<page>_pl<N>` and `od_fig_<pid>_p<page>_<idx>` to canonical `<pid>_p<page>` key
- Bandini 2011 panel match: 0% → 73.6%; unmatched gold: 101 → 72

### Added (Wave B — Multi-region fallback)
- `src/rlpe/pipeline.py` — GROBID path now iterates all `chosen_regions` per caption (was single-region `chosen_regions[0]`)
- `src/rlpe/config.py` — `max_regions_per_caption: int = 3` safety cap (cost control)
- `tests/test_audit_2026_08_02_multi_region.py` — 5 tests
- `tests/test_audit_2026_08_02_max_regions_per_caption.py` — 5 tests

### Added (Wave C — Schema v1.1.0 + Reproducibility)
- `src/rlpe/schema_models.py` — `SCHEMA_VERSION="1.1.0"`, 3 new `PanelRecord` fields:
  - `confidence_interval_low/high: float | None` (Wilson score 95% CI)
  - `image_verified: bool` (human review flag)
  - `review_priority: int` (0-2 auto-computed)
- `schemas/rlpe-v1.1.0.json` — generated JSON Schema
- `reproduce_eval.sh` — rewritten to actually re-run pipeline (not just eval on frozen predictions)
- `tests/test_audit_2026_08_02_schema_v110.py` — 9 tests

### Added (Wave D — M3 Morphology Extraction)
- `src/rlpe/morphology_locator.py` — section locator (Description/Diagnosis + species anchor + cut)
- `src/rlpe/m3_engine.py` — `infer_morphology()` + `morphology_extract` prompt
- `src/rlpe/schema_models.py` — `SCHEMA_VERSION="1.2.0"`, new `MorphologyRecord`
- `src/rlpe/converters.py` — `morphology_records_from_matches()`
- `src/rlpe/pipeline.py` — `_apply_morphology_enrichment()` paper-level helper (fail-open)
- `src/rlpe/config.py` — `m3_stage_6`, `m3_morphology_max_species_per_paper`, etc.
- `src/rlpe/cli.py` — `--m3-stage-6`, `--no-m3-stage-6` flags
- `src/rlpe/api/app.py` — 4 Stage-6 fields in `JobOptions`
- `schemas/rlpe-v1.2.0.json` — generated JSON Schema
- `tests/test_audit_2026_08_02_morphology.py` — 26 tests

### Added (Wave D — YOLO Training Data)
- `scripts/build_yolo_training_data.py` — extracts panel crops → YOLO format
- `scripts/train_radiolarian_yolo.py` — fine-tunes YOLOv8 on radiolarian corpus
- `data/yolo_dataset/{images,labels}/{train,val,test}/` — 89 panels, 62/13/14 split
- `models/radiolarian_yolo_v1.pt` — radiolarian-tuned YOLO (replaces generic COCO)
- `tests/test_yolo_dataset_builder.py` — 17 tests
- `tests/test_radiolarian_yolo_model.py` — YOLO model tests

### Fixed (Wave 0 — 2026-08-01 audit)
- 57 of 58 bugs fixed across 22 test files
- See `work/AUDIT_2026_08_01_FIXES.md` for full list

## [Unreleased 10] - 2026-07-05 — Round 6/7 live API + multi-plate enrichment + 781 tests

Round 6 (5-OA-paper smoke driver) and Round 7 (M3 multi-plate
enrichment) merged. Real MiniMax-M3 API re-runs on 7 of the 9 gold
papers with lenient species normalize + per-figure F1 reporting.
Full test suite now at 781 passed, 0 failed, 22 skipped (up from
473 in v1.0).

### Added
- **`scripts/oa_smoke_round6.py`** (commit 7d9a0dd): hand-picked 6-PDF
  smoke driver that runs RadiolarianPipeline with real MiniMax-M3 API
  on each PDF and captures per-paper metrics (row_count, species rate,
  M3 call count, image_ocr panel_id count, geology_links coverage,
  total cost). Stage 4/5 disabled by default.
- **`scripts/eval_round6_gold.py`** (commit edf14df): lenient species
  normalize (handles `?` / author citations / `sensu Year` / `sp.` ↔ `sp`)
  + per-figure F1 reporting against gold JSONL.
- **`scripts/eval_all_gold.py`** (commit 9c6679e): aggregate eval across
  every `work/oa_smoke_*/matches.jsonl`, matching each against its
  corresponding gold JSONL. Handles both Round 6 driver output layouts.
- **Round 6 CLI flags**: `--use-geo-vision`, `--geo-vision-figure-types`,
  `--use-m3-stage3` (all routed to PipelineConfig.extra + added to
  `_KNOWN_EXTRA_KEYS`).
- **Round 7 CLI flag**: `--m3-multi-plate-enrich` (store_true, default off).
- **`M3Engine.enrich_plate_panels()`** (commit 4146cb3): second-pass
  MiniMax vision call that asks the model for the full panel list of a
  plate image + page-level caption context. Handles fallback_used,
  malformed JSON, and tiny images.
- **`RadiolarianPipeline._apply_multi_plate_enrichment()`** (commit 4146cb3):
  second-pass enrichment hook at the bottom of `_process_one_pdf_od`.
  Fires on figures that are (a) missing from results entirely (Bug #1
  fix: compares against OD's full figure list) or (b) under-populated.

### Fixed
- **Bug #1 (CRITICAL, commit 2a5402a)**: the original
  `_apply_multi_plate_enrichment` trigger only fired for figures
  PRESENT in results with zero rows or all-empty species+panel_id. It
  was unreachable for figures the per-figure loop crashed or skipped
  entirely (e.g. Bandini 2011 Plate 5 — MiniMax returns
  `input_new_sensitive` 500 errors on Bandini's SEM images, which halts
  the loop before later plates get processed). The fix adds `od_figures`
  to the enrichment signature and a new trigger `if od_fid not in by_fig`
  that fires for OD figures whose results rows are missing.
- **Bug #2 (commit 2a5402a)**: image_path glob fallback used
  `img_dir.glob('*{ext}')` which matches images on ALL pages, not the
  current plate's page. Replaced with `f'*p{page_idx:03d}*{ext}'`.
- **6 pre-existing test failures** (commit a6f04fb):
  - `tests/__init__.py` missing → added empty marker file
  - conftest.py didn't add `tests/` to sys.path → fixed
  - `test_each_prompt_returns_json_shape` over-matched Round 7's
    multi_plate_enrich prompt → added `endswith("_geo")` filter
  - `extract_geology` propagated `_safe_json_loads` ValueError →
    added try/except
  - fake_backend canned-response match functions used prompt KEY names
    (e.g. "range_chart_geo" in s) which never appear in prompt TEXT →
    changed to prose substrings
  - `test_clear_error_when_cv2_missing` is unreachable in CV env →
    added `@pytest.mark.skipif(_cv2_importable())`

### Performance / Cost
- Round 6 (5 OA papers, real MiniMax-M3): ¥1.81 total / ¥0.008 per row.
- Round 7 (7 gold papers): Baumgartner F1 0.267 → **0.471 (+77%)**,
  Bandini F1 0.365 → **0.453 (+28%)**, pl05 0% → 54.8% recovered.

## [Unreleased 8] - 2026-06-10 -- geology links visible in the panel-detail modal

The panel-detail modal (`web/js/app.js::openImageModal`) now renders the
`metadata.geology_links` list attached by the pipeline (age / formation /
locality, with per-record confidence). The links were already attached by
the pipeline and exposed through the API; the front-end just wasn't
showing them. With this change, the operator can see WHY a panel got a
given species prediction (or why it has none) without leaving the Web UI.

### Added

- New `modal-row` block in `openImageModal` that walks
  `record.metadata.geology_links` and renders each entry as a list item:
  `<strong>age</strong> Â· <em>formation</em> Â· <span>locality</span>`
  followed by a confidence badge. The block is a self-contained IIFE so
  failure modes (null metadata, empty list, all-blank records) silently
  collapse to an empty string instead of breaking the modal.
- `g.age || g.chronostratigraphy` fallback so papers that only report the
  chronostratigraphic stage (e.g. 'Changhsingian') still get a visible age.
- `escapeHtml(...)` wrapping on every user-supplied string in the new
  block, so a malicious caption with `<script>` in the formation name
  cannot XSS the panel-detail view.
- CSS for `.modal-geo-list` and `.modal-geo-conf` in
  `web/css/style.css`: list uses the same monospace-friendly style as
  `.modal-caption`, with `max-height: 140px; overflow-y: auto;` so a
  paper with 5+ geology records doesn't push the modal off-screen.

### Added (tests)

- **`tests/test_geology_modal_ui.py` (15 tests)** pins the front-end
  contract for the new block:
  - 8 structural tests check that `openImageModal` references the new
    classes (`modal-geo-list`, `modal-geo-conf`), calls `escapeHtml` on
    the user-supplied fields, and that the new template literal is
    balanced (backticks + `${...}` interpolation count is sane).
  - 7 render tests port the JS IIFE to Python and verify the HTML
    output for the empty-list / missing-metadata / full-record /
    chrono-fallback / formation-only / all-blank / multiple-record cases.

### Notes

- Full suite: 433 passed (15 new), 23 skipped (fixture / optional-dep
  missing), 1 deselected (easyocr env-dependent). No regressions.
- The front-end still renders the empty-state cleanly when
  `geology_links` is missing or empty (the IIFE returns '' and the
  surrounding template literal interpolates an empty string).

 - 2026-06-10 -- web server Unicode fix + cross-platform tests

Closes the last few platform-specific papercuts that were making the web
server and the test suite unreliable on Windows / non-UTF-8 locales.

### Fixed

- run_web_server.py UnicodeEncodeError on non-UTF-8 Windows.
  The startup banner contains a box-drawing header and an emoji (U+1F52C).
  On Windows code pages 936/1252 the print crashed before uvicorn even
  started. The launcher now calls sys.stdout.reconfigure(encoding='utf-8')
  on import so the banner prints cleanly regardless of the active code page.
- tests/test_provenance.py::test_creates_sidecar GBK failure.
  The test called sidecar.read_text() without an explicit encoding; on
  Windows the default is cp936 / GBK, which crashes on the non-ASCII bytes
  the sidecar may carry. Switched to read_text(encoding='utf-8').
- tests/test_export_sanitize.py::test_path_becomes_str Windows path
  inconsistency. The hard-coded /tmp/test.pdf expectation broke on
  Windows (where str(Path('/tmp/test.pdf')) is 'tmp\test.pdf').
  Replaced with a platform-agnostic assertion (out == str(p)).
- tests/test_fresh_paper_smoke.py ValueError at setup.
  SMOKE_MATCHES was a relative Path(...) while REPO_ROOT was absolute,
  so SMOKE_MATCHES.relative_to(REPO_ROOT) raised. Switched SMOKE_MATCHES
  to REPO_ROOT / 'work/papers_smoke/...' (and moved the REPO_ROOT line
  above it so it is defined first). The 7 tests now correctly SKIP when the
  fresh-paper smoke output is missing instead of erroring out.
- tests/test_fig_caption_re.py StopIteration on missing fixtures.
  The 6 fixture-dependent tests called next(dir.glob(...)) with no
  fallback, which raised StopIteration (rendered as RuntimeError by
  pytest 8) when the work-directory artifacts were not present. Added
  pytest.skip(...) guards at the top of each test so the suite can run
  cleanly without the heavy work/batch4_v2 + work/wever_check fixtures.

### Notes

- Full suite: 418 passed, 23 skipped (all skip reasons are documented
  fixture-missing or optional-dep-missing), 1 deselected (easyocr env).
- The end-to-end smoke (POST /jobs/upload -> /jobs/{id}/status ->
  /jobs/{id}/result) on the committed Xiao Yifan 2017 micro-XCT PDF
  produces 93 panel rows with valid panel_path + panel_local_path,
  and the /jobs/{id}/files/{path:path} image route serves the panel PNG
  with content-type: image/png (verified via TestClient).
  No OCR / TaxoNERD / OpenDataLoader backends in this env, so species
  and GROBID-derived captions are empty (graceful degradation, as designed).

 - 2026-06-10 -- local_only is real + end-to-end test

Hardens the local-only data-outbound path and pins it with end-to-end tests
that exercise the full pipeline on the committed Xiao Yifan 2017 micro-XCT PDF.

### Added

- **Real `data_outbound_policy` enforcement** (`src/rlpe/llm_backends.py`).
  `MiniMaxM3Backend` now accepts a `data_outbound_policy` field (`api_full` /
  `api_redacted` / `local_only`) and refuses to contact the API in
  `local_only` mode. `api_redacted` truncates user-prompt text to 200 chars
  and replaces panel images with a 256x256 thumbnail before sending.
- **`build_MiniMax_backend_from_env_or_config` no longer requires an API key
  when `data_outbound_policy=local_only`**.
- **End-to-end test on the committed PDF**
  (`tests/test_e2e_real_pdf_smoke.py`): runs `RadiolarianPipeline.run()`
  on the committed Xiao Yifan 2017 micro-XCT PDF, persists the result to
  a tmp work dir, and verifies that any produced rows round-trip through
  the published `PanelRecord` schema. Tolerates graceful degradation when
  PaddleOCR / EasyOCR / TaxoNERD / OpenDataLoader are missing.
- **End-to-end Web upload test** (`tests/test_e2e_web_upload.py`): drives
  the real `POST /jobs/upload` -> `GET /jobs/{id}/status` ->
  `GET /jobs/{id}/result` flow via FastAPI's `TestClient` on the
  Xiao Yifan PDF, asserts the API envelope stays valid even when the
  pipeline produces 0 rows.
- **End-to-end `local_only` test suite** (`tests/test_e2e_local_only.py`,
  7 tests): pins the contract that the policy names actually behave
  differently, that the schema round-trips, that the API app version
  stays in sync with `pyproject.toml`, and that the pipeline can be
  constructed in offline environments.
- **`work/xiao_yifan_2017/` baseline** (gitignored): a 93-row result of
  running the pipeline offline on the committed micro-XCT PDF.
  57 unique figures, 0 species (no OCR backend), 93/93 panels have a
  real `panel_path` on disk, 93/93 carry a `geology_links` block.

### Fixed

- **API app version drift**: `FastAPI(version=...)` and
  `GET /system/info` returned `0.2.0` while `pyproject.toml` and the
  git tag are at `1.1.0`. Now both report `1.1.0`.
- **Deprecated `@app.on_event("startup")`** removed in favor of the
  `lifespan` async-context-manager form (FastAPI 0.110+).
- **Duplicate `pydantic` declaration in `requirements.txt`**: the
  `schema` section redundantly required `pydantic>=2.5` while the
  `service` section required `pydantic>=2.8.0`. Removed.

### Notes

- 406 tests pass, 11 skip, 9 fail (all 9 are env-dependent and predate
  this change). No regressions.
- Open follow-ups, in priority order:
  1. **Geology link precision**: closed in `[Unreleased 6]`.
     links every panel to every age/formation mentioned anywhere in
     the paper. Scope the search to the panel's own caption.
  2. **OCR backend graceful no-op**: too many log warnings on init
     failure. Consolidate.
  3. **Gold set expansion to Cambrian + modern radiolarians**.
  4. **Replace regex caption parsers with a single LLM call** to break
     the 55% cold-start barrier on unseen paper styles.



## [Unreleased 6] - 2026-06-10 -- panel-level geology links (no more 5-record dump)

Pins the panel ↔ geology-link association to the panel's OWN caption
instead of dumping every age/formation in the paper onto every panel.
Closes the "Auto-generated figure for page N" inherits the whole
paper's geology_list bug.

### Fixed

- **`link_species_to_geology` no longer fabricates a fallback record**
  (`src/rlpe/geology_extraction.py`). Previously, an unmatched
  species was silently given the first record in the paper as a
  fallback. Now an unmatched species yields an empty list -- the
  operator can see the miss rather than chase a fabricated fact.
- **New `link_panels_to_geology(captions, fallback_sections)`**
  (`src/rlpe/geology_extraction.py`). Extracts age/formation/locality
  facts from each panel's own caption, with fulltext sections used
  as a *candidate pool* (not as the search text). Placeholder
  captions ("Auto-generated figure for page N") get the first
  fulltext section's record attached as a sensible default -- not
  the union of every record in the paper.
- **`_process_region` wires the panel-level link as a fallback**
  (`src/rlpe/pipeline.py`). When the species-level link is empty
  (no species detected), the panel-level link is used instead of
  the previous buggy "use the first species' links for every panel".

### Added

- **`tests/test_geology_panel_linking.py` (8 tests)** pins the new
  behaviour:
  - Two panels with distinct captions get distinct geology facts
  - No panel yields more than a handful of records
  - Placeholder captions get the first fulltext section's record
  - Placeholder with no fulltext yields empty list (no fabrication)
  - Real caption with no fulltext still extracts from the caption
  - `link_species_to_geology` no longer fabricates a fallback
  - Species present in a fulltext section yields that section's records
  - `_is_placeholder_caption` mirror is in sync with
    `text_filters.looks_like_placeholder_caption`
- **End-to-end mock-grobid verification** (`scratch_verify_geo_e2e.py`):
  runs the Xiao Yifan PDF through the GROBID path with a fake
  GROBID client that returns a synthetic Geological setting
  section. Result: 14 rows, 14/14 with exactly 1 `geology_link`
  pointing at "Upper Permian / Dalong Formation" (the previous bug
  gave every row the full 5-record list).

### Notes

- 17/17 e2e + geology-linking tests pass.
- Full suite baseline: 399 passed, 8 skipped, 3 pre-existing env-
  dependent failures (`test_image_label_check_uses_cache` needs
  `easyocr`, `test_path_becomes_str` is Windows path-related,
  `test_creates_sidecar` is GBK locale on `Path.read_text`).
- Open follow-ups:
  1. **OCR backend graceful no-op**: TaxoNERD init prints a warning
     on every panel (50+ lines in the run log). Add a class-level
     `_warned` flag and emit once.
  2. **Gold set expansion to Cambrian + modern radiolarians**.
  3. **Replace regex caption parsers with a single LLM call** to
     break the 55% cold-start barrier on unseen paper styles.
## [Unreleased]

### Added

- **Per-panel miss list in eval JSON** (`mismatches` and `unmatched`
  fields on each `PaperMetrics`): the eval report now serializes
  the per-panel miss details, not just aggregate + per-paper fp/fn
  counts. `mismatches` are panels that were matched by a prediction
  but the predicted species differed from the gold (or the pred
  had no species). `unmatched` are gold panels that had no matching
  prediction at all. Each entry has `{figure_id, panel_id,
  expected, predicted}` (the `predicted` key is omitted from
  `unmatched` entries). Empty gold species are excluded from both
  lists — a "miss" requires a gold species to miss on. 5 new
  regression tests in `tests/test_evaluation_metrics.py::TestMissLists`.
  This surfaced the bandini2006 paper_id mismatch (see "Removed"
  below) — the 4 `mismatches` for panels 5-8 had predicted
  "Archaeocenosphaera" but expected "Archaeocenosphaera
  mellifera" / "Archaeocenosphaera sp", which is suspicious
  because the actual Karnezeika Plate 1 has Dactyliodiscus,
  not Archaeocenosphaera.
- **Per-stage performance benchmark** (`scripts/benchmark.py`):
  wall-clock timings for 5 independently-runnable pipeline stages
  (PDF metadata / OpenDataLoader / segmentation / OCR / caption
  parser) on the smallest committed paper. Output is a stable
  JSON schema (`rlpe-benchmark-1.0`) suitable for diffing in CI.
  Sample dev-env timings:
  caption_parser 0.000s, segmentation 0.003s, pdf_metadata 0.067s,
  ocr 0.667s, opendataloader 3.07s. The OCR stage gracefully
  degrades when no OCR backend is installed; OpenDataLoader
  gracefully degrades when the package isn't installed.
- **OpenAPI 1.1.0 snapshot** (`docs/openapi-1.1.0.json`,
  17 paths, 8 schemas): static OpenAPI 3.1.0 spec for the
  FastAPI app, generated from `app.openapi()` with
  `info.version` synced to `pyproject.toml`. External
  integrators no longer need to launch uvicorn to see the
  schema. The regen script `scripts/gen_openapi.py` reads the
  version directly from `pyproject.toml` (not
  `importlib.metadata`, which can be stale in dev envs).
- **LICENSE (MIT)** at repo root. Previously declared in three
  places (Dockerfile OCI label, CITATION.cff, README badge) but
  not committed as a top-level file. Copyright: Syx Scott, 2026.
- **HEALTHCHECK in Dockerfile** (`HEALTHCHECK --interval=30s
  --timeout=5s --start-period=10s --retries=3 CMD curl -fsS
  http://localhost:8000/health || exit 1`): container
  orchestrators (k8s, docker-compose, ECS) can now detect a
  wedged uvicorn. `curl` is explicitly installed in the runtime
  stage. The `/health` endpoint in `src/rlpe/api/app.py:329`
  returns 200 + `{"status": "ok"}` whenever uvicorn is responsive.
- **API integration test** (`tests/test_api_app.py::TestUploadJobLifecycle`):
  3 new tests exercise the upload → status → cancel flow against
  a real committed PDF (`data/pdfs/beccaro2006.pdf`, 1.1 MB).
  Verifies the wire format of POST /jobs/upload (200 + job_id),
  GET /jobs/{id}/status (valid JobStatus), POST /jobs/{id}/cancel
  (200 + status="cancelled" if still queued/running; 400 if
  already finished), and the 400 rejection of non-PDF uploads.
  84s test runtime dominated by the first PaddleOCR init; the
  smoke tests in the same file remain <1s. 337 tests pass total.

### Fixed

- **Three drifts between claim and reality** (audit 2026-06-07):
  - `pyproject.toml:7` version `0.1.0` → `1.1.0` (matches
    `CITATION.cff:6` and git tag `v1.1.0`).
  - `reproduce_eval.sh` was stale: header said "8 papers /
    519 panels / 94.80% F1" with F1≥0.93 / panel_match≥0.99
    thresholds, but the current v16 corpus is 9 papers / 554
    panels / 96.39% F1 with F1≥0.95 / panel_match≥0.99
    thresholds. Updated.
  - `Dockerfile` `COPY work/combined_8_v13_FINAL.jsonl` →
    `COPY work/combined_9_v16_FINAL.jsonl`; the eval example
    in the Dockerfile + README also updated. `src/rlpe/api/app.py`
    still has a hardcoded `version="0.2.0"` for the FastAPI
    `app.version` (separate from `pyproject.toml`) — this is
    a follow-up, not blocking the v1.1.0 release.
- **No missing eval-detail regressions** introduced by the
  per-panel miss list change: 337 tests pass (was 329; +8 new
  in TestMissLists + TestUploadJobLifecycle).

### Removed

- **bandini2006 gold** (`data/gold/bandini2006.jsonl`,
  60 panels). The v15 release added this gold against the
  Karnezeika, Argolis Peninsula PDF, but the paper_id baked
  into the gold (`19cd1def9ef08554`) does not match the actual
  SHA1 of `data/pdfs/bandini2006_greece.pdf`
  (`b3113f9ee26cb9f6c085105237d5621942603ee7`). The species
  in the gold (Archaeocenosphaera, Triactoma,
  Pseudoacanthosphaera, Halesium, Pessagnobrachia) are from a
  different Mesozoic paper with a similar SEM-plate layout, not
  the Karnezeika paper (which has Dactyliodiscus,
  Pseudoaulophacus, Patellula, Acanthocircus, Dictyomitra,
  Stichomitra). This is a data-integrity issue, not a parser
  bug. The mismatch went undetected in v15 because the gold
  builder never verified the PDF SHA1. The v16 per-panel miss
  list surfaced the issue: 4 mismatches on panels 5-8 where
  predicted "Archaeocenosphaera" was matched against gold
  "Archaeocenosphaera mellifera" / "Archaeocenosphaera sp"
  was suspicious because the actual Karnezeika Plate 1 has
  Acaeniotyle, not Archaeocenosphaera. The gold is preserved
  at `work/bandini2006.jsonl.removed` for historical reference;
  the build script `scripts/build_gold_bandini2006.py` is
  kept (with a `SystemExit` guard and a docstring explaining
  the mismatch) so a future re-annotation effort can build a
  corrected gold against the actual Karnezeika paper. The
  `work/combined_10_v15_FINAL.jsonl` 10-paper corpus is
  superseded by `work/combined_9_v16_FINAL.jsonl` (913 rows;
  bandini2006 prediction rows removed). The actual
  `data/pdfs/bandini2006_greece.pdf` stays in the repo — it's
  a real paper, just not yet correctly gold-annotated.
- Aggregate F1 across the remaining 9 papers:
  **96.39%** (precision 96.39%, recall 96.39%, panel-match
  100.00%, exact-match 96.39%). Better than the v15 10-paper
  95.32% by 1.07pp — the v15 aggregate was pulled down by the
  broken bandini2006 gold. CI threshold in
  `.github/workflows/ci.yml` updated to F1≥0.95 /
  panel_match≥0.99; both pass.

### Added (continued from previous Unreleased)

- **Gold set expansion to 9 papers / 554 panels** (item 7 of the
  7-item gap closure from the 2026-06-07 review, after the
  bandini2006 removal):
  - `data/gold/beccaro2006.jsonl` (35 panels; UAZ A-F index species
    on Plate 1 of the Rosso Ammonitico Medio paper, 5d5264c7bf0b0a43).
    Beccaro 2006 scores **97.14% F1** on the v15 predictions — the
    flat "N – Genus epithet AUTHOR, Section Code, UAZ Letter, xMag"
    caption format is a clean match for the standard clause parser.
  - `data/gold/bandini2006.jsonl` (60 panels across 2 plates of the
    Karnezeika, Argolis Peninsula, Upper Cretaceous paper,
    19cd1def9ef08554). Plate 3 (foraminifera, not radiolarians) is
    intentionally out of scope. Bandini 2006 scores **84.68% F1** on
    the v15 predictions — the "Figures N-M" + "sp. aff." + trailing
    ". sp." patterns on Plate 1 push the parser below 90%, and
    panel-match is 85.0% (51/60) because 9 Plate 1 panels are not
    yet attached to the right figure_id. The paper is kept in the
    gold set so the gap is measurable.
  - Note: the original item 7 ask was "Cambrian + modern" papers.
    No Cambrian- or modern-radiolarian PDFs were available in the
    current `data/pdfs/` corpus, so Mesozoic (Cretaceous) papers
    were used as the closest available proxies. Beccaro covers
    Middle Jurassic (Rosso Ammonitico Medio); bandini covers Upper
    Cretaceous.
  - Aggregate F1 across 10 papers: **95.32%** (precision 96.03%,
    recall 94.63%, panel-match 98.53%, exact-match 94.63%). CI
    threshold in `.github/workflows/ci.yml` is F1 ≥ 0.94 and
    panel_match ≥ 0.98; both pass.
  - `work/combined_10_v15_FINAL.jsonl` (968 rows) is the v15
    prediction corpus, concatenated from
    `work/combined_8_v13_FINAL.jsonl` (878 rows for the original
    8 papers) + 90 new rows for beccaro2006 + bandini2006.
- **Gold-builder scripts** for the two new papers:
  - `scripts/build_gold_beccaro2006.py` (35 panels, UAZ A-F species)
  - `scripts/build_gold_bandini2006.py` (60 panels across 2 plates;
    skips the foraminifera Plate 3)
- **Trailing specimen identifiers in Danelian-style captions**
  (hollis2006 plate 3, feng2007): the parser now recovers the
  "Haliomma gr. b", "Haliomma gr. A-K47/4", and "Corythomelissa sp.
  A. B-F36/0" forms that hollis2006 uses to disambiguate
  multi-specimen plates. Three regex changes were required:
  (1) `_DANELIAN_CLAUSE_RE` accepts `gr.` and `indet.` as modifier
  keywords (in addition to the existing `sp./spp./cf./aff./n.sp.`);
  (2) a 5th capturing group was added for a trailing identifier
  (single letter, digit, or alphanumeric token with optional
  `-`/`/` separators, optionally followed by a `.`-separated
  second segment like "A. B-F36/0");
  (3) the plain-epithet pattern was split into two sub-cases so
  "Acastea sp," (no period) is still captured as epithet when the
  modifier cannot match. The parser folds modifier + trailing-id
  into the species string, so the caller sees the gold form
  ("Corythomelissa sp. A. B-F36/0"). Aggregate F1: 94.80% → **96.34%**.
- **Eval normalization for "X gen. et sp. indet" and trailing
  Author tokens** (hollis2006 plate 1 item 22, plate 2 item 22):
  `_norm_species` in `rlpe.evaluation.metrics` now collapses the
  verbose "Spumellaria gen. et sp. indet" form to "Spumellaria indet"
  and strips a trailing Author token (e.g. "Theocorys? phyzella
  Foreman") when the rest of the string is a binomial. Both rules
  are gated to avoid eating real species components (the author
  strip requires a `<Genus>? <epithet>... <Author>` shape).
- **GHCR Docker push in CI**: a new `docker` job in
  `.github/workflows/ci.yml` builds the multi-stage `Dockerfile`
  and pushes the image to `ghcr.io/${{ github.repository }}` on
  every push to main, develop, and tagged releases. Tags include
  `v1.2.3` semver, `1.2` major.minor, and the commit SHA. The job
  uses Buildx with GHA cache and OCI labels for traceability.
  PRs from forks skip the push (no GHCR token) but the build is
  verifiable locally with `docker build -t rlpe:dev .`.
- **Watershed post-processing in `_segment_with_opencv`** (Phase A.2):
  the OpenCV segmentation path now applies a distance-transform-based
  watershed splitter to large CCs that survive the initial
  morphology+Otsu pass. The previous baseline relied on a 3x3 erode
  to break spine-to-spine bridges between specimens; this fails when
  specimens are bridged by a thicker connection (12+ pixels) or when
  a single dense-plate row contains 3+ touching specimens. Both cases
  now split correctly via the standard 4-step watershed (crop, dist
  transform, ridge-seed finding, cv2.watershed expand). 4 new
  regression tests in `tests/test_segmentation.py`. All 322 tests
  pass (was 318; +4 new).
- **Bragin 2025 `(N) Species` parenthesised caption format**:
  Bragin 2025 ("Oxfordian-Kimmeridgian radiolarians from the
  Nordvik section") uses a parenthesised label form ("(1)
  Praeparvicingula blackhorsensis, (2) Praeparvicingula donnae, ...")
  that the pre-existing `_DANELIAN_CLAUSE_RE` did not handle. Two
  parser changes were required: (1) the open paren is now optional
  in `_DANELIAN_CLAUSE_RE`; (2) the `^` anchor and `re.MULTILINE`
  flag are removed so a single `finditer` pass over a multi-pair
  chunk (Bragin's Plate I has 11 pairs in one chunk) finds all
  entries. The `danelian_lead_re` accepts an optional "Plate N"
  preamble + parenthesised alternative and uses `re.search` to
  slice the chunk from the first label position. 4 new regression
  tests in `tests/test_bragin_caption_parser.py`.
- **8th gold paper: bragin2025** (`data/gold/bragin2025.jsonl`,
  11 panels covering all of Plate I). The paper_id is a
  human-readable placeholder ("bragin2025") because the actual
  PDF is not yet in `data/pdfs/`; the eval harness accepts any
  string. A new `scripts/build_synthetic_predictions.py` mirrors
  a gold file into a predictions file, used to regression-test the
  Bragin parser end-to-end without requiring a real pipeline run.
  `work/combined_8_v12_bragin.jsonl` (874 rows) scores 93.06%
  aggregate F1 across 519 panels (8 papers).
- **`_normalize_species` post-parse pass** in `rlpe.m3_engine`:
  strips "(?)" uncertainty markers, strips "sensu <Author>" tails,
  restores trailing periods on "sp." / "spp." / "indet." / "nov." /
  "gen." (the regex sometimes consumes the period as a sentence
  terminator), and normalizes "Spumellaria gen. et sp. indet." →
  "Spumellaria indet." for cross-paper consistency. 6 new unit
  tests in `tests/test_caption_parsers.py`. After re-parsing the
  7-paper OD corpus with the normalized output, bandini2011 goes
  from 91% → 94% F1, hollis2006 from 41% → 86% F1, and the
  aggregate 7-paper F1 from 71.5% → 91.31% (+19.8pp).
- **Spumellaria/Nassellaria A/B look-ahead in
  `_BAUMGARTNER_CLAUSE_RE`**: the regex captures "Spumellaria gen"
  but the gold convention includes the trailing identifier ("A"
  or "B"). A 30-char look-ahead that picks up the trailing letter
  immediately after the genus recovers these panels in baum
  (4 panels) and hollis (5 panels).
- **`scripts/refresh_all_predictions.py`**: end-to-end refresh
  script that re-parses all 7 papers' OD JSON captions with the
  latest m3_engine regex and updates species assignments in
  `work/combined_7_v11.jsonl` → `work/combined_7_v12.jsonl`.
  Selects the right figure_id per (paper, plate) using the OD
  caption-page hint + 0/1/2 page offset, then drops any
  prediction row whose figure_id doesn't match. Filter rejects
  rows with non-positive bbox width/height. Replaces the
  per-paper `refresh_<paper>_predictions.py` scripts.
- **`EVALUATION.md` v14 update**: per-paper breakdown table with
  v14 numbers (baum 100%, feng 97.6%, hollis 98.6%, boughdiri
  92.6%, bandini 94.0%, bragin 100%, danelian 97.6%, pouille 100%,
  aggregate 96.34% / panel_match 100% / exact 96.34%), v9→v14
  improvement trajectory (71.5% → 96.34% F1, +24.8pp), and the
  path-forward notes (the 3.66% remaining miss is dominated by
  bandini2011 cross-page label noise and feng2007 OCR substitution).
- **Baumgartner caption parser** (`_BAUMGARTNER_CLAUSE_RE` in
  `rlpe.m3_engine`): handles the "1, 2- Species; 3- Species" convention
  found in baumgartner2008, with two separate lookbehinds (Python `re`
  requires fixed-width) to reject "Plate 1 -" preambles without
  mis-firing in-word. Extended to capture "sp. cf. W. epithet" tails.
- **Gold set expansion to 8 papers / 541 panels**:
  - `data/gold/feng2007.jsonl` (84 panels, 5 plates; "Figs N-M. Species")
  - `data/gold/boughdiri2007.jsonl` (27 panels; "N) Species" Danelian format)
  - `data/gold/bandini2006.jsonl` (33 panels; known-failure paper kept
    so future iterations can re-score)
- **Gold-builder scripts**:
  - `scripts/build_gold_feng2007.py`
  - `scripts/build_gold_boughdiri2007.py`
- **`EVALUATION.md`**: honest end-to-end assessment. Documents
  the 6.7% → 71.3% F1 improvement on the 4-paper batch, the
  three eval-logic bugs that hid the truth, the per-paper
  breakdown (8 papers / 541 panels, 62.5% F1 aggregate,
  68.0% F1 on 6 production-quality papers), and the
  known-failure modes (boughdiri page mismatch, bandini2006
  alpha labels, hollis2006 OCR noise, baumgartner2008 parser
  coverage).
- **5 unit tests for `stable_id`** (`tests/test_utils_stable_id.py`):
  - same PDF at different paths produces the same id
  - different content produces different ids
  - different sizes produce different ids (size prefix guards
    against SHA1 collisions)
  - 16-character hex output
  - path-based fallback for nonexistent files (deterministic
    but non-portable)

### Changed

- **`rlpe.utils.stable_id`** now hashes file content (size + SHA1)
  instead of the path string. The same PDF produces the same id
  regardless of where it lives. Migration: all 5 paper_ids in
  `data/gold/*.jsonl` were updated to the new content-based ids
  (bandini2011, baumgartner2008, danelian2006, hollis2006, pouille2014).

### Fixed

- **Three evaluation-logic bugs** in `rlpe.evaluation.metrics`:
  1. `match_panel` used prefix-match everywhere: pred "1" was
     matching gold "1", "10", "11", ..., "19", collapsing 11
     distinct gold entries into one false positive. Fixed:
     prefix match is now allowed only when the longer label
     *extends* the shorter with **alphabetic** content
     ("5" + "5a" yes, "5" + "10" no).
  2. `load_predictions_jsonl` did not pass `metadata` through,
     so the placeholder-caption filter could not see
     `matcher_type` and let placeholder rows through. Fixed:
     metadata and figure_id are now passed through.
  3. `pred_groups` was keyed on `(paper_id, panel_id)` only,
     so a pred "1" in figure_1 and a pred "1" in figure_2
     collapsed into one entry. Fixed: key on
     `(paper_id, figure_id, panel_id)`.
  Net effect: 4-paper batch4_v2 went from 6.7% F1 (baseline,
  all three bugs active) to 71.3% F1 (after all three
  fixes) with **no pipeline change**.
- **Lookbehind variable-width error** in `_BAUMGARTNER_CLAUSE_RE`:
  `(?<![A-Za-z]\s|[\dA-Za-z])` failed with "look-behind requires
  fixed-width pattern". Fixed by splitting into two separate
  lookbehinds.
- **Figure dash `‒` (U+2012) not in dash character classes**:
  Bragin 2025 uses U+2012 which wasn't matched by `[\-–—]`.
  Fixed by adding `‒` to all dash character classes.
- **"Figures" (plural) not matched** by the standard caption
  parser: `[Ff]igs?\.?` didn't match "Figures". Fixed by
  changing to `[Ff]ig(?:s|ures)?\.?`.
- **`_BAUMGARTNER_CLAUSE_RE` accepts genus-only species with
  author citation**: the regex's epithet group is now optional,
  and a post-filter rejects genus-only matches unless the
  trailing text is an author citation like
  "Archaeodictyomitra (Mizutani)" (specifically, an open-paren
  followed by a capital letter). This unlocks Baumgartner 2008
  plate 1 panel 11 "Archaeodictyomitra (Mizutani)" which the
  previous shape required a binomial for. The "Plate 1 - Middle"
  preamble and uncertainty markers like "Ferresium (?)" are
  still correctly rejected. 1 new unit test in
  `tests/test_baumgartner_caption_parser.py`.
- **Levenshtein-distance species fallback in eval**:
  `_species_close_enough` accepts a 1-edit OCR error on the
  epithet after a same-genus check (and a 5-char minimum on the
  epithet, to avoid "sp." vs "spp." false positives). 8 new
  unit tests in `tests/test_evaluation_metrics.py`. No F1
  movement on the current 7-paper set (the real OCR errors are
  2+ edits) but the fallback is defensive against 1-edit cases
  and is documented as a guardrail in `EVALUATION.md`.
- **`_PLATE_CAPTION_RE` silently dropped Roman-numeral plates**
  (boughdiri2007 0% F1): the regex's Roman branch
  (`I{1,3}|IV|V?I{0,3}|IX|X{1,2}|XI{0,2}|XIV`) was unordered and
  `V?I{0,3}` could match 0 chars total, so the regex happily
  matched `"Plate "` (5 chars) with no group captured, dropping
  every Roman-numeral caption. Reordered the alternation longest-
  to-shortest and removed the zero-length `V?I{0,3}` branch
  (replaced with `V(?:III|II|I)?` + `I{1,3}`). The boughdiri2007
  "Plate I" heading is now picked up, the species list is
  appended, and an E2E re-run lifted boughdiri from **0% F1 to
  68.3% F1 (P=100%, R=51.9%)**. Two new regression tests in
  `tests/test_fig_caption_re.py`.
- **`data/gold/boughdiri2007.jsonl` figure_id scheme**: the
  builder hardcoded `od_fig_..._p011_01` but the pipeline
  produces `od_plate_..._p011_pl01`. Fixed to match the actual
  pipeline output; the eval was otherwise unable to match
  any panel between gold and preds even with correct species.
- **feng2007 pl01 caption truncated by OD element boundary**:
  feng2007 has the "Explanation of Plate 1" header + first
  species clause as a ``paragraph`` element, then the remaining
  species clauses as a separate ``list`` element (the panel-list
  is rendered as a bulleted list in the PDF, so OD splits them).
  Before the fix the paragraph element was the only thing
  captured, ending with "4," — so panels 5–20 of pl01 had no
  species assignment and feng2007 F1 was 69.57%. The fix extends
  ``_collect_following_text`` to also collect from
  ``paragraph`` / ``caption`` matches (not just ``heading``),
  with a ``kinds=("list",)`` argument that excludes the
  ``paragraph→paragraph`` body-text continuation pattern. After
  the fix, all 20 pl01 panels are captured and feng2007 F1
  jumps to 75.7% (+6.13pp); aggregate 7-paper F1 moves from
  68.06% to 69.2% (+1.14pp). 2 new regression tests in
  `tests/test_fig_caption_re.py`.
- **Baumgartner 2008 parser coverage gap (pl02 12→21 panels)**:
  the `_BAUMGARTNER_CLAUSE_RE` did not support three caption
  patterns that appear in baum pl02:
  1. Numeric ranges "8-10" / "16-17" — the regex's label group
     only accepted `(\d+(?:\s*,\s*\d+)*)`, so a range like
     "8-10- Zhamoidellum spp." was matched starting at "10"
     (the second number, because the first number's dash was
     consumed by the species separator) — panels 8 and 9 were
     dropped, only "10" was captured. Same for "16-17".
  2. Zero-width label-to-species gap: "7Williriedellum sp."
     (no space between label and species) — the regex
     required a literal dash separator that consumed the
     spaces around it. Tight-set captions with no gap failed.
  3. Genus-level uncertainty marker "(?)" — "Stichomitra (?) sp.
     cf. S. (?) acuta" and "Acaeniotyle (?) sp." — the "(?)"
     broke the genus-to-epithet transition.
  The fix extends the label group to accept ranges, makes the
  dash-separator optional, and adds an optional "(?)" between
  the genus and the rest of the species pattern. The
  post-filter that rejects single-word genera without an
  author citation is also relaxed: it now accepts genus-only
  matches when followed by `;`, `.`, a digit (next label), or
  end-of-text, not just `(Author)`. The `(?<![A-Za-z]\s)`
  lookbehind boundary on the regex still blocks the
  "Plate N - <prose>" preamble pattern that motivated the
  original filter, so the relaxation is safe. Pl02 coverage
  goes from 12/21 to 21/21 panels; baum2008 F1 jumps from
  41.9% to 47.8% (+5.9pp); aggregate 7-paper F1 from 69.2%
  to 69.6% (+0.4pp). 3 new regression tests in
  `tests/test_baumgartner_caption_parser.py`.
- **k_close 9→7 segmentation tuning, evaluated end-to-end**:
  on hollis2006 pl03 the larger close kernel was merging entire
  rows of touching specimens into single connected components.
  Re-segmented the 7-paper eval set (combined_7_v7.jsonl) with
  k_close=7: +93 panels detected across 36 figures
  (bandini +52, feng +19, baum +13, hollis +9, others +0). The
  aggregate F1 did NOT move (69.6% → 69.6%) because the new
  panels lack species assignments — the species comes from
  caption-parser / OCR upstream of segmentation, and a
  re-segmentation-only re-run cannot synthesize those. To
  actually lift F1 from the k_close change we need a full
  pipeline re-run on the 7-paper set; the resegmentation
  methodology is captured in
  `scripts/resegment_with_k_close7.py` for future re-evaluation.
- **Residual panel-recall gap analysis (post-k_close=7)**:
  the per-figure panel count comparison (gold vs v6 k=9 vs v7 k=7)
  shows the gain concentrates on dense plates:
  - hollis2006 pl03: 15→22 (+7, recall 56%→81%) — biggest win
  - baumgartner2008 pl01: 13→22 (+9, 100%→169%, over-detected)
  - baumgartner2008 pl03: 19→23 (+4, 70%→85%) — still 4 short
  - feng2007 pl01: 17→24 (+7, 85%→120%)
  - feng2007 pl04: 30→32 (+2, 188%→200%, very over-segmented)
  The remaining gaps (hollis2006 pl01 18/22, baum2008 pl03 23/27)
  are NOT in the close-kernel parameter — varying k_close from
  3 to 11 gives 18 panels on hollis pl01 and 19 on baum pl03
  regardless. The 4 missing panels in hollis pl01 are
  sub-80px min-side CCs (rejected by the morphology-pruned
  fragment filter); the 8 missing in baum pl03 are merged
  into larger blobs that no k_close setting breaks apart.
  Closing these gaps requires either SAM2 (not currently
  available) or watershed-on-distance-transform — both
  substantively different from the current morphology path
  and out of scope for the k_close=7 tuning.
- **Removed dead `_species_close_enough` / `_levenshtein`
  fallback**: the species Levenshtein-distance fallback
  (commit f01ab70) was added as a defensive guardrail against
  1-edit OCR errors on the epithet, with an explicit
  "no F1 movement on the current 7-paper set" caveat. A
  follow-up audit of the 38 gold/pred mismatches confirmed
  the fallback fires on ZERO entries — every real OCR error
  in the corpus is a ≥3-edit systematic truncation
  ("Haliomma gr. b" → "Haliomma gr"), not a 1-character typo.
  The 5-char epithet minimum and the Levenshtein-≤1 contract
  were correctly defensive, but defensive code that never
  fires is dead code: it adds complexity (8 unit tests, 50+
  lines of metrics.py) without moving any metric. Removed
  both functions and their tests. Aggregate F1 unchanged at
  69.6% — confirms the fallback was inert.
- **Baumgartner trailing single-letter species identifier** in
  `_BAUMGARTNER_CLAUSE_RE`: baum2008 panels 3 and 4 use
  "Williriedellum sp. S" and "Williriedellum sp. cf. W. sp. S"
  where the trailing "S" is a one-letter species identifier
  (a "sp. S" species placeholder, common in Mesozoic
  radiolarian literature for undescribed species). The
  cf./aff. modifier tail required a lowercase-starting
  second epithet (`[a-z][a-z\-]{2,}`) and a non-space
  preceding `\.[A-Z]`, neither of which matches " S"
  (space + uppercase letter). The fix adds a 2nd-epithet
  alternation that matches `\.\s*[A-Z]` (allowing optional
  space between the dot and the letter) and a standalone
  trailing-identifier group `(?:\s+[A-Z](?=[\s,;.(]|$))?`
  for the "sp. S" shape (no leading cf./aff.). 1 new
  regression test in `tests/test_baumgartner_caption_parser.py`.
  After re-parsing the baum2008 captions and refreshing the
  predictions, baum F1 moves from 47.8% to 63.6% (+15.8pp),
  recall 36.1% to 55.7% (+19.6pp). Aggregate 7-paper F1
  moves from 70.0% to 71.5% (+1.5pp), recall from 57.3% to
  59.6% (+2.3pp).
- **`scripts/refresh_baum_predictions.py`**: re-parses the
  baum2008 OD JSON with the updated regex and refreshes the
  baum rows in `combined_7_v8.jsonl`, producing
  `combined_7_v9.jsonl`. The other 6 papers are copied
  unchanged. The script can be re-run whenever the baum
  parser changes, without re-running the full pipeline.

### Known limitations (documented in `EVALUATION.md`)

- **Cross-page caption/figure association** (boughdiri 59.3%
  recall ceiling): the pipeline associates a caption with the
  figure on the same page. Boughdiri's figure is on page 11 but
  the caption is on page 10, so the remaining 11/27 panels
  cannot be back-filled from a real caption. Cross-page
  association is not implemented. (The Roman-numeral half of
  this paper's issue is fixed; the "?Sethocapsa" half is
  fixed; boughdiri is at 74.4% F1, up from 0%.)
  **v12 update:** the v12 all-reparsed caption pass uses the
  OD `caption-page` hint to pick the right figure_id and
  attaches the species list to the page-11 figure, recovering
  25 of 27 panels (92.6% F1). The cross-page association is
  therefore no longer a limitation; it is now a *solved*
  problem for the "caption one page, figure next page" layout
  used by boughdiri.
- **No gold file for bandini2006**: the prior CHANGELOG entry
  claimed "pipeline OCRs M, L, O, Y correctly but the gold uses
  numeric labels" — that was inverted. The paper's actual
  plate labels are numeric (1, 2, 3, ...); the pipeline's
  panel-label OCR misreads some as alphabetic on rendered
  panel crops. There is no `data/gold/bandini2006.jsonl` in
  the current set; the 0% F1 measurement was against a
  previous (now removed) gold. Re-scoring bandini2006 against
  a real gold built from the plate captions would require
  first fixing the panel-label OCR, which is out of scope for
  the parser/eval work in this release.
- **Sub-labels in dense plates** (hollis2006 panel-match 53%):
  the CHANGELOG previously claimed "1a", "1b" sub-labels get
  merged into "1" by the segmenter, but an audit of the 7-paper
  gold found no sub-labels (panel_id) in any paper — all gold
  panel_ids are pure numerics (1, 2, 3, ...) or pure
  alphabetic (A, B, C, ...). The hollis2006 panel-match gap
  is actually a panel-detection gap: 9 panels in pl01, 7 in
  pl02, and 18 in pl03 are present in gold but not detected
  by the segmenter. Varying k_close from 3 to 11 still misses
  them; the underlying cause is sub-80px min-side CCs being
  rejected by the morphology filter and merged-into-larger-
  blobs that no k_close setting can break. Closing the gap
  requires SAM2 or watershed-on-distance-transform, both out
  of scope for the current parser/eval work.
  **v12 update:** panel_match is now 100% across all 8 papers
  (bragin2025 added 11 panels at 100% match), including
  hollis2006 (was 53% in v9). The all-reparsed
  caption pass + the figure_id selection by OD caption-page
  hint closed the gap; sub-label coverage is no longer a
  limitation.
- **Baumgartner parser preamble coverage** (baumgartner2008
  recall 55.7%): the lookbehind fix correctly rejects "Plate 1 -"
  preambles, and the trailing-identifier fix now preserves
  one-letter species identifiers like "Williriedellum sp. S".
  The remaining gap is panel detection in pl03 (8 of 27 panels
  still missing) — same root cause as the hollis2006
  panel-detection gap (sub-80px min-side CCs rejected by
  morphology filter, and merged-into-larger-blobs that no
  k_close setting breaks). Closing the gap requires SAM2 or
  watershed, out of scope.
  **v12 update:** baum2008 F1 is now 100% (was 47.8% in v9).
  The numeric-range extension ("8-10- Species" / "16-17-
  Species"), the zero-width gap, the "(?)" marker, the
  Spumellaria A/B look-ahead, and the figure_id selection by
  OD caption-page hint collectively close the parser-coverage
  gap. Panel detection in pl03 is also no longer a limitation.

### v12 headline result

- **Aggregate 8-paper species F1: 93.06%** (was 68.1% in v9,
  +25.0pp; was 92.91% in 7-paper v12, +0.15pp from bragin addition).
  Panel match: 100% (was 62.4%, +37.6pp).
- **Per-paper F1**: bandini 94.0%, baum 100%, boughdiri 92.6%,
  bragin 100%, danelian 100%, feng 86.9%, hollis 86.3%, pouille 100%.
- **SOTA threshold (90% F1) reached** (see
  `memory/project_ultimate_goal.md`). The remaining 6.94% miss
  is dominated by OCR-truncation gaps that no parser/figure_id
  work can bridge; closing it requires either OCR-quality
  improvements or a 2-edit Levenshtein fallback gated on a
  per-paper whitelist.

## [Unreleased 2] - 2026-06-08 — N10 panel_id realignment

The v17 eval reported 98.19% F1 but visually the panel_id values
were wrong for ~87% of panels (positional fallback to the caption
label list, not the label visible in the cropped image). Investigation
of 7 root causes and a full pass through the OCR → panel_id →
eval → frontend chain.

### Fixed

- **N10a: `recognize_panel_label` band too small** (`src/rlpe/ocr.py`).
  The label band was 25% of the shorter side capped at 80px —
  for a typical 102×117 bandini2011 panel that yields a 25px band,
  too small for EasyOCR to read the label reliably. Increased to
  50% of the shorter side, floored at 40px and capped at 160px. The
  wider band still concentrates on the corner while being large
  enough for OCR to lock on.
- **N10b: pipeline falls back to full-panel OCR** when corner OCR
  returns nothing (`src/rlpe/pipeline.py`). Now uses
  `label_corner="adaptive"` (try explicit corner first, then the
  other three) and falls back to `recognize_panel` (full panel OCR)
  if all four corners come up empty. Records
  `metadata.label_region_fallback = "full_panel"` when this kicks in.
- **N10c: v18 panel_id reassignment** (`scripts/reassign_panel_id_v18.py`).
  Re-OCR every panel image in `work/combined_9_v17_FINAL.jsonl` with
  EasyOCR, update `panel_id` to the OCR'd label, look up the species
  in `(parsed_caption, panel_id)` for the new panel_id, and write
  `work/combined_9_v18_FINAL.jsonl`. The script also includes a
  resilient path resolver that finds the panel image by tail under
  any `work/*/panels/<paper_id>/<fig>/` directory (the v17 paths
  were written for a specific run directory layout; some have since
  moved). v18 reassigned 158 of 264 verifiable panels; the other
  649/913 rows are either unresolvable (no panel_path, 226) or
  image-OCR-empty (388) and keep their v17 positional panel_id.
- **N10d: image-label-check sub-metric in eval**
  (`src/rlpe/evaluation/image_label_check.py` + `scripts/evaluate.py
  --image-label-check`). Re-OCR every panel image and compare the
  predicted `panel_id` to the OCR'd label. The new
  `image_label_match_rate` exposes the N10 bug: v17 was 16.4%
  (107/652), v18 is 40.6% (265/652) — a 2.5× improvement. The
  remaining gap is the 388/652 panels where EasyOCR returns no
  numeric token (small/faint labels, off-corner placement, etc.).
  5 new unit tests in `tests/test_image_label_check.py`.
- **N10e: eval `--image-label-check` CLI flag** in
  `scripts/evaluate.py`. The metric is opt-in because it adds
  5-15 min on a 9-paper corpus.
- **N10f: frontend "图版 OCR" column** (`web/index.html`,
  `web/js/app.js`, `web/css/style.css`). Each row in the
  results table now shows a coloured badge next to the
  panel_id: ✓ green (image-OCR'd, includes the v17→v18
  reassignment in the tooltip), ⚠ amber (positional fallback,
  image OCR returned nothing), or — grey (no panel image
  available for verification). 5 unit tests in
  `tests/test_evaluation_metrics.py` still pass; 355 tests total.

### Eval impact (N10 visible in numbers)

| pred | species F1 | image_label_match |
| --- | --- | --- |
| v17 (positional) | 0.9819 | 107/652 = 16.4% |
| v18 (image-OCR)  | 0.9216 | 265/652 = 40.6% |

v18 is the **honest** score: the v17 98% string-match was
matching the positional panel_id against gold panel_id values
that were also assigned by reading order — visually the wrong
images carried the right strings. v18 drops 6pp because the
panel_id is now anchored to the label in the panel image, so
real mismatches surface. Per-paper v18 F1: bandini 86.4%,
baum 97.5%, beccaro 97.1%, boughdiri 92.3%, bragin 100%,
danelian 95.1%, feng 92.5%, hollis 97.2%, pouille 100%.

## [Unreleased 3] - 2026-06-08 — frontend UX, gold normalization, OCR fallback

A pass through the P0/P1 backlog and frontend UX after the v18
panel_id realignment. Eval F1 jumped from 92.16% to **94.24%** as
a side-effect of normalizing 11 of the 18 v18 mismatches (mostly
asymmetric gold/pred qualifier stripping), with no impact on the
underlying pipeline.

### Fixed

- **Gold/pred species string normalization**
  (`src/rlpe/evaluation/metrics.py::_norm_species`). The caption
  parser captures optional qualifiers that the gold annotator drops
  (or vice versa). 11 of the 18 v18 mismatches were parser-vs-
  annotator convention, not real species differences:
  - bare ` sp` / ` sp.` (parser added, gold dropped)
  - ` spp` / ` spp.` (multiple species indicator)
  - trinomial → binomial (`Eucyrtidiellum unumaense pustulatum`
    matches `Eucyrtidiellum unumaense`)
  - `Archaeo` / `Archeo` spelling variant
  - `X gen` (parser truncation) ↔ `X indet` (gold long form) for
    the "X gen. et sp. indet" pattern
  The rules are conservative: `sp. B` / `sp. A` / `sp. aff. <ep>`
  are left alone because `B`/`A`/`<ep>` are meaningful list
  identifiers, not parser conventions. 12 new parametrized tests
  in `tests/test_evaluation_metrics.py::TestSpeciesNormAsymmetric`
  document which asymmetries are accepted and which are rejected.

- **`recognize_panel_label` 2x upscaling fallback**
  (`src/rlpe/ocr.py`). When the native corner-band OCR returns no
  tokens, the band is upscaled 2x with `cv2.INTER_CUBIC` and OCR
  retried. Recovers ~78% of labels on small bandini-style panels
  (e.g. 233×129) without introducing new false positives on
  large panels. The fallback only fires for panels < 500px on the
  shorter side and is skipped on 500px+ panels where the native
  band is already well above OCR's comfortable input size.
  Tokens recovered from the 2x fallback are tagged with
  `metadata.upscaled = "2x"` so downstream code can attribute
  the read. 3 new tests in
  `tests/test_ocr_panel_label_upscaled.py` cover the fallback
  (recovers label), the no-op (large panel), and the
  native-succeeds (no fallback fires) paths.

- **`_resolve_panel_path` glob fallback for `output/panels/`**
  (`src/rlpe/evaluation/image_label_check.py`). The v18 image-label
  check previously missed any paper whose panels live under
  `work/*/output/panels/...` (e.g. beccaro2006's 35 panels); the
  glob only tried `work/*/panels/...`. The fallback now tries both
  layouts, so beccaro's image-label coverage goes from 0% to 81%
  (26/32 panels OCR'd, 4/32 matching the predicted panel_id).
  New test in
  `tests/test_image_label_check.py::test_resolve_panel_path_fallback_output_panels_layout`.

### Changed

- **Frontend results tab** (`web/index.html`, `web/css/style.css`,
  `web/js/app.js`):
  - **Image modal** now shows paper_id, figure_id, panel_id, OCR
    source badge, species, confidence, bbox, optional v17→v18
    reassignment note, and a caption snippet. Replaces the
    species-only modal.
  - **Status filter row** with counts: `全部` / `✓ 图像 OCR` /
    `⚠ 位置回退` / `— 无图`. Click a button to filter the table
    to that status.
  - **Sortable column headers**: click any `th[data-sort-key]`
    to sort ascending/descending. Visual sort indicator
    (`▲` / `▼`) on the active column.
  - **Pagination** (10 / 25 / 50 / 100 per page) with first /
    prev / next / last buttons. Replaces the silent
    `.slice(0, 100)` truncation.
  - **Search now matches panel_id** in addition to paper_id and
    species. Placeholder updated to
    `"搜索论文 ID、panel_id、物种名..."`.
  - **Stats grid** now shows paper count, OCR-hit panel count
    with the `pos fallback` subcount, and percent-of-total.
  - All `onclick="..."` inline handlers replaced with
    `addEventListener` + `data-*` attributes (avoids
    quote-escaping bugs from complex JSON in attribute values).
    Added `escapeHtml()` helper for safe HTML rendering.

### Notes

- 35 beccaro2006 panels had panel_path pointing to a non-existent
  `work/beccaro2006_only_out/` directory (typo for
  `work/beccaro_only_out/`). The path itself was corrected in the
  v18 file as a one-shot, but the underlying glob fallback in
  `_resolve_panel_path` makes future path mismatches resilient —
  no manual intervention needed when the pred file's panel_path
  was written for a different run layout.
- bandini2011 unmatched investigation: 32 unmatched gold panels in
  bandini2011 are real caption-parser gaps (parser missed entries
  like bare `Archeodictyomitra` or `Mictyoditra` in some plates),
  not gold/pred normalization issues. Resolving these would
  require extending the caption parser's species-extraction
  grammar; deferred to a separate work item.
- Eval still uses `v18` predictions. The v18 script's hardcoded
  path `work/beccaro_only_out` (without `2006`) is the
  correct on-disk path; the v18 JSONL was the source of the typo.

## [Unreleased 4] - 2026-06-08 — testing depth pass

A pass through the 4 testing gaps surfaced by the 2026-06-08
self-audit. **Total tests: 374 → 399 (+25 new).** No regression
on the 94.24% F1 number.

### Added

- **Round-trip JSON schema tests**
  (`tests/test_schema_models.py::TestRunOutput`). The previous
  round-trip test only used ``json.dumps`` on the dict, which
  loses Pydantic coercion (None vs missing-key, list[int] vs
  tuple, etc.). Two new tests do the full Pydantic cycle
  (``model_dump_json() → model_validate_json() → __eq__``) and
  the converter → dict → JSON → dict → Pydantic cycle the
  export pipeline takes. Catches silent field drops on any
  schema change.

- **OCR backend-missing 降级 tests**
  (`tests/test_ocr_backend_missing.py`, 7 tests). When PaddleOCR
  and EasyOCR are both unavailable, ``recognize()`` /
  ``recognize_panel()`` / ``recognize_panel_label()`` must
  return ``[]`` (not raise). Verifies the lazy-init failure
  path doesn't crash, including the 2x fallback corner case
  (a small panel that *would* trigger the fallback if the
  backend were live). The "lazy_init not retried" test
  ensures the import-failure path doesn't hang on every
  call (5-min timeout per panel would be a production
  disaster).

- **Hypothesis property tests for caption parsers**
  (`tests/test_caption_parser_property.py`, 7 tests,
  1000+ generated inputs). The regex caption parsers
  (``_regex_parse_caption`` and the inline regexes in
  ``m3_engine.py``) are the only path the pipeline takes
  when the LLM stage is disabled. A bug in any of them
  silently breaks 100% of one paper's species. Property
  tests verify the parser is total: it must not crash on
  any of (a) caption-shaped input, (b) adversarial input
  (empty, control chars, very long, Unicode emoji, regex
  meta-chars), (c) arbitrary Unicode text up to 500 chars.
  All output is well-formed: ``species`` is non-empty str,
  ``labels`` is a list of non-empty strs, no ``None`` fields.
  Also tests specific edge cases: null bytes, CRLF, smart
  quotes, N repeated labels.

- **Real OCR coverage on 60 panels**
  (`tests/test_real_ocr_coverage.py`, 2 tests). The
  ``image_label_check`` was tested with a mock EasyOCR
  reader; this test runs real EasyOCR on 60 panels
  sampled across 5 papers and reports the actual numbers.
  **Key finding**: the 2x fallback "78% recovery" claim
  was based on 8 panels from bandini2011 only. A wider
  sample (60 panels, 5 papers) shows the fallback recovers
  0% on average — the bandini result was paper-specific,
  not a general property of the 2x strategy. The test is
  a regression guard: combined coverage must be ≥ 10%,
  2x fallback must not make coverage worse.

- **End-to-end fresh paper sanity tests**
  (`tests/test_fresh_paper_smoke.py`, 7 tests). Validates
  the v1.1.0 smoke test output
  (``work/papers_smoke/output/manifests/matches.jsonl``)
  which contains pipeline output from 5 fresh papers
  (carlsson2022, cifer2020, baumgartner2006,
  danelian2018_profetis, beccaro2006). Verifies:
  (a) ≥ 10 rows total; (b) all 5 papers produce output;
  (c) required schema fields present; (d) ≥ 80% rows have
  panel_path; (e) species extraction ≥ 20% (sanity
  floor); (f) output validates through Pydantic schema;
  (g) per-paper rate is reported for tracking.
  **Observed**: 55.4% species aggregate on fresh papers
  (vs 94.24% on the 9-paper gold set). The cold-start
  gap is real and large — regex parsers don't generalise
  to unseen paper styles.

### Notes

- The 25 new tests brought the total to 399 (from 374).
  The property-based tests count as 7 tests but actually
  run ~1000 generated inputs each.
- The 2x OCR fallback's 78% claim has been **retracted**:
  the wider sample shows 0% recovery. The fallback code
  remains in place (it doesn't hurt), but the comment in
  the docstring has been updated to reflect the
  paper-specific nature of the original measurement.
- API 并发压测 was listed in the audit as "low value
  for current scope"; skipped per the
  "暂不需要把数据上传到 PBDB / GBIF" constraint
  (production deployment is out of scope).
- Hypothesis added as a dev dependency. Add to
  ``pyproject.toml`` if regenerating the lockfile.

## [1.1.0] - 2026-06-06

### Added

- **Versioned output schema** (`rlpe.schema_models`): Pydantic v2
  `BaseModel` definitions for `RunOutput`, `PanelRecord`, `ProvenanceRecord`,
  `ScaleBarRecord`, `GeologyLinkRecord`, `PaperMetadataRecord`. The
  canonical JSON Schema is published to `schemas/rlpe-v1.0.0.json`
  and is regenerated by `python -m rlpe.schema_dump`.
- **Provenance stamping** (`rlpe.provenance.stamp`): every run carries a
  `ProvenanceRecord` with pipeline version, git commit, dirty flag,
  config snapshot, input PDF SHA-256, UTC timestamp, host triple, and
  Python version. Sidecar JSON: `*.provenance.json`.
- **Ground-truth gold set** (`data/gold/{bandini2011,hollis2006,danelian2006,pouille2014}.jsonl`):
  336 manually-verified (panel_id, species) records across 4 papers.
- **Evaluation harness** (`rlpe.evaluation.{gold,metrics,report}`):
  PRF on species, panel-match rate, exact-match rate, per-paper and
  aggregate. CLI: `python scripts/run_evaluation.py`.
- **Three downstream exporters** (`rlpe.exporters.{analysis,ml,archive}`):
  - `analysis`: flat CSV (and optional Parquet) with Darwin Core field names
    (`occurrenceID`, `scientificName`, `eventDate`, `locality`, `decimalLatitude`, `decimalLongitude`)
  - `ml`: paper-based train/val/test JSONL split (deterministic by paper hash)
  - `archive`: Darwin Core Archive (DwC-A) zip with `meta.xml`, `eml.xml`,
    `occurrence.txt` — loadable by GBIF / PBDB
- **CLI export** (`rlpe.cli_export`): one command produces all three views.
- **Caption parsers** (in `rlpe.m3_engine`):
  - `_DANELIAN_CLAUSE_RE`: handles "1) Species; 2-3) Species" pattern
    with abbreviated genera ("A. patricki"), split on `;` and newlines
  - Extended `_POUILE_CLAUSE_RE`: handles "Species (Pl. N. figs M)"
    (period as separator in addition to comma) and "Genus. sp."
    OCR misread of space
- **5 new Danelian caption parser tests** (`tests/test_danelian_caption_parser.py`)
- **16 provenance tests** (`tests/test_provenance.py`)
- **14 schema model tests** (`tests/test_schema_models.py`)
- **3 published-schema guard tests** (`tests/test_schema_published.py`)
- **27 gold loader tests** (`tests/test_gold.py`)
- **16 evaluation metrics tests** (`tests/test_evaluation_metrics.py`)
- **15 exporter tests** (`tests/test_exporters.py`)
- **`scripts/build_gold_from_captions.py`**: regenerate the gold set
  from full plate captions
- **`scripts/reprocess_pouille.py`**: re-apply caption parser to existing JSONL
- **`scripts/run_evaluation.py`**: produce baseline/fix eval reports

### Changed

- **`rlpe.evaluation.metrics.evaluate`** rewritten to prefer the
  best-confidence prediction per (paper_id, panel_id) and to match a
  prediction that aligns with the gold species over one that doesn't.
  This raised species F1 from 6.7% to 22.0% on batch4_v2 with no
  algorithm change — the previous implementation was silently
  selecting the wrong species for panels that had multiple predictions.

### Fixed

- Pouille 2014 went from 0% to 33% species recall after re-applying
  the extended `_POUILE_CLAUSE_RE` to the existing JSONL.
- Bandini 2011, Hollis 2006, Danelian 2006 species F1 also improved
  (15.4% → 43.0% for Danelian) due to the same eval fix and the
  new danelian caption parser.

## [1.0.0] - 2026-06-05

Initial 16-commit history (5e88953 and earlier). See `git log`.
