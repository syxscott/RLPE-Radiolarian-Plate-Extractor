# Backend extraction optimization — final report (2026-12-19)

**Plan:** `docs/plans/2026-12-19-backend-extraction-optimization.md`
**Branch:** `perf/backend-extraction-p3-2026-12-19` (commit list in the appendix below)
**Base:** `main` `cfe20bb`
**Head at report time:** `0498ad7` (this report is committed on top)

## Outcome summary

| Phase | Result |
|-------|--------|
| 0 — Storage reclaim | **Done.** `service_work` 489.8 MiB → 56.7 MiB; 433.1 MiB reclaimed (V1 PASS). |
| 1 — Multi-panel batching | **Done, opt-in only.** Batch API + Stage 4/4.5 loops + telemetry landed; accuracy gate FAILED, so `llm_match_batch_size` / `llm_per_panel_batch_size` stay at default `1`. Batch is only usable under `data_outbound_policy=api_full`. |
| 2 — Streaming rows | **Done, API opt-in only.** `run_streaming()` + `stream_rows` flag landed; V4 memory target NOT MET (ratio 1.001). |
| 3 — API cache limits | **Done (documented).** `api_redacted` cache-prefix limitation documented; privacy-variant task cancelled per D4. |
| 4 — Decode/read-back efficiency | **Done.** Bounded decode cache wired from config; read-back reuses cached plate image/tokens; `od_ocr_zoom` configurable. |
| 5 — Repo hygiene | **Done except Release.** Stale references fixed, chunked full-suite runner added, merged `perf/llm-cache-p2-2026-12-19` branch deleted (local + remote). Release blocked pending a user-supplied version number. |
| 6 — Verification | **Reported below.** Static check, targeted regression, smoke attempted. |

## Storage before / after (V1 — PASS)

Source: `docs/reports/2026-12-19-storage-reclaim.md`.

| metric | before | after |
|--------|--------|-------|
| `service_work` total (unique inodes) | 489.8 MiB | **56.7 MiB** |
| unique inodes | 1,739 | 527 |
| file paths | 1,739 | 1,742 |
| reclaimed | — | **433.1 MiB** |
| PDFs | 49 paths (3 unique) | 49 paths, 3 inodes, max 34 links, 0 empty (211.3 MiB freed) |
| images | 1,268 paths (102 unique) | 1,268 paths, 102 inodes, max 34 links, 0 empty (221.8 MiB freed) |

The dedup scripts now count hard links by inode in dry-run mode (`fix(storage): count hard-linked files once in dedup dry-run`, commit `36059b0`); a re-run reports `reclaimable=0.0 MiB`.

## Call-count before / after (V3 — NOT DEMONSTRATED at default)

No production call-count baseline was measured; batching is **off by default** because the accuracy gate failed:

- Telemetry counters `batch_calls_saved` and `batch_groups` were added to `llm_usage.py` and the Stage 4/4.5 batch loops (commit `763437e`), with unit tests.
- With the shipped defaults (`llm_match_batch_size=1`, `llm_per_panel_batch_size=1`) no batch call happens, so `batch_calls_saved` stays 0 in normal runs.
- `V3` (`batch_calls_saved > 0` in `llm_usage.json`) is therefore not met in the smoke run; the smoke's `llm_usage.json` reported `calls=18, errors=18` (no batch group).
- Mock accuracy probe (no network/OCR): `panels=7 label_agreement=1.00 species_agreement=1.00 species_delta=+0.00`, confirming batch result mapping plumbing works.

## Peak RSS before / after (V4 — NOT MET)

Source: `docs/reports/2026-12-19-memory.md`. Flag-level runs on the real pipeline code paths (2,000 rows, fresh process, 3 repeats):

| scenario | peak RSS mean | ratio vs `run` | target |
|----------|---------------|-----------------|--------|
| `run` (`stream_rows=False`) | 321.4 MB | 1.000 | — |
| `stream` (consume `run_streaming()`) | 321.4 MB | 1.000 | ≤ 0.70 |
| `stream_cache` (API `RESULT_CACHE` retention, `stream_rows=True`) | 321.7 MB | **1.001** | ≤ 0.70 |

`run_streaming()` still materialises the full aggregate before returning and the API consumer retains all rows, so peak RSS is unchanged. Streaming currently provides incremental persistence capability, not a memory reduction. A real 5-paper run could not be measured (pre-existing EasyOCR/torch native crash, exit `0xC0000005`).

## Accuracy agreement (V2 — FAIL)

Source: `docs/reports/2026-12-19-batch-accuracy.md` (acceptance: agreement ≥ 0.95 and delta ≥ −0.02):

| run | panels | label_agreement | species_agreement | species_delta | verdict |
|-----|--------|-----------------|-------------------|---------------|---------|
| full pipeline (production path) | 4 | 1.00 | 0.50 | −0.50 | FAIL |
| controlled Stage-4 (fixed panel set) | 6 | 1.00 | 0.17 | −0.83 | FAIL |
| control: batch=1 vs batch=1 | 3 | 1.00 | 0.67 | −0.33 | FAIL |

Notes: single paper (`beccaro2006`), saved Minimax provider (Volcengine Ark 400, DeepSeek 402, GLM 429 were unavailable). Fix round 1 (`fce60ce`) made batch mode return per-image error results under `data_outbound_policy=api_redacted` so `match_panels_batch` falls back to sequential; the measured FAIL was on the earlier buggy `api_redacted` path, and the `api_full` re-measurement was not done. Batch stays opt-in default `1`.

## Changes shipped

- **Phase 1 batching:** `infer_panels` (multi-image request), `match_panels_batch` + `identify_panels_batch`, Stage 4 / 4.5 chunked loops with per-panel fallback, `llm_match_batch_size` / `llm_per_panel_batch_size` config fields and CLI/API options, telemetry counters, outbound-policy guard.
- **Phase 2 streaming:** `RadiolarianPipeline.run_streaming()`, `run()` returns merged `_last_run_rows`, `PipelineConfig.stream_rows` API opt-in.
- **Phase 3 docs:** `CHANGELOG.md` + `docs/guides/WEB_GUIDE.md` note that prompt-prefix caching and batching are only active under `api_full`.
- **Phase 4 efficiency:** bounded LRU image decode cache (`preprocess.py`, default 256 MB, `image_decode_cache_mb` wired from `RadiolarianPipeline.__init__`); plate-OCR cache entries carry the plate ndarray and read-back reuses it (at most one plate image retained per cache); `od_ocr_zoom` config field (default 2.0) threaded through in-process and subprocess full-page OCR.
- **Phase 5 hygiene:** fixed stale references (`bin/start_dev.sh`, `bin/start_dev.bat`, `scripts/archive/refresh_all_predictions.py` header note, `docs/guides/EVALUATION.md`, `src/rlpe/ocr_corrections.py`); added `scripts/ops/run_full_pytest.py` (chunk size 40, 474 test files → 12 chunks); deleted `perf/llm-cache-p2-2026-12-19` local + remote.

## Verification (Phase 6)

### Static checks (V5 — PARTIAL)

- `ruff check src/ tests/ scripts/ production/` → `All checks passed!`.
- `ruff format --check src/ tests/ scripts/ production/` → clean for `src/`, `tests/`, `scripts/`; **24 pre-existing files under `production/`** would be reformatted (untouched by this branch; confirmed via empty `git diff --stat main -- production/`; out of scope of the optimization changes).
- All files changed in this branch pass both `ruff check` and `ruff format --check`.

### Targeted regression (V6 — PARTIAL)

```
pytest tests/test_audit_2026_12_19_batch_panels.py \
       tests/test_audit_2026_12_19_stream_rows.py \
       tests/test_audit_2026_12_19_decode_cache.py \
       tests/test_audit_2026_12_19_llm_cache.py \
       tests/test_audit_2026_12_19_storage_dedup.py -q
80 passed in 8.16s
```

Additional regression runs: OD/OCR suite `81 passed, 2 skipped`; P4.2 read-back/v4 suite `36 passed`; `test_audit_all_2026_12_05_export_image.py` `33 passed`; `test_config_io.py` `4 passed`.

Full suite: not green because of known environment failures (see below). The chunked runner is provided to isolate them; `--list` reports 474 test files in 12 chunks. A real run with `scripts/ops/run_full_pytest.py --chunk-size 20` stopped at **chunk 1/24** with exit `3221225477` (native access violation inside EasyOCR/torch, starting from `tests/test_api_app.py`); the runner printed the failing chunk file list and returned the failure, confirming its failure-reporting contract.

### Smoke (V7 — PARTIAL)

Command:

```
python -m rlpe --pdf-dir tests/fixtures --work-dir D:/rlpe_out/smoke_20261219 --llm-enhanced-mode
```

Result: exit code `1`, `processed=1 rows=1`, `ERROR: 1 paper(s) failed during processing: cf16f28a9601baf3`.
Outputs exist and parse:

- `D:/rlpe_out/smoke_20261219/manifests/matches.jsonl` (540 B, one `_ingestion_zero_rows` stub row)
- `D:/rlpe_out/smoke_20261219/output/manifests/run_output.json` (7,506 B, valid JSON, schema 1.4.0)
- `D:/rlpe_out/smoke_20261219/output/manifests/llm_usage.json`: `calls=18, errors=18, input_tokens=0, output_tokens=0`, backend `anthropic`, model `glm-5.3-flash`
- `manifest.json` reports `n_rows=1`, engine `zero_rows`, ingestion_error "0 rows after extraction + all fallbacks"

A second attempt with the saved Minimax preset (`--llm-profile Minimax`, fresh work dir `D:/rlpe_out/smoke_20261219_minimax`) reached the model — `llm_usage.json` reported `calls=18, errors=2, input_tokens=21100, output_tokens=1670, cache_read_input_tokens=4608` (model `MiniMax-M3`) — but still ended with exit `1`, `rows=1`, and the same `_ingestion_zero_rows` stub ("0 rows after extraction + all fallbacks"). The output files exist and parse in both runs.

So the smoke produced valid files but **not** a valid species extraction: with the default saved provider all LLM calls errored; with Minimax most LLM calls answered, yet figure-caption pairing / panel matching rejected every detected figure (consistent with known PaddleOCR `NotImplementedError` / OCR limitations on this host). This smoke validates file generation, JSON parsing, and provider connectivity, not end-to-end extraction quality.

## Skipped / known-broken tests and environment issues

- **EasyOCR/torch native crash** (pre-existing, Windows host): `tests/test_real_ocr_coverage.py` (access violation in `torchvision vgg16_bn` init during EasyOCR init), `tests/test_api_app.py::test_upload_returns_queued_status` and other OCR-invoking tests; crashed runs exit `3221225477` (`0xC0000005`).
- **PaddleOCR `NotImplementedError: ConvertPirAttribute2RuntimeAttribute`** on every OCR call on this host; SAM2 module missing (`ModuleNotFoundError: No module named 'sam2'`); GROBID unavailable at `http://localhost:8070`.
- **Real 5-paper runs** (Task 2.3 / 1.5) blocked by the native crash; synthetic/flag-level or single-paper measurements used and labelled.
- **Skipped tests (external fixtures absent):** `tests/test_od_page_rescue_2026_09_05.py::...Soeka_2019...`, `tests/test_opendataloader_list_item_captions.py::...bandini2011...`; `tests/test_cached_data_replay.py` and `tests/test_real_ocr_coverage.py` are runtime-skip guards kept as-is per plan.
- **LLM provider failures during smoke:** `glm-5.3-flash` (saved current provider) returned 18 errors; measuring used saved Minimax preset; Volcengine Ark `400 InvalidSubscription`, DeepSeek `402 Insufficient Balance`, GLM `429`.

## Deferred / blocked

- **Task 3.2** (privacy cache variant) cancelled per decision D4 (document only).
- **Task 5.4** Release blocked: no version number supplied; no tag, GitHub Release, or changelog bump was created.
- Review fixes (2026-12-19, follow-up commit): API `stream_rows` crash, batch `PanelMatch` audit/telemetry parity, batch telemetry counting, Stage 4 lazy chunk image loading, CLI/API exposure for `llm_per_panel_batch_size`/`image_decode_cache_mb`/`od_ocr_zoom`, Stage 4.5 fallback caption/OCR forwarding, `inf` zoom rejection, and lock-protected decode-cache limit updates. GUI form controls for the three knobs remain unchanged.
- `production/` ruff format has 24 pre-existing unformatted files (untouched).
- Batch accuracy under `data_outbound_policy=api_full` should be re-measured before any consideration of changing the default.
- Other merged branches (`chore/repo-layout-pass2-2026-12-15`, `chore/tidy-root-2026-12-15`, `fix/audit-all-2026-12-05`, `fix/frontend-backend-data-2026-12-13`) were left in place; only `perf/llm-cache-p2-2026-12-19` was deleted per Task 5.3.

## Commit list (main..HEAD)

```
0498ad7 test: chunked full-suite runner
0cc94e7 chore: fix stale path references
5d0a23e feat(ocr): configurable full-page zoom
2602c83 perf(pipeline): reuse plate image in read-back
b801b89 fix(preprocess): wire decode cache limit from config
58107b8 perf(preprocess): bounded decode cache
aaf613b docs: api_redacted cache-prefix limitation
9fd6e0e fix(docs): measure stream_rows peak RSS per flag
a387b56 docs: streaming rows memory report
b608244 feat(api): streaming rows opt-in
a21f9bb fix(pipeline): run() returns merged rows
12715f4 feat(pipeline): run_streaming
763437e feat(telemetry): batch call savings
fce60ce fix(llm): enforce outbound policy in infer_panels
c9a8af1 test: batch-vs-sequential accuracy gate
10dd121 feat(pipeline): Stage 4.5 batch loop
fab557f feat(pipeline): Stage 4 batch loop
a846f1b fix(semantic): guard non-dict batch panel entries
9d4dd2c feat(semantic): match_panels_batch
0e90bb3 feat(llm): multi-image infer_panels
36059b0 fix(storage): count hard-linked files once in dedup dry-run
3300197 docs: storage reclaim report (433.1 MiB reclaimed)
7384f9f chore(storage): apply PDF blob migration (211.3 MiB reclaimed)
7787cc8 docs: storage reclaim before snapshot
```
