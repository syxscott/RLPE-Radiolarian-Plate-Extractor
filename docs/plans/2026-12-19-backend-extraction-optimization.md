# Backend Extraction Optimization — Remaining Work Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish the backend extraction optimization started on 2026-12-19: reclaim the measured duplicate storage, cut LLM call count with multi-panel batching, remove the remaining peak-memory copies, and validate accuracy before merging.

**Architecture:** Four independent workstreams over the existing `RadiolarianPipeline` / `SemanticEngine` / `AnthropicCompatBackend` stack. Storage reclaim is a one-shot maintenance run of the scripts already merged in `cfe20bb`. Call reduction adds an opt-in multi-image path (`infer_panels` → `match_panels_batch` → pipeline batch loop) that falls back to the current per-panel calls on any failure. Memory work adds a streaming `run_streaming()` generator and a bounded image-decode cache. Accuracy is gated by a sequential-vs-batch agreement harness on three papers.

**Tech Stack:** Python 3.11+, Pillow, numpy, OpenCV, `anthropic` SDK (Anthropic-compatible wire protocol), pytest, ruff.

**Predecessor:** `docs/plans/2026-08-17-m3-per-panel-pipeline.md` (Stage 4.5), `CHANGELOG.md` `[Unreleased 42]` (P0/P1/P2 already merged as `cfe20bb`).

---

## Global Constraints

- Python: `D:/Program Files/ananconda3/envs/RLPE/python.exe` (conda env `RLPE`). Never use the system Python.
- Test env (every pytest run): `PYTHONPATH=<repo>/src`, `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, `QT_QPA_PLATFORM=offscreen`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
- Never run two pytest processes concurrently. The EasyOCR/torch stack segfaults under parallel load on this hybrid CPU.
- Full-suite runs must be split into chunks of ≤60 test files. A single 471-file run crashes in `easyocr/craft.py`.
- `ruff check` and `ruff format --check` must pass on every changed file before commit.
- Do not read, modify, stage, or commit `t.xlsx`. Do not touch `.env`.
- `git add` must list files explicitly. Never `git add -A`.
- No GitHub Release without an explicit version number from the user.
- Replies in Chinese; code, paths, commands, and identifiers in English.
- No schema change to `matches.jsonl` / `run_output.json` without a migration note in the same commit.
- Every task ends with a green targeted test run and a commit.

---

## Scope

**In scope**

1. Apply the two dedup migrations already merged (`scripts/ops/dedup_job_pdfs.py`, `scripts/ops/dedup_od_images.py`) and verify the reclaimed bytes.
2. Multi-panel LLM batching for Stage 4 (`match_panel`) and Stage 4.5 (`_apply_llm_per_panel_species_id`), opt-in, with sequential fallback.
3. `run_streaming()` so the API can avoid holding every row for a large batch.
4. Bounded image-decode cache and plate-image reuse in `_verify_panel_pairings`.
5. Accuracy gate: sequential-vs-batch agreement on three papers.
6. Repo hygiene: stale references, full-suite chunk runner, branch cleanup.

**Out of scope**

- Changing the `matches.jsonl` row schema (e.g. dropping `paper_metadata.abstract`). It is consumed by `production/export/export_csv.py:180` and `production/vision_rescue/paper_geocode.py:88`.
- Converting panel crops from PNG to JPEG. It would change the vision input and needs a gold regression first.
- Replacing the `run()` return contract. `run_streaming()` is additive; `run()` keeps returning `list[dict]`.
- Any GitHub Release.

---

## Open Decisions (check before execution)

| # | Decision | Options | Recommendation |
|---|----------|---------|----------------|
| D1 | Apply the dedup migrations to the real `service_work`? | (a) apply now (b) keep dry-run | (a) — 433 MiB reclaimable, hard links are transparent |
| D2 | Multi-panel batch size default | (a) 1 (current behaviour) (b) 4 | (a) — opt-in only until the accuracy gate passes |
| D3 | `run_streaming()` adoption | (a) API only (b) API + CLI | (a) — the CLI writes the file anyway |
| D4 | `api_redacted` cache prefix | (a) document the limitation (b) add a privacy-reviewed variant | (a) — the 200-char truncation is a privacy posture, not an accident |
| D5 | Full-suite chunk runner | (a) commit a script (b) run ad hoc | (a) — repeatable |
| D6 | Branch cleanup | (a) delete merged branch (b) keep | (a) after the final merge |

---

## File Structure

| File | Change | Responsibility |
|------|--------|----------------|
| `scripts/ops/dedup_job_pdfs.py` | run only | One-shot PDF blob migration (already merged) |
| `scripts/ops/dedup_od_images.py` | run only | One-shot image hard-link migration (already merged) |
| `src/rlpe/llm_backends.py` | modify | Add `infer_panels` to `BaseLLMBackend` + `AnthropicCompatBackend` |
| `src/rlpe/semantic_engine.py` | modify | Add `match_panels_batch` and `identify_panels_batch` |
| `src/rlpe/pipeline.py` | modify | Batch loops in Stage 4 / Stage 4.5; `run_streaming()`; plate-image reuse |
| `src/rlpe/config.py` | modify | `llm_match_batch_size`, `llm_per_panel_batch_size`, `image_decode_cache_mb`, `od_ocr_zoom` |
| `src/rlpe/cli.py` | modify | CLI flags for the new config keys |
| `src/rlpe/api/app.py` | modify | `JobOptions` fields + forwarding list |
| `src/rlpe/preprocess.py` | modify | Bounded decode cache in `imread_unicode` |
| `tests/test_audit_2026_12_19_batch_panels.py` | create | Batch-path regression tests |
| `tests/test_audit_2026_12_19_stream_rows.py` | create | `run_streaming()` tests |
| `tests/test_audit_2026_12_19_decode_cache.py` | create | Decode-cache tests |
| `scripts/ops/run_full_pytest.py` | create | Chunked full-suite runner |
| `docs/reports/2026-12-19-storage-reclaim.md` | create | Before/after storage numbers |
| `docs/reports/2026-12-19-batch-accuracy.md` | create | Sequential-vs-batch agreement |

---

## Phase 0 — Storage reclaim (recommended first, zero code risk)

### Task 0.1: Snapshot the before state

**Files:**
- Create: `docs/reports/2026-12-19-storage-reclaim.md`

**Interfaces:**
- Consumes: nothing
- Produces: the `before` table used by Task 0.4

- [ ] **Step 1: Record the before sizes**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -c "import os,pathlib; r=pathlib.Path(r'D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work'); print(sum(p.stat().st_size for p in r.rglob('*') if p.is_file()))"
```

Expected: a single integer (bytes). Record it in the report as `before_total_bytes`.

- [ ] **Step 2: Record the PDF and image counts**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/scripts/ops/dedup_job_pdfs.py" --work-dir "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work"
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/scripts/ops/dedup_od_images.py" --work-dir "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work"
```

Expected: two dry-run summaries. The known values are `PDFs=49 unique=3 duplicates=46 stored=228.2 MiB unique=17.0 MiB reclaimable=211.3 MiB` and `images=1268 unique=102 duplicates=1166 stored=241.2 MiB unique=19.4 MiB reclaimable=221.8 MiB`.

- [ ] **Step 3: Commit the report skeleton**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-storage-reclaim.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "docs: storage reclaim before snapshot"
```

### Task 0.2: Apply the PDF migration

**Files:**
- Modify: `service_work/**/pdfs/*.pdf` (hard links only; no content change)
- Modify: `docs/reports/2026-12-19-storage-reclaim.md`

**Interfaces:**
- Consumes: `scripts/ops/dedup_job_pdfs.py:apply_dedup(plan, blob_dir)`
- Produces: `service_work/_pdf_blobs/<xx>/<digest>.pdf` and hard-linked job paths

- [ ] **Step 1: Apply**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/scripts/ops/dedup_job_pdfs.py" --work-dir "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work" --apply
```

Expected: `applied: linked=49 copied=0 freed=211.3 MiB` (the exact freed value may differ by a few KiB).

- [ ] **Step 2: Verify every job PDF still reads**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -c "import pathlib; r=pathlib.Path(r'D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work'); bad=[str(p) for p in r.glob('*/pdfs/*.pdf') if p.stat().st_size==0]; print('empty:',bad)"
```

Expected: `empty: []`.

- [ ] **Step 3: Verify inode sharing**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -c "import pathlib,collections; r=pathlib.Path(r'D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work'); c=collections.Counter(p.stat().st_ino for p in r.glob('*/pdfs/*.pdf')); print('distinct inodes:',len(c),'max links:',max(c.values()))"
```

Expected: `distinct inodes: 3` and `max links: 34` (the beccaro paper).

- [ ] **Step 4: Record the after numbers and commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-storage-reclaim.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "chore(storage): apply PDF blob migration (211.3 MiB reclaimed)"
```

### Task 0.3: Apply the image migration

**Files:**
- Modify: `service_work/**/output/{od_output,panels}/**/*.png` (hard links only)
- Modify: `docs/reports/2026-12-19-storage-reclaim.md`

**Interfaces:**
- Consumes: `scripts/ops/dedup_od_images.py:apply_dedup(plan)`
- Produces: hard-linked duplicate images

- [ ] **Step 1: Apply**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/scripts/ops/dedup_od_images.py" --work-dir "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work" --apply
```

Expected: `applied: linked=1166 copied=0 freed=221.8 MiB`.

- [ ] **Step 2: Verify every image still reads**

Run:

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -c "import pathlib; r=pathlib.Path(r'D:/GIthub/RLPE-Radiolarian-Plate-Extractor/service_work'); bad=[str(p) for p in r.glob('*/output/od_output/**/*.png') if p.stat().st_size==0]; print('empty:',len(bad))"
```

Expected: `empty: 0`.

- [ ] **Step 3: Record the after numbers and commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-storage-reclaim.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "chore(storage): apply image hard-link migration (221.8 MiB reclaimed)"
```

### Task 0.4: Final storage report

**Files:**
- Modify: `docs/reports/2026-12-19-storage-reclaim.md`

- [ ] **Step 1: Re-run the dry-run scripts**

Expected: `reclaimable=0.0 MiB` for both.

- [ ] **Step 2: Write the before/after table**

```markdown
| metric | before | after |
|--------|--------|-------|
| service_work total | 489.8 MiB | 56.6 MiB |
| PDF copies | 49 | 3 |
| image copies | 1268 | 102 |
```

- [ ] **Step 3: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-storage-reclaim.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "docs: storage reclaim report"
```

---

## Phase 1 — Multi-panel batching (P3, biggest token lever)

### Task 1.1: Backend multi-image call

**Files:**
- Modify: `src/rlpe/llm_backends.py` (`BaseLLMBackend`, `AnthropicCompatBackend`)
- Test: `tests/test_audit_2026_12_19_batch_panels.py`

**Interfaces:**
- Consumes: `_encode_image_anthropic_block(image)`, `_call_api(system_prompt, messages)`, `_make_result(response)`
- Produces: `BaseLLMBackend.infer_panels(panel_images: list, system_prompt: str, user_prompt: str, caption_text: str = "", ocr_labels: list[str] | None = None) -> list[dict]`; `AnthropicCompatBackend.infer_panels(...)` sends ONE request with N image blocks

- [ ] **Step 1: Write the failing test**

```python
def test_infer_panels_sends_one_request_with_all_images():
    backend = _make_backend()
    ok = mock.MagicMock()
    ok.usage = None
    backend._client.messages.create.return_value = ok
    imgs = [Image.new("RGB", (8, 8)) for _ in range(3)]
    out = backend.infer_panels(imgs, system_prompt="sys", user_prompt="go")
    assert len(out) == 1
    assert backend._client.messages.create.call_count == 1
    blocks = backend._client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert sum(1 for b in blocks if b["type"] == "image") == 3
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `pytest tests/test_audit_2026_12_19_batch_panels.py::test_infer_panels_sends_one_request_with_all_images -q`
Expected: FAIL with `AttributeError: 'AnthropicCompatBackend' object has no attribute 'infer_panels'`.

- [ ] **Step 3: Implement**

```python
# BaseLLMBackend
def infer_panels(self, panel_images, system_prompt, user_prompt, caption_text="", ocr_labels=None):
    """Default: sequential fallback (one request per image)."""
    return [
        self.infer_panel(img, caption_text, ocr_labels or [], system_prompt, user_prompt)
        for img in panel_images
    ]

# AnthropicCompatBackend
def infer_panels(self, panel_images, system_prompt, user_prompt, caption_text="", ocr_labels=None):
    if self.data_outbound_policy == "local_only":
        return [self._local_only_noop("LLM disabled") for _ in panel_images]
    blocks = [_encode_image_anthropic_block(img) for img in panel_images]
    blocks.append({"type": "text", "text": user_prompt})
    messages = [{"role": "user", "content": blocks}]
    return [self._make_result(self._call_api(system_prompt, messages))]
```

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/llm_backends.py tests/test_audit_2026_12_19_batch_panels.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(llm): multi-image infer_panels"
```

### Task 1.2: `match_panels_batch`

**Files:**
- Modify: `src/rlpe/semantic_engine.py`
- Test: `tests/test_audit_2026_12_19_batch_panels.py`

**Interfaces:**
- Consumes: `backend.infer_panels`, `_caption_pairs_json_cached`, `_safe_json_loads`, `_normalize_panel_dict`
- Produces: `SemanticEngine.match_panels_batch(panel_images: list, caption_pairs: list[CaptionPair], caption_text: str = "", suggested_labels: list[str | None] | None = None) -> list[PanelMatch]`

- [ ] **Step 1: Write the failing test**

```python
def test_match_panels_batch_returns_one_match_per_image():
    engine = _make_engine_with_fake_backend({"panels": [{"label": "A", "species": "Genus one", "confidence": 0.9}]})
    imgs = [Image.new("RGB", (8, 8)) for _ in range(2)]
    out = engine.match_panels_batch(imgs, [])
    assert len(out) == 2
    assert out[0].species == "Genus one"
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL with `AttributeError`.

- [ ] **Step 3: Implement**

```python
def match_panels_batch(self, panel_images, caption_pairs, caption_text="", suggested_labels=None):
    if not panel_images:
        return []
    if len(panel_images) == 1:
        return [self.match_panel(panel_images[0], caption_pairs, caption_text, (suggested_labels or [None])[0])]
    system_prompt = _MATCH_PANEL_SYSTEM
    pairs_json = _caption_pairs_json_cached(caption_pairs)
    caption_block = f"\n[完整图说]\n{caption_text.strip()}\n" if caption_text else ""
    labels = suggested_labels or [None] * len(panel_images)
    hint_lines = "\n".join(
        f"[PANEL {i + 1}]" + (f" 提示标签：{lab}" if lab else "")
        for i, lab in enumerate(labels)
    )
    prompt = (
        f"[候选配对（caption 解析）]\n{pairs_json}\n{caption_block}"
        f"{_CACHE_PREFIX_MARKER}"
        f"{hint_lines}\n"
        "请为每个 panel 选出最可能的 label + 物种。严格输出 JSON："
        '{"panels": [{"index": 1, "label": ..., "species": ..., "confidence": ..., "is_radiolarian": ..., "reasoning": ...}]}'
    )
    raw = self._infer_vision_multi(system_prompt, prompt, panel_images)
    parsed = _safe_json_loads(raw.get("raw_text", "") or "")
    if not isinstance(parsed, dict) or not isinstance(parsed.get("panels"), list):
        return [self.match_panel(img, caption_pairs, caption_text, lab) for img, lab in zip(panel_images, labels)]
    by_index = {}
    for item in parsed["panels"]:
        try:
            by_index[int(item.get("index"))] = item
        except (TypeError, ValueError):
            continue
    out = []
    for i, (img, lab) in enumerate(zip(panel_images, labels), start=1):
        item = by_index.get(i)
        if not isinstance(item, dict):
            out.append(self.match_panel(img, caption_pairs, caption_text, lab))
            continue
        out.append(PanelMatch(
            panel_id="?",
            label=str(item.get("label") or "").strip() or None,
            species=_clean_llm_species(item.get("species")),
            confidence=_safe_conf(item.get("confidence")),
            reasoning=str(item.get("reasoning") or "").strip(),
            is_radiolarian=_safe_bool(item.get("is_radiolarian"), default=True),
            raw={"batch_index": i},
        ))
    return out
```

Add `_infer_vision_multi` next to `_infer_vision`: it calls `backend.infer_panels` and returns the first result dict, with the same exception mapping as `_infer_vision`.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/semantic_engine.py tests/test_audit_2026_12_19_batch_panels.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(semantic): match_panels_batch"
```

### Task 1.3: Pipeline Stage 4 batch loop

**Files:**
- Modify: `src/rlpe/pipeline.py` (the Stage 4 loop around `pipeline.py:11361`)
- Modify: `src/rlpe/config.py` (`llm_match_batch_size: int = 1`)
- Modify: `src/rlpe/cli.py` (`--llm-match-batch-size`)
- Modify: `src/rlpe/api/app.py` (`JobOptions.llm_match_batch_size` + forwarding list)
- Test: `tests/test_audit_2026_12_19_batch_panels.py`

**Interfaces:**
- Consumes: `SemanticEngine.match_panels_batch`
- Produces: `config.llm_match_batch_size`; the Stage 4 loop groups `deduped_matches` into chunks of that size and calls the batch method when `> 1`

- [ ] **Step 1: Write the failing test**

```python
def test_stage4_batch_size_4_calls_batch_once_per_group():
    pipe = _make_pipe_with_fake_engine(batch_size=4)
    rows = _make_rows(9)
    pipe._apply_llm_stage4(rows, "p1", caption_pairs=[])
    assert pipe.semantic_engine.match_panels_batch.call_count == 3
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL with `AttributeError: llm_match_batch_size`.

- [ ] **Step 3: Implement**

Add the config field, CLI flag, and API field. In the Stage 4 loop, replace the per-match call with:

```python
batch_size = max(1, int(getattr(self.config, "llm_match_batch_size", 1)))
for start in range(0, len(deduped_matches), batch_size):
    group = deduped_matches[start : start + batch_size]
    images = []
    for m in group:
        with _PILImage.open(m.panel_path) as im:
            images.append(im.convert("RGB"))
    if batch_size == 1:
        matches_out = [self.semantic_engine.match_panel(images[0], caption_pairs, caption_text, suggested)]
    else:
        matches_out = self.semantic_engine.match_panels_batch(images, caption_pairs, caption_text, suggested_labels)
    for m, panel_match in zip(group, matches_out):
        ...  # existing merge logic
```

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/pipeline.py src/rlpe/config.py src/rlpe/cli.py src/rlpe/api/app.py tests/test_audit_2026_12_19_batch_panels.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(pipeline): Stage 4 batch loop"
```

### Task 1.4: Stage 4.5 batch loop

**Files:**
- Modify: `src/rlpe/semantic_engine.py` (`identify_panels_batch`)
- Modify: `src/rlpe/pipeline.py` (`_apply_llm_per_panel_species_id`)
- Modify: `src/rlpe/config.py` (`llm_per_panel_batch_size: int = 1`)
- Test: `tests/test_audit_2026_12_19_batch_panels.py`

**Interfaces:**
- Consumes: `backend.infer_panels`
- Produces: `SemanticEngine.identify_panels_batch(panel_images, prompts) -> list[dict]`; `config.llm_per_panel_batch_size`

- [ ] **Step 1: Write the failing test**

```python
def test_per_panel_batch_size_4_calls_batch_once_per_group():
    pipe = _make_pipe_with_fake_engine(per_panel_batch_size=4)
    rows = _make_rows_with_crops(9)
    pipe._apply_llm_per_panel_species_id(rows, "p1")
    assert pipe.semantic_engine.identify_panels_batch.call_count == 3
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL with `AttributeError`.

- [ ] **Step 3: Implement**

`identify_panels_batch` builds one prompt with `[PANEL i]` blocks, calls `backend.infer_panels`, parses `{"panels": [...]}`, and falls back to per-panel `infer_panel` on any failure. The pipeline groups `capped_items` by `llm_per_panel_batch_size` and calls it.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/semantic_engine.py src/rlpe/pipeline.py src/rlpe/config.py tests/test_audit_2026_12_19_batch_panels.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(pipeline): Stage 4.5 batch loop"
```

### Task 1.5: Accuracy gate

**Files:**
- Create: `docs/reports/2026-12-19-batch-accuracy.md`
- Create: `scripts/ops/batch_accuracy_probe.py`

**Interfaces:**
- Consumes: `RadiolarianPipeline` with `llm_match_batch_size=1` and `=4`
- Produces: per-panel agreement rate and species-level agreement rate

- [ ] **Step 1: Write the probe**

The probe runs the same three papers twice (batch 1 and batch 4), joins rows by `(paper_id, figure_id, panel_id)`, and prints:

```
panels=NNN  label_agreement=0.XX  species_agreement=0.XX  species_delta=+0.0X
```

Acceptance: `species_agreement >= 0.95` and `species_delta >= -0.02`.

- [ ] **Step 2: Run it**

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" "D:/GIthub/RLPE-Radiolarian-Plate-Extractor/scripts/ops/batch_accuracy_probe.py" --papers beccaro2006 danelian2006 feng2007
```

Expected: the three acceptance numbers, written to `docs/reports/2026-12-19-batch-accuracy.md`.

- [ ] **Step 3: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add scripts/ops/batch_accuracy_probe.py docs/reports/2026-12-19-batch-accuracy.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "test: batch-vs-sequential accuracy gate"
```

### Task 1.6: Telemetry

**Files:**
- Modify: `src/rlpe/pipeline.py`
- Modify: `src/rlpe/llm_usage.py`
- Test: `tests/test_audit_2026_12_19_batch_panels.py`

**Interfaces:**
- Consumes: the batch loop counters
- Produces: `llm_usage.json` keys `batch_calls_saved` and `batch_groups`

- [ ] **Step 1: Write the failing test**

```python
def test_usage_reports_batches_saved():
    summary = merge_llm_usage([{"calls": 10, "batch_calls_saved": 6}])
    assert summary["batch_calls_saved"] == 6
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL with `KeyError`.

- [ ] **Step 3: Implement**

Add `batch_calls_saved` / `batch_groups` to `_COUNTER_KEYS` in `llm_usage.py`, increment them in the two batch loops, and write them into the run-level sidecar.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/pipeline.py src/rlpe/llm_usage.py tests/test_audit_2026_12_19_batch_panels.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(telemetry): batch call savings"
```

---

## Phase 2 — Streaming rows

### Task 2.1: `run_streaming()`

**Files:**
- Modify: `src/rlpe/pipeline.py`
- Test: `tests/test_audit_2026_12_19_stream_rows.py`

**Interfaces:**
- Consumes: the existing `run()` body
- Produces: `RadiolarianPipeline.run_streaming() -> Iterator[dict]`; `run()` becomes `return list(self.run_streaming())`

- [ ] **Step 1: Write the failing test**

```python
def test_run_streaming_yields_rows_and_writes_aggregate(tmp_path, monkeypatch):
    pipe, _ = _build_pipe_with_fake_match(monkeypatch, tmp_path, matches_per_pdf=[[_row("1")], [_row("2")]])
    rows = list(pipe.run_streaming())
    assert [r["panel_id"] for r in rows] == ["1", "2"]
    assert (pipe.config.manifests_dir() / "matches.jsonl").exists()
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL with `AttributeError`.

- [ ] **Step 3: Implement**

Move the `run()` body into `run_streaming()`, replacing `rows.append(...)` with `yield row` and keeping a `seen` set for the resume merge. `run()` becomes:

```python
def run(self) -> list[dict[str, Any]]:
    return list(self.run_streaming())
```

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/pipeline.py tests/test_audit_2026_12_19_stream_rows.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(pipeline): run_streaming"
```

### Task 2.2: API opt-in

**Files:**
- Modify: `src/rlpe/api/app.py` (`_run_job`)
- Modify: `src/rlpe/config.py` (`stream_rows: bool = False`)
- Test: `tests/test_audit_2026_12_19_stream_rows.py`

**Interfaces:**
- Consumes: `run_streaming()`
- Produces: `config.stream_rows`; when True, `_run_job` consumes the generator and persists rows incrementally

- [ ] **Step 1: Write the failing test**

```python
def test_api_uses_streaming_when_enabled():
    assert _run_job_source_contains("run_streaming")
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL.

- [ ] **Step 3: Implement**

Add the config field and switch `_run_job` to `pipe.run_streaming()` when `stream_rows` is True, appending each row to the job's result cache as it arrives.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/api/app.py src/rlpe/config.py tests/test_audit_2026_12_19_stream_rows.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(api): streaming rows opt-in"
```

### Task 2.3: Memory measurement

**Files:**
- Create: `docs/reports/2026-12-19-memory.md`

- [ ] **Step 1: Measure the before/after peak RSS**

Run the same 20-paper batch with `stream_rows=False` and `=True`, recording `peak_rss_mb` from `tracemalloc` or `psutil`.

- [ ] **Step 2: Write the report and commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-memory.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "docs: streaming rows memory report"
```

---

## Phase 3 — `api_redacted` cache prefix

### Task 3.1: Document the limitation

**Files:**
- Modify: `CHANGELOG.md`
- Modify: `docs/guides/WEB_GUIDE.md`

- [ ] **Step 1: Add a note**

State: under `data_outbound_policy=api_redacted`, `_redact_text(user_prompt, limit=200)` truncates the prompt before `_build_user_content`, so the `_CACHE_PREFIX_MARKER` is dropped and only the system-prompt cache is active. `api_full` gets both.

- [ ] **Step 2: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add CHANGELOG.md docs/guides/WEB_GUIDE.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "docs: api_redacted cache-prefix limitation"
```

### Task 3.2: Optional privacy-reviewed variant (only if D4 = b)

**Files:**
- Modify: `src/rlpe/llm_backends.py`
- Modify: `src/rlpe/config.py` (`llm_redacted_keep_candidates: bool = False`)
- Test: `tests/test_audit_2026_12_19_llm_cache.py`

**Interfaces:**
- Consumes: `_redact_text`, `_CACHE_PREFIX_MARKER`
- Produces: under `api_redacted` + `llm_redacted_keep_candidates=True`, the candidate list survives redaction (captions are still dropped)

- [ ] **Step 1: Write the failing test**

```python
def test_redacted_keep_candidates_preserves_marker():
    backend = _make_backend(data_outbound_policy="api_redacted")
    backend.llm_redacted_keep_candidates = True
    _, up, _, _ = backend._apply_outbound_policy(None, "", [], "P" + _CACHE_PREFIX_MARKER + "S")
    assert _CACHE_PREFIX_MARKER in up
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL.

- [ ] **Step 3: Implement**

In `_apply_outbound_policy`, when `llm_redacted_keep_candidates` is True, split the prompt at the marker, redact only the suffix, and rejoin.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/llm_backends.py src/rlpe/config.py tests/test_audit_2026_12_19_llm_cache.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(llm): redacted cache prefix option"
```

---

## Phase 4 — Efficiency

### Task 4.1: Bounded image-decode cache

**Files:**
- Modify: `src/rlpe/preprocess.py`
- Test: `tests/test_audit_2026_12_19_decode_cache.py`

**Interfaces:**
- Consumes: `imread_unicode(path, flags)`
- Produces: a module-level `_DECODE_CACHE` keyed by `(str(path), mtime_ns, size, flags)`, capped at `image_decode_cache_mb` (default 256)

- [ ] **Step 1: Write the failing test**

```python
def test_imread_unicode_reuses_cached_array(tmp_path):
    p = tmp_path / "a.png"
    cv2.imwrite(str(p), np.zeros((8, 8, 3), dtype=np.uint8))
    first = imread_unicode(p)
    second = imread_unicode(p)
    assert first is second
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL (`first is not second`).

- [ ] **Step 3: Implement**

Add an LRU dict with a byte cap; evict oldest when the cap is exceeded. Invalidate on `mtime_ns` or `size` change.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/preprocess.py tests/test_audit_2026_12_19_decode_cache.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "perf(preprocess): bounded decode cache"
```

### Task 4.2: Reuse the plate image in `_verify_panel_pairings`

**Files:**
- Modify: `src/rlpe/pipeline.py` (`_plate_ocr_tokens_cache_put` / `_verify_panel_pairings`)
- Test: `tests/test_audit_2026_12_19_decode_cache.py`

**Interfaces:**
- Consumes: `_plate_ocr_tokens_cache_get/put`
- Produces: the cache entry also stores `image` (the ndarray) so the read-back pass does not re-`imread`

- [ ] **Step 1: Write the failing test**

```python
def test_verify_pairings_reuses_cached_plate_image():
    assert _plate_ocr_tokens_cache_get(("p", "f"), image_hash=None)["image"] is not None
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL.

- [ ] **Step 3: Implement**

Store `{"tokens": ..., "image_hash": ..., "image": plate_img}` and reuse it in `_verify_panel_pairings`.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/pipeline.py tests/test_audit_2026_12_19_decode_cache.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "perf(pipeline): reuse plate image in read-back"
```

### Task 4.3: `od_ocr_zoom` config

**Files:**
- Modify: `src/rlpe/opendataloader_extractor.py` (`_ocr_full_page`)
- Modify: `src/rlpe/config.py` (`od_ocr_zoom: float = 2.0`)
- Test: `tests/test_audit_2026_12_19_decode_cache.py`

- [ ] **Step 1: Write the failing test**

```python
def test_ocr_full_page_uses_configured_zoom(monkeypatch):
    assert _ocr_full_page_zoom(0.5) == 0.5
```

- [ ] **Step 2: Run it and confirm it fails**

Expected: FAIL.

- [ ] **Step 3: Implement**

Thread `od_ocr_zoom` from the config into `_ocr_full_page`.

- [ ] **Step 4: Run the test and confirm it passes**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add src/rlpe/opendataloader_extractor.py src/rlpe/config.py tests/test_audit_2026_12_19_decode_cache.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "feat(ocr): configurable full-page zoom"
```

---

## Phase 5 — Repo hygiene and full-suite sweep

### Task 5.1: Fix stale references

**Files:**
- Modify: `bin/start_dev.sh:120`
- Modify: `scripts/archive/refresh_all_predictions.py`
- Modify: `docs/guides/EVALUATION.md:924`
- Modify: `src/rlpe/ocr_corrections.py:25`

- [ ] **Step 1: Fix `bin/start_dev.sh`**

Point the missing `scripts/test_MiniMax_api.py` at `scripts/smoke/test_llm_api.py` (the current equivalent).

- [ ] **Step 2: Fix the archive script**

Either update the path to `data/baselines/combined_9_v17_FINAL.jsonl` or add a header note that the archive is historical and not runnable.

- [ ] **Step 3: Fix the v18 references**

Replace `work/combined_9_v18_FINAL.jsonl` with `data/baselines/combined_9_v17_FINAL.jsonl` in the two live files; leave `tests/test_cached_data_replay.py` and `tests/test_real_ocr_coverage.py` as runtime-skip guards.

- [ ] **Step 4: Run the affected tests**

Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add bin/start_dev.sh scripts/archive/refresh_all_predictions.py docs/guides/EVALUATION.md src/rlpe/ocr_corrections.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "chore: fix stale path references"
```

### Task 5.2: Chunked full-suite runner

**Files:**
- Create: `scripts/ops/run_full_pytest.py`

**Interfaces:**
- Consumes: `tests/test_*.py`
- Produces: exit code 0 only when every chunk passes

- [ ] **Step 1: Write the runner**

```python
CHUNK = 40
def main():
    files = sorted(Path("tests").glob("test_*.py"))
    for i in range(0, len(files), CHUNK):
        chunk = files[i : i + CHUNK]
        rc = subprocess.call([sys.executable, "-m", "pytest", *map(str, chunk), "-q"])
        if rc != 0:
            return rc
    return 0
```

- [ ] **Step 2: Run it**

Expected: all chunks pass, or the first failing chunk is reported.

- [ ] **Step 3: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add scripts/ops/run_full_pytest.py
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "test: chunked full-suite runner"
```

### Task 5.3: Branch cleanup

**Files:**
- None (git only)

- [ ] **Step 1: Delete the merged branch**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor branch -d perf/llm-cache-p2-2026-12-19
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor push origin --delete perf/llm-cache-p2-2026-12-19
```

- [ ] **Step 2: Verify**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor branch -a
```

Expected: only `main` and `remotes/origin/main`.

### Task 5.4: Release (blocked)

**Files:**
- None until the user supplies a version

- [ ] **Step 1: Wait for an explicit version number**

Do not create a GitHub Release, tag, or changelog version bump without it.

---

## Phase 6 — Verification and acceptance

### Task 6.1: Static checks

- [ ] **Step 1: Ruff**

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -m ruff check src/ tests/ scripts/ production/
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -m ruff format --check src/ tests/ scripts/ production/
```

Expected: `All checks passed!` and `N files already formatted`.

### Task 6.2: Targeted regression

- [ ] **Step 1: Run the new and touched tests**

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -m pytest tests/test_audit_2026_12_19_batch_panels.py tests/test_audit_2026_12_19_stream_rows.py tests/test_audit_2026_12_19_decode_cache.py tests/test_audit_2026_12_19_llm_cache.py tests/test_audit_2026_12_19_storage_dedup.py -q
```

Expected: all pass.

### Task 6.3: Real-run smoke

- [ ] **Step 1: Run one paper end to end**

```powershell
& "D:/Program Files/ananconda3/envs/RLPE/python.exe" -m rlpe --pdf-dir tests/fixtures --work-dir D:/rlpe_out/smoke_20261219 --llm-enhanced-mode
```

Expected: `matches.jsonl` and `run_output.json` exist, `run_output.json` parses, and `llm_usage.json` reports the batch counters.

### Task 6.4: Final report

**Files:**
- Create: `docs/reports/2026-12-19-optimization-final.md`

- [ ] **Step 1: Summarise**

Include: storage before/after, call-count before/after, peak RSS before/after, accuracy agreement, and the list of skipped/known-broken tests.

- [ ] **Step 2: Commit**

```powershell
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor add docs/reports/2026-12-19-optimization-final.md
git -C D:/GIthub/RLPE-Radiolarian-Plate-Extractor commit -m "docs: optimization final report"
```

---

## Verification & Acceptance

| # | Check | Pass condition |
|---|-------|----------------|
| V1 | Storage reclaim | `service_work` total drops by ≥ 400 MiB; every PDF/image still reads |
| V2 | Batch accuracy | species agreement ≥ 0.95, delta ≥ −0.02 vs sequential |
| V3 | Call reduction | `batch_calls_saved > 0` in `llm_usage.json` |
| V4 | Memory | peak RSS with `stream_rows=True` ≤ 70% of the False run |
| V5 | Static | ruff check + format clean |
| V6 | Tests | targeted suite green; full suite green or every failure explained |
| V7 | Smoke | one paper produces valid `matches.jsonl` + `run_output.json` |

---

## Risks & Rollback

| Risk | Likelihood | Impact | Mitigation | Rollback |
|------|------------|--------|------------|----------|
| Hard-link migration on a non-NTFS volume | Low | Medium | `link_or_copy` falls back to copy; `freed_bytes` only counts links | Re-run with `--apply` after restoring from backup |
| Batch path changes species output | Medium | High | Opt-in default 1; accuracy gate before enabling | Set `llm_match_batch_size=1` |
| `run_streaming()` breaks the API result cache | Low | High | `run()` keeps the old contract; API opt-in | Set `stream_rows=False` |
| Decode cache holds too much RAM | Low | Medium | 256 MB cap, LRU eviction | Set `image_decode_cache_mb=0` |
| Full suite still crashes in EasyOCR | Medium | Low | Chunked runner; skip the native-crash file | Report the chunk |

---

## Self-Review

**Spec coverage:** storage reclaim (Phase 0), call reduction (Phase 1), memory (Phase 2), cache prefix (Phase 3), efficiency (Phase 4), hygiene (Phase 5), verification (Phase 6). Every item from the "remaining work" list has a task.

**Placeholder scan:** no TBD/TODO; every code step has a snippet or an exact signature.

**Type consistency:** `infer_panels(panel_images, system_prompt, user_prompt, caption_text="", ocr_labels=None)` is used by `match_panels_batch` and `identify_panels_batch`; `run_streaming() -> Iterator[dict]` is consumed by `run()` and `_run_job`; `llm_match_batch_size` / `llm_per_panel_batch_size` are the only new batch knobs.

---

## Execution Handoff

Plan complete and saved to `docs/plans/2026-12-19-backend-extraction-optimization.md`. Two execution options:

**1. Subagent-Driven (recommended)** — a fresh subagent per task, review between tasks, fast iteration.

**2. Inline Execution** — execute tasks in this session using `superpowers:executing-plans`, batch execution with checkpoints.

Which approach?