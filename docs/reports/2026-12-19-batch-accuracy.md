# Batch-vs-sequential accuracy gate (Task 1.5)

**Date:** 2026-12-19
**Branch:** perf/backend-extraction-p3-2026-12-19
**Probe:** `scripts/ops/batch_accuracy_probe.py`
**Acceptance:** `species_agreement >= 0.95` and `species_delta >= -0.02`

## Verdict

**FAIL** — the acceptance gate is not met on `beccaro2006`.

| run | panels | label_agreement | species_agreement | species_delta | verdict |
|-----|--------|-----------------|-------------------|---------------|---------|
| full pipeline (production path) | 4 | 1.00 | 0.50 | -0.50 | FAIL |
| controlled Stage-4 (fixed panel set) | 6 | 1.00 | 0.17 | -0.83 | FAIL |
| control: batch=1 vs batch=1 | 3 | 1.00 | 0.67 | -0.33 | FAIL |

`llm_match_batch_size` must therefore stay at its opt-in default of `1`; the
batched path is not accuracy-safe on this paper.

## Method

The probe runs the same paper twice through the production pipeline -- once
with `llm_match_batch_size=1` (sequential, one `match_panel` call per panel)
and once with `llm_match_batch_size=4` (batched, one `match_panels_batch`
call per group of four) -- joins the emitted rows by
`(paper_id, figure_id, panel_id)` and prints

```
panels=N  label_agreement=0.XX  species_agreement=0.XX  species_delta=+0.0X
```

Metric definitions (the plan fixes the field names but not the arithmetic):

- `panels` -- rows present in **both** runs under the join key.
- `label_agreement` -- share of joined rows whose label (`label_text`,
  falling back to `panel_id`) is identical in both runs.
- `species_agreement` -- share of joined rows whose `species` is identical in
  both runs (`None == None` counts as agreement; a species vs `None` counts
  as a disagreement).
- `species_delta` -- `species_agreement - label_agreement`.

### Real run

```
python scripts/ops/batch_accuracy_probe.py --papers beccaro2006 --llm-profile Minimax
```

- PDF: `data/pdfs/beccaro2006.pdf` (1.18 MB, 14 pages, 1 plate figure).
- LLM provider: the saved **Minimax** preset (`MiniMax-M3`,
  `https://api.minimaxi.com/anthropic`). The saved **current** provider
  (火山方舟 / Volcengine Ark, `glm-5.3-flash`) is unusable on this machine --
  every call returns `400 InvalidSubscription` (the account AgentPlan
  subscription has expired). DeepSeek returns `402 Insufficient Balance` and
  GLM returns `429 余额不足`; Minimax is the only saved provider that answers.
- `llm_match_samples=1`, `--num-workers 1`.
- The main runs completed without the EasyOCR/torch native crash (the crash
  did hit the control run -- see below).

### Full-pipeline result

Sequential produced 6 rows, batched produced 9 rows; 4 rows joined by
`(paper_id, figure_id, panel_id)`. Of the 4 joined panels, 2 kept the same
species and 2 changed:

| panel_id | sequential species | batched species |
|----------|--------------------|-----------------|
| 6 | Stylocapsa oblongula | Stylocapsa oblongula |
| 14 | Eucyrtidiellum unumaense dentatum | Angulobracchia biordinalis |
| 15 | Eucyrtidiellum unumaense dentatum | Eucyrtidiellum unumaense dentatum |
| 21 | Napora boneti | Eucyrtidiellum unumaense |

`panels=4 label_agreement=1.00 species_agreement=0.50 species_delta=-0.50`
-> **FAIL**.

### Controlled Stage-4 result

The full-pipeline diff is confounded: the two runs produced **different panel
sets** (6 vs 9 rows, different bboxes for the same `panel_id`), because the
pipeline LLM stages re-decide the panel set on every run. To isolate the
batching variable, the probe `--mode stage4` loads one reference run, rebuilds
the pre-Stage-4 inputs (panel crops + caption pairs) and runs the real Stage-4
loop twice with the real backend -- the only variable is
`llm_match_batch_size`.

`panels=6 label_agreement=1.00 species_agreement=0.17 species_delta=-0.83`
-> **FAIL**.

The batched prompt produced caption-matching binomials (e.g. `Stylocapsa
oblongula KOCHER`) while the sequential prompt produced genus-only guesses
(e.g. `Actinomma sp.`) that the pipeline genus-attestation gate then rejected
(so the sequential rows kept `species=None`). The two prompt shapes therefore
elicit materially different verdicts on the same panels.

### Control: batch=1 vs batch=1

A repeat `batch=1` run (same flags, fresh work dir) joined only 3 panels with
the first run and agreed on 2 of them:

`panels=3 label_agreement=1.00 species_agreement=0.67 species_delta=-0.33`
-> **FAIL**.

This is the pipeline non-determinism baseline: even the *same* configuration
run twice disagrees on ~1/3 of the joined panels. The full-pipeline
batch-vs-sequential number (0.50) is therefore inside the noise band and does
not by itself isolate the batching effect; the controlled Stage-4 number
(0.17) is the cleaner signal, and it also fails.

## Limitations

1. **Single paper.** `beccaro2006` only. The parent brief allows documenting
   the single-paper result; extending to `danelian2006` / `feng2007` was not
   done because the gate already fails on the first paper and the runs are
   ~3 min + real API tokens each.
2. **Pipeline non-determinism.** The pipeline LLM stages re-decide the panel
   set on every run (control batch=1 vs batch=1 = 0.67), so a whole-pipeline
   batch-vs-sequential diff is not a clean isolation of the batching
   variable. The controlled `--mode stage4` result is the cleaner signal.
3. **Provider substitution.** The saved current provider is expired; the
   measurement used the saved Minimax preset. A different model may give
   different agreement numbers.
4. **Small joined set.** 3-6 joined panels is a small sample; the verdict is
   directional, not statistically strong.
5. **Native crash.** The repeat `batch=1` control run hit the pre-existing
   EasyOCR/torch native crash (`exit=3221225477`, ACCESS_VIOLATION) twice and
   only completed on the third worker attempt.

## Probe usage

```
# production path (real OCR + real LLM backend)
python scripts/ops/batch_accuracy_probe.py --papers beccaro2006 --llm-profile Minimax

# controlled Stage-4 comparison on a fixed panel set
python scripts/ops/batch_accuracy_probe.py --mode stage4 \
    --reference-work-dir <work_dir> --papers beccaro2006 --llm-profile Minimax

# deterministic mock backend (no network / OCR)
python scripts/ops/batch_accuracy_probe.py --mode mock
```

`--mode mock` is the deterministic fallback: a fake backend returns fixed
per-panel JSON derived from the panel image bytes, so the batch-vs-sequential
plumbing is exercised without any network or OCR. It passes
(`panels=7 label_agreement=1.00 species_agreement=1.00 species_delta=+0.00`),
which confirms the batch path maps results back to the correct images.

## Fix round 1 -- outbound policy enforced in the batch path

**Finding (task review):** AnthropicCompatBackend.infer_panels bypassed
_apply_outbound_policy. Under the default api_redacted policy, sequential
infer_panel sends a 200-char-truncated prompt (caption dropped) and a
thumbnailed image, while the batch path sent the full prompt (including the
caption-derived candidate list) and full-resolution images -- a privacy
regression against the documented api_redacted posture.

**Fix (commit fix(llm): enforce outbound policy in infer_panels):**

- infer_panels now returns one _make_error_result(RuntimeError("batch mode
  requires data_outbound_policy=api_full")) per image when
  data_outbound_policy == "api_redacted". match_panels_batch sees the
  fallback and calls per-panel match_panel, which applies the policy
  correctly. The local_only short-circuit is unchanged.
- Test added: test_infer_panels_redacted_returns_fallback_and_batch_falls_back
  asserts the redacted backend returns fallback results, makes **no** API call,
  and that match_panels_batch then calls match_panel once per image.

**Consequence for this report:** batch mode is only available under
data_outbound_policy=api_full. The measured FAIL above was taken with the CLI
default api_redacted (the batch path ran with the full prompt/images); it is
therefore **not** a reason to enable batch mode under api_redacted -- under
that policy the batch path is now disabled and every panel falls back to the
sequential path. The accuracy question is only meaningful under api_full.
