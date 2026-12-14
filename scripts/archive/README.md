# Archived scripts — historical, not runnable as-is

2026-12-14 (audit scripts P2-8). Every script here has a **frozen, versioned
input that no longer exists in a normal checkout**: they each read one specific
`work/combined_*_v1x_FINAL*.jsonl` artifact and write another fixed name next to
it. They have no caller in the repository (verified by grep: only `CHANGELOG.md`
and `docs/` mention them), so re-running one of them overwrites a name some other
archived script also writes.

| script | input it expects |
| --- | --- |
| `refresh_all_predictions.py` | `combined_9_v16_FINAL` -> `combined_9_v17_FINAL` |
| `refresh_baum_predictions.py` | v17 corpus, Baumgartner plates |
| `refresh_pouille_predictions.py` | v17 corpus, Pouille plates |
| `rebuild_bragin_predictions.py` | v17 corpus, Bragin plates |
| `resegment_with_k_close7.py` | `combined_7_v6` -> `combined_7_v7` |

They are kept for provenance: they document how a given release was produced.
If a historical result genuinely needs reproducing, restore the matching corpus
artifact first — do not point them at current data.

`reassign_panel_id_v18.py` deliberately stayed in `scripts/`: `src/rlpe/`
references it, so it is not a dead file.
