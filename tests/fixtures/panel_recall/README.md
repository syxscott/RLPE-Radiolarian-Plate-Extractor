# Panel recall fixtures (synthetic only)

No real paper images or gold data are shipped here.

All panel-recall test images are generated at test time with NumPy/OpenCV
(4-circle 2x2 connected grid, 520x520 px) inside `tmp_path`, so no binary
fixtures are committed. `synthetic_expectations.json` is a hand-written
synthetic example for the `--expectations` fixture mode of
`scripts/eval_panel_recall.py`; every value is fabricated for testing and
clearly marked `"synthetic": true`.

Run the unit tests with:

```
pytest tests/test_research_b_panel_recall.py -q
```

Run the gate on a real run directory:

```
python scripts/eval_panel_recall.py --run-dir work/<run>/output --min-recall 0.8
```
