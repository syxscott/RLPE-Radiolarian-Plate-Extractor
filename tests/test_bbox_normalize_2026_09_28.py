"""2026-09-28 (F4 / stage 3): LLM bbox normalization anti-overfit tests.

Contract:
  - normalize_bbox is pure geometry (4 numeric swaps + sign recovery)
  - No string rules, no frequency filters, no corpus-specific cases
  - Every test below uses a synthetic input; no paper id, no figure id,
    no species string
  - The 7-row behavior matrix mirrors the comments in
    src/rlpe/pipeline.py normalize_bbox
"""

import pytest

from rlpe.pipeline import normalize_bbox


# 1. already ordered: pass-through
@pytest.mark.parametrize(
    "inp,expected",
    [
        ([5, 10, 15, 20], [5, 10, 15, 20]),
        ([0, 0, 100, 50], [0, 0, 100, 50]),
        ([5, 5, 5, 5], [5, 5, 5, 5]),  # degenerate — kept as-is
        ([-3, -4, 100, 50], [-3, -4, 100, 50]),  # negative origin OK
    ],
)
def test_already_ordered_unchanged(inp, expected):
    assert normalize_bbox(inp) == expected, f"inp={inp}"


# 2. swap on x and y
@pytest.mark.parametrize(
    "inp,expected",
    [
        ([15, 20, 5, 10], [5, 10, 15, 20]),
        ([10, 20, 5, 15], [5, 15, 10, 20]),
        ([20, 10, 5, 30], [5, 10, 20, 30]),
    ],
)
def test_swap_inverts_to_canonical(inp, expected):
    assert normalize_bbox(inp) == expected, f"inp={inp}"


# 3. (x, y, w, h) with negative w and h: recover as (x, y, x+|w|, y+|h|)
def test_xywh_with_negative_wh_recovered():
    # bbox = [x=10, y=20, w=-15, h=-25]
    out = normalize_bbox([10, 20, -15, -25])
    # After recovery: [10, 20, 10+15, 20+25] = [10, 20, 25, 45]
    assert out == [10, 20, 25, 45], f"got {out}"


# 4. None / wrong length / non-numeric: return None
@pytest.mark.parametrize(
    "inp",
    [
        None,
        [],
        [1, 2, 3],
        [1, 2, 3, 4, 5],
        "not a bbox",
        [1, 2, "x", 4],
        [None, None, None, None],
    ],
)
def test_invalid_input_returns_none(inp):
    assert normalize_bbox(inp) is None, f"inp={inp!r}"


# 5. tuple input also accepted
def test_tuple_input():
    assert normalize_bbox((15, 20, 5, 10)) == [5, 10, 15, 20]


# 6. mixed float coerced to int
def test_float_input_rounded_to_int():
    out = normalize_bbox([1.6, 2.4, 7.5, 9.9])
    assert out == [2, 2, 8, 10], f"got {out}"
    assert all(isinstance(v, int) for v in out)


# 7. swap + (x,y,w,h) recovery combination
def test_swap_then_recovery_path():
    # negative coords + wrong order. The (x2<0 and y2<0) trigger fires
    # BEFORE swap, so it takes the negative coordinates as a (x,y,w,h)
    # box. After recovery we then swap if needed.
    out = normalize_bbox([10, 20, -15, -5])
    # both x2 and y2 negative => recovery => [10, 20, 25, 25] (10+15, 20+5)
    assert out == [10, 20, 25, 25], f"got {out}"


# 8. invariant: normalized bbox always has x2 >= x1 and y2 >= y1
@pytest.mark.parametrize(
    "inp",
    [
        [0, 0, 0, 0],
        [10, 10, 10, 10],
        [100, 50, 1, 2],
        [-100, -100, 100, 100],
        [50, 100, 100, 50],
        [7, 9, 1, 3],
    ],
)
def test_invariant_x2_ge_x1_and_y2_ge_y1(inp):
    out = normalize_bbox(inp)
    assert out is not None
    x1, y1, x2, y2 = out
    assert x2 >= x1, f"inp={inp} out={out}"
    assert y2 >= y1, f"inp={inp} out={out}"


# 9. invariant: area never shrinks (recovery may grow but swap is neutral)
def test_invariant_area_preserved_or_grown_by_recovery():
    # Already-ordered, no recovery needed: area unchanged
    out = normalize_bbox([10, 20, 50, 80])
    assert out is not None
    x1, y1, x2, y2 = out
    assert (x2 - x1) * (y2 - y1) == (50 - 10) * (80 - 20)
