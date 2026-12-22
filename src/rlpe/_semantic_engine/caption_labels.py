from __future__ import annotations

from . import _compat


def _regex_expand_label_list(s: str) -> list[str]:
    """Expand "1-3" → ["1","2","3"]; "1, 3" → ["1","3"]; "13, 16" → ["13","16"];
    "12-14b" → ["12","13","14b"] (trailing letter applies only to the last
    label of the range — bandini/pouille papers use "figs 12-14b" for a
    single sub-figure that spans the plate, not "figs 12b, 13b, 14b").

    The pre-existing ``_expand_label_range`` (defined later in this file) only
    handles ``A-D`` and ``1-5`` ranges, not comma-separated lists. We need a
    version that handles both for caption parsing.
    """
    out: list[str] = []
    for chunk in _compat.re.split(r"[,;]", s):
        chunk = chunk.strip().strip(".").strip()
        if not chunk:
            continue
        # Range with optional letter suffix on the upper bound:
        # "1-3" or "12-14b" — the suffix applies only to the last label.
        # audit 2026-07-31: also "1a-b" — the lower bound carries the
        # number+suffix and the upper bound is a BARE letter that
        # inherits the number ("1a-b" → ["1a","1b"]).
        m_letter = _compat.re.match(r"(\d+)([a-z])\s*[–\-—]\s*([a-z])$", chunk)
        if m_letter:
            lo_num, lo_suf, hi_suf = m_letter.groups()
            if ord(hi_suf) >= ord(lo_suf):
                out.extend(f"{lo_num}{chr(c)}" for c in range(ord(lo_suf), ord(hi_suf) + 1))
            else:
                out.extend(f"{lo_num}{chr(c)}" for c in range(ord(hi_suf), ord(lo_suf) + 1))
            continue
        m = _compat.re.match(r"(\d+)([a-z]?)\s*[–\-—]\s*(\d+)([a-z]?)$", chunk)
        if m:
            try:
                lo, hi = int(m.group(1)), int(m.group(3))
                suffix = m.group(4)
                # Track which endpoint the user actually attached the
                # suffix to in the original string — by value, not by
                # the post-swap ``hi``. The user's "5-3b" means
                # ``3b``; the suffix belongs to the value 3, not the
                # numerically-largest label of the expanded range.
                # (audit 2026-07-31: group(2) is the LOWER bound's
                # letter suffix — "1a-b" is handled by m_letter above;
                # a lower-bound suffix here without an upper suffix is
                # an unusual shape, fall back to raw chunk.)
                if m.group(2) and not suffix:
                    out.append(chunk)
                    continue
                suffix_on_lo = bool(suffix) and lo > hi
                if lo > hi:
                    lo, hi = hi, lo
                # Phase 55 audit HIGH-5 fix: the previous code appended
                # str(hi)+suffix unconditionally AND, for reversed ranges,
                # also replaced expanded[0] with lo+suffix. This produced
                # "5-3b" → ['3b','4','5b'] (suffix appeared TWICE).
                # The fix: attach the suffix to exactly ONE endpoint.
                expanded = [str(x) for x in range(lo, hi + 1)]
                if suffix:
                    if suffix_on_lo:
                        # Suffix on original lo (smaller value after swap).
                        # Replace the first element.
                        expanded = [str(lo) + suffix] + expanded[1:]
                    else:
                        # Suffix on original hi (larger value).
                        # Replace the last element.
                        expanded = expanded[:-1] + [str(hi) + suffix]
                out.extend(expanded)
            except Exception:
                out.append(chunk)
        else:
            # Single number, possibly with a letter suffix ("5a", "14b").
            m2 = _compat.re.match(r"(\d+)([a-z]?)$", chunk)
            if m2:
                out.append(m2.group(1) + m2.group(2))
            else:
                out.append(chunk)
    seen: set[str] = set()
    result: list[str] = []
    for x in out:
        if x and x not in seen:
            seen.add(x)
            result.append(x)
    return result


def _expand_letter_labels(s: str) -> list[str]:
    """Expand "(D-G)" -> ["D","E","F","G"]; "(B, C)" -> ["B","C"].
    Uppercase primary; lowercase accepted and preserved. A two-letter
    dash form is a RANGE and expands alphabetically ("D-G" -> D..G),
    mirroring the numeric "1-3" semantics."""
    out: list[str] = []
    chunks = [c.strip() for c in _compat.re.split(r"[,–—-]", s)]
    if len(chunks) == 2 and all(len(c) == 1 and c.isalpha() for c in chunks):
        lo, hi = chunks
        lo_o, hi_o = ord(lo), ord(hi)
        if lo_o <= hi_o:
            out.extend(chr(c) for c in range(lo_o, hi_o + 1))
        else:
            out.extend(chr(c) for c in range(hi_o, lo_o + 1))
        return out
    for c in chunks:
        if len(c) == 1 and c.isalpha():
            out.append(c)
    return out
