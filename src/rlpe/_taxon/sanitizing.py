"""Sanitizing helpers for ``rlpe.taxon``."""

from __future__ import annotations

from typing import NamedTuple

from . import _compat


def normalize_open_nomenclature_spacing(value: str) -> str:
    """Insert the missing space after sp./spp./cf./aff. markers."""
    if not value or "." not in value:
        return value
    out = _compat._OPEN_NOM_SPACING_RE.sub(r"\1. ", value)
    return _compat.re.sub(r"\s+", " ", out).strip()


class SpeciesSanitizeResult(NamedTuple):
    species: str | None
    action: str  # "keep" | "flag" | "drop"
    reason: str | None


def sanitize_species_value(
    value: str | None, caption: str | None = None
) -> _compat.SpeciesSanitizeResult:
    """Last-line species gate: returns (species, action, reason).

    action "drop"  -> value is not a taxon; caller should null the
                      species (and let normal empty-row handling apply).
    action "flag"  -> value is suspect but possibly legitimate; caller
                      should keep it and mark needs_review with reason.
    action "keep"  -> value survives (possibly whitespace-normalised,
                      or genus-reattached from verbatim caption
                      evidence).
    """
    if value is None:
        return _compat.SpeciesSanitizeResult(None, "keep", None)
    s = _compat.re.sub(r"\s+", " ", str(value).strip())
    if not s:
        return _compat.SpeciesSanitizeResult(None, "keep", None)
    # 2026-12-20 live-test fix: normalize missing space after open-
    # nomenclature markers ("sp. cf.Y." -> "sp. cf. Y.") without dropping
    # information.
    s = _compat.normalize_open_nomenclature_spacing(s)

    lowered = s.lower()
    if _compat._VERDICT_ECHO_RE.search(s) or lowered in (
        "no indication",
        "none",
        "null",
        "n/a",
        "na",
    ):
        return _compat.SpeciesSanitizeResult(None, "drop", "verdict_echo")
    if _compat._NON_LATIN_SCRIPT_RE.search(s):
        # homoglyph OCR inside real names is repairable — flag, don't drop
        return _compat.SpeciesSanitizeResult(s, "flag", "non_latin_script")
    tokens = s.split()
    if any(
        t.lower().strip(".,;:()") in _compat._WATERMARK_TOKENS for t in tokens
    ) or _compat._URLISH_RE.search(s):
        return _compat.SpeciesSanitizeResult(None, "drop", "watermark_token")
    # 2026-12-20 live-test fix (Ito 2021 / Zhang 2021): descriptive phrases,
    # lithology / figure-furniture words and prose fragments are not species
    # names. Drop them so the row keeps its panel but carries species=None.
    _non_taxon = _compat.non_taxon_reason(s)
    if _non_taxon:
        return _compat.SpeciesSanitizeResult(None, "drop", _non_taxon)
    if not any(ch.isalpha() for ch in s) or _compat._PURE_NUMBER_RE.match(s):
        return _compat.SpeciesSanitizeResult(None, "drop", "not_a_name")

    # "All rights (reserved)" and friends.
    if lowered.rstrip(".") in ("all rights", "all rights reserved", "rights reserved"):
        return _compat.SpeciesSanitizeResult(None, "drop", "watermark_token")

    first_l = tokens[0].lower().rstrip(".,;:?!")
    last_l = tokens[-1].lower().rstrip(".,;:()")

    if len(tokens) == 1:
        tok = tokens[0]
        if tok in _compat.HIGHER_RANK_NAMES or first_l.rstrip("?") in _compat.HIGHER_RANK_NAMES:
            return _compat.SpeciesSanitizeResult(None, "drop", "higher_rank_name")
        if _compat._HIGHER_RANK_SUFFIX_RE.match(tok):
            return _compat.SpeciesSanitizeResult(None, "drop", "higher_rank_suffix")
        if _compat.re.match(r"^[A-Z][a-z]{2,}aria$", tok):
            # order-name shape; a genuine -aria genus is conceivable — flag
            return _compat.SpeciesSanitizeResult(s, "flag", "suspect_higher_rank_name")
        if _compat._UNIT_SHAPE_RE.match(tok):
            return _compat.SpeciesSanitizeResult(None, "drop", "measure_unit")
        if first_l in _compat._TABLE_HEADER_VOCAB:
            return _compat.SpeciesSanitizeResult(None, "drop", "table_header_token")
        bare = tok.lower().strip(".,;:()?")
        if len(bare) <= 3:
            return _compat.SpeciesSanitizeResult(s, "flag", "short_species_token")
        if tok.isupper():
            return _compat.SpeciesSanitizeResult(s, "flag", "all_caps_token")

    # Prose fragments: article-initial or trailing-preposition.
    # A single-letter first token is an abbreviated genus ("L.
    # pylomaticus"), not the French article.
    if first_l in _compat._ARTICLE_INITIALS and len(first_l.rstrip(".")) >= 2:
        return _compat.SpeciesSanitizeResult(None, "drop", "prose_article_initial")
    # "Cannartus sp. Y": a single-letter form label after an open-nom
    # marker is not a trailing conjunction.
    _prev_l = tokens[-2].lower().rstrip(".,;:()") if len(tokens) >= 2 else ""
    _last_bare = last_l.rstrip(".")
    if len(tokens) >= 2 and last_l in _compat._TRAILING_PREPOSITIONS and len(_last_bare) >= 2:
        return _compat.SpeciesSanitizeResult(None, "drop", "truncated_prose")
    if len(tokens) >= 2 and len(_last_bare) == 1 and _prev_l in _compat._FORM_LABEL_PRECEDERS:
        return _compat.SpeciesSanitizeResult(s, "keep", None)
    if len(tokens) >= 2 and last_l in _compat._TRAILING_PREPOSITIONS:
        return _compat.SpeciesSanitizeResult(None, "drop", "truncated_prose")

    # Open-nomenclature-leading values carry no genus but are legitimate
    # citation fragments — flag for review, never silently drop.
    # Exception: an abbreviated genus followed by an epithet-shaped word
    # ("L. pylomaticus") is a valid citation form — keep as-is.
    if (
        len(first_l.rstrip(".")) == 1
        and len(tokens) >= 2
        and _compat.re.fullmatch(r"[a-z][a-z\-]{3,}", tokens[1].rstrip(".,;:?").lower())
    ):
        return _compat.SpeciesSanitizeResult(s, "keep", None)
    if first_l.rstrip(".") in _compat._OPEN_NOM_INITIALS:
        return _compat.SpeciesSanitizeResult(s, "flag", "open_nomenclature_no_genus")
    # "L. sp" — abbreviated genus followed by an open-nom token: no
    # recoverable binomial, flag.  (Dot test uses the RAW token —
    # first_l was already stripped.)
    if len(first_l) == 1 and "." in tokens[0]:
        return _compat.SpeciesSanitizeResult(s, "flag", "open_nomenclature_no_genus")

    # Bare epithet (lowercase first token): a lone Latin-looking word is
    # recoverable from the caption (flag); a multi-word lowercase phrase
    # is descriptive prose and carries no recoverable taxon (drop).
    # Reattachment happens on verbatim caption evidence only.
    # 2026-10-23 (P3): when the caption contains SEVERAL distinct
    # genera directly followed by this epithet, reattachment would be
    # a guess — flag instead of picking the first match.
    if tokens[0][:1].islower() and not tokens[0][:1].isdigit():
        first_tok = tokens[0].rstrip(".,;:?")
        reattached = None
        if caption and first_tok.isalpha():
            genera: list[str] = []
            for m in _compat.re.finditer(
                r"\b([A-Z][a-z]{2,})\s+" + _compat.re.escape(first_tok) + r"\b", caption
            ):
                if m.group(1) not in genera:
                    genera.append(m.group(1))
            if len(genera) == 1:
                reattached = f"{genera[0]} {s}" if len(tokens) > 1 else f"{genera[0]} {first_tok}"
            elif len(genera) > 1:
                return _compat.SpeciesSanitizeResult(s, "flag", "reattachment_ambiguous")
        if reattached:
            return _compat.SpeciesSanitizeResult(reattached, "keep", None)
        if len(tokens) == 1 and _compat.re.fullmatch(r"[a-z][a-z\-]{3,}", first_tok):
            return _compat.SpeciesSanitizeResult(s, "flag", "bare_latin_epithet")
        return _compat.SpeciesSanitizeResult(None, "drop", "bare_epithet")

    return _compat.SpeciesSanitizeResult(s, "keep", None)


# 2026-09-28 (F3 / P0 traceability): 旁路 species writer 统一兜底接口。
#
# Stage 4.5 vision / multi-plate enrich / no-panel fallback / neural-matcher /
# _apply_review_corrections 这 5 条历史旁路 writer 各自写 species 时只过
# ``_is_valid_species`` + ``_gate_species_candidate``,不调 sanitize。
# ``_finalize_rows`` 兜底发生在它们之后,但 sanitize 看到的是被覆写过的值,
# 看不到原始 token 的 caption 证据,且 vision 路径不标来源导致下游
# 无法区分视觉/文本误识。
#
# 统一接入契约:
#   1. 在 writer 写完 species 立即调本函数
#   2. drop/flag 后果与 _finalize_rows 一致: drop -> species=None,
#      flag -> needs_review=True + 追加 review_reason, keep -> 原值不变
#   3. 当 caller 传 source="vision" 且 sanitize 返回 keep 时,追加
#      review_reason "vision_read_from_image" —— 这是来源标签,
#      不是字符串黑名单(类==来源,不是类=="某个 genus")。
#   4. caption 取 caption_text 优先,缺则 caption_snippet,与 LLM-first 路径同。
#
# 反过拟合保证: 本函数不引入新规则;所有判定仍走 sanitize_species_value。
# 任何 patch 须保持 tests/test_species_sanitizer_2026_09_26.py 16-positive 全 keep。
def sanitize_species_for_writer(
    row: dict,
    *,
    caption: str | None = None,
    source: str | None = None,
) -> dict:
    """在旁路 writer 写完 species 后调用,返回 row 本身以便链式写法。

    Parameters
    ----------
    row : dict
        已写完 species 的 row dict(in-place 修改 + 返回)
    caption : str | None
        备选 caption;若 None 则从 row.get("caption_text") 或 caption_snippet 取
    source : str | None
        "vision" 时 keep 仍追加 "vision_read_from_image" review_reason
    """
    sp_raw = row.get("species")
    if not sp_raw:
        return row
    cap = caption or row.get("caption_text") or row.get("caption_snippet") or ""
    _san = _compat.sanitize_species_value(str(sp_raw), caption=cap)
    md = row.setdefault("metadata", {})
    if _san.action == "drop":
        md["species_dropped_reason"] = _san.reason
        row["species"] = None
        return row
    # flag 或 keep 任一情形都走这条: reasons 列表复用同一 list 引用,
    # append 后 list 已更新(无需再赋回 md["review_reasons"],BugH3)。
    reasons = list(md.get("review_reasons") or [])
    if _san.action == "flag":
        md.setdefault("needs_review", True)
        if _san.reason not in reasons:
            reasons.append(_san.reason)
    elif _san.action == "keep":
        # BugH2 fix (2026-09-28): keep + vision 不应改 needs_review,
        # 否则反过拟合契约破坏 (16 positive 走 vision 路径会被误标 True)。
        # 仅追加来源标签,下游按 reason 列表判来源即可。
        # 2026-10-23 (P3): 记录重附着溯源 —— sanitize 改写了 species
        # (如裸种加词从 caption 证据重挂属名) 时,下游应能看到这一事实,
        # 而不是把重建出来的名字当成原文提取结果。
        row["species"] = _san.species
        if str(sp_raw).strip() != str(_san.species).strip():
            md["species_reattached_from_caption"] = True
    # BugH4 fix (2026-09-28): 仅当我们实际修改 reasons 时才写回,
    # 否则会把 keep() 路径的 review_reasons 清空 (原 metadata 可能已有 reasons)。
    if source == "vision":
        if "vision_read_from_image" not in reasons:
            reasons.append("vision_read_from_image")
        md["review_reasons"] = reasons
    elif _san.action == "flag" and _san.reason in reasons:
        md["review_reasons"] = reasons
    return row
