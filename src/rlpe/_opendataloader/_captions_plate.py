"""Private implementation helpers moved out of the public module."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .captions import Any


def _looks_like_plate_caption(content: str) -> bool:
    """Distinguish specimen-plate captions from charts/maps called ``Fig. N``."""
    text = str(content or "")
    low = text.lower()
    if "facing page" in low:
        return True
    clauses = re.findall(
        r"\b\d{1,3}[a-z]?(?:\s*[,–—-]\s*\d{1,3}[a-z]?)*\s*[,.]\s*[A-Z]",
        text,
    )
    if len(clauses) >= 2:
        return True
    return bool(re.search(r"\b(?:radiolarians?|conodonts?|specimens?)\b", low)) and bool(
        re.search(r"\bscale bar\b", low)
    )


_CAPTION_START_RE = re.compile(
    r"^\s*(?:Explanation\s+of\s+)?(?:Plate|Fig(?:ure)?s?\.?|図版|図|图版|图)\s*\.?\s*[IVX\d]",
    re.IGNORECASE,
)
_CAPTION_CONTINUATION_RE = re.compile(r"^\s*(?:=|\\d{1,3}[a-z]?\s*[,.:])")


def _collect_split_caption_text(
    kids: list[dict[str, Any]],
    start_idx: int,
    same_page: int,
    max_items: int = 20,
) -> str:
    """Collect list items and continuation paragraphs from a split caption."""
    parts: list[str] = []
    for j in range(start_idx + 1, len(kids)):
        sib = kids[j]
        if not isinstance(sib, dict):
            continue
        sib_type = sib.get("type", "")
        if sib_type in ("heading", "image", "table"):
            break
        if int(sib.get("page number", 0) or 0) != same_page:
            break
        if sib_type == "list":
            for item in sib.get("list items", []) or []:
                if not isinstance(item, dict):
                    continue
                text = (item.get("content") or "").strip()
                if not text:
                    continue
                if _CAPTION_START_RE.match(text):
                    return "\n\n".join(parts)
                parts.append(text)
        elif sib_type in ("paragraph", "caption"):
            text = (sib.get("content") or "").strip()
            if not text:
                continue
            if _CAPTION_START_RE.match(text):
                break
            if not _CAPTION_CONTINUATION_RE.match(text):
                break
            parts.append(text)
        if len(parts) >= max_items:
            break
    return "\n\n".join(parts)


def _find_plate_captions(
    kids: list[dict[str, Any]],
    caption_window: int = 5,
    cross_page: bool = True,
) -> list[dict[str, Any]]:
    """Return elements whose text starts with ``Plate N`` /
    ``Explanation of Plate N``.

    OpenDataLoader surfaces plate captions as one of:
      * ``type=caption`` (with a ``content`` field) — already complete text
      * ``type=paragraph`` — Bandini-style: full caption with species list
      * ``type=heading`` — Hollis-style: bare ``Plate N`` followed by a
        description paragraph and a list of species on the same page
    For heading-type matches we expand the content by appending the next
    few siblings (paragraph + list) so the downstream caption parser sees
    the actual species list, not just ``Plate 1``.

    When no real "Plate N" / "Explanation of Plate N" caption is found
    for a given plate (e.g. Pouille 2014, where the species live in the
    systematic paleontology descriptions), we fall back to **reconstructing**
    a caption by harvesting every "Pl. N, fig. M (Species)" mention from
    the body text. This synthesises a caption shaped like:
        "Plate 1. (Reconstructed from systematic descriptions)
         Syntagentactinia biocculosa ... (Pl. 1, figs 5–7)
         Syntagentactinia? angulata n. sp. ... (Pl. 1, figs 12–14b) ..."
    so the downstream caption parser has *something* to match against.

    Returns a list of dicts with keys:
      - ``plate_number`` (int)
      - ``page_number``  (int, 1-indexed; the earliest body page where
                         the plate was referenced)
      - ``content``      (str, full text)
      - ``element``      (original dict, in case the caller needs more)
    Sorted by (plate_number, page_number).
    """
    from .captions import compat

    found: list[dict[str, Any]] = []
    # Plate-kind captions only — used by the reconstruction pass to
    # compute the cap (so body "(Pl. N, fig. M)" mentions don't get
    # misread as plates of *this* paper) and to dedup reconstructed
    # entries against real ones. Fig-kind captions are NOT in this
    # set: a paper that uses "Fig. 1..6" for chart figures and
    # "Plate 1..3" for micrograph plates (e.g. Pouille 2014) must
    # still let the reconstruction pass synthesise Plate 1, 2 even
    # though Fig 1, 2 are real captions of charts.
    seen_plates: set[int] = set()
    # Per-kind dedup — keeps "Plate 1" and "Fig. 1" as separate
    # captions when a paper uses both numbering conventions.
    seen_plates_with_kind: set[tuple[int, str]] = set()
    # Some papers (Bandini 2011 plates 7-9, where OD parks the
    # "Plate N" header inside PDF-UA tagged ``list`` elements and
    # the top-level list element has empty content with the caption
    # text living in ``list_items[i].content``) bury the caption
    # header inside ``list`` elements. Re-surface those list-items
    # that match ``_PLATE_CAPTION_RE`` as synthetic paragraph
    # siblings so the regex below can match them. This restores
    # routing for the buried plates; without it, leftover images
    # on those pages get stamped with bogus ``od_fig_*`` IDs and
    # the strict ``match_panel(figure_id)`` matcher rejects them.
    #
    # When the entire list contains a single list_item matching
    # ``_PLATE_CAPTION_RE`` (the bandini pattern: one "Plate N ..."
    # list_item with no other content), we DROP the original list
    # element to avoid duplicating its text in the synthetic
    # paragraph expansion. Lists with mixed content (one Plate
    # header + other body text) are preserved as siblings so the
    # caption parser can still pick up the body text.
    expanded_kids: list[dict[str, Any]] = []
    for _kid in kids:
        if isinstance(_kid, dict) and _kid.get("type") == "list":
            _list_page = _kid.get("page number", 0)
            _list_items = _kid.get("list items") or []
            _plate_match_count = 0
            for _li in _list_items:
                if not isinstance(_li, dict):
                    continue
                _txt = (_li.get("content") or "").strip()
                # Phase 27: also recognise JA plate markers here so JA
                # papers whose list_items hold 図版 N headers get the
                # same synthetic-paragraph expansion as English papers.
                # Phase 30: extend to ZH (``图版`` / ``圖版``) so Mainland
                # China + Taiwan papers get the same treatment.
                _is_fig_item = bool(
                    _txt
                    and compat._FIG_CAPTION_RE.match(_txt)
                    and compat._looks_like_fig_caption(_txt)
                )
                if compat._is_plate_list_item(_txt) or _is_fig_item:
                    expanded_kids.append(
                        {
                            "type": "paragraph",
                            "page number": _list_page,
                            "content": compat._normalize_od_caption_text(_txt),
                        }
                    )
                    _plate_match_count += 1
            # Drop the original list ONLY when it has exactly one
            # list_item AND that one is the Plate N header (would
            # otherwise duplicate the synthetic paragraph's text).
            # Otherwise keep the list as a sibling.
            if len(_list_items) == 1 and _plate_match_count == 1:
                continue
        expanded_kids.append(_kid)
    for idx, kid in enumerate(expanded_kids):
        if not isinstance(kid, dict):
            continue
        etype = kid.get("type", "")
        if etype not in ("paragraph", "caption", "heading"):
            continue
        content = (kid.get("content") or "").strip()
        if not content:
            continue
        # F2 (audit 2026-09-06): font-shift decode. JGSJ-cluster papers
        # emit caption text through fonts whose ToUnicode CMap is a
        # constant ASCII shift — Soeka_2019 stores "Plate" as "3ODWH"
        # (+0x1D) and "Figs" as ")LJV". If the raw content matches no
        # caption pattern, try constant-shift decodes; a decode that
        # hits a caption pattern AND is ≥90% letters/space wins.
        decoded = compat._try_decode_font_shift(content)
        if decoded:
            content = decoded
            kid["font_shift_decoded"] = True
        # Try Plate N first (preferred — radiolarian-plate papers use this
        # convention). Fall back to Fig. N for review/synthesis papers
        # that use "Fig. 1..6" numbering instead (Wever 2006 et al.).
        # Phase 27: also try Japanese 図版 (plate) and 図 (figure)
        # markers so JA papers like Takahashi 2004 / Uchino 2005 produce
        # real captions instead of the empty "Auto-generated figure"
        # stub. Each kind is tracked separately so a paper that uses
        # multiple conventions (e.g. Plate 1..3 + Fig. 1..6 + 図1..3)
        # keeps all sets of captions rather than collapsing them on
        # the same int.
        m, kind = compat._match_caption_kind(content)
        if not m:
            continue
        # Fig-kind matches need an extra content-quality check: the
        # regex also matches body-text paragraphs that happen to start
        # with "Fig. N" (e.g. "Fig. 14 continued c", "Fig. 26", or a
        # species description starting with "Fig. N Archaeodictyomitra
        # montisserei(SQUINABOL) Pl. 8"). The same quality gate
        # applies to JA fig-kind matches. Reject:
        #   1. too-short matches (< 25 chars) — almost always a list
        #      reference or a continuation marker, not a real caption.
        #   2. body-text species descriptions: any "(UPPERCASE_WORD)"
        #      author citation within the first 200 chars is a strong
        #      signal this is a species list, not a figure caption.
        if kind == "fig" and not compat._looks_like_fig_caption(content):
            continue
        # 2026-10-25 (round-6 P1): reject journal running headers/footers
        # BEFORE the dedup insert below. The check previously ran only
        # at the very end of this function, so a page header like
        # "Plate 4 ... Vol. 54 No. 12 2020" (afanasieva2020c shape,
        # which precedes the real caption in document order) claimed
        # the plate number first — the REAL caption was then skipped as
        # a duplicate, the reconstruction pass and the journal binder
        # also skipped the plate (``plate in seen_plates``), and the
        # header entry itself was dropped at the end: the plate ended
        # up with NO caption at all, silently.
        if compat._is_running_header_footer(content):
            continue
        plate_number = compat._plate_number_from_match(m)
        # 2026-10-25 (round-7 P3): 0 means "no parseable number" (an
        # unmapped Roman garble like "VX" now that the pattern is
        # generalised) — never a real plate; emit nothing rather than a
        # plate-0 caption.
        if plate_number == 0:
            continue
        dedup_key = (plate_number, kind or "plate")
        if dedup_key in seen_plates_with_kind:
            continue
        if kind == "plate":
            seen_plates.add(plate_number)
        seen_plates_with_kind.add(dedup_key)
        page = int(kid.get("page number", 0) or 0)
        # For heading/paragraph/caption-type matches, expand by appending
        # following content on the same page. feng2007 has the
        # "Explanation of Plate 1" header + first species clause as a
        # ``paragraph`` element, then a ``list`` element with the remaining
        # species clauses (the list is a separate OD element because the
        # species panel-list is rendered as a bulleted list in the PDF).
        # Hollis 2006 has the bare "Plate N" as a heading, followed by a
        # description paragraph and a list — same expansion logic, but
        # the description paragraph IS collected because it's a header→
        # paragraph transition, not a paragraph→paragraph transition.
        # Paragraph→paragraph is the body-text continuation pattern (e.g.
        # a "Fig. 1 Geological map" caption immediately followed by a
        # species description paragraph) so we exclude paragraphs from
        # the expansion when the matched element is itself a paragraph.
        if etype == "heading":
            extra = compat._collect_following_text(
                expanded_kids, idx, page, max_items=3, kinds=("paragraph", "list")
            )
        elif etype in ("paragraph", "caption"):
            extra = _collect_split_caption_text(expanded_kids, idx, page, max_items=20)
        else:
            extra = ""
        if extra:
            content = content + "\n\n" + extra
        # Second running-header guard: the matched element itself was
        # clean (e.g. a bare "Plate 4" heading) but the EXPANSION
        # dragged journal boilerplate in. Undo the plate claim so a
        # later genuine caption for this plate is still collected (and
        # the reconstruction pass isn't blocked by ``seen_plates``).
        if compat._is_running_header_footer(content):
            seen_plates_with_kind.discard(dedup_key)
            if kind == "plate":
                seen_plates.discard(plate_number)
            continue
        found.append(
            {
                "plate_number": plate_number,
                "page_number": page,
                "content": content,
                "element": kid,
                "kind": kind,
                "plate_like": kind == "plate" or _looks_like_plate_caption(content),
            }
        )

    # Reconstruction pass: for plates without a real caption, scan the
    # body paragraphs for inline "Pl. N, fig. M" mentions and assemble
    # a synthetic caption from the species preceding each mention.
    # We only keep reconstructed plates whose number is plausibly a
    # paper-internal plate — i.e. it doesn't exceed the highest plate
    # number already detected (e.g. real caption says "Plate 3", so
    # reconstructed "Plate 6" must be a citation to another paper) and
    # there is at least one image on the pages where the plate is
    # referenced. The cap-on-real-plate-number filter is the load-bearing
    # one: without it, "De Wever et al. (2001) pl. 6, fig. 3" gets
    # misread as plate 6 of *this* paper.
    images_by_page = compat._images_page_index(compat._collect_images(kids))
    # Sorted real plate caption pages; used to bound the image-window
    # search so a "Plate 5 (Pl. 5, fig. 3)" body mention on page 4
    # doesn't accidentally grab the image of plate 7.
    real_plate_pages = sorted({p["page_number"] for p in found})
    max_real_plate = max(seen_plates) if seen_plates else 0
    # Bump the cap a little so the very last plate of the paper (whose
    # only mention is in the body, not in a standalone caption header)
    # still gets a chance to be reconstructed.
    plate_cap = max_real_plate + 1 if max_real_plate else 0
    inline_refs = compat._harvest_inline_plate_refs(kids)
    # 2026-09-15 (batch_2020 audit, Suzuki & Gawlick P3): OD's
    # sibling-window/pagination limits in _collect_following_text can
    # detach the numbered ITEM LIST from a plate-caption HEADER, leaving
    # a header-only caption (209 chars, zero species) — the whole plate
    # then extracts zero rows. The systematic paleontology section carries
    # the same mapping as inline refs ("Tetracapsa sp. A ... (Plate 3,
    # figs. 1, 32)"): merge harvested mentions into header-only captions
    # as synthesized numbered item lines so the caption parser can pair
    # every panel. Conservative gate: only when the caption has NO item
    # marks AND fewer than 2 binomial patterns (i.e. genuinely
    # header-only), and the harvest found >= 3 mentions for the plate.
    for entry in found:
        content = entry.get("content") or ""
        if compat._ITEM_MARK_RE.search(content):
            continue
        cap_page = int(entry.get("page_number") or 0)
        # 2026-09-15 (softening): only mentions BEFORE the caption page —
        # systematic paleontology precedes the plates; a "(Pl. 2, fig. 3)"
        # citation in the reference list (after the plates) is another
        # paper's figure and must not be merged into this caption.
        mentions = [
            (sp, ref, pg)
            for sp, ref, pg in (inline_refs.get(entry.get("plate_number")) or [])
            if not cap_page or pg < cap_page
        ]
        if len(mentions) < 3:
            continue
        item_lines: list[tuple[int, str]] = []
        for sp, plate_ref, _page in mentions:
            for fig_no in compat._fig_numbers_from_ref(plate_ref):
                item_lines.append((fig_no, sp))
        if len({n for n, _ in item_lines}) < 3:
            continue
        item_lines.sort(key=lambda t: t[0])
        seen_figs: set[int] = set()
        merged: list[str] = []
        for fig_no, sp in item_lines:
            if fig_no in seen_figs:
                continue
            seen_figs.add(fig_no)
            merged.append(f"{fig_no}. {sp}")
        entry["content"] = content.rstrip() + "\n(systematic backfill)\n" + "\n".join(merged)
        compat.logger.info(
            "plate %s: header-only caption backfilled with %d item(s) from "
            "systematic-section mentions",
            entry.get("plate_number"),
            len(merged),
        )
    for plate_number, mentions in inline_refs.items():
        if plate_number in seen_plates:
            continue
        if not mentions:
            continue
        if plate_cap and plate_number > plate_cap:
            continue
        ref_pages = sorted({m[2] for m in mentions})
        ref_page = ref_pages[0]
        # The plate's image is somewhere between the body mention page
        # and the *next* real plate's caption page. The figure may sit
        # a page or two after the body description (Pouille 2014 plate
        # 1 is described on p4 with the figure on p5).
        next_plate_page = next((pp for pp in real_plate_pages if pp > ref_page), None)
        page_lo = ref_page
        page_hi = next_plate_page if next_plate_page is not None else ref_page + int(caption_window)
        has_image = any(page_lo <= p <= page_hi for p in images_by_page)
        if not has_image:
            continue
        seen_plates.add(plate_number)
        lines: list[str] = [f"Plate {plate_number}. (Reconstructed from systematic descriptions)"]
        for sp, plate_ref, page in mentions:
            lines.append(f"{sp} ({plate_ref})")
        earliest_page = ref_pages[0]
        found.append(
            {
                "plate_number": plate_number,
                "page_number": earliest_page,
                "content": "\n".join(lines),
                "element": None,
            }
        )
    # 2026-09-12 strategy 4: journal-style cross-page captions (body
    # paragraphs "Figs. X–Y. Species ..." on the page after a full-bleed
    # plate). Multi-evidence gated — see _bind_journal_cross_page_captions.
    if cross_page:
        compat._bind_journal_cross_page_captions(
            kids=kids,
            found=found,
            seen_plates=seen_plates,
            seen_plates_with_kind=seen_plates_with_kind,
            images_by_page=images_by_page,
            caption_window=caption_window,
        )
    found.sort(key=lambda d: (d["plate_number"], d["page_number"]))
    # 2026-09-12: drop journal running-header/footer "captions" (see
    # _is_running_header_footer). Log at DEBUG so a shadowed plate stays
    # diagnosable.
    real_found = [d for d in found if not compat._is_running_header_footer(d.get("content", ""))]
    if len(real_found) != len(found):
        dropped = {d["plate_number"] for d in found} - {d["plate_number"] for d in real_found}
        compat.logger.debug(
            "_find_plate_captions: dropped running-header/footer caption(s) for plate(s) %s",
            sorted(dropped),
        )
    return real_found
