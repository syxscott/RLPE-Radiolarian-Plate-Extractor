from __future__ import annotations

import re
from typing import Any

from ._compat import compat


def _roman_numerals_up_to(n: int = 39) -> dict[str, int]:
    """Canonical subtractive Roman numerals 1..n (I..XXXIX by default —
    far beyond any real plate count; keeps the .get() dict API the
    round-15 tests pin)."""
    vals = ((10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"))
    out: dict[str, int] = {}
    for i in range(1, n + 1):
        num, s = i, ""
        for v, sym in vals:
            while num >= v:
                s += sym
                num -= v
        out[s] = i
    return out


_ROMAN_TO_INT = _roman_numerals_up_to(39)


def _plate_number_from_match(m: re.Match) -> int:
    """Extract the integer plate number from a _PLATE_CAPTION_RE match.

    The regex captures either an Arabic digit string (group 1) or a
    Roman numeral (group 2). Exactly one is set per match.
    """
    arabic = m.group(1)
    if arabic is not None:
        return int(arabic)
    roman = m.group(2)
    if roman is not None:
        return compat._ROMAN_TO_INT.get(roman.upper(), 0)
    return 0


# Match "Fig. 1", "Fig 1", "Figure 1" — covers review/synthesis papers
# that use "Fig." numbering instead of "Plate" (e.g. Wever 2006, where
# the six "Fig. 1..6" paragraphs are the only figure captions in the PDF
# and there are no "Plate N" headers to anchor on). The match anchors
# at the START of the paragraph so body-text mentions like
# "(see Fig. 1)" are not picked up.
#
# We further require the "Fig. N" prefix to be followed by a caption-
# like delimiter (". " or " " + capital letter, possibly with a
# sub-figure letter like "1a") and the whole content to be at least
# 25 chars. This rejects body-text paragraphs that happen to start
# with a "Fig. N" reference, e.g. "Fig. 1), PR-SB23 (Plate 6, Fig. 10)"
# (Bandini 2011 p37) or "Fig. 14 continued c" (Bandini 2011 p34) or
# the short list-items "Fig. 26", "Fig. 34" (Bandini 2011 p8).
_FIG_CAPTION_RE = re.compile(
    r"^\s*Fig(?:ure)?\s*\.?\s*(\d+)([a-z]?)\s*([.\s])\s*(\S)",
    re.IGNORECASE,
)

# 2026-09-12 (journal cross-page strategy): the PLURAL "Figs. 1–3."
# / "Figs. 12, 13." caption form. _FIG_CAPTION_RE cannot match it
# ("Figs" has an intervening "s" before the digit) and journals in the
# Paleontological-Journal house style print plate captions as body
# paragraphs in exactly this shape on the page AFTER the plate:
#   "Figs. 1–3. Albaillella tetraspinosa (Kozur, 1981): (1) specimen ..."
#   "Figs. 12, 13. Holdsworthella perforata Kozur, 1981, specimen ..."
_FIGS_CAPTION_RE = re.compile(
    r"^\s*Figs\.?\s*((?:\d+[a-z]?)(?:\s*[,–—-]\s*(?:\d+[a-z]?))*)\s*[.:]?\s*([A-Z])"
)

# Binomial-shaped clause ("Genus epithet") used as the species-density
# evidence signal for the cross-page strategy.
_BINOMIAL_CLAUSE_RE = re.compile(r"\b[A-Z][a-z]{3,}\s+[a-z]{4,}\b")

# A bare "Plate N" reference (capital P, no comma-fig tail) inside the
# caption page's text — the journal's own linkage between the caption
# block and the plate it explains. Lowercase "pl. 1, fig. 2" citations
# to OTHER papers do not match (capital-P anchored).
_PLATE_REF_RE = re.compile(r"\bPlate\s+(\d+)\b")

# Audit 2026-09-05 (orphan-page rescue): lenient caption-marker probe.
# Unlike the anchored regexes above, this is SEARCHED (not matched) in
# the first ~120 chars of band OCR text because OCR ordering often
# drops the "Plate N" header (it sits ABOVE the image bbox) and
# captions frequently open with the plural "Figs. 1-2." form, which
# defeats both the "Plate" anchor and _FIG_CAPTION_RE's singular


def _try_decode_font_shift(text: str) -> str | None:
    """F2 (audit 2026-09-06): try constant-ASCII-shift decodes of
    ``text`` and return the decode that reads as a caption header.

    JGSJ-cluster PDFs emit caption text through fonts whose ToUnicode
    CMap is a constant ASCII offset — Soeka_2019 stores "Plate" as
    "3ODWH" (+0x1D) and "Figs" as ")LJV", which defeats every caption
    regex on the text layer. Readable captions (matching any caption
    regex as-is) pass through unchanged; mixed-font elements whose
    decode yields <90% letters/space are rejected so readable runs are
    never corrupted. Acceptance is a SOFT marker check (decoded text
    starts with Plate/Figs/Figure/図版/图版) — the digit often lives in
    a separate element, so requiring the full anchored regex here would
    miss exactly the Soeka shape. Returns ``None`` when no shift in
    [0x01, 0x2F] produces a caption-header hit.
    """
    if not text or len(text.strip()) < 4:
        return None
    stripped = text.lstrip()
    if (
        compat._PLATE_CAPTION_RE.match(stripped)
        or compat._FIG_CAPTION_RE.match(stripped)
        or compat._JA_PLATE_CAPTION_RE.match(stripped)
        or compat._JA_FIG_CAPTION_RE.match(stripped)
        or compat._ZH_PLATE_CAPTION_RE.match(stripped)
        or compat._ZH_FIG_CAPTION_RE.match(stripped)
    ):
        return None  # already readable — nothing to decode
    best: str | None = None
    best_score = 0.0
    for shift in range(0x01, 0x30):
        decoded = "".join(chr(ord(c) + shift) if 0x20 <= ord(c) + shift < 0x7F else c for c in text)
        dstripped = decoded.lstrip()
        # Soft marker: decoded header reads like a caption opening.
        if not re.match(
            r"^\s*(?:Plate|Figs?|Figure|図版|图版)\b", dstripped, re.IGNORECASE
        ) and not re.match(r"^\s*(?:図|图)\s*\d", dstripped):
            continue
        letters = sum(1 for c in decoded if c.isalpha() or c in " .,()-–&'")
        ratio = letters / max(len(decoded), 1)
        if ratio > best_score:
            best_score = ratio
            best = decoded
    if best and best_score >= 0.9:
        return best
    return None


# Match an inline plate figure reference inside a body paragraph.
# Pouille 2014 has no real "Plate N" captions; the species list lives
# in the systematic paleontology descriptions, e.g.:
#   "Genus species AUTHOR (Pl. 1, figs 5–7)"
#   "Genus species AUTHOR (Plate 2, figure 7)"
#   "Genus species (Pl. 3. fig. 11)"
# We detect these and reconstruct a per-plate caption by concatenating
# all matching "Pl. N" / "Plate N" mentions found in the body.
_PLATE_INLINE_REF_RE = re.compile(
    # 2026-09-17 (geology review): the fig-list tail used to stop at the
    # first comma — "figs. 1, 32" harvested only fig 1 and the
    # systematic backfill silently lost every comma-separated figure.
    # The tail now consumes comma/space-separated items too; ranges
    # ("figs 5–7") and letter suffixes ("14b") unchanged.
    r"\b(?:[Pp]l(?:ate)?\.?)\s*(\d+)\s*[,.]?\s*[Ff]ig(?:s|ure)?\.?\s*"
    r"(\d+(?:[a-z\-–—]*\d*[a-z]?)?)"
    r"(?:\s*,\s*\d+(?:[a-z\-–—]*\d*[a-z]?)?)*",
)
# Match a Genus species (or Genus? sp. cf./aff. species) preceding the
# plate reference — e.g. "Syntagentactinia biocculosa ... (Pl. 1, figs 5–7)"
# or "Syntagentactinia? sp. cf. S. excelsa (Pl. 1, figs 1–4)".
# We grab the species name(s) from the start of the line, then look right-
# ward for the plate ref. Pouille 2014 is the canonical example.
_SPECIES_NAME_RE = re.compile(
    r"([A-Z][a-z]+"  # Genus
    r"(?:"
    r"[?.]?\s+sp\."  # "Genus? sp." (?, period, or no marker — OCR
    #  often prints "Polyentactinia. sp." instead of
    #  "Polyentactinia sp.")
    r"(?:\s+(?:[A-Z]\.|[A-Z]))?"  #   S. (abbrev genus) OR " sp. A" form
    r"(?:\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s+)?[A-Z]?[a-z][a-z\-]+)?"  # cf./aff. S. species
    r"|"
    r"[?.]?\s+[a-z][a-z\-]+"  # "Genus? species" (Pouille) or "Genus species"
    r"(?:\s+(?!nov\b)[a-z][a-z\-]+)*"  # optional third epithet (not "nov")
    # 2026-09-15 (external review): "Becus naidini nov. sp." — the
    # new-taxon marker must survive the harvest; cutting it degraded a
    # nov. sp. designation to a bare binomial. Bragin also prints
    # "nov" without the dot.
    r"(?:\s+nov\.?\s*(?:sp\.?)?)?"
    r")"
    r")"
)

# 2026-09-15 (systematic backfill for header-only plate captions):
# detect whether a caption carries numbered item marks ("1. Species",
# "2–Species", "; 3)", single-line "Plate 2. 1-5–Species") so a
# header-only caption (Suzuki & Gawlick P3: "Plate 3. Scanning electron
# micrographs... (1–6), EW146 (7–17)..." — zero items) can be enriched
# from systematic-section mentions. The `\.\s` alternative catches
# items that start right after the "Plate N." header on ONE line.
_ITEM_MARK_RE = re.compile(r"(?:^|[\n;]|\.\s)\s*\d{1,3}\s*[-–—.)]\s*[A-Za-z]")
_FIG_NUM_RE = re.compile(
    r"fig(?:s|ure)?\.?\s*([0-9][0-9,\s\u2013\u2014\-]*[0-9a-z]*)", re.IGNORECASE
)


def _fig_numbers_from_ref(ref: str) -> list[int]:
    """Extract the figure numbers from an inline plate reference like
    ``"Plate 3, figs. 1, 32"`` → ``[1, 32]``; ranges expand (``figs 5–7``
    → ``[5, 6, 7]``). Returns [] when the ref carries no fig numbers."""
    m = compat._FIG_NUM_RE.search(ref or "")
    if not m:
        return []
    blob = m.group(1)
    out: list[int] = []
    for part in re.split(r"[,]", blob):
        part = part.strip()
        if not part:
            continue
        rm = re.match(r"(\d+)\s*[\u2013\u2014-]\s*(\d+)", part)
        if rm:
            lo, hi = int(rm.group(1)), int(rm.group(2))
            if 0 < lo <= hi <= 200:
                out.extend(range(lo, hi + 1))
            continue
        dm = re.match(r"(\d+)", part)
        if dm:
            out.append(int(dm.group(1)))
    return out


def _collect_following_text(
    kids: list[dict[str, Any]],
    start_idx: int,
    same_page: int,
    max_items: int = 4,
    kinds: tuple[str, ...] = ("paragraph", "list"),
) -> str:
    """Return the concatenated ``content`` of up to ``max_items`` siblings
    after ``start_idx`` on the same page, stopping at the next ``heading``
    or ``image`` / ``table``. Used to expand a bare ``Plate N`` heading
    into a full caption by appending the description paragraph and the
    species list that usually follow it (Hollis 2006 plates 1-3).

    The ``kinds`` tuple controls which sibling element types are appended:
    defaults to ``("paragraph", "list")`` for heading-style matches.
    For paragraph/caption-style matches the caller passes
    ``kinds=("list",)`` so a body-text paragraph that happens to follow
    the caption header (e.g. the next species description) is NOT
    collected — the feng2007 "Explanation of Plate N" pattern has the
    species list rendered as a separate ``list`` element, so list-only
    is the right call there.
    """
    parts: list[str] = []
    end = min(len(kids), start_idx + 1 + max_items * 2)
    for j in range(start_idx + 1, end):
        sib = kids[j]
        if not isinstance(sib, dict):
            continue
        sib_type = sib.get("type", "")
        if sib_type in ("heading", "image", "table"):
            break
        sib_page = int(sib.get("page number", 0) or 0)
        if sib_page != same_page:
            break
        if sib_type in ("paragraph",) and "paragraph" in kinds:
            text = (sib.get("content") or "").strip()
            if text:
                parts.append(text)
        elif sib_type in ("list",) and "list" in kinds:
            # Flatten list items into a single text block
            items: list[str] = []
            for item in sib.get("list items", []) or []:
                if isinstance(item, dict):
                    txt = (item.get("content") or "").strip()
                    if txt:
                        items.append(txt)
            if items:
                parts.append("\n".join(items))
        if len(parts) >= max_items:
            break
    return "\n\n".join(parts)


def _is_running_header_footer(text: str) -> bool:
    """True when *text* looks like a journal running header / footer.

    Observed on afanasieva2020c Plate 4: the page header
    ``'1452 AFANASIEVA Plate 4 10 PALEONTOLOGICAL JOURNAL Vol. 54
    No. 12 2020'`` merely CONTAINS "Plate 4" and matched
    ``_PLATE_CAPTION_RE`` via the heading-expansion path. With the real
    plate caption shadowed, the plate's rows were built from header
    text — no species signal, 13 ``species="None"`` rows. A genuine
    plate caption never cites volume/issue numbers, so the combined
    ``Vol. N`` + ``No. N`` signature (optionally + year) is a safe
    rejection test.
    """
    if not text:
        return False
    return bool(
        re.search(r"\bVol\.\s*\d+\b", text, re.IGNORECASE)
        and re.search(r"\bNo\.\s*\d+\b", text, re.IGNORECASE)
    )


def _page_text_by_number(kids: list[dict[str, Any]]) -> dict[int, str]:
    """Concatenate every text-bearing element's content per page number.

    Used by the cross-page caption strategy for evidence checks over the
    whole page ("does this page reference Plate N?").
    """
    texts: dict[int, list[str]] = {}
    for el in compat._iter_all_elements(kids):
        if not isinstance(el, dict):
            continue
        c = el.get("content") or el.get("text") or ""
        if not isinstance(c, str) or not c:
            continue
        pg = int(el.get("page number", 0) or 0)
        if pg:
            texts.setdefault(pg, []).append(c)
    return {pg: "\n".join(lines) for pg, lines in texts.items()}


def _strip_running_header_lines(content: str) -> str:
    """Drop lines carrying the Vol.+No. running-header signature so a
    synthesized caption survives the _is_running_header_footer filter."""
    kept = [
        line
        for line in content.splitlines()
        if not (
            re.search(r"\bVol\.\s*\d+\b", line, re.IGNORECASE)
            and re.search(r"\bNo\.\s*\d+\b", line, re.IGNORECASE)
        )
    ]
    return "\n".join(kept).strip()


def _bind_journal_cross_page_captions(
    kids: list[dict[str, Any]],
    found: list[dict[str, Any]],
    seen_plates: set[int],
    seen_plates_with_kind: set[tuple[int, str]],
    images_by_page: set[int],
    caption_window: int,
) -> None:
    """Strategy 4 (2026-09-12): bind journal-style captions printed as
    body paragraphs on the page AFTER a full-bleed plate.

    Layout (Paleontological Journal house style, afanasieva2020c): the
    plate page carries only a bare "Plate N" title + running header +
    panel numbers; the species caption ("Figs. 1–3. Genus species
    (Author): (1) specimen ...") is a body paragraph on the NEXT page,
    whose text also cites "Plate N".

    EVIDENCE GATES — every one must hold; any failure leaves the page
    unbound (this strategy never overrides an existing caption):

    G1 paragraph opens with the PLURAL "Figs. X–Y." / "Figs. X, Y."
       form (singular "Fig." paragraphs belong to the existing paths);
    G2 the caption page's text contains a bare "Plate N" reference
       (capital-P anchored, so lowercase "pl. N" citations to other
       papers don't fire), with exactly ONE distinct plate number —
       two+ numbers is too ambiguous to bind;
    G3 the preceding page carries images AND every caption already
       claiming that page is species-free (the bare-title signature);
       a real species-bearing caption there means the figure is
       already handled;
    G4 the plate number is not already claimed with a species-bearing
       caption (dedup vs seen_plates_with_kind / seen_plates);
    G5 the caption paragraph itself is not a running header/footer.

    On success the caption text is MERGED into the existing bare-title
    entry for that plate when one exists (enriching "Plate 3" with the
    real species list), or appended as a new plate-kind caption
    otherwise. ``recovered_via`` is stamped on the dict; the pair
    builder propagates it into pair.metadata. The dict's page_number
    stays on the IMAGE page so the existing forward window in
    ``_build_figures_from_plate_captions`` claims the plate images
    unchanged.
    """
    if not kids or not images_by_page:
        return
    page_texts = compat._page_text_by_number(kids)
    # Collect ALL plural-form caption paragraphs per page (a plate's
    # explanation may span several "Figs." paragraphs, e.g.
    # "Figs. 1–11. ..." + "Figs. 12, 13. ...").
    caption_blocks: dict[int, list[tuple[str, dict[str, Any]]]] = {}
    for el in compat._iter_all_elements(kids):
        if not isinstance(el, dict) or el.get("type") != "paragraph":
            continue
        content = (el.get("content") or "").strip()
        if not content or not compat._FIGS_CAPTION_RE.match(content):
            continue
        if compat._is_running_header_footer(content):
            continue
        pg = int(el.get("page number", 0) or 0)
        if pg:
            caption_blocks.setdefault(pg, []).append((content, el))

    # Bare-title PLATE captions on image pages — the merge targets for
    # the structural-evidence fallback (their plate_number IS the answer
    # when the caption page cites no "Plate N"). Fig-kind captions are
    # EXCLUDED from both the occupancy check and the merge targets: a
    # fig caption's number is a FIGURE number, not a plate number ("Fig.
    # 4. Morphology ..." on p9 must not read as "plate 4 claimed").
    bare_titles = [
        d
        for d in found
        if d.get("kind") != "fig"
        and not compat._BINOMIAL_CLAUSE_RE.search(d.get("content", ""))
        and (d.get("page_number") or 0) in images_by_page
    ]
    for cap_page, blocks in caption_blocks.items():
        content = compat._strip_running_header_lines("\n".join(text for text, _ in blocks))
        if not content or not compat._BINOMIAL_CLAUSE_RE.search(content):
            continue
        # G3 (structural): the caption page carries NO images at all
        # (a pure text page) and the PRECEDING page carries images —
        # the "caption printed after the plate" signature.
        if cap_page in images_by_page:
            continue
        image_page = cap_page - 1
        if image_page not in images_by_page:
            continue
        # G2a (preferred): the caption page cites exactly one bare
        # "Plate N" — the journal's own linkage.
        refs = set(compat._PLATE_REF_RE.findall(page_texts.get(cap_page, "")))
        # G2b (structural fallback): bind to an existing bare-title
        # caption on the image page. Two+ distinct refs is ambiguous on
        # its own, but an unambiguous adjacent bare title still binds.
        plate_number: int | None = None
        if len(refs) > 1:
            # 2026-12-14 (audit extract_llm P1-3): two or more DISTINCT plate
            # numbers on the caption page means the paragraph explains
            # several plates. Binding it to the single adjacent bare title
            # merged every species of that mixed explanation into one plate
            # ("Figs. 1-3. Genus A ... (Plate 3, fig. 4; Plate 7, figs
            # 1-3)" landed entirely on Plate 3). Skip instead of guessing.
            compat.logger.debug(
                "cross-page strategy: page %s ambiguous (%d distinct Plate "
                "refs); leaving the caption unbound",
                cap_page,
                len(refs),
            )
            continue
        if len(refs) == 1:
            plate_number = int(next(iter(refs)))
        else:
            candidates = [d for d in bare_titles if d.get("page_number") == image_page]
            if len(candidates) == 1:
                plate_number = candidates[0].get("plate_number")
        if plate_number is None:
            compat.logger.debug(
                "cross-page strategy: page %s skipped (no unambiguous "
                "Plate ref / adjacent bare title)",
                cap_page,
            )
            continue
        # G4: plate number already claimed with a SPECIES-bearing PLATE
        # caption? Fig-kind captions are excluded — a fig caption's
        # number is a figure number ("Fig. 4. Morphology ..." is not
        # "plate 4 claimed").
        already_rich = any(
            d.get("kind") != "fig"
            and d.get("plate_number") == plate_number
            and compat._BINOMIAL_CLAUSE_RE.search(d.get("content", ""))
            for d in found
        )
        if already_rich:
            continue
        merged = False
        for d in found:
            if (
                d.get("kind") != "fig"
                and d.get("plate_number") == plate_number
                and d.get("page_number") == image_page
                and not compat._BINOMIAL_CLAUSE_RE.search(d.get("content", ""))
            ):
                # Merge into the existing bare-title caption ("Plate 3"
                # -> "Plate 3\nFigs. 1–3. Albaillella ...").
                d["content"] = f"{d.get('content', '').strip()}\n{content}".strip()
                d["recovered_via"] = "journal_cross_page"
                merged = True
                break
        if not merged:
            found.append(
                {
                    "plate_number": plate_number,
                    "page_number": image_page,
                    "content": content,
                    "element": blocks[0][1],
                    "kind": "plate",
                    "recovered_via": "journal_cross_page",
                }
            )
            seen_plates.add(plate_number)
            seen_plates_with_kind.add((plate_number, "plate"))
        compat.logger.info(
            "cross-page strategy: bound %d caption block(s) on page %s to plate %s (image page %s)",
            len(blocks),
            cap_page,
            plate_number,
            image_page,
        )
    _ = caption_window  # reserved: future backward-window variants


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
            extra = compat._collect_following_text(
                expanded_kids, idx, page, max_items=3, kinds=("list",)
            )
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


def _harvest_inline_plate_refs(kids: list[dict[str, Any]]) -> dict[int, list[tuple[str, str, int]]]:
    """Walk the body paragraphs looking for inline ``Pl. N, fig M``
    references and capture the species name preceding each ref.

    Returns a dict ``{plate_number: [(species_text, full_ref, page), ...]}``
    where ``full_ref`` is the matched text (e.g. ``"Pl. 1, figs 5–7"``)
    and ``page`` is the 1-indexed page where the mention was found.
    """
    out: dict[int, list[tuple[str, str, int]]] = {}
    for k in kids:
        if not isinstance(k, dict):
            continue
        if k.get("type") != "paragraph":
            continue
        text = k.get("content") or ""
        if not text:
            continue
        # 2026-09-15: join PDF hyphenation ("perapedien-\nsis") so the
        # species regex sees intact epithets.
        text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
        page = int(k.get("page number", 0) or 0)
        for m in compat._PLATE_INLINE_REF_RE.finditer(text):
            plate_number = int(m.group(1))  # inline refs are always Arabic
            ref = m.group(0)
            # Walk left from the match to find the species name. Look
            # for a binomial that starts a sentence/line OR follows
            # typical parens/commas.
            left_start = max(0, m.start() - 250)
            prefix = text[left_start : m.start()]
            sp_match = None
            # Find ALL species matches in the prefix and take the
            # closest non-author-citation one. Splitting on ".\n;" was
            # wrong here: "Syntagentactinia? sp. cf. S. excelsa" has
            # internal periods ("sp.", "S.") that get treated as
            # sentence ends, fragmenting the species across pieces.
            # Taking findall instead avoids the fragmentation, but
            # the new "last match" strategy can land on an author
            # citation like "Nazarov in" if it appears in the
            # parenthetical author info. Filter those out.
            for candidate in reversed(list(compat._SPECIES_NAME_RE.finditer(prefix))):
                cand_species = candidate.group(1)
                if not compat._looks_like_author_citation(cand_species):
                    sp_match = candidate
                    break
            if not sp_match:
                # Last resort: a single Genus followed by "?" — used
                # in "Genus? sp." inline references.
                gen_match = re.search(r"([A-Z][a-z]+)\s+\?", prefix[-80:])
                if gen_match:
                    species = gen_match.group(1) + " ?"
                else:
                    continue
            else:
                species = sp_match.group(1)
                # 2026-09-15 (synonymy guard, external review): a species
                # mention immediately preceded by a YEAR ("…1976
                # Dumitricaia maxwellensis nov. sp. — Pessagno, pl. 4,
                # figs. 10, 11") is a synonymy entry citing ANOTHER
                # paper's plate. Its pl./fig. numbers are not this
                # paper's figures — mapping them minted a wrong species
                # on a vacant panel (Bragina & Bragin 2020 Lower
                # Cenomanian Plate 4, fig. 10). Skip the whole ref: an
                # earlier candidate must not inherit another paper's
                # fig numbers either.
                _pre = prefix[max(0, sp_match.start() - 30) : sp_match.start()]
                # NOTE (2026-09-17): a year-AFTER guard ("Nazarov, 1981, pl. 4")
                # was tried and REVERTED — first-description citations in the
                # paper's OWN systematic section use the same layout
                # ("Tetracapsa sp. A sensu Suzuki and Gawlick, 2003b (Plate 3,
                # figs. 1, 32)"), so the guard broke the legitimate backfill.
                # Year-BEFORE synonymy entries ("1976 D. maxwellensis …
                # Pessagno, pl. 4") remain guarded below.
                if re.search(r"(?:1[6-9]|20)\d{2}[a-z]?\s*[-–—.:;]?\s*$", _pre):
                    continue
            # Reject false positives: parenthetical authorship that
            # precedes the plate ref (e.g. "Nazarov in (Pl. 1, fig. 15)"
            # in Pouille 2014 — "Nazarov in" is an author citation, not
            # a species). The literal "Genus in" / "Genus & Author"
            # patterns are how paleontology formats citations inline.
            if compat._looks_like_author_citation(species):
                continue
            out.setdefault(plate_number, []).append((species, ref, page))
    return out


_AUTHOR_CITATION_WORDS = frozenset(
    {
        "in",
        "and",
        "&",
        "et",
        "al",
        "al.",
        "of",
        "de",
        "von",
        "van",
        "in Nazarov",
        "in Ormiston",
    }
)

# Detect an inline "(SURNAME)" style author citation in the head of a
# paragraph — a strong signal that a "Fig. N" match is body text (a
# species description), not a figure caption. Used by
# _looks_like_fig_caption to filter out Bandini-style body paragraphs
# like "Fig. 21 Archaeodictyomitra montisserei (SQUINABOL) Pl. 8 ..."
_FIG_HEAD_AUTHOR_CITE_RE = re.compile(r"\(([A-Z]{3,})\)")

# Standard instrument / analytical acronyms that head SEM-plate
# captions ("Scanning Electron Micrographs (SEM) of ..."). These are
# NOT author citations — every SEM-plate caption in the literature
# carries "(SEM)" — and must not trip the author-citation gate.
_FIG_HEAD_ACRONYM_ALLOW = {
    "SEM",
    "TEM",
    "BSE",
    "EDS",
    "SE",
    "CL",
    "XRD",
    "XRF",
    "EBSD",
}


def _looks_like_fig_caption(content: str) -> bool:
    """Return True if a paragraph whose text starts with "Fig. N" is
    actually a figure caption (not body text).

    Rejects three common false-positive patterns:
      1. too-short matches (< 25 chars) — typically list references
         like "Fig. 26" or continuation markers like "Fig. 14 continued c".
      2. body-text species descriptions — a paragraph whose first 200
         chars contain a "(UPPERCASE)" author citation is almost
         always a species list / description, not a caption.
      3. inline body-text "Fig. N X" mentions where X is a known
         non-caption verb (Photograph, Map, Schematic, Diagram, ...)
         — these are always inline body-text references to figures
         that have their own caption elsewhere, NOT a new caption.
         Without this guard, bandini2011's "Fig. 7 Photograph of
         the Early Cretaceous radiolarite ..." body paragraph was
         promoted to a plate figure, hijacking page-27 images
         from plate 8 and breaking the pl08 image routing.
    """
    if len(content) < 25:
        return False
    for _cite_m in compat._FIG_HEAD_AUTHOR_CITE_RE.finditer(content[:200]):
        # 2026-09-12: standard instrument acronyms ("(SEM)") are exempt
        # — the Thassanapak SEM-plate caption was rejected as an author
        # citation because of it.
        if _cite_m.group(1) not in compat._FIG_HEAD_ACRONYM_ALLOW:
            return False
    # Inline body-text "Fig. N" mentions: a leading word like
    # "Photograph" right after the figure number signals that this
    # is an inline body-text reference to a figure that has its
    # own caption elsewhere, NOT a new caption. Conservative list —
    # only includes words that are unambiguous body-text patterns
    # in the radiolarian literature (e.g. bandini2011's "Fig. 7
    # Photograph of the Early Cretaceous radiolarite..."). "Schematic"
    # / "Diagram" / "Map" are excluded because some papers use
    # them as legitimate caption titles ("Fig. 1 Schematic of the
    # apparatus").
    first_words = content.split(None, 3)[:3]
    if len(first_words) >= 3 and first_words[2].lower() in (
        "photograph",
        "photographs",
    ):
        return False
    return True


def _looks_like_author_citation(species: str) -> bool:
    """Heuristic: a captured "species" that is actually a citation.

    "Nazarov in" / "Nazarov & Jones" / "Smith in" are typical
    author-citation patterns. A real species name is *Genus epithet*
    (two words, lowercase second word); anything else is suspect.
    """
    if not species:
        return True
    parts = species.split()
    if len(parts) < 2:
        return True
    if parts[-1].lower() in compat._AUTHOR_CITATION_WORDS:
        return True
    if any(p == "&" for p in parts):
        return True
    return False
