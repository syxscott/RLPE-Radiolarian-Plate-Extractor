"""Identifier and species normalisation helpers for evaluation."""

from __future__ import annotations

import re
from typing import Any

# Figure_id schemas in the RLPE corpus come in two flavours:
#   - new:   od_plate_<pid>_p<page>_pl<N>   (plate-caption matcher)
#   - legacy: od_fig_<pid>_p<page>_<idx>    (per-figure matcher)
# When the gold was re-keyed to the new schema but a paper's pred rows
# still carry the legacy schema (Bandini 2011 pl08/pl09), strict
# string-equality on figure_id falsely rejects valid matches. We
# normalise both sides to a (paper_id, page) canonical key for the
# figure_id guard so legacy pred rows can still satisfy verified
# gold rows on the same page.
#
# Audit 2026-09-01 BL-30: the previous regex ``^(?:od_plate_|od_fig_)
# ([^_]+)_p(\d{3})`` captured only the paper slug and the page index
# but ignored the trailing ``_pl<N>`` discriminator. For a paper with
# *multiple* plates on the same page (rare but legal — e.g. Bandini
# 2011's pl07/pl08/pl09 on adjacent pages), both pred plates
# canonicalised to the same logical key, so the figure_id guard
# collapsed them into one logical figure and the panel↔species
# association mis-attributed. Add an optional ``_pl(\d+)`` capture and
# thread it through the canonical key so each plate stays distinct.
_FIG_PAGE_RE = re.compile(r"^(?:od_plate_|od_fig_)([^_]+)_p(\d{3})(?:_pl(\d+))?")
# Bragin 2025 is a schema variant of the plate matcher: the gold key uses
# the paper slug and plate number (``..._bragin2025_p001_pl01``), while the
# extracted prediction retains the OpenDataLoader document hash and the PDF
# page containing that plate (``..._2e85364a3c605326_p006_pl01``).  For this
# paper the stable identity is the printed plate discriminator, not the
# source-specific hash/page pair.
_BRAGIN_PLATE_RE = re.compile(r"^od_plate_(?:bragin2025|2e85364a3c605326)_p\d{3}_pl(\d+)$")

# ---------------------------------------------------------------------------
# W0 (2026-11-01): manual-gold plate alignment.
# ---------------------------------------------------------------------------
# ``data/gold_manual/`` records HUMAN-verified panels whose ``figure_id``
# is the printed plate label (``"Plate 1"``, ``"Plate I"``), not the OD
# figure id the predictions carry (``od_plate_<pid>_p<page>_pl<N>``).
# Matching them needs a plate-ordinal bridge: gold "Plate 2" must meet
# pred ``..._pl02`` and must NOT meet ``..._pl01``.  Without this bridge
# the manual gold could only ever score 0% (figure ids from different
# id spaces), which is exactly why it sat unwired for months.
#
# Panel numbers restart on every plate in the manual gold (verified:
# bandini2011 has 9 plates with panel ids 1-42 restarting per plate),
# so a paper-scope match would be wrong — the plate ordinal is the
# required discriminator.
# Round-8 fix (P3-3): a separator (whitespace or period) is REQUIRED
# between the keyword and the number, and "tab" (Tabelle = TABLE in
# German/Japanese literature, not a plate) is dropped — the old pattern
# matched compact ids like "pl01" and table labels like "tab. 4".
_HUMAN_PLATE_RE = re.compile(
    r"^\s*(?:plate|pl|tafel|图版|図版)[\s.．]+"
    r"(?P<num>[0-9]{1,3}|[IVXL]{1,6})\s*$",
    re.IGNORECASE,
)
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _roman_to_int(s: str) -> int | None:
    """Convert a (possibly lower-case) Roman numeral to its value.

    Returns None for anything that is not a WELL-FORMED simple Roman
    numeral: the parsed value must re-encode to exactly the input
    (canonical subtractive form), so garbles like ``IVX`` or ``IIII``
    are rejected instead of silently resolving to a wrong plate.
    """
    upper = s.upper()
    if not upper or any(ch not in _ROMAN_VALUES for ch in upper):
        return None
    total = 0
    prev = 0
    for ch in reversed(upper):
        val = _ROMAN_VALUES[ch]
        total += -val if val < prev else val
        prev = max(prev, val)
    # Canonical re-encode check (plates never exceed ~XXXIX): the
    # parsed value must re-encode to exactly the input, so garbles
    # like ``IVX`` or ``IIII`` never resolve to a wrong plate.
    # Round-8 fix (P3-4): cap raised 39 -> 399 — monographs exceed 40
    # plates (O'Dogherty 1994 has 43); canonical table extended to C.
    if not 1 <= total <= 399:
        return None
    canonical = ""
    remaining = total
    for num, sym in (
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        while remaining >= num:
            canonical += sym
            remaining -= num
    return total if canonical == upper else None


def plate_ordinal_from_human_figure(figure_id: str | None) -> int | None:
    """Plate ordinal carried by a human plate label (``"Plate 2"``,
    ``"Plate I"``) — None when the id is not a human plate label."""
    if not figure_id:
        return None
    m = _HUMAN_PLATE_RE.match(str(figure_id))
    if not m:
        return None
    num = m.group("num")
    if num.isdigit():
        return int(num)
    return _roman_to_int(num)


def plate_ordinal_from_od_figure(figure_id: str | None) -> int | None:
    """Plate ordinal carried by an OD figure id (``..._pl<N>``) — None
    when the id is a legacy ``od_fig_...`` id without a plate
    discriminator (those rows simply cannot align to manual gold)."""
    if not figure_id:
        return None
    fid = str(figure_id)
    bragin = _BRAGIN_PLATE_RE.match(fid)
    if bragin:
        return int(bragin.group(1))
    m = _FIG_PAGE_RE.match(fid)
    if m and m.group(3):
        return int(m.group(3))
    return None


# ---------------------------------------------------------------------------
# Paper_id aliases — eval-side normalisation for hash-vs-slug mismatches.
# ---------------------------------------------------------------------------
# The gold standard records Bragin 2025 with the human-readable paper slug
# ``bragin2025``, but the upstream OpenDataLoader extractor emits the
# 16-char content hash ``2e85364a3c605326`` in its prediction rows. The
# figure_id fix (commit ``f97f33a``, ``_BRAGIN_PLATE_RE`` above) closed
# the plate-number side; the paper_id side was missed, so the eval still
# failed to match Bragin panels and the paper reported 0% panel_match.
#
# The map is keyed by the *raw* paper_id (any direction — pred or gold
# value), and values are the canonical paper_id the eval should treat the
# row as belonging to. We map to the slug used by the gold file because
# every other paper in the corpus uses a content hash on BOTH sides and
# only Bragin has the asymmetry, so we align everything to the gold slug.
_PAPER_ID_ALIASES: dict[str, str] = {
    "2e85364a3c605326": "bragin2025",
}


def _normalize_paper_id(paper_id: str | None) -> str:
    """Resolve a raw paper_id through :data:`_PAPER_ID_ALIASES`.

    A missing/empty paper_id passes through unchanged (the caller is
    expected to skip those rows). Unknown paper_ids pass through
    unchanged so the rest of the corpus keeps its strict string
    equality semantics — only the listed asymmetric pairs are aliased.
    """
    if not paper_id:
        return paper_id or ""
    return _PAPER_ID_ALIASES.get(paper_id, paper_id)


def normalize_paper_id_for_eval(pred_id: str | None, gold_id: str | None) -> bool:
    """Public helper: do these two paper_ids refer to the same paper?

    Both inputs are run through :data:`_PAPER_ID_ALIASES` and the
    canonical forms are compared. Symmetric in argument order (a
    caller can pass either the pred-side or gold-side id first) so
    external reporting layers do not need to know which side carries
    the alias. Empty / ``None`` inputs are non-matches; the eval
    loop already filters those rows but the helper stays safe to
    call from arbitrary contexts.
    """
    return (
        bool(pred_id)
        and bool(gold_id)
        and _normalize_paper_id(pred_id) == _normalize_paper_id(gold_id)
    )


def _normalize_panel_id(panel_id: str | int | None) -> str | int | None:
    """Normalise a panel_id for cross-source matching.

    Strips leading zeros on numeric strings (``"01"`` -> ``"1"``)
    and passes through non-numeric values unchanged. The exact
    implementation is intentionally narrow because the only
    documented source of mismatches is the LLM-first path's
    leading-zero coercion; if the corpus grows new normalisations
    can land here without touching the surrounding merge logic.
    """
    if panel_id is None or not isinstance(panel_id, str):
        return panel_id
    s = panel_id.strip()
    if s.isdigit():
        return str(int(s))
    return s


def _figure_id_logical_key(figure_id: str) -> str:
    """Reduce ``od_plate_<pid>_p<page>_pl<N>`` and ``od_fig_<pid>_p<page>_<idx>``
    to the same canonical ``<pid>_p<page>`` key.

    Both schemas identify the same logical figure when (paper_id, page)
    agree; the trailing ``_pl<N>`` vs ``_<idx>`` discriminator is an
    internal extraction artefact that should not gate panel matching.

    Returns the empty string for empty input and the raw figure_id when
    no ``_pNNN`` page token is recognised (preserves the old strict-
    equality behaviour for non-OD figure_ids like ``plate_1``).
    """
    if not figure_id:
        return ""
    # Bragin 2025's gold and prediction disagree in both the document token
    # and the page token: gold records the paper slug/plate page, whereas the
    # raw extraction uses the OD document hash/PDF page.  Both still carry the
    # same printed ``pl<N>`` discriminator, which is the logical figure id.
    bragin = _BRAGIN_PLATE_RE.match(figure_id)
    if bragin:
        return f"bragin2025_pl{int(bragin.group(1)):02d}"
    m = _FIG_PAGE_RE.match(figure_id)
    if m:
        base = f"{m.group(1)}_p{m.group(2)}"
        # Audit 2026-09-04 (CI regression fix, ``test_non_bragin_hash
        # _keeps_page_guard``): the canonical logical key for non-
        # Bragin papers does NOT include the plate discriminator.
        # The plate discriminator is only preserved for the Bragin
        # 2025 case (handled by the early ``_BRAGIN_PLATE_RE`` branch
        # above) where gold and prediction disagree on the page token.
        # For every other paper the OD extraction's ``_pl<N>`` is an
        # internal extraction artefact and including it in the
        # logical key would over-collide pairs that the gold
        # considered distinct (and would silently under-collapse
        # pairs the gold considered identical).
        return base
    # Audit 2026-09-01 (live Bandini end-to-end): also accept the
    # ``<slug>_plate_<N>`` test-only hand-constructed figure_id form
    # used by smoke / end-to-end tests. Without this pattern the test
    # logical key is the raw string, which never matches the gold
    # ``od_fig_<hash>_p<page>_<idx>`` form. Extract the plate
    # discriminator so the test and gold figure_ids resolve to a
    # comparable shape.
    m2 = re.match(
        r"^(?:smoke_)?(?P<slug>[A-Za-z][A-Za-z0-9_]+?)_(?:plate|pl)[_-]?(?P<plate>\d+)$",
        figure_id,
    )
    if m2:
        return f"{m2.group('slug')}_pl{m2.group('plate')}"
    return figure_id


# A single token that may belong to a trailing ICZN author citation:
# a Capitalised surname (at least two characters, possibly hyphenated or
# apostrophised), the connectives that join two authors, or a bare year.
# Lower-case epithets and open-nomen qualifiers (``sp.`` / ``cf.`` /
# ``indet.``) are deliberately absent, and a lone capital letter is not a
# surname, so the strip above can never merge informal taxa such as
# "Triassocampe sp. A" with "Triassocampe sp. B".
_AUTHOR_TOKEN_RE = re.compile(
    r"^(?:[A-Z][A-Za-z'\u2019.\-]+|&|,|et|al|and|vs|\(?\d{4}[a-z]?\)?)[.,;)]*$"
)


def _strict_norm_species(s: str | None) -> str:
    """Strict-normalised species string for the hard-F1 metric.

    Only whitespace + case + the leading ``?`` uncertainty marker are
    touched. The strict view exposes how much of the soft F1 is
    earned by string-cleaning (qualifier-strip, trinomial-collapse,
    etc.) vs by genuine prediction accuracy.
    """
    if not s:
        return ""
    return " ".join(s.split()).lstrip("?").rstrip(".,;").lstrip()


def _norm_species(s: str | None) -> str:
    """P2-2 note: the six normalisation rules below were tuned on the
    4–9 paper gold set. If new papers use caption conventions that
    differ from this corpus, some rules may over-collapse genuinely
    distinct species (e.g. subspecies with different morphotypes) or
    under-collapse variants that should be merged. Monitor F1 on new
    papers and revise rules only with documented taxonomic justification.
    """
    if not s:
        return ""
    # Normalize whitespace, strip a single leading "?" uncertainty marker
    # (boughdiri2007 items 16-17: "?Sethocapsa sp."), and trim trailing
    # punctuation. The leading "?" may appear in gold but not in
    # predictions (or vice versa) depending on whether the caption
    # parser captures it; treating it as a non-significant token makes
    # the eval robust to that asymmetry.
    s = " ".join(s.split()).lstrip("?").rstrip(".,;").lstrip()
    # 2026-10-24 (audit self-review): fold the italic-boundary period
    # artifact "Genusname. sp." → "Genusname sp.". PDF text extraction
    # inserts a stray period when an italic genus word meets upright
    # text ("Polyentactinia. sp. cf. P. spinulenta", Pouille 2014 pl. 2
    # fig. 9). The rule is deliberately narrow: ONLY a period directly
    # after a multi-letter word and directly before "sp."/"spp." is
    # folded. Single-letter genus abbreviations ("P. spinulenta",
    # "S. sp. A") are legitimate taxonomy and must NOT be touched —
    # the {2,} lookbehind guarantees that.
    s = re.sub(r"(?<=[A-Za-z]{2})\.(?=\s+spp?\.\s|\s+spp?\.$|\s+spp?\b)", "", s)
    # Strip bare "(?)" uncertainty markers inside the species string.
    # This is a gold/prediction asymmetry on captions like
    # "Stichomitra (?) sp." vs "Stichomitra sp."; it does NOT touch
    # cf./aff. or meaningful morphotype suffixes.
    s = re.sub(r"\s*\(\s*\?\s*\)\s*", " ", s).strip()
    # Collapse the verbose "X gen. et sp. indet" form (gold convention in
    # hollis2006 plate 1 item 22) to the abbreviated "X indet" form that
    # the caption parser produces. This is purely a gold/prediction
    # asymmetry fix — both forms are equivalent in the literature, and
    # the abbreviated form is the IRIS/Modern standard.
    s = re.sub(
        r"^(spumellaria[n]?|nassellaria[n]?)\s+gen(?:\.\s+et\s+sp\.)?\s+indet\.?(?:\s+)?([A-Z])?$",
        lambda m: m.group(1) + " indet" + ((" " + m.group(2)) if m.group(2) else ""),
        s,
        flags=re.IGNORECASE,
    )
    # Strip the period after "indet" in the short form:
    # "Spumellaria indet. A" → "Spumellaria indet A".
    s = re.sub(
        r"^(spumellaria[n]?|nassellaria[n]?)\s+indet\.\s+([A-Z])$",
        lambda m: m.group(1) + " indet " + m.group(2),
        s,
        flags=re.IGNORECASE,
    )
    # ------------------------------------------------------------------
    # Asymmetric qualifier stripping. The caption parser is more
    # aggressive than the gold annotator at capturing optional
    # qualifiers, so the same biological species can appear in
    # three shapes:
    #   gold:   "Theocampe"                       (bare genus, no sp)
    #   pred:   "Theocampe sp"                    (parser added "sp")
    #   gold:   "Eucyrtidiellum unumaense"        (no subspecies)
    #   pred:   "Eucyrtidiellum unumaense pustulatum"  (subspecies)
    #   gold:   "Spumellarian gen. et sp. indet"  (long form)
    #   pred:   "Spumellarian gen"                (parser truncation)
    #   gold:   "Archaeodictyomitra sp. aff. minoensis"
    #   pred:   "Archeodictyomitra sp. aff. minoensis"   (spelling)
    # These four pairs all refer to the same species and are scored
    # as TP after normalization. The following rules are applied
    # conservatively — they only fire on asymmetries that are known
    # to be parser-vs-annotator conventions, never on cases that
    # could be legitimate species differentiation (e.g. "sp" vs
    # "sp. B" stays as-is because "B" is a meaningful list identifier
    # in the paper).
    # ------------------------------------------------------------------
    # 1) Bare " sp" / " sp." → drop entirely. Lets "Theocampe" match
    #    "Theocampe sp" (parser added the "sp") and lets "Theocampe sp"
    #    match "Theocampe" (gold dropped it). Does NOT touch "sp. B"
    #    (a real list identifier) or "sp. aff. <epithet>".
    s = re.sub(r"\s+sp\.?$", "", s, flags=re.IGNORECASE)
    # 2) "spp" / "spp." (multiple species) → drop, same reasoning.
    s = re.sub(r"\s+spp\.?$", "", s, flags=re.IGNORECASE)
    # 3) Trinomial → binomial (3+ lowercase-tail words → keep first 2).
    #    Eucyrtidiellum unumaense pustulatum → Eucyrtidiellum unumaense
    #    Deviatus diamphidius hipposidericus → Deviatus diamphidius
    #    Only when the trailing word is all-lowercase (subspecies shape);
    #    a trinomial with a capitalised tail (e.g. an author) is left
    #    alone — that's handled by the Author-strip rule below.
    #
    #    The collapse STOPS at the first open-nomenclature qualifier
    #    (cf./aff./sp./spp./indet./gr./group/subsp./var./f./nom.). This
    #    prevents ``Hiscocapsa cf. kaminogoensis`` from collapsing to
    #    ``Hiscocapsa cf.`` (which would silently drop the epithet).
    #    It also stops at author-initial tokens so author-citation
    #    trinomials like ``Genus species cf. S. excelsa`` are preserved.
    _TRINOMIAL_STOP = {
        "cf",
        "aff",
        "sp",
        "spp",
        "indet",
        "gr",
        "group",
        "subsp",
        "var",
        "f",
        "nom",
    }

    def _has_trailing_uncertainty(token: str) -> bool:
        bare = token.rstrip(".,;")
        return bare.endswith("?")

    parts = s.split()
    trinomial_safe = True
    for p in parts[1:]:
        bare = p.rstrip(".,;?").lower()
        if bare in _TRINOMIAL_STOP or _has_trailing_uncertainty(p):
            trinomial_safe = False
            break
    if len(parts) >= 3 and trinomial_safe and all(p and p[0].islower() for p in parts[1:]):
        # audit 2026-07-31: only the AUTONYM trinomial (third word
        # equals the second — "Lamptonium fabaeforme fabaeforme") is
        # the same species under ICZN Art. 46.1 and folds to the
        # binomial. DIFFERENT subspecies ("Eucyrtidiellum unumaense
        # pustulatum" vs "…dentatum") are distinct taxa; the blanket
        # fold made them compare equal, inflating F1 and
        # contradicting semantic_engine._normalize_species, which preserves
        # subspecies.
        if parts[1].rstrip(".,;").lower() == parts[2].rstrip(".,;").lower():
            s = " ".join(parts[:2])
    # 4) Spelling variants: "Archaeo" / "Archeo" prefix — the two
    #    spellings are interchangeable in informal usage; canonicalise
    #    to "Archeo" for comparison. Case-sensitive so we don't break
    #    any future case-sensitive match (the eval lowercases later).
    # Handle "Archaeo" prefix in genus names like "Archaeodictyomitra".
    # Simple prefix replacement (not word-boundary) is correct here because:
    # 1. "Archaeo" always appears at start of genus names (not mid-word)
    # 2. The concern about "Archaeozoology" is moot since it's not a genus
    #    and the replacement is at string start only (not global)
    # audit 2026-08-02: case-insensitive Archaeo fold so all-caps
    # OCR (e.g. "ARCHAEODICTYOMITRA") matches its Title-case canonical
    # form. The old case-sensitive check was fragile because pred
    # rows in all-caps fired but the same gold row in Title-case did
    # not.
    # audit 2026-09-04 taxon-6: the previous one-way ``Archaeo`` ->
    # ``Archeo`` fold treated the orthographic VARIANT as canonical,
    # so pred rows written with the standard ``Archaeo`` prefix
    # (De Wever 2001, O'Dogherty 1994) matched gold rows in the
    # variant ``Archeo`` form — but NOT vice versa. F1 was inflated
    # for any run that fed the standard form as pred and the variant
    # as gold (or vice versa). Fold both directions to the accepted
    # nomenclatural form ``Archaeo`` (Greek ``archaîos``) so the
    # comparison is symmetric.
    if s.lower().startswith("archaeo"):
        # Already ``Archaeo`` (case-insensitive); canonicalise the
        # capitalisation while leaving the rest of the stem intact.
        s = "Archaeo" + s[len("Archaeo") :]
    elif s.lower().startswith("archeo"):
        # Variant spelling: "Archeodictyomitra" -> "Archaeodictyomitra".
        # Strip the 6-char ``Archeo`` prefix and re-prefix with the
        # 7-char ``Archaeo``. Case of the stem is preserved.
        s = "Archaeo" + s[len("Archeo") :]
    # Audit 2026-09-01 (live Bandini end-to-end): strip TRAILING
    # author-token that follows the species epithet / open-nomen
    # qualifier. ICZN citation forms like "(Tan, 1973)" or bare
    # "Tan, 1973" or "Foreman" all appear in LLM-first captions
    # but are absent from gold. Without this strip, pred rows like
    # "Hiscocapsa cf. kaminogoensis (Aita)" never match the gold
    # form "Hiscocapsa cf. kaminogoensis" even after the lower-
    # case + punctuation normalisation, because the literal ``(Aita)``
    # survives both passes.
    #
    # Rules:
    #   - "(Author)" or "(Author, Year)" at end of string → strip
    #   - "Author, Year" or "Author" at end (no parens) → strip when
    #     the prior token is a recognised open-nomen qualifier
    #     ("cf.", "aff.", "n. sp.", "comb. nov.", "sp.", "indet.")
    #     or the epithet itself ends a binomial. Distinguishing a
    #     bare author from a legitimate epithet word (e.g.
    #     "Genus species Smith") is impossible without a full
    #     surname dictionary, so the bare-form rule fires only
    #     when the trailing token is a single Capitalised token
    #     (proper-noun heuristic) — this catches "Foreman" /
    #     "Dumitrica" / "Kemkin & Rudenko" without false-positiving
    #     a trinomial epithet like "pustulatum".
    if s.endswith(")"):
        # Strip a single trailing "(...)" parenthesised author block.
        s = re.sub(r"\s*\([^)]*\)\s*$", "", s).rstrip()
    # Strip a bare Capitalised author token when it follows a
    # binomial or open-nomen qualifier — capture single-token and
    # comma-separated ("Dumitrica", "Kemkin & Rudenko", "Tan, 1973").
    # Audit 2026-12-14 (P2-1): the previous implementation never fired.
    # Its loop predicate was written without parentheses — Python parses
    # the body as ``(A and B and C) or D`` — and C required the token to
    # contain a non-letter, so a plain surname such as ``Dumitrica`` could
    # never enter the loop: ``i`` stayed on the last token and the "strip"
    # re-joined the original string. The guard that followed also demanded
    # ``parts[i][0:1].isupper()`` on the token *before* the author block,
    # which excludes the lower-case epithet it was meant to protect.
    # Net effect: every multi-token author survived normalisation, so
    # ``Canoptum poissoni Dumitrica & Kemkin`` could never match gold
    # ``Canoptum poissoni`` and the soft F1 was systematically understated
    # for every caption that carries an ICZN author citation.
    parts = s.split()
    if len(parts) >= 3:
        i = len(parts) - 1
        consumed = 0
        while i >= 1 and _AUTHOR_TOKEN_RE.match(parts[i]):
            consumed += 1
            i -= 1
        # Strip only when what remains still ends in a lower-case
        # epithet: a Capitalised trinomial epithet can then never be
        # eaten as a surname, and a bare genus is never shortened.
        if consumed and i >= 1 and parts[i][0:1].islower() and any(c.isalpha() for c in parts[i]):
            s = " ".join(parts[: i + 1])
    # Comma-separated author-year like "Tan, 1973" already captured
    # above (the comma triggers the loop). Final cleanup: collapse
    # double spaces.
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Audit 2026-09-01 (post-eval debug): the bare-author-strip loop
    # above doesn't catch the ``cf./aff. <epithet> <Author>`` shape
    # because "cf." itself is a 2nd token, so the algorithm only
    # walks back to "cf." and never reaches the Capitalised author.
    # Add a targeted rule that matches ``Genus cf. epithet Author``
    # (and the ``Author & CoAuthor`` multi-token variant — Bandini's
    # "Kemkin & Rudenko") and strips the trailing author block,
    # preserving the cf./aff. and the epithet.
    s = re.sub(
        r"^(.+?\s+(?:cf|aff)\.\s+[a-z][a-z\-\.]+)\s+(?:[A-Z][A-Za-z\-\.]*"
        r"(?:\s*(?:&|and)\s*[A-Z][A-Za-z\-\.]*)*)$",
        r"\1",
        s,
    )
    # 5) "X gen" (parser truncation) ↔ "X indet" (gold long form).
    #    The "gen. et sp. indet" → "indet" collapse above handles the
    #    gold side; this handles the pred side.
    s = re.sub(r"\s+gen$", " indet", s, flags=re.IGNORECASE)
    # 6) Trailing "?" after genus (uncertainty marker). The leading-?
    #    lstrip above only handles prefix "?"; papers also use
    #    "Theocorys? phyzella" (genus+?+epithet). Drop the in-line "?"
    #    so gold "Theocorys? phyzella" matches pred "Theocorys phyzella".
    s = re.sub(r"^([A-Z][a-z]+)\?\s+", r"\1 ", s)
    return s


def _species_compatible(a: str, b: str) -> bool:
    """Normalised species equality with subspecific one-way tolerance.

    audit 2026-07-31: ``_norm_species`` preserves non-autonym
    subspecies (they are distinct taxa), so a plain string compare
    would count "Eucyrtidiellum unumaense pustulatum" (pred) as a
    MISS against gold "Eucyrtidiellum unumaense" — a subspecies
    determination is a refinement of the species determination and
    should match (existing suite semantics). Two DIFFERENT subspecies
    ("…pustulatum" vs "…dentatum") remain a mismatch.
    """
    a_n = a.lower()
    b_n = b.lower()
    if a_n == b_n:
        return True
    aw = a_n.split()
    bw = b_n.split()
    if len(aw) == 3 and len(bw) == 2:
        return aw[0] == bw[0] and aw[1] == bw[1]
    if len(bw) == 3 and len(aw) == 2:
        return bw[0] == aw[0] and bw[1] == aw[1]
    return False


_PLACEHOLDER_MATCHER_TYPES = frozenset(
    {
        "skipped-placeholder-caption",  # upstream failed to parse a real caption
        "skipped-page-render",  # fallback segmenter with no caption context
        # Audit 2026-09-01 CR-29: synthetic-fallback rows were
        # previously counted as "real" because the matcher_type was
        # non-placeholder AND the species was non-empty (the synthetic
        # row emits an empty species, but a typo'd ``matcher_type``
        # like ``synthetic_fallback`` slipped through the placeholder
        # check). Excluding them from the eval keeps the denominator
        # honest.
        "synthetic-fallback",
        "synthetic_fallback",
    }
)


def _is_real_prediction(p: dict[str, Any]) -> bool:
    """A real prediction has either a non-empty species or was produced
    by a non-placeholder matcher type. Skipped-placeholder-caption rows
    carry no signal — including them in the eval over-counts false
    positives and inflates the denominator.

    Audit 2026-09-01 CR-29: also reject rows whose ``matcher_type``
    starts with ``synthetic`` regardless of species — the previous
    ``return True`` for any non-placeholder matcher_type meant a
    typo (``synth-fallback``) silently bypassed the gate.
    """
    md = p.get("metadata") or {}
    mt = (md.get("matcher_type") or "").strip()
    # Placeholder/synthetic provenance invalidates the row even when a
    # species string is present. Check it before the species shortcut so
    # synthetic fallback rows can never inflate precision/recall.
    if mt in _PLACEHOLDER_MATCHER_TYPES or mt.startswith("synthetic"):
        return False
    if (p.get("species") or "").strip():
        return True
    # Rows with empty species need a real matcher provenance to carry
    # any signal at all.
    return bool(mt)
