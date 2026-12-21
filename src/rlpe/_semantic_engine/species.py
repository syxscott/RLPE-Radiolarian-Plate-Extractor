from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

from ..semantic_engine import CaptionPair
from ..taxon import HIGHER_RANK_NAMES

# 2026-09-17 (v4 67-paper visual audit): subclass/order-level radiolarian
# names. A candidate that is ONLY one of these (optionally + "gen"/"sp.")
# is a higher-taxonomy mention, not a specimen identification. Normalized
# open-nomenclature forms ("Spumellaria gen. et sp. indet.") carry an
# indet. marker and are exempt.
# 2026-09-26 (production audit P1): canonical set moved to taxon.py so
# the finalize-stage sanitizer and this caption-stage gate cannot drift.
_HIGHER_RANK_NAMES = HIGHER_RANK_NAMES



def _normalize_species(species: str) -> str | None:
    """Canonicalize a species string to the form expected by gold annotations.

    - PRESERVE the "(?)" uncertainty marker (2026-10-24 audit — the
      previous behaviour stripped it, upgrading a tentative genus
      assignment to a firm one; the eval layer folds it independently):
        "Ferresium (?) sp." -> "Ferresium (?) sp." (unchanged)
        "Canutus (?) beehivensis" -> "Canutus (?) beehivensis" (unchanged)
    - Strip "sensu <Author> ..." tails:
        "Tetraporobracchia sp. C sensu" -> "Tetraporobracchia sp. C"
        "Globolaxtorum sp. B (?) sensu Tekin 1999" -> "Globolaxtorum sp. B"
    - Normalize Spumellaria / Nassellaria "gen. et sp. indet." forms:
        "Spumellaria gen. et sp. indet." -> "Spumellaria indet."
        "Nassellaria gen. et sp. indet." -> "Nassellaria indet."
        Note: "Spumellaria gen" / "Nassellaria gen" (bandini 2011
        convention) is preserved as-is — different gold uses different
        conventions.
    - Strip trailing bare " gr" (no period) — bandini 2011 uses
        "mitra gr." / "maxwelli gr." subgenus-group markers; gold
        records species-only ("Archaeodictyomitra mitra",
        "Transhsuum maxwelli"). Hollis 2006's period form
        "Haliomma gr. b" / "Haliomma gr. A-K47/4" is preserved.
    - Strip trinomial tails: bandini 2011 gold records species-only
        even when the caption has subspecies ("unumaense pustulatum",
        "diamphidius hipposidericus"); we trim those. Hollis 2006
        genuinely uses trinomials ("Lamptonium fabaeforme fabaeforme")
        and those are preserved (we only trim when the second epithet
        is a single token that doesn't itself appear as a
        species/identifier in any gold record; conservative: skip
        when in doubt, only trim " <word>" after a cf./aff./species
        epithet IF the result is 2 tokens ending in plain lowercase).
    - Strip " sp. A" / " sp. B" letter-group markers (danelian 2006,
        beccaro 2006 gold uses bare "sp"):
        "Archaeodictyomitra sp. A" -> "Archaeodictyomitra sp"
        "Pseudoeucyrtis sp. B" -> "Pseudoeucyrtis sp"
        Note: baum 2008's "Globolaxtorum sp. A" is gold-preserved
        (different corpus convention) — see comment below.
    - Drop trailing ".,;" punctuation.
    - Restore the trailing period on "sp." / "spp." / "indet." / "nov." /
      "gen." (the trailing-punctuation strip would otherwise drop it).

    Returns the normalized string, or None if the result is empty.
    """
    s = species.strip()
    if not s:
        return None
    # Audit 2026-09-04 taxon-2: the OCR character-level normalizer
    # (l/1, I/l, macrons) previously had zero production call sites —
    # mangled LLM output ("Sponguru1", "Archaeodictyomitrā") was
    # exported verbatim. Apply it before any gold-shape rule so the
    # structured passes below see clean ASCII.
    s = _compat._normalize_ocr_chars(s)
    # Phase 6D audit 2026-08-19 NIT-4: collapse runs of whitespace
    # *before* any downstream regex so the per-corpus suffix rules
    # (gen/sp/gr stripping, parens folding, etc.) see a single-spaced
    # input. The previous code only collapsed at the very end, which
    # meant a malformed ``"Entactinia   sp."`` (3 spaces, a common
    # OCR tabular artefact) would survive all the structured-rule
    # passes unchanged and only be normalised when the final
    # ``re.sub(r"\s+", " ", s)`` ran. Collapsing early is also a
    # defensive guard against future regex additions that don't
    # anticipate multi-space input.
    s = _compat.re.sub(r"\s+", " ", s)
    # Collapse "Spumellaria gen. et sp. indet." (and the OCR variant
    # "Spumellaria gen, et sp. indet.") to the abbreviated form that
    # gold uses. The BAUMGARTNER_CLAUSE_RE captures "Spumellaria gen"
    # because the regex stops at the first space (since "et" is
    # lowercase and the epithet shape is "sp." with period). The
    # gold labels in baum are "Spumellaria indet. A" /
    # "Spumellaria indet. B" etc.
    #
    # Note: the bandini 2011 corpus uses the *abbreviated* form
    # "Spumellaria gen" / "Nassellaria gen" (no "indet.", no trailing
    # period, no identifier) — bare "Spumellaria gen" passes through
    # unchanged. The baum 2008 corpus uses "Spumellaria gen A" /
    # "Spumellaria gen. et sp. indet. A" (with identifier "A/B");
    # gold is "Spumellaria indet. A". The first pattern below folds
    # the full "gen. et sp. indet." form; the second folds the
    # abbreviated "gen <ID>" form so the trailing identifier is
    # preserved.
    s = _compat.re.sub(
        r"^(Spumellaria|Nassellaria)\s+gen\.?\,?(?:\s+et\s+sp\.?)?\s+indet\.?",
        lambda m: m.group(1) + " indet.",
        s,
        flags=_compat.re.IGNORECASE,
    )
    s = _compat.re.sub(
        r"^(Spumellaria|Nassellaria)\s+gen(?:\.|\s+et\s+sp\.)?\s+([A-Z]|\d+)$",
        lambda m: m.group(1) + " indet. " + m.group(2),
        s,
        flags=_compat.re.IGNORECASE,
    )
    # 2026-10-24 (audit): the "(?)" uncertainty marker is NO LONGER
    # stripped here. It is an ICZN-grade uncertainty statement
    # ("Ferresium (?) sp." claims the genus only tentatively) — deleting
    # it from the row-facing species upgraded a tentative determination
    # to a firm one. The evaluation layer independently folds parens and
    # "?" markers (evaluation.gold.normalize_species step 4 +
    # metrics._norm_species), so gold equality is unaffected; the
    # exporter now sees the marker the paper actually carried.
    # Strip "sensu <Author> [<year>]" tail. The tail may be empty
    # (e.g. "Tetraporobracchia sp. C sensu" with no author) or contain
    # an author/year citation. Stop at the next semicolon which begins
    # a new clause.
    s = _compat.re.sub(r"\s+sensu\b(?:\s+[^;]*)?", "", s, flags=_compat.re.IGNORECASE)
    # Strip trailing bare " gr" (no period) — bandini 2011's
    # `mitra gr` / `maxwelli gr` / `cf. maxwelli gr` forms are
    # subspecific group markers; gold records species-only. Hollis
    # 2006 uses the period form `gr.` (Haliomma gr. b, Haliomma
    # gr. A-K47/4) which is preserved by this rule (we only strip
    # the bare `gr` token, not `gr.`).
    s = _compat.re.sub(r"\s+gr$", "", s, flags=_compat.re.IGNORECASE)
    # NOTE: trinomial "epithet2" stripping (e.g. "Eucyrtidiellum
    # unumaense pustulatum" -> "Eucyrtidiellum unumaense") is
    # intentionally NOT done at this layer because the gold
    # convention differs by corpus — bandini 2011 gold records
    # species-only (5 cases: "mitra gr", "maxwelli gr",
    # "unumaense pustulatum", "diamphidius hipposidericus",
    # "cf. maxwelli gr"), but beccaro 2006 gold KEEPS trinomials
    # ("Eucyrtidiellum unumaense dentatum", "Mirifusus dianae
    # minor", "Ristola altissima nodosa") and hollis 2006 gold
    # KEEPS the trinomial autonym ("Lamptonium fabaeforme
    # fabaeforme"). A global 3-token-strip rule would mis-align
    # beccaro's 3 panels and hollis's autonym. Only the bare " gr"
    # tail (subgenus group marker) is stripped, which is unique to
    # bandini. The 2 bandini "pustulatum" / "hipposidericus"
    # trinomial cases are accepted as residual mismatches; fixing
    # them requires paper_id-aware normalize or a caller-side
    # decision.
    # NOTE: stripping " sp. A" / " sp. B" letter-group markers is
    # intentionally NOT done here because the gold convention differs
    # by corpus — danelian 2006 and beccaro 2006 use bare "sp"
    # (1 mismatch each), while baum 2008 KEEPS the letter
    # ("Globolaxtorum sp. A" / "Tetraporobracchia sp. C" /
    # "Williriedellum sp. S"). A global rule would mis-align baum's
    # 6 panels. The 2 mismatches in danelian/beccaro are accepted as
    # a corpus-convention difference; fixing them requires a
    # paper_id-aware normalize or a caller-side decision.
    # Drop any remaining trailing punctuation and whitespace.
    s = s.strip().strip(",;.")
    # Restore the trailing period on "sp" / "spp" / "indet" / "nov".
    # The eval harness strips trailing period before comparing to
    # gold, so this rule does not change the aggregate F1 for
    # bandini/danelian/beccaro (which use bare "sp" in gold) — it
    # just keeps the captured string in the form the rest of the
    # pipeline and the historical test suite expects. Hollis/baum
    # "gr." / "indet." / "sp. A" are preserved by the
    # "no period after ." lookahead `(?!\.)`.
    s = _compat.re.sub(r"\b(sp|spp|indet|nov)\b(?!\.)", r"\1.", s)
    s = _compat.re.sub(r"\s+", " ", s)
    return s or None



def _species_candidate_rejected(species: str) -> str | None:
    """Return a rejection reason when a regex-captured "species" candidate
    is not plausible binomial nomenclature, else ``None``.

    2026-09-11 caption-pairing quality fix: ``_CAPTION_CLAUSE_RE``'s genus
    branch matches any Capitalised word and its epithet branch any
    lowercase word (minus open-nomenclature keywords), so prose captions
    like ``"Fig. 2. Asselian and Sakmarian radiolarians of the Lower
    Permian South Urals ..."`` produced the non-species ``"Asselian and"``
    — which then propagated into ``matches.jsonl`` and the panel image
    file names. Two cheap guards kill it:

    * **stopword tokens** — ``association._TAXON_STOP_WORDS`` (which
      contains "and") is already applied on the taxon-entity paths but
      was never applied to the clause-regex candidates;
    * **geologic-time genus** — "Asselian" / "Sakmarian" are ICS stage
      names; ``stratigraphy.classify_age_string`` identifies them at
      0.95 confidence, and no legitimate genus is a bare stage name.
    """
    tokens = (species or "").split()
    if not tokens:
        return "empty"
    lowered = [t.lower().strip(".,;:()") for t in tokens]
    # 2026-09-15 (batch_2020 audit): stringified nulls ("None", "null",
    # "n/a") reaching the species field are never taxa.
    if lowered == ["none"] or lowered == ["null"] or lowered == ["na"]:
        return "stringified_null"
    # 2026-12-20 live-test fix (Zhang 2021): share the finalize sanitizer's
    # lexical gate so LLM-first / caption-parser candidates cannot ship
    # descriptive phrases or lithology / figure-furniture words as species
    # ("Boundary between", "Chert interbedded", "Siliceous sponge spicules").
    try:
        from ..taxon import non_taxon_reason

        _non_taxon = non_taxon_reason(species)
        if _non_taxon:
            return _non_taxon
    except Exception:  # shared gate unavailable -> skip that guard
        pass
    try:
        from ..association import _TAXON_STOP_WORDS

        if any(t in _TAXON_STOP_WORDS for t in lowered):
            return "stopword_token"
    except Exception:  # stopword set unavailable → skip that guard
        pass
    # 2026-09-15 (batch_2020 comparison round): non-plate figures that
    # entered the species pipeline minted prose taxa from map/photo
    # captions — observed "River basin" (a field-section figure legend)
    # and "Siberian abundance" (title-page running text). None of these
    # common geography/ecology nouns can appear inside a valid binomial:
    # a candidate built only of such words is prose, and ANY word from
    # the hard-impossible set is equally impossible as genus or epithet.
    _PROSE_NOUNS = {
        "river",
        "creek",
        "basin",
        "abundance",
        "section",
        "boundary",
        "massif",
        "terrane",
        "map",
        "figure",
        "fig",
        "plate",
        "sample",
        "specimen",
        "specimens",
        "scale",
        "area",
        "areas",
        "data",
        "assemblage",
        "spectrum",
        "core",
        "sediments",
        "water",
        # 2026-09-15 (external review): lithology / rock terms minted from
        # columnar-section legends ("Struganik limestone") and figure-word /
        # layout fragments ("Legend same", "Field photographs") that passed
        # the shape checks because they look like Capitalised + lowercase
        # binomials. None can be a genus or epithet.
        "limestone",
        "limestones",
        "sandstone",
        "sandstones",
        "clay",
        "clays",
        "marl",
        "marls",
        "chert",
        "silex",
        "radiolarite",
        "radiolarites",
        "flysch",
        "shale",
        "shales",
        "conglomerate",
        "calcarenite",
        "legend",
        "correlation",
        "photographs",
        "photograph",
        "photo",
        "view",
        "same",
        "when",
        "only",
        "single",
        "optical",
        "field",
        "black",
        "hard",
        "detail",
        "details",
        "overview",
        # 2026-09-17 (v4 67-paper visual audit): legend / chart / map
        # annotation words minted as species on figure-heavy pages.
        "lined",
        "fields",
        "transport",
        "oxygen",
        "sites",
        "composition",
        "divisions",
        "integrated",
        "history",
        "article",
        "research",
        "paper",
        "extending",
        "arrows",
        "strata",
        "images",
        "matrix",
        "layer",
        "layers",
        "numbers",
        "coastal",
        "calcare",
        "coralline",
        "sand",
        "insights",
        "there",
        "was",
        "gate",
        "studied",
    }
    _HARD_PROSE_NOUNS = {
        "abundance",
        "basin",
        "creek",
        "terrane",
        "massif",
        "sediments",
        # 2026-09-15 (external review): impossible as taxon name components.
        "limestone",
        "sandstone",
        "legend",
        "correlation",
        "photographs",
        "flysch",
        "radiolarite",
        # 2026-09-17 (v4 audit): impossible anywhere in a binomial.
        "paper",
        "article",
        "research",
        "images",
        "matrix",
        "oxygen",
        "transport",
        "history",
    }
    if lowered and all(t in _PROSE_NOUNS for t in lowered):
        return "prose_noun_candidate"
    if any(t in _HARD_PROSE_NOUNS for t in lowered):
        return "prose_noun_candidate"
    # 2026-09-15 (external review): connective/preposition words inside a
    # candidate ("Correlation of", "When only") are caption prose, never
    # binomial components — valid open-nomenclature forms (sp. aff. C. x,
    # gen. et sp. indet.) never contain these bare tokens.
    _INTERIOR_STOPWORDS = {
        "of",
        "the",
        "and",
        "from",
        "with",
        "only",
        "same",
        "at",
        "in",
        "into",
        "was",
    }
    if any(t in _INTERIOR_STOPWORDS for t in lowered[1:]):
        return "interior_stopword"
    # Truncated open-nomenclature candidates ("Cyclastrum sp. aff" with no
    # compared genus after aff./cf.) are caption parse fragments; a complete
    # form always names the genus being compared.
    if lowered[-1] in {"aff", "cf"}:
        return "truncated_open_nomenclature"
    # 2026-09-17 (v4 67-paper visual audit): internal parser markers leaked
    # into species fields when the Stage-4.5 prompt context concatenated
    # CaptionPair.notes and the model parroted them back
    # ("Archaeodictyomitra regex_fallback_composite"). Exit gate — no
    # internal diagnostic token may ever ship as a taxon.
    joined = " ".join(lowered)
    if any(
        mark in joined
        for mark in ("regex_fallback", "_composite", "_fallback", "llm_vision", "regex_only")
    ):
        return "internal_marker"
    # 2026-09-17 (v4 audit): legend/figure fragments shaped like
    # "-ly adverb + -ed participle" ("Horizontally lined", "Integrated
    # printed") are layout descriptions, never binomials.
    if len(lowered) == 2 and lowered[0].endswith("ly") and lowered[1].endswith("ed"):
        return "legend_fragment"
    # 2026-09-17 (v4 audit): higher-rank names (subclass/order) with no real
    # epithet ("Nassellaria gen", "Spumellaria") are class-level mentions,
    # not specimen identifications. The normalized open-nomenclature forms
    # ("Spumellaria gen. et sp. indet.") are handled earlier and keep their
    # indet. marker, so anything reaching here without one is a fragment.
    if len(lowered) == 1 and lowered[0].rstrip("?").rstrip(".") in _compat._HIGHER_RANK_NAMES:
        return "higher_rank_name"
    if (
        len(lowered) == 2
        and lowered[0].rstrip("?").rstrip(".") in _compat._HIGHER_RANK_NAMES
        and lowered[1] in {"gen", "gen.", "sp", "sp."}
    ):
        return "higher_rank_name"
    try:
        from ..stratigraphy import classify_age_string

        cls = classify_age_string(tokens[0])
        if (
            cls is not None
            and cls.rank in {"age", "epoch", "period", "era", "eon"}
            and cls.confidence > 0
        ):
            return "geologic_time_term"
    except Exception:  # stratigraphy unavailable → skip that guard
        pass
    return None



def _reject_non_taxon_pairs(pairs: list[CaptionPair]) -> list[CaptionPair]:
    """Filter regex-parsed caption pairs whose species candidate fails the
    plausibility gate (:func:`_species_candidate_rejected`). Rejections are
    logged at DEBUG so the remaining gaps stay auditable."""
    kept: list[CaptionPair] = []
    for p in pairs:
        reason = _compat._species_candidate_rejected(p.species)
        if reason:
            _compat.logger.debug(
                "regex caption pair rejected (%s): labels=%s species=%r raw=%r",
                reason,
                p.labels,
                p.species,
                p.raw_text[:80] if p.raw_text else "",
            )
            continue
        kept.append(p)
    return kept



def _norm_for_support(text: str) -> str:
    """Normalise text for species-support lookups: fold PDF ligatures,
    lowercase, strip every non-alphanumeric char."""
    text = _compat.unicodedata.normalize("NFKD", text or "")
    for lig, rep in (("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi"), ("ﬄ", "ffl")):
        text = text.replace(lig, rep)
    return _compat.re.sub(r"[^a-z0-9]", "", text.lower())



# 2026-09-17 (v4 audit): completion helper for truncated epithets.
# "Heliocryptocapsa pera" — the epithet is a strict prefix of the intact
# word "perapediensis" in the same caption. When the caption contains a
# word that extends the epithet by 2+ more letters, complete it.
def complete_truncated_epithet(species: str, context_text: str | None) -> str:
    """Return `species` with a truncated epithet completed from the context.

    No-op when the species is a single word, an open-nomenclature form, or
    when no strictly-elongating continuation of the epithet exists in the
    context. Conservative by design: only completions where the context
    word = epithet + lowercase letters are applied.
    """
    if not species or not context_text:
        return species
    words = species.split()
    if len(words) < 2:
        return species
    epithet = words[-1].strip(".,;:()")
    base = epithet.rstrip(".?")
    if len(base) < 4 or not base.isalpha() or not base.islower():
        return species
    # Attestation guard: if the SHORT epithet itself occurs standalone in
    # the caption, the identification is presumably complete — completing
    # it from a longer neighbour ("aura" vs "auranticum") would corrupt a
    # valid name.
    if _compat.re.search(rf"\b{_compat.re.escape(base)}\b", context_text):
        return species
    # 2026-09-17 (parse review): a completion candidate must belong to the
    # SAME taxon mention — require the genus to appear within 60 chars
    # before the longer word. Otherwise "Haliomma aura" + "the auranticum
    # zone" rewrites a valid epithet from an unrelated chronozone name.
    genus_word = words[0].rstrip(".,;:()?")
    pat = _compat.re.compile(rf"{_compat.re.escape(genus_word)}[^.|;]{{0,60}}?\b{_compat.re.escape(base)}([a-z]{{2,}})\b")
    for m in pat.finditer(context_text):
        full = base + m.group(1)
        words[-1] = words[-1].replace(epithet, full, 1)
        return " ".join(words)
    return species



def species_supported_by_text(species: str | None, context_text: str | None) -> bool:
    """True when the species string is supported by its source text.

    2026-09-15 (batch_2020 audit, Hernandez-Almeida FAIL): LLM caption
    parsing is prompted to return a full binomial, so a caption that only
    carries the abbreviation "A. setosa" got expanded from model world
    knowledge into a real-but-WRONG genus ("Acanthodesmia setosa" — the
    paper's taxon is Amphimelissa setosa).

    Gate: the GENUS must occur in the context text (normalized: PDF
    ligatures/linebreaks/punctuation folded). Abbreviated-caption cases
    pass only when the full genus appears elsewhere in the SAME context
    (caption + page text) — expansion of "X. epithet" must self-verify
    against the paper's own wording, otherwise the row is dropped.
    Genus-level swaps inside one caption are the association layer's
    job, not this gate's.

    Open-nomenclature forms ("gen. et sp. indet.", "Parvicingula sp.")
    and paper-native descriptive labels return True — they come from the
    source verbatim and have no expansion to verify.
    """
    words = _compat.re.findall(r"[A-Za-z][A-Za-z-]*", species or "")
    if not words:
        return True
    low = [w.lower().strip("-") for w in words]
    skip = {"sp", "spp", "cf", "aff", "nov", "gr", "gen", "et", "juv"}
    content = [w for w in low if w not in skip]
    if not content or "indet" in low:
        return True  # "sp." / "gen. et sp. indet." — nothing to expand
    genus = content[0]
    n_ctx = _compat._norm_for_support(context_text)
    if not n_ctx:
        return True  # no context available → other layers must judge
    if _compat._norm_for_support(genus) in n_ctx:
        return True
    # 2026-09-15 (softening): OCR print defects and LLM spelling
    # corrections ("Williriedelum" → "Williriedellum") fail the exact
    # match — accept a near-identical context word (ratio ≥ 0.9). For
    # an 8+ letter genus a 0.9 cutoff cannot smuggle in a different
    # real genus.
    try:
        from difflib import get_close_matches

        ctx_words = _compat.re.findall(r"[A-Za-z]{4,}", context_text or "")
        if get_close_matches(genus, [w.lower() for w in ctx_words], n=1, cutoff=0.9):
            return True
    except Exception:
        pass
    return False



def stamp_epithet_attestation(
    metadata: dict | None, species: str | None, context_text: str | None
) -> None:
    """Flag (never drop) a species whose epithet appears nowhere in the
    attested text.

    2026-10-25 (round-6 P1): the epithet gate added 2026-10-24 was wired
    into the Stage-4 per-panel path only — the DEFAULT LLM-first row
    builder, the multi-plate enricher and the gemma fallback writers
    shipped species with no epithet check at all. This shared helper
    stamps ``epithet_not_in_text`` + ``needs_review`` wherever a species
    reaches a row, so consumers filtering on the review flag see every
    unattested epithet regardless of which writer produced it.
    """
    if metadata is None or not species:
        # NOTE: ``metadata is None`` — an EMPTY dict is a valid target
        # (the caller's freshly-built metadata), only a missing one is
        # not. Truthiness here would make the helper a no-op everywhere.
        return
    try:
        verdict = _compat.epithet_supported_by_text(species, context_text)
    except Exception:
        return
    if verdict is False:
        reasons = metadata.setdefault("review_reasons", [])
        if "epithet_not_in_text" not in reasons:
            reasons.append("epithet_not_in_text")
        metadata["needs_review"] = True



def epithet_supported_by_text(species: str | None, context_text: str | None) -> bool | None:
    """Trinary epithet attestation: ``None`` when there is no epithet to check.

    Audit 2026-10-24 (live validation): ``species_supported_by_text`` only
    ever checked the GENUS, so the most common LLM hallucination shape —
    a correct genus paired with a wrong or invented epithet — passed every
    gate. This helper checks the EPITHET of a binomial against the context
    (same normalisation + 0.9 fuzzy cutoff as the genus gate).

    Returns:
        ``None`` — nothing to attest (open nomenclature, genus-only,
        indet.); the caller must not treat this as a failure.
        ``True``  — the epithet (or a near-identical word) occurs in the
        context text.
        ``False`` — the genus was attested but the epithet appears
        nowhere in the source text: a world-knowledge completion, kept
        for recall but flagged for review by the caller.
    """
    words = _compat.re.findall(r"[A-Za-z][A-Za-z-]*", species or "")
    if len(words) < 2:
        return None
    low = [w.lower().strip("-") for w in words]
    skip = {"sp", "spp", "cf", "aff", "nov", "gr", "gen", "et", "juv", "subgen"}
    content = [w for w in low if w not in skip]
    if len(content) < 2 or "indet" in low:
        return None
    epithet = content[-1]
    if epithet in {g.lower() for g in content[:-1]}:
        return None  # malformed repeat, nothing extra to attest
    n_ctx = _compat._norm_for_support(context_text)
    if not n_ctx:
        return None  # no context available → other layers must judge
    if _compat._norm_for_support(epithet) in n_ctx:
        return True
    try:
        from difflib import get_close_matches

        ctx_words = _compat.re.findall(r"[A-Za-z]{4,}", context_text or "")
        if get_close_matches(epithet, [w.lower() for w in ctx_words], n=1, cutoff=0.9):
            return True
    except Exception:
        pass
    return False
