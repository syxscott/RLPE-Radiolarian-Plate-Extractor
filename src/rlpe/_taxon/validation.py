"""Validation helpers for ``rlpe.taxon``."""

from __future__ import annotations

from . import _compat


def _is_valid_species(species: str | None) -> bool:
    if species is None:
        return True
    if not isinstance(species, str):
        return True
    s = species.strip()
    if not s:
        return True
    # Audit 2026-09-07 (F11): figure-caption fragments leaking as species.
    # The LLM sometimes copies "Photographs of polished rock surfaces…"
    # or "Photomicrographs showing the…" from figure captions into the
    # species field. These are always wrong.
    if s.lower().startswith(("photograph", "photomi", "photomicro")):
        return False
    # Audit 2026-09-07 (F13): chemical formulas (SiO2, TiOz, CaCO3) are
    # not species. A valid genus has only its first char uppercase; a
    # string with mid-word uppercase (SiO2, CaCO3) is a formula.
    if _compat.re.match(r"^\S+$", s.strip()) and _compat.re.search(r"(?<=.)[A-Z]", s.strip()):
        return False
    # 2026-09-12: author-assigned morphotype identifiers — "gen. et sp.
    # indet. A" / "sp. indet. B" carry a qualifier letter and are how
    # the paper's own caption references those figures (Bragin Plate 2
    # figs 4-5 and 10-12). They are real referenced taxa, not lazy LLM
    # placeholders; the bare qualifier-less forms stay invalid.
    if _compat.re.fullmatch(
        r"(?:gen\.\s*)?(?:(?:et\s+)?sp\.|gen\.)\s+indet\.\s*[A-Z]",
        s.strip(),
    ):
        return True
    # 2026-12-14 (audit import_norm P1-6): _taxon_parts now accepts a
    # lower-cased genus (OCR drops the capital: "podocyrtis amphora"), but
    # this hallucination gate stays conservative - it must not start
    # accepting English words as genera. A real ICZN genus begins with an
    # upper-case letter; a leading cf./aff. qualifier is skipped first so
    # "cf. Podocyrtis amphora" is still judged on its genus.
    _head = s
    for _q in ("cf.", "cf", "aff.", "aff"):
        if _head.lower().startswith(_q + " "):
            _head = _head[len(_q) :].lstrip()
            break
    if _head[:1].islower():
        return False
    if _compat.re.match(
        r"^\S+\s+(?:plots?|data|values|records)$", s.strip(), _compat.re.IGNORECASE
    ):
        return False
    # Audit 2026-09-07 (F11): ultra-short fragments ("Ih") are OCR noise
    # or truncation artefacts, never real taxon names.
    if len(s) <= 2:
        return False
    # Audit 2026-09-07 (F11): descriptive text / figure caption fragments.
    # Real species names never contain English function words ("the",
    # "of", "with", "and", "in", "from") or exceed ~6 words before the
    # author citation. A >40-char string with function words is a
    # caption fragment or descriptive text, not a species.
    if len(s) > 40:
        _function_words = {
            "the",
            "of",
            "with",
            "and",
            "in",
            "to",
            "for",
            "from",
            "containing",
            "showing",
            "intercalated",
        }
        words = s.lower().split()
        if any(w in _function_words for w in words):
            return False
        if len(words) > 6:
            return False
    # F19 review: English non-taxon first words seen leaking through
    # the OCR page-rescue path ("Portrait of", "New", "Report of the
    # collection"). A real genus never starts with these common words —
    # check BEFORE the >40-char function-word rule, which these short
    # fragments slip past.
    _non_taxon_first_words = {
        "portrait",
        "portraits",
        # 2026-09-12: SEM-plate caption head words ("Fig. 7. Scanning
        # electron micrographs of ...") — generic instrument prose, not
        # genus names.
        "scanning",
        "electron",
        "micrograph",
        "micrographs",
        # 2026-09-12: batch_2020 leaks — caption prose heads ("After acid
        # treatment"), section/figure-description words, truncated frags.
        "after",
        "dimensions",
        "dimension",
        "material",
        "materials",
        "sel",
        "clay",
        "bodrak",
        "gin",
        "new",
        "report",
        "reports",
        "figure",
        "figures",
        "fig",
        "figs",
        "plate",
        "plates",
        "collection",
        "cover",
        "contents",
        "note",
        "notes",
        "observation",
        "observations",
        "list",
        "sketch",
        "map",
        "table",
    }
    first_word = s.split(maxsplit=1)[0].lower().rstrip(".,;:?!")
    if first_word in _non_taxon_first_words:
        return False

    # Cheap placeholder-token guard. The LLM sometimes emits these
    # when it cannot determine the species from the image alone.
    placeholder_tokens = {
        "dubious",
        "indet",
        "indeterminate",
        "unknown",
        "unidentified",
        "unresolved",
        "n. gen.",
        "n. sp.",
        "new genus",
        "new species",
        "gen.",  # open nomenclature (without "n." prefix)
        "sp.",  # open nomenclature (without "n." prefix)
        "spp.",  # plural open nomenclature
    }
    first = s.split(maxsplit=1)[0].lower().rstrip(".,;:?!")
    if first in placeholder_tokens:
        return False

    # Author-surname blocklist on the genus token.
    genus_token = s.split(maxsplit=1)[0]
    bare = genus_token.rstrip(".,;:?!")
    if bare.lower() in _compat._KNOWN_AUTHOR_SURNAMES:
        return False

    # 2026-09-11 caption-quality gate: reject candidates whose genus
    # token is a geologic time term ("Asselian", "Sakmarian", ...) —
    # prose captions like "Fig. 2. Asselian and Sakmarian radiolarians"
    # used to yield the non-species "Asselian and". Also reject when a
    # function/stop word appears as ANY token: real binomials never
    # contain them, and the previous >40-char length gate let short
    # prose fragments like "Asselian and" slip through.
    try:
        from ..stratigraphy import classify_age_string

        cls = classify_age_string(bare)
        if (
            cls is not None
            and cls.rank in {"age", "epoch", "period", "era", "eon"}
            and cls.confidence > 0
        ):
            return False
    except Exception:  # stratigraphy unavailable → skip that guard
        pass
    _function_words = {"and", "or", "of", "the", "in", "on", "at", "to", "from", "with", "for"}
    if any(t.lower().rstrip(".,;:?!") in _function_words for t in s.split()):
        return False

    # Shape check: must decompose to a real-looking taxon. We reuse
    # ``_taxon_parts`` (Phase 60) for consistency with the data-package
    # view. A bare single token (no epithet) and no recognised
    # open-nomenclature fails this check.
    try:
        from ..converters import _taxon_parts
    except Exception:
        return True
    parts = _taxon_parts(species) or {}
    genus = parts.get("genus")
    epithet = parts.get("specific_epithet")
    qualifier = parts.get("qualifier")
    if not genus:
        return False
    # Must have either a real epithet OR a recognised open-nom shape.
    has_epithet = bool(epithet and epithet.strip())
    # Audit 2026-09-04 taxon-1: "Genus n." tokenizes with the bare
    # "n." landing in the epithet slot, slipping past the bare-"n."
    # guard below. A single-letter "n" epithet is incomplete ICZN
    # nomenclature either way.
    if has_epithet and epithet.strip().rstrip(".").lower() == "n":
        has_epithet = False
    qual_lower = (qualifier or "").strip().rstrip(".").lower()
    # "n." (new species) is only valid when paired with "sp." — bare "n."
    # without a following epithet is incomplete ICZN nomenclature.
    if qual_lower == "n":
        # bare "n." alone — reject; caller should use "n. sp." form instead
        return False
    # Audit 2026-09-04 taxon-1: the membership test previously
    # compared the WHOLE qualifier phrase against single words, so
    # "cf. tumandae" / "gr. b" / "sp. 1" never matched and ~22% of
    # gold-shaped rows were silently dropped by the hybrid-fill loop.
    # Compare only the FIRST token of the phrase — "cf. tumandae" is
    # the "cf" shape; the trailing comparison reference is content.
    qual_first = qual_lower.split()[0].rstrip(".") if qual_lower else ""
    has_open_nom = bool(
        qualifier
        and qual_first
        in {
            "sp",
            "spp",
            "indet",
            "gr",
            "group",
            "subsp",
            "var",
            "nom",
            "cf",
            "aff",
            "gen",  # bandini 2011 convention: "Spumellaria gen"
        }
    )
    if has_epithet or has_open_nom:
        return True
    # Audit 2026-09-04 taxon-1: a bare genus ("Stichomitra") is a
    # legitimate citation form in the radiolarian literature — accept
    # a single token that survived the placeholder/surname guards
    # above; anything longer without an epithet or open-nom shape
    # stays rejected.
    return len(s.split()) == 1


def non_taxon_reason(value: str | None) -> str | None:
    """Return a rejection reason when *value* cannot be a Latin taxon name.

    Shared by every species writer (LLM-first gate, caption parser, finalize
    sanitizer, converter splitter) and by the figure classifier's species-
    clause override. Purely lexical: rejects descriptive phrases
    ('Closed nassellarian'), rock/sediment/figure furniture words
    ('Boundary between', 'Chert interbedded', 'Phosphorus nodules',
    'Siliceous sponge spicules') and English function-word fragments.
    Legitimate open-nomenclature forms ('Nassellaria gen. et sp. indet.')
    are preserved because they carry an explicit marker.
    """
    s = " ".join(str(value or "").split())
    if not s:
        return None
    raw_tokens = _compat.re.findall(r"[A-Za-z][A-Za-z\-']*", s)
    if not raw_tokens:
        return None
    lowered = [t.lower().strip(".,;:?!()[]\"'").rstrip("-'") for t in raw_tokens]
    has_open_marker = any(t in _compat.OPEN_NOMENCLATURE_MARKERS for t in lowered)
    # Plain-English morphology descriptors in epithet position: reject unless
    # the string is an explicit open-nomenclature citation (which legitimately
    # mentions the higher rank, e.g. 'Multi-segmented Nassellaria gen. et sp.
    # indet.'). A lone descriptor ('Radiolarians') is never a species.
    if not has_open_marker:
        if len(lowered) == 1 and lowered[0] in _compat.INFORMAL_DESCRIPTOR_TOKENS:
            return "informal_descriptor"
        if len(lowered) >= 2 and lowered[1] in _compat.INFORMAL_DESCRIPTOR_TOKENS:
            return "informal_descriptor"
    if len(lowered) < 2:
        return None
    if any(t in _compat.HARD_NON_TAXON_TOKENS for t in lowered):
        return "non_taxon_word"
    if any(t in _compat.PROSE_NON_TAXON_TOKENS for t in lowered):
        return "prose_fragment"
    return None
