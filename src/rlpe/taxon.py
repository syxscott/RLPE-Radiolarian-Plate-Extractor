from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

logger = logging.getLogger(__name__)


# Phase 60 Plan 3 (Bug 3.2): a curated set of well-known radiolarian
# (and broader micropalaeontologist) author surnames that, when
# capitalised at the start of a phrase, would otherwise be mis-extracted
# as a genus name by the binomial regex. Lower-cased for case-insensitive
# comparison. Add new surnames when auditing adds them; do NOT add
# genus names even if they look like surnames — the check is explicitly
# a blocklist of human names.
_KNOWN_AUTHOR_SURNAMES: frozenset[str] = frozenset(
    {
        # Core radiolarian workers (after Phase 60 audit)
        "riedel",
        "kozur",
        "bütschli",
        "butschli",
        "haeckel",
        "sanfilippo",
        "pessagno",
        "de wever",
        "dumitrica",
        "o'dogherty",
        "odogherty",
        "foreman",
        "hull",
        "bailey",
        "carter",
        "clark",
        "dunn",
        "foster",
        "goll",
        "kiessling",
        "lazarus",
        "martin",
        "nishimura",
        "palmer",
        "renaudie",
        "sugiyama",
        "takemura",
        "umeda",
        "vishnevskaya",
        "won",
        "yeh",
        "zhang",
        # Extended set — common in citations of any kind
        "smith",
        "jones",
        "johnson",
        "williams",
        "brown",
        "davis",
        "miller",
        "wilson",
        "moore",
        "taylor",
        "anderson",
        "thomas",
        "jackson",
        "white",
        "harris",
        "thompson",
        "garcia",
        "martinez",
        "robinson",
        "rodriguez",
        "lewis",
        "lee",
        "walker",
        "hall",
        "allen",
        "young",
        "king",
        "wright",
        "scott",
        "hill",
        "green",
        "adams",
        "baker",
        "nelson",
        "mitchell",
        "perez",
        "roberts",
        "turner",
        "phillips",
        "campbell",
        "parker",
        "evans",
        "edwards",
        "collins",
        "stewart",
        "sanchez",
        "morris",
        "rogers",
        "reed",
        "cook",
        "morgan",
        "bell",
        "murphy",
        "rivera",
        "cooper",
        "richardson",
        "cox",
        "howard",
        "ward",
        "torres",
        "peterson",
        "gray",
        "ramirez",
        "james",
        "watson",
        "brooks",
        "kelly",
        "sanders",
        "price",
        "bennett",
        "wood",
        "barnes",
        "ross",
        "henderson",
        "coleman",
        "jenkins",
        "perry",
        "powell",
        "long",
        "patterson",
        "hughes",
        "flores",
        "washington",
        "butler",
        "simmons",
        "hendricks",
        "cole",
        "russell",
        "griffin",
        "diaz",
        "hayes",
        # Audit 2026-08-01 (Bug M6): Chinese, Japanese, Russian radiolarian
        # worker surnames that the LLM-first hybrid path was reading as
        # species binomials. The "Extended set" above is predominantly
        # Anglo-American surnames; this block adds the East-Asian and
        # Russian block that audit batch W3 flagged. (zhang was already
        # present in the "Core" block above.)
        "afanasieva",
        "bragin",
        "chen",
        "huang",
        "kamata",
        "kazintsova",
        "korchagin",
        "kurihara",
        "li",
        "liu",
        "mizutani",
        "nagai",
        "sakai",
        "sashida",
        "tikhomirova",
        "toyota",
        "wang",
        "wu",
        "yang",
    }
)


# Phase 61 Plan 4 (Bug 4.2): conservative species-validity check used by
# the LLM-first hybrid fill path before it overwrites rule-extracted
# species with LLM-hallucinated text. The check combines two signals:
#
#   1. ``_taxon_parts`` decomposition shape (must produce a genus AND
#      an epithet, OR a recognised open-nomenclature shape like
#      ``Genus sp.``).
#   2. The genus must NOT be in the known-author-surname blocklist
#      above (catches "Foreman" → "Foreman 1995" hallucinations) and
#      must NOT be the placeholder "Dubious" / "Indet" tokens that
#      LLMs surface when they cannot determine the species.
#
# The function returns True for ``None`` and empty strings because
# those are the normal "no species yet" sentinel the upstream extractor
# emits — they must NOT be flagged as invalid (otherwise the rule
# path would also be filtered).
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
    if re.match(r"^\S+$", s.strip()) and re.search(r"(?<=.)[A-Z]", s.strip()):
        return False
    # 2026-09-12: author-assigned morphotype identifiers — "gen. et sp.
    # indet. A" / "sp. indet. B" carry a qualifier letter and are how
    # the paper's own caption references those figures (Bragin Plate 2
    # figs 4-5 and 10-12). They are real referenced taxa, not lazy LLM
    # placeholders; the bare qualifier-less forms stay invalid.
    if re.fullmatch(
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
    if re.match(r"^\S+\s+(?:plots?|data|values|records)$", s.strip(), re.IGNORECASE):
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
    if bare.lower() in _KNOWN_AUTHOR_SURNAMES:
        return False

    # 2026-09-11 caption-quality gate: reject candidates whose genus
    # token is a geologic time term ("Asselian", "Sakmarian", ...) —
    # prose captions like "Fig. 2. Asselian and Sakmarian radiolarians"
    # used to yield the non-species "Asselian and". Also reject when a
    # function/stop word appears as ANY token: real binomials never
    # contain them, and the previous >40-char length gate let short
    # prose fragments like "Asselian and" slip through.
    try:
        from .stratigraphy import classify_age_string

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
        from .converters import _taxon_parts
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


# ===================================================================
# 2026-09-26 (production audit P1): central species-field sanitizer.
#
# The Ubuntu 8144-paper production run leaked non-taxon strings into
# the species field through writers that bypass
# ``_species_candidate_rejected`` (stage-4 merge, stage-4.5 vision,
# gemma fallback, no-panel association fallback, neural-matcher
# overwrite).  ``sanitize_species_value`` is the single last-line gate
# applied to EVERY row at finalize.
#
# Anti-overfit contract: every rule below belongs to a GENERAL class
# (nomenclature-code rank suffixes, script validity, LLM verdict
# echoes, table-header/measure vocabulary, article/preposition prose
# fragments, verbatim-evidence reattachment).  No rule may reference a
# specific paper id, figure id, or string unique to one corpus — see
# tests/test_species_sanitizer_2026_09_26.py for the positive/negative
# fixture contract.
# ===================================================================

# Curated higher-rank names (order/subclass level).  Canonical home is
# HERE; semantic_engine aliases this set for its caption-stage gate.
HIGHER_RANK_NAMES: frozenset[str] = frozenset(
    {
        "nassellaria",
        "spumellaria",
        "entactinaria",
        "polycystina",
        "polycystine",
        "radiolaria",
        "radiolarians",
        "acantharia",
        "phaeodaria",
        "collodaria",
        "spicularia",
    }
)

# LLM verdict/refusal echo leaking into the data field — a prompt
# contract violation class, corpus-independent.  (Lookaround bounds,
# not \b: "non_radiolarian_text_page" has no word boundary before "_".)
_VERDICT_ECHO_RE = re.compile(
    r"(?i)(?<![A-Za-z])(?:"
    r"not a radiolarian|non[-_ ]?radiolarian|nonradiolarian|not radiolarian"
    r"|is[_ ]?radiolarian|no indication|table[_ ]?artifact|text[_ ]?page"
    r"|not a (?:fossil|specimen)"
    r")(?![A-Za-z])"
)

# ICZN/ICN rank suffixes: -idae (family), -inae (subfamily),
# -oidea (superfamily).  A bare single token with one of these endings
# is a higher taxon, never a species.  (-aria is NOT listed: order
# names end in -aria, but so can legitimate genus shapes — those get a
# soft flag instead of a drop.)
_HIGHER_RANK_SUFFIX_RE = re.compile(r"^[A-Z][a-z]{2,}(idae|inae|oidea)$")

# Species names are Latin (transliterable to basic Latin script).
# Greek (α from OCR), Cyrillic, kana, han and hangul are not.
# NOTE (2026-09-26 validation): OCR substitutes homoglyphs INSIDE real
# names ("Trαcerinα horrida", "sp. γ" form labels), so this class only
# FLAGS for review/repair instead of dropping.
_NON_LATIN_SCRIPT_RE = re.compile(
    "[\u0370-\u03ff\u0400-\u04ff\u0300-\u036f\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]"
)

# Measure-unit shapes: "Scm", "mm", "5cm" — range-chart column
# artifacts, not names.
_UNIT_SHAPE_RE = re.compile(r"^[0-9]*[A-Za-z]{0,2}(?:cm|mm|dm|km|um|μm)$", re.IGNORECASE)
_PURE_NUMBER_RE = re.compile(r"^[0-9]+(?:[.,][0-9]+)?%?$")

# Range-chart / table header vocabulary.  Any corpus's stratigraphic
# range table uses the same column words, so this closed vocabulary is
# domain knowledge, not overfitting to one batch.  Single-token
# candidates only — "Range" alone is a header, "Rangia" is a genus and
# does not match.
_TABLE_HEADER_VOCAB: frozenset[str] = frozenset(
    {
        "type",
        "width",
        "length",
        "height",
        "range",
        "scale",
        "total",
        "count",
        "size",
        "diameter",
        "thickness",
        "item",
        "legend",
        "rights",
        "reserved",
        "all",
    }
)

# Repository / watermark tokens (CNKI, JSTOR, web): any token here
# disqualifies the candidate.
_WATERMARK_TOKENS: frozenset[str] = frozenset(
    {"www", "http", "https", "cnki", "wanfang", "jstor", "pdf", "jpg", "png"}
)
_URLISH_RE = re.compile(r"(?i)https?://|www\.|@(?:gmail|hotmail)|\.(?:com|net|org|cn|info)\b")

# Romance/Germanic articles as the FIRST token, and trailing
# prepositions, mark truncated caption prose ("Les grands traits...",
# "Berge von") — sentence fragments, never names.  (Single-letter
# first tokens are EXEMPT: "L. pylomaticus" is an abbreviated genus,
# not the French article.)
_ARTICLE_INITIALS: frozenset[str] = frozenset(
    {
        "le",
        "la",
        "les",
        "l",
        "der",
        "die",
        "das",
        "il",
        "un",
        "une",
        "el",
        "los",
        "las",
        "ein",
        "eine",
    }
)
_TRAILING_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "von",
        "de",
        "du",
        "del",
        "der",
        "die",
        "das",
        "la",
        "le",
        "les",
        "of",
        "et",
        "in",
        "im",
        "auf",
        "zur",
        "zum",
        "y",
    }
)

# Open-nomenclature leading tokens: "cf. Canoptum", "sp. aff. ...",
# "gen. et sp. indet." carry no genus in first position but are
# legitimate expressions — flagged, never dropped.
_OPEN_NOM_INITIALS: frozenset[str] = frozenset(
    {"cf", "aff", "sp", "spp", "gen", "nov", "indet", "var", "ssp", "uncert", "g"}
)
# "Cannartus sp. Y" — a single-letter form label after an open-nom
# marker is NOT a trailing Spanish conjunction.
_FORM_LABEL_PRECEDERS: frozenset[str] = frozenset({"sp", "spp", "cf", "aff", "subsp"})
# 2026-12-20 live-test fix (Ito 2021): plain-English morphology descriptors
# ("Closed nassellarian", "Conodont fragment") are not Latin binomials. When
# one of these appears as the second token the value is a descriptive phrase,
# never a species name — neither the species gate nor the taxon splitter may
# treat the word as a specific epithet.
INFORMAL_DESCRIPTOR_TOKENS: frozenset[str] = frozenset(
    {
        "nassellarian",
        "nassellarians",
        "nassellaria",
        "spumellarian",
        "spumellarians",
        "spumellaria",
        "radiolarian",
        "radiolarians",
        "radiolaria",
        "foraminifer",
        "foraminifera",
        "foraminifers",
        "conodont",
        "conodonts",
        "ostracod",
        "ostracods",
        "sponge",
        "sponges",
        "indeterminate",
        "fragment",
        "fragments",
        "test",
        "tests",
        "shell",
        "shells",
        "skeleton",
        "spine",
        "spines",
        "valve",
        "valves",
        "piece",
        "pieces",
        "debris",
        "cone",
        "cones",
    }
)


# 2026-12-20 live-test fix (Zhang 2021): the species field is a Latin
# taxon designation, never a caption prose fragment, lithology term, figure
# furniture word, or non-radiolarian component label. These shared word sets
# are used by the species gate (semantic_engine._species_candidate_rejected),
# the finalize sanitizer, the converter splitter and the figure classifier so
# all writers agree on what cannot be a taxon name.
#
# Open-nomenclature markers legitimate a string even when it also carries a
# descriptive word (e.g. "Multi-segmented Nassellaria gen. et sp. indet.").
OPEN_NOMENCLATURE_MARKERS: frozenset[str] = frozenset(
    {
        "sp",
        "spp",
        "cf",
        "aff",
        "ex",
        "gr",
        "group",
        "gen",
        "et",
        "indet",
        "subsp",
        "var",
        "nov",
        "juv",
        "sensu",
    }
)
# Function words / prepositions that never occur inside a binomial.
PROSE_NON_TAXON_TOKENS: frozenset[str] = frozenset(
    {
        "between",
        "with",
        "without",
        "from",
        "within",
        "into",
        "onto",
        "upon",
        "over",
        "under",
        "near",
        "along",
        "across",
        "through",
        "during",
        "after",
        "before",
        "about",
        "above",
        "below",
        "the",
        "and",
        "or",
        "but",
        "for",
        "nor",
        "yet",
        "of",
        "in",
        "on",
        "at",
        "to",
        "by",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "its",
        "their",
        "which",
        "where",
        "when",
        "while",
        "only",
        "same",
        "also",
        "more",
        "most",
        "less",
        "least",
        "than",
        "then",
        "there",
        "here",
        "shown",
        "showing",
        "shows",
        "each",
        "every",
        "both",
        "all",
        "some",
        "any",
        "many",
        "much",
        "few",
        "several",
        "other",
        "another",
        "such",
        "no",
        "none",
        "time",
        "times",
    }
)
# Rock / sediment / microscopy / figure-furniture words: impossible as a
# binomial component (genus or epithet) when the value carries no open-
# nomenclature marker.
HARD_NON_TAXON_TOKENS: frozenset[str] = frozenset(
    {
        # sedimentology / lithology / stratigraphy
        "boundary",
        "boundaries",
        "contact",
        "contacts",
        "interbedded",
        "interbedding",
        "bed",
        "beds",
        "bedded",
        "nodule",
        "nodules",
        "nodular",
        "lens",
        "lenses",
        "layer",
        "layers",
        "lamina",
        "laminae",
        "laminated",
        "chert",
        "cherts",
        "shale",
        "shales",
        "mudstone",
        "mudstones",
        "siltstone",
        "sandstone",
        "sandstones",
        "limestone",
        "limestones",
        "dolomite",
        "dolomites",
        "dolostone",
        "argillaceous",
        "calcareous",
        "siliceous",
        "phosphorus",
        "phosphorous",
        "phosphatic",
        "phosphorite",
        "spicule",
        "spicules",
        "spicular",
        "radiolarite",
        "radiolarites",
        "basalt",
        "basalts",
        "volcanic",
        "volcanics",
        "tuff",
        "tuffs",
        "conglomerate",
        "calcarenite",
        "flysch",
        "silex",
        "clay",
        "clays",
        "marl",
        "marls",
        "gypsum",
        "coal",
        # microscopy / sample / figure furniture
        "sample",
        "samples",
        "specimen",
        "specimens",
        "section",
        "sections",
        "thinsection",
        "micrograph",
        "micrographs",
        "microscope",
        "optical",
        "photo",
        "photograph",
        "photographs",
        "photographic",
        "outcrop",
        "outcrops",
        "field",
        "fieldwork",
        "map",
        "maps",
        "mapping",
        "tree",
        "trees",
        "cladogram",
        "cladograms",
        "phylogeny",
        "phylogenetic",
        "phylogenies",
        "chart",
        "charts",
        "graph",
        "graphs",
        "plot",
        "plots",
        "diagram",
        "diagrams",
        "figure",
        "figures",
        "fig",
        "figs",
        "plate",
        "plates",
        "table",
        "tables",
        "legend",
        "caption",
        "captions",
        "scale",
        "bar",
        "bars",
        "data",
        "dataset",
        "datasets",
        "analysis",
        "analyses",
        "model",
        "models",
        "method",
        "methods",
        "site",
        "sites",
        "locality",
        "localities",
        "location",
        "locations",
        "area",
        "areas",
        "basin",
        "basins",
        "river",
        "creek",
        "formation",
        "formations",
        "member",
        "members",
        "unit",
        "units",
        "zone",
        "zones",
        "stage",
        "stages",
        "age",
        "ages",
        "assemblage",
        "assemblages",
        "abundance",
        "abundances",
        "distribution",
        "distributions",
        "occurrence",
        "occurrences",
        "record",
        "records",
        "range",
        "ranges",
        "diversity",
        "temperature",
        "salinity",
        # 2026-12-20 live-test fix (Lawler Fig. 1): common caption / chart
        # nouns that form capitalised-lowercase prose pairs ("Surface
        # sediment", "Ocean frontal") and were mis-counted as binomials by
        # the figure classifier's species-clause override.
        "sediment",
        "sediments",
        "sedimentary",
        "ocean",
        "oceans",
        "surface",
        "surfaces",
        "frontal",
        "water",
        "waters",
        "depth",
        "depths",
        "sea",
        "seas",
        "ice",
        "line",
        "lines",
        "dashed",
        "solid",
        "median",
        "extent",
        "sector",
        "sectors",
        "coast",
        "coastal",
        "margin",
        "margins",
        "slope",
        "slopes",
        "column",
        "columns",
        "row",
        "rows",
        "value",
        "values",
        "variable",
        "variables",
        "cell",
        "cells",
        "grid",
        "grids",
        "concentration",
        "concentrations",
        "dot",
        "dots",
        "circle",
        "circles",
        "diameter",
        "size",
        "sizes",
        "black",
        "green",
        "orange",
        "purple",
        "red",
        "blue",
        "latitude",
        "longitude",
        "elevation",
        "bathymetry",
        "oxygen",
        "carbon",
        "isotope",
        "isotopes",
        "composition",
        "content",
        "contents",
        "structure",
        "structures",
        "morphology",
        "morphologies",
        "node",
        "nodes",
        "clade",
        "clades",
        "branch",
        "branches",
        "calibrated",
        "molecular",
        "clock",
        "divergence",
        "credible",
        "interval",
        "intervals",
        # 2026-12-20 (Liang 2021 Fig. 3/6/7): plain geological caption prose
        # that the figure classifier's species-clause override mistook for
        # binomials ("Dark grey", "Bouma sequence", "General lithofacies").
        "grey",
        "gray",
        "dark",
        "sequence",
        "sequences",
        "lithofacies",
        "petrology",
        "lamination",
        "foliated",
        "dioritic",
        "pyrite",
        "rippled",
        "boudinaged",
        "asymmetric",
        "measured",
        "trench",
    }
)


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
    raw_tokens = re.findall(r"[A-Za-z][A-Za-z\-']*", s)
    if not raw_tokens:
        return None
    lowered = [t.lower().strip(".,;:?!()[]\"'").rstrip("-'") for t in raw_tokens]
    has_open_marker = any(t in OPEN_NOMENCLATURE_MARKERS for t in lowered)
    # Plain-English morphology descriptors in epithet position: reject unless
    # the string is an explicit open-nomenclature citation (which legitimately
    # mentions the higher rank, e.g. 'Multi-segmented Nassellaria gen. et sp.
    # indet.'). A lone descriptor ('Radiolarians') is never a species.
    if not has_open_marker:
        if len(lowered) == 1 and lowered[0] in INFORMAL_DESCRIPTOR_TOKENS:
            return "informal_descriptor"
        if len(lowered) >= 2 and lowered[1] in INFORMAL_DESCRIPTOR_TOKENS:
            return "informal_descriptor"
    if len(lowered) < 2:
        return None
    if any(t in HARD_NON_TAXON_TOKENS for t in lowered):
        return "non_taxon_word"
    if any(t in PROSE_NON_TAXON_TOKENS for t in lowered):
        return "prose_fragment"
    return None


_OPEN_NOM_SPACING_RE = re.compile(r"\b(sp|spp|cf|aff)\.(?=[A-Za-z])")


def normalize_open_nomenclature_spacing(value: str) -> str:
    """Insert the missing space after sp./spp./cf./aff. markers."""
    if not value or "." not in value:
        return value
    out = _OPEN_NOM_SPACING_RE.sub(r"\1. ", value)
    return re.sub(r"\s+", " ", out).strip()


class SpeciesSanitizeResult(NamedTuple):
    species: str | None
    action: str  # "keep" | "flag" | "drop"
    reason: str | None


def sanitize_species_value(value: str | None, caption: str | None = None) -> SpeciesSanitizeResult:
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
        return SpeciesSanitizeResult(None, "keep", None)
    s = re.sub(r"\s+", " ", str(value).strip())
    if not s:
        return SpeciesSanitizeResult(None, "keep", None)
    # 2026-12-20 live-test fix: normalize missing space after open-
    # nomenclature markers ("sp. cf.Y." -> "sp. cf. Y.") without dropping
    # information.
    s = normalize_open_nomenclature_spacing(s)

    lowered = s.lower()
    if _VERDICT_ECHO_RE.search(s) or lowered in ("no indication", "none", "null", "n/a", "na"):
        return SpeciesSanitizeResult(None, "drop", "verdict_echo")
    if _NON_LATIN_SCRIPT_RE.search(s):
        # homoglyph OCR inside real names is repairable — flag, don't drop
        return SpeciesSanitizeResult(s, "flag", "non_latin_script")
    tokens = s.split()
    if any(t.lower().strip(".,;:()") in _WATERMARK_TOKENS for t in tokens) or _URLISH_RE.search(s):
        return SpeciesSanitizeResult(None, "drop", "watermark_token")
    # 2026-12-20 live-test fix (Ito 2021 / Zhang 2021): descriptive phrases,
    # lithology / figure-furniture words and prose fragments are not species
    # names. Drop them so the row keeps its panel but carries species=None.
    _non_taxon = non_taxon_reason(s)
    if _non_taxon:
        return SpeciesSanitizeResult(None, "drop", _non_taxon)
    if not any(ch.isalpha() for ch in s) or _PURE_NUMBER_RE.match(s):
        return SpeciesSanitizeResult(None, "drop", "not_a_name")

    # "All rights (reserved)" and friends.
    if lowered.rstrip(".") in ("all rights", "all rights reserved", "rights reserved"):
        return SpeciesSanitizeResult(None, "drop", "watermark_token")

    first_l = tokens[0].lower().rstrip(".,;:?!")
    last_l = tokens[-1].lower().rstrip(".,;:()")

    if len(tokens) == 1:
        tok = tokens[0]
        if tok in HIGHER_RANK_NAMES or first_l.rstrip("?") in HIGHER_RANK_NAMES:
            return SpeciesSanitizeResult(None, "drop", "higher_rank_name")
        if _HIGHER_RANK_SUFFIX_RE.match(tok):
            return SpeciesSanitizeResult(None, "drop", "higher_rank_suffix")
        if re.match(r"^[A-Z][a-z]{2,}aria$", tok):
            # order-name shape; a genuine -aria genus is conceivable — flag
            return SpeciesSanitizeResult(s, "flag", "suspect_higher_rank_name")
        if _UNIT_SHAPE_RE.match(tok):
            return SpeciesSanitizeResult(None, "drop", "measure_unit")
        if first_l in _TABLE_HEADER_VOCAB:
            return SpeciesSanitizeResult(None, "drop", "table_header_token")
        bare = tok.lower().strip(".,;:()?")
        if len(bare) <= 3:
            return SpeciesSanitizeResult(s, "flag", "short_species_token")
        if tok.isupper():
            return SpeciesSanitizeResult(s, "flag", "all_caps_token")

    # Prose fragments: article-initial or trailing-preposition.
    # A single-letter first token is an abbreviated genus ("L.
    # pylomaticus"), not the French article.
    if first_l in _ARTICLE_INITIALS and len(first_l.rstrip(".")) >= 2:
        return SpeciesSanitizeResult(None, "drop", "prose_article_initial")
    # "Cannartus sp. Y": a single-letter form label after an open-nom
    # marker is not a trailing conjunction.
    _prev_l = tokens[-2].lower().rstrip(".,;:()") if len(tokens) >= 2 else ""
    _last_bare = last_l.rstrip(".")
    if len(tokens) >= 2 and last_l in _TRAILING_PREPOSITIONS and len(_last_bare) >= 2:
        return SpeciesSanitizeResult(None, "drop", "truncated_prose")
    if len(tokens) >= 2 and len(_last_bare) == 1 and _prev_l in _FORM_LABEL_PRECEDERS:
        return SpeciesSanitizeResult(s, "keep", None)
    if len(tokens) >= 2 and last_l in _TRAILING_PREPOSITIONS:
        return SpeciesSanitizeResult(None, "drop", "truncated_prose")

    # Open-nomenclature-leading values carry no genus but are legitimate
    # citation fragments — flag for review, never silently drop.
    # Exception: an abbreviated genus followed by an epithet-shaped word
    # ("L. pylomaticus") is a valid citation form — keep as-is.
    if (
        len(first_l.rstrip(".")) == 1
        and len(tokens) >= 2
        and re.fullmatch(r"[a-z][a-z\-]{3,}", tokens[1].rstrip(".,;:?").lower())
    ):
        return SpeciesSanitizeResult(s, "keep", None)
    if first_l.rstrip(".") in _OPEN_NOM_INITIALS:
        return SpeciesSanitizeResult(s, "flag", "open_nomenclature_no_genus")
    # "L. sp" — abbreviated genus followed by an open-nom token: no
    # recoverable binomial, flag.  (Dot test uses the RAW token —
    # first_l was already stripped.)
    if len(first_l) == 1 and "." in tokens[0]:
        return SpeciesSanitizeResult(s, "flag", "open_nomenclature_no_genus")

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
            for m in re.finditer(r"\b([A-Z][a-z]{2,})\s+" + re.escape(first_tok) + r"\b", caption):
                if m.group(1) not in genera:
                    genera.append(m.group(1))
            if len(genera) == 1:
                reattached = f"{genera[0]} {s}" if len(tokens) > 1 else f"{genera[0]} {first_tok}"
            elif len(genera) > 1:
                return SpeciesSanitizeResult(s, "flag", "reattachment_ambiguous")
        if reattached:
            return SpeciesSanitizeResult(reattached, "keep", None)
        if len(tokens) == 1 and re.fullmatch(r"[a-z][a-z\-]{3,}", first_tok):
            return SpeciesSanitizeResult(s, "flag", "bare_latin_epithet")
        return SpeciesSanitizeResult(None, "drop", "bare_epithet")

    return SpeciesSanitizeResult(s, "keep", None)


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
    _san = sanitize_species_value(str(sp_raw), caption=cap)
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


@dataclass(slots=True)
class TaxonEntity:
    text: str
    start: int
    end: int
    label: str = "taxon"
    score: float = 0.0


class TaxonRecognizer:
    def __init__(
        self,
        model: str = "en_eco",
        hf_model_path: str | None = None,
        lexicon_path: str | None = None,
    ) -> None:
        # ``model`` is kept for API compat with earlier TaxoNERD versions
        # but the installed TaxoNERD 1.5.x signature is
        # ``(self, prefer_gpu=False, verbose=False, logger=None)`` —
        # the ``model`` kwarg is silently ignored / raises. We store
        # the preference and pass ``prefer_gpu`` instead at init time.
        self.model = model
        self.hf_model_path = hf_model_path
        self.lexicon_path = lexicon_path
        self._engine = None
        self._hf_ner = None
        self._lexicon: set[str] = set()
        self._lock = threading.Lock()
        # Separate lock for predict-time model calls. TaxoNERD and HF
        # ``token-classification`` pipelines share mutable internal state
        # (model weights, attention cache, random state) that is NOT
        # thread-safe. The pipeline's ThreadPoolExecutor calls
        # ``predict`` concurrently from multiple workers; without this
        # lock, concurrent ``engine.predict()`` / ``self._hf_ner()``
        # calls corrupt each other's output or crash with a CUDA error.
        self._predict_lock = threading.Lock()

    def _lazy_init(self):
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is not None:
                return self._engine
            try:
                from taxonerd import TaxoNERD

                # Round 18 audit: previous code did
                # ``TaxoNERD(model=self.model)`` which raises
                # ``TypeError: __init__() got an unexpected keyword
                # argument 'model'`` on TaxoNERD 1.5.x. The accepted
                # kwargs are ``prefer_gpu``, ``verbose``, ``logger``;
                # the model name is fixed at package level (en_eco /
                # en_plus / etc., set via TaxoNERD's own config).
                # Silently swallowed exceptions meant the pipeline
                # fell back to regex without telling anyone.
                try:
                    self._engine = TaxoNERD(prefer_gpu=False, verbose=False)
                except TypeError:
                    # Older signature (rare; some 1.4.x versions accept it)
                    self._engine = TaxoNERD()
            except Exception as exc:
                # TaxoNERD is the primary species-recognition engine.
                # A silent fallback to the regex path leaves the
                # operator wondering why species extraction is so
                # weak — log at warning so the cause is visible.
                # ``self._engine = None`` is correct: the predictor
                # below branches on it to use the regex fallback.
                logger.warning(
                    "TaxoNERD init failed (model=%r): %s; falling back to "
                    "regex-based species extraction",
                    self.model,
                    exc,
                )
                self._engine = None

            if self.hf_model_path and self._hf_ner is None:
                try:
                    from transformers import pipeline

                    self._hf_ner = pipeline(
                        task="token-classification",
                        model=self.hf_model_path,
                        tokenizer=self.hf_model_path,
                        aggregation_strategy="simple",
                    )
                except Exception:
                    self._hf_ner = None

            if self.lexicon_path and not self._lexicon:
                p = Path(self.lexicon_path)
                if p.exists():
                    try:
                        with p.open("r", encoding="utf-8") as f:
                            for line in f:
                                item = line.strip()
                                if item:
                                    self._lexicon.add(item)
                    except Exception:
                        self._lexicon = set()
        return self._engine

    def predict(self, text: str) -> list[TaxonEntity]:
        self._lazy_init()
        engine = self._engine
        entities: list[TaxonEntity] = []

        # A) TaxoNERD 通用模型
        if engine is not None:
            try:
                with self._predict_lock:
                    result = engine.predict(text)
                # Guard: TaxoNERD sometimes returns a string / None / an
                # object whose elements aren't dicts (model-mismatch error
                # path, off-spec version). The previous version assumed
                # ``item.get(...)`` always worked and silently swallowed
                # the AttributeError — that masked model-mismatch bugs
                # and produced empty entity lists. Skip non-dict items
                # explicitly so the loop survives a bad element shape.
                if not isinstance(result, (list, tuple)):
                    result = []
                for item in result:
                    if not isinstance(item, dict):
                        continue
                    entities.append(
                        TaxonEntity(
                            text=item.get("text", ""),
                            start=int(item.get("start", 0)),
                            end=int(item.get("end", 0)),
                            label=item.get("label", "taxon"),
                            score=float(item.get("score", 0.0)),
                        )
                    )
            except Exception:
                # 2026-10-24 (code audit): an engine crash here silently
                # produced an empty entity list — indistinguishable from
                # "no taxa in this text". Surface it.
                logger.warning(
                    "TaxoNERD predict failed; taxon entities from this text are missing",
                    exc_info=True,
                )

        # B) 可选垂类HF NER模型（建议后续用古生物语料微调）
        if self._hf_ner is not None:
            try:
                with self._predict_lock:
                    hf_res = self._hf_ner(text)
                for item in hf_res:
                    label = str(item.get("entity_group", "taxon")).lower()
                    if "tax" not in label and "species" not in label and "org" not in label:
                        continue
                    ent_text = str(item.get("word", "")).replace("##", "").strip()
                    if not ent_text:
                        continue
                    entities.append(
                        TaxonEntity(
                            text=ent_text,
                            start=int(item.get("start", 0)),
                            end=int(item.get("end", 0)),
                            label="taxon",
                            score=float(item.get("score", 0.0)),
                        )
                    )
            except Exception:
                pass

        # C) 规则与词典兜底
        entities.extend(self._fallback_predict(text))
        entities.extend(self._lexicon_predict(text))

        # D) 去重融合
        return self._merge_entities(entities)

    def _fallback_predict(self, text: str) -> list[TaxonEntity]:
        cleaned = self._clean_caption_for_taxon(text)
        # Phase 60 Plan 3 (Bug 3.4): apply Unicode NFKD normalisation
        # so ligatures (``æ`` → ``ae``, ``ﬁ`` → ``fi``, ``œ`` → ``oe``)
        # and combining diacritics (``ö`` → ``o`` + combining diaeresis,
        # stripped on ASCII encode) are flattened to their ASCII
        # equivalents before the regex runs. Match positions are mapped
        # back to ``cleaned`` so expanded ligatures do not corrupt entity
        # offsets or the original surface form stored in ``text``.
        #
        # Note: Greek letters (α β γ δ …) are NOT preserved by NFKD
        # → ASCII encode (they get dropped). The Greek-letter shape
        # ``Genus α`` is therefore matched by a separate scan on the
        # pre-normalised ``cleaned`` string (Bug 3.5).
        # Phase 60 Plan 3 (Bug 3.3): NFKD+ASCIIignore drops æ/œ ligatures
        # entirely (they decompose to a+e but encode("ascii","ignore") removes
        # both). Fix: explicit replacement before NFKD+ASCII.
        cleaned_ascii = (
            cleaned.replace("æ", "ae")
            .replace("œ", "oe")
            .replace("Æ", "Ae")
            .replace("Œ", "Oe")
            .encode("ascii", "ignore")
            .decode("ascii")
        )
        ligature_replacements = {"æ": "ae", "œ": "oe", "Æ": "Ae", "Œ": "Oe"}
        cleaned_idx_map: list[int] = []
        for cleaned_idx, char in enumerate(cleaned):
            ascii_chunk = (
                ligature_replacements.get(char, char).encode("ascii", "ignore").decode("ascii")
            )
            cleaned_idx_map.extend([cleaned_idx] * len(ascii_chunk))
        # Phase 60 Plan 3 (Bug 3.3): extended to also accept isolated-
        # genus open-nomenclature forms (``Genus sp.``, ``Genus spp.``,
        # ``Genus n. sp.``, ``Genus sp. nov.``, ``Genus nom. nov.``,
        # ``Genus comb. nov.``). The new alternative uses the qualifier
        # directly as the second token instead of a lowercase epithet.
        #
        # IMPORTANT: the isolated-genus alternative MUST come BEFORE the
        # generic ``\s+[a-z][a-zA-Z-]{2,}`` epithet branch. Otherwise
        # ``Genus spp.`` greedily matches the epithet branch as
        # ``spp`` (3 lowercase chars) and the trailing ``.`` is lost.
        pattern = re.compile(
            r"\b("
            r"[A-Z][a-zA-Z-]{2,}"
            r"(?:"
            # Bug 3.3: isolated-genus open nomenclature. ``sp.`` /
            # ``spp.`` / ``n. sp.`` / ``sp. nov.`` / ``nom. nov.`` /
            # ``comb. nov.`` all appear as the second token in real
            # radiolarian captions and must be matched. MUST come
            # before the generic epithet branch (see comment above).
            r"\s+(?:sp\.|spp\.|n\.\s*sp\.|sp\.\s*nov\.|nom\.\s*nov\.|comb\.\s*nov\.)"
            r"|"
            r"\s+(?:cf\.|aff\.)\s+[a-z][a-zA-Z-]{2,}"
            r"|"
            r"\s+[a-z][a-zA-Z-]{2,}"
            r")"
            r"(?:\s+(?:n\.\s*sp\.|sp\.\s*nov\.|sp\.|spp\.|cf\.|aff\.|n\.\s*gen\.\s*&\s*sp\.|nov\.))?"
            r")"
            # Trailing boundary: ``spp.`` ends in ``.`` which is a
            # non-word char, so the original ``\b`` dropped the
            # trailing period for ``Entactinia spp.``. A positive
            # lookahead on whitespace / sentence-punctuation /
            # end-of-string keeps the period in the match and is
            # still safe for non-``spp.`` shapes.
            r"(?=\s|[.,;:]|$)"
        )
        # Phase 60 Plan 3 (Bug 3.5): Greek-letter and ``sp. A`` shapes
        # are matched on the pre-NFKD ``cleaned`` text because NFKD →
        # ASCII drops Greek letters. ``sp. A`` is the common De Wever /
        # Bandini shape for an informally-labelled variant; single capital
        # ``A`` / ``B`` / ``C`` is the informal-variant descriptor.
        greek_or_capital_pattern = re.compile(
            r"\b([A-Z][a-zA-Z-]{2,})"
            r"(?:\s+(?:sp\.|spp\.|n\.\s*sp\.|sp\.\s*nov\.|nom\.\s*nov\.|comb\.\s*nov\.)\s+[A-Z])"
            r"|\b([A-Z][a-zA-Z-]{2,})\s+([αβγδεζηθικλμνξοπρστυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ])"
        )
        entities: list[TaxonEntity] = []
        for m in pattern.finditer(cleaned_ascii):
            words = m.group(1).split()
            if len(words) < 2:
                continue
            if words[0].lower() in _NON_TAXON_FIRST_WORDS:
                continue
            # Phase 60 Plan 3 (Bug 3.2): reject matches whose first
            # token is a known paleontologist surname. Catches the
            # common citation shape "Genus species Riedel & Sanfilippo"
            # which the regex would otherwise turn into the bogus
            # "Riedel Sanfilippo" binomial.
            if words[0].lower() in _KNOWN_AUTHOR_SURNAMES:
                continue
            epithet_idx = 1
            if len(words) > 2 and words[1].lower() in ("cf.", "aff."):
                epithet_idx = 2
            if epithet_idx >= len(words):
                continue
            if words[epithet_idx].lower() in _NON_TAXON_SECOND_WORDS:
                continue
            start = cleaned_idx_map[m.start(1)]
            end = cleaned_idx_map[m.end(1) - 1] + 1
            entities.append(TaxonEntity(text=cleaned[start:end], start=start, end=end, score=0.55))
        # Phase 60 Plan 3 (Bug 3.5): Greek-letter / ``sp. A`` open-
        # nomenclature shapes on the pre-NFKD text. NFKD→ASCII drops
        # Greek letters so we scan ``cleaned`` (not ``cleaned_ascii``)
        # with a separate pattern.
        for m in greek_or_capital_pattern.finditer(cleaned):
            full = m.group(0).strip()
            if not full:
                continue
            first_word = full.split()[0]
            if first_word.lower() in _NON_TAXON_FIRST_WORDS:
                continue
            if first_word.lower() in _KNOWN_AUTHOR_SURNAMES:
                continue
            entities.append(TaxonEntity(text=full, start=m.start(0), end=m.end(0), score=0.55))
        return entities

    @staticmethod
    def _clean_caption_for_taxon(text: str) -> str:
        """Strip the leading "Explanation of Plate N." header that confuses the
        binomial regex. Radiolarian plate captions always start with that exact
        phrase, and the rest of the caption is a list of "fig N. Species X"
        entries. Removing the header eliminates the "Explanation of" false
        positive at the head of the list."""
        if not text:
            return ""
        s = text
        # "Explanation of Plate 1. ..."  /  "Explanation of Plate 1, ..."
        s = re.sub(
            r"^\s*Explanation\s+of\s+Plate\s+\d+\s*[\.:,]?\s*",
            "",
            s,
            count=1,
            flags=re.IGNORECASE,
        )
        # "Plate 1. ..."  /  "Plate 1 — ..."
        s = re.sub(
            r"^\s*Plate\s+\d+\s*[\.:,\-—–]?\s*",
            "",
            s,
            count=1,
            flags=re.IGNORECASE,
        )
        return s

    def _lexicon_predict(self, text: str) -> list[TaxonEntity]:
        if not text or not self._lexicon:
            return []
        # Phase 60 Plan 3 (Bug 3.12): the previous implementation
        # used ``lower.find(name.lower())`` which is a substring match
        # with no word-boundary check. The lexicon entry ``can`` would
        # match inside ``canned`` / ``scan`` / ``canvas`` and emit a
        # bogus taxon. The fix uses ``re.search(r\"\\b{word}\\b\")``
        # so the entry must start AND end at a word boundary.
        out: list[TaxonEntity] = []
        for name in self._lexicon:
            # Pre-compile per call — the lexicon size is small (handful
            # of entries on the order of 10s-100s) so the cost is
            # negligible vs the alternative of maintaining a module-
            # level cache that would have to invalidate on
            # ``self._lexicon`` mutation.
            pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
            m = pattern.search(text)
            if m:
                out.append(
                    TaxonEntity(
                        text=name,
                        start=m.start(),
                        end=m.end(),
                        score=0.75,
                    )
                )
        return out

    @staticmethod
    def _merge_entities(entities: list[TaxonEntity]) -> list[TaxonEntity]:
        if not entities:
            return []
        merged: dict[tuple[int, int, str], TaxonEntity] = {}
        for e in entities:
            key = (e.start, e.end, e.text.lower())
            old = merged.get(key)
            if old is None or e.score > old.score:
                merged[key] = e
        return sorted(merged.values(), key=lambda x: (x.start, x.end))


# Words that often start a figure caption but are never a genus name.
# These either start the header ("Explanation of Plate N.") or refer to a
# caption-internal non-taxonomic noun ("Scale bar", "Fig. caption").
_NON_TAXON_FIRST_WORDS: frozenset[str] = frozenset(
    {
        "explanation",
        "scale",
        "figure",
        "fig",
        "figs",
        "plate",
        "pl",
        "text",
        "image",
        "photo",
        "photograph",
        "drawing",
        "line",
        "caption",
        "all",
        "bar",
        "see",
        "shown",
        "above",
        "below",
        "early",
        "late",
        "middle",
        "upper",
        "lower",
        "type",
        "genus",
        "species",
        "order",
        "family",
        "class",
        "subclass",
        "north",
        "south",
        "east",
        "west",
        "central",
        "tropical",
        "arctic",
        "pacific",
        "atlantic",
        "indian",
        "remarks",
        "note",
        "notes",
        "from",
        "with",
        "without",
        "northeastern",
        "northwestern",
        "southeastern",
        "southwestern",
        # Caption-header nouns that look like binomials but never are.
        # "Plate 1 Scanning electron microscope pictures..." — the
        # "Scanning electron" pair matches the regex but is not a taxon.
        # audit 2026-07-31: the microscopy acronyms themselves —
        # "SEM photographs: 1-5." is a routine plate caption opening.
        "sem",
        "tem",
        "eds",
        "sem-images",
        "semimages",
        "scanning",
        "electron",
        "microscope",
        "transmission",
        "light",
        "secondary",
        "photomicrograph",
        "photomicrographs",
        "marker",
        "sample",
        "section",
        "locality",
        "thin",
        "thins",
        "stereo",
        "backscattered",
        "overview",
        "detail",
        # Pipeline placeholder text (OpenDataLoader / GROBID fallback). When
        # the upstream tool can't extract a real caption it returns strings
        # like "Auto-generated figure for page 17" — these used to slip
        # through the binomial regex as "Auto-generated figure".
        "auto",
        "auto-generated",
        "automated",
        "generated",
        "placeholder",
        "undefined",
        "unknown",
        "missing",
        "empty",
        "n/a",
        "na",
        # Synthetic captions built from body-text plate references also
        # need a sentinel header ("(Reconstructed from systematic
        # descriptions)") that the binomial regex used to match as the
        # species "Reconstructed from".
        "reconstructed",
        "reconstructed from",
        "synthesized",
        "synthetic",
        "copyright",
        "published",
        "springer",
        "elsevier",
        "wiley",
        "downloaded",
        "downloadedfrom",
        "rights",
        "reserved",
    }
)

# Common 2-3 letter non-Latin epithets that the binomial regex used to match.
# Anything here is a stopword / preposition / article, never a species epithet.
#
# Phase 60 Plan 3 (Bug 3.6): the previous list blocked only ~20
# high-frequency stopwords. Real radiolarian-caption text contains
# title-case bigrams like ``Crystal Structure``, ``Late Jurassic``,
# ``Rosso Ammonitico Formation``, ``Crystal Distribution`` that match
# the binomial regex but are NOT species. Extended with a curated set
# of common geological / microscopy / stratigraphy nouns.
_NON_TAXON_SECOND_WORDS: frozenset[str] = frozenset(
    {
        # Original short stopwords
        "of",
        "in",
        "on",
        "by",
        "an",
        "at",
        "to",
        "or",
        "is",
        "as",
        "bar",
        "fig",
        "figs",
        "no",
        "all",
        "the",
        "and",
        "sp",
        "spp",
        "cf",
        "aff",
        "nov",
        "gen",
        "comb",
        # Phase 60 Plan 3 (Bug 3.6): extended common-noun blocklist.
        # Each entry is a word that, when it appears as the SECOND
        # token of a title-case bigram, is overwhelmingly more likely
        # to be a topic-phrase noun than a species epithet.
        "structure",
        "distribution",
        "occurrence",
        "assemblage",
        "fauna",
        "flora",
        "biostratigraphy",
        "recovery",
        "extinction",
        "diversity",
        "abundance",
        "range",
        "radiolarian",
        "sponge",
        "section",
        "outcrop",
        "sample",
        "specimen",
        "species",
        "genus",
        "group",
        "member",
        "zone",
        "age",
        "epoch",
        "era",
        "period",
        "stage",
        "system",
        # Bonus: more nouns seen in real papers' section headings
        "formation",
        "locality",
        "material",
        "method",
        "methods",
        "results",
        "discussion",
        "introduction",
        "abstract",
        "references",
        "acknowledgements",
        "acknowledgments",
        "conclusion",
        "summary",
        "figure",
        "table",
        "plate",
        "appendix",
        # audit 2026-07-31: microscopy / imaging nouns — "SEM
        # photographs", "TEM micrographs", "EDS images" and the bare
        # "gen" truncation ("Spumellarian gen") matched as epithets.
        "photographs",
        "micrographs",
        "micrograph",
        "images",
        "image",
        "spectra",
        "spectrum",
        "gen.",
    }
)
