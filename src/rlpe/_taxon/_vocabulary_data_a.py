"""Vocabulary data tables (part A)."""

from __future__ import annotations

import re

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
