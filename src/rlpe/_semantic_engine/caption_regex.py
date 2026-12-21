from __future__ import annotations

import importlib as _importlib

_compat = _importlib.import_module("rlpe.semantic_engine")

import re
from functools import lru_cache
from threading import RLock

from ..semantic_engine import CaptionPair

# Regex-based caption parser. Handles the convention used in most OA
# radiolarian papers, where each clause is "figs X-Y. Species Name" or
# "fig N. Species Name", separated by periods, semicolons, or newlines.
# Same pattern family as the LLM prompt example, but deterministic.
# Range separator: hyphen-minus (-), en-dash (–), em-dash (—), or
# figure-dash (‒) — the latter is used by some publishers (e.g. Bragin 2025)
# in place of an en-dash for compact numeric ranges like "1‒3".
# Handles "Fig. 1 Svinitzium cf. kamoense" (cf./aff. mid-binomial),
# "Fig. 4 Hiscocapsa lugeoni" (plain binomial),
# "Fig. 6 Praewilliriedellum sp." (genus + sp.), and
# "Figures 1–2 Species" (plural form, Bandini 2006).
_CAPTION_CLAUSE_RE = re.compile(
    # Optional "Fig." / "Figures" / "Figure" prefix OR a numbered
    # bare list like "1. Amphisphaera ..." (Hollis 2006 Paleocene-
    # Eocene radiolarian captions use the numbered-list form without
    # a "Fig." anchor). The alternative form is gated on the next
    # char being an uppercase letter (genus name) so prose like
    # "1. Introduction" doesn't match.
    r"(?:(?:[Ff]ig(?:s|ure|ures)?\.?)\s*|\d+\.\s+(?=[A-Z])|\d+\s+[—–]\s+(?=[A-Z]))"
    # audit 2026-07-31: the label list only accepted pure digits, so
    # the very common letter-suffixed forms ("figs 12-14b",
    # "figs 1a-b") failed to match the whole clause and the panel
    # mapping silently vanished. Each label token may now carry an
    # optional letter suffix ("12", "14b", "1a"), and a range end may
    # be a BARE letter that inherits the leading number ("1a-b").
    # 2026-09-17 (parse review): the previous single group nested TWO
    # comma-consuming loops — for a comma list not followed by a species
    # clause the engine explored every 2^k partition (25 items = 15 s,
    # longer lists hung the run). Collapsed into ONE unambiguous
    # separator loop: identical matches, linear time.
    r"((?:\d+[a-z]?)(?:\s*[,\-–—]\s*(?:\d+[a-z]?|[a-z]))*)"  # label list
    r"\s*[\.:]?\s*"
    r"([A-Z][a-zA-Z-]+"  # Genus (capitalized)
    # Optional uncertainty marker. We always consume it so the genus
    # token includes it (e.g. "Periphaena?" / Bragin 2020 Omolon
    # "Hexapyramis(?) sp. cf. H. perforatum" — the parenthesised "(?)"
    # form sits tight against the genus with no space). After a "?"
    # the epithet may follow WITHOUT a space (e.g. "Periphaena? duplus"
    # has a space, but "Trilonche? sp." also has a space). The epithet
    # pattern below uses `(?:\s+|\s*\?\s*)` to handle both: " sp" via
    # the leading `\s+` branch, "? sp" via the `\?\s+` branch. We
    # require the "?" to come right after a letter (no extra space) by
    # using a non-space boundary below.
    r"(?:\?|\(\?\))?"
    r"(?:"  # optionally followed by epithet, possibly with cf./aff. between
    r"(?:\s+(?:cf\.|aff\.)\s+[a-z][a-zA-Z-]+)"  # cf./aff. + species
    r"|"
    # "Genus (?) epithet" / "Genus (?) sp." — bandini2006 (Karnezeika)
    # uses "(?)" to mark a tentative genus assignment, placed BETWEEN
    # the genus and the epithet ("Archaeocenosphaera (?) mellifera",
    # "Pseudoacanthosphaera (?) sp."). The "(?)" form is structurally
    # inside the species token, not a leading uncertainty marker; the
    # leading-genus "?" branch above only matches when "?" comes right
    # after the genus letters. We accept the "(?)" before the epithet
    # OR before a bare "sp." (which then flows into the modifier group).
    r"(?:\s+\(\?\)\s+(?:(?!sp\b|spp\b|cf\b|aff\b|n\b|nov\b)(?=[a-z])[a-z][a-zA-Z-]+|sp\b|spp\b))"
    r"|"
    # Plain epithet — uses a word-boundary negative lookahead to
    # reject the bare modifier keywords ("sp", "spp", "cf", "aff",
    # "n", "nov"). The lookahead fires only at the END of the
    # epithet token, so "Entactinia sphaericus" still matches but
    # "Entactinia sp" doesn't (the modifier group then matches
    # " sp." and the trailing-identifier group can match " 1").
    r"(?:\s+(?!sp\b|spp\b|cf\b|aff\b|n\b|nov\b)(?=[a-z])[a-z][a-zA-Z-]+)"
    r"|"
    # " sp. cf./aff. <W>?. <epithet>" tail (boughdiri2007-style).
    # Mirrors BAUMGARTNER Shape 1 / DANELIAN sp-aff branch. The
    # leading " sp." is REQUIRED so this branch only fires after a
    # bare "sp."; the bare " cf./aff. <W>?. <epithet>" without "sp."
    # is handled by the shape above.
    r"(?:\s+sp\.\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s*(?:\(\?\))?\s+)?[A-Z]?[a-z][a-zA-Z\-]+)"
    r")?"
    # optional third epithet (trinomial: "Lamptonium fabaeforme fabaeforme",
    # "Phormocyrtis striata striata"). The same word-boundary exclusion
    # is needed so the modifier group gets a chance to match " sp." in
    # "Entactinia sp. 1" — without it the third epithet greedily eats
    # " sp" and the trailing identifier " 1" never matches. The
    # `(?=[a-z])` after the negation is critical: a bare `(?!sp\b)` at
    # the end of the epithet token fires only AFTER `[a-zA-Z-]+` has
    # matched the modifier keyword's first char (e.g. "s"), so the
    # engine backtracks to a 1-char match and the lookahead no longer
    # rejects. Anchoring on the first char of the next word fixes it.
    r"(?:\s+(?!sp\b|spp\b|cf\b|aff\b|n\b|nov\b)(?=[a-z])[a-z][a-zA-Z-]+)?"
    r")"
    r"(\s+(?:n\.\s*sp\.|sp\.\s*nov\.|nov\.\s*sp\.|sp\.|spp\.|cf\.|aff\.|n\.\s*gen\.\s*&\s*sp\.|nov\.))?"
    # Trailing identifier after the (modifier+) species. Captures the
    # "sp. 1" / "sp. A" / "epithet 2" forms that feng2007 uses to
    # distinguish multiple "sp." specimens in the same genus. The
    # identifier is a single letter or digit immediately preceded by
    # whitespace (no other characters between). Boundary: must be
    # followed by whitespace, comma, semicolon, period, paren, or
    # end-of-string. Captured as group 4 so _regex_parse_caption can
    # append it to the species string ("Entactinia sp." + " 1" =
    # "Entactinia sp. 1") to match the gold convention.
    # audit 2026-07-31: a capital letter must NOT be consumed as the
    # identifier when it is an author INITIAL of a compared species —
    # "Stichocapsa excelsa cf. S. excelsa" used to fold " S" into the
    # species string ("… cf. S", a corrupt pseudo-taxon). The negative
    # lookahead rejects "X." followed by a lowercase word.
    r"(\s+(?:[A-Z](?!\.\s*[a-z])|\d+)(?=[\s,;:.()]|$))?",
)


# Danelian-style "1) Species; 2-3) Species" caption clauses. Each
# clause starts a new line with a bare number + ")" (no "Fig." prefix).
# This is line-anchored to prevent the regex from matching stray
# numbers in the prose (e.g. the "1" inside "100 µm" in Danelian 2006
# Plate 1's preamble). Group 1: label list. Group 2: species. Group 3:
# optional modifier. Species accepts either a full binomial
# ("Archaeodictyomitra apiarium") or an abbreviated form ("A. apiarium",
# "E. ptyctum") — common in Danelian when a genus was just named.
#
# The opening `(?:\()?` makes the open-paren optional so the same
# pattern matches Bragin 2025's "(1) Praeparvicingula blackhorsensis"
# parenthesised form. The close-paren group is unchanged so "1)"
# (Danelian) and "(1)" (Bragin) both match.
_DANELIAN_CLAUSE_RE = re.compile(
    r"\s*"
    r"(?:\()?"  # optional open paren (Bragin-style "(N) Species")
    r"((?:\d+(?:\s*[,\-–—]\s*\d+)*(?:\s*,\s*\d+(?:\s*[,\-–—]\s*\d+)*)*))"
    r"\s*[)\.:]\s+"
    r"(\??)"  # optional "?" uncertainty marker on the genus
    # (boughdiri2007 items 16, 17: "?Sethocapsa sp.",
    # "?Archaeodictyomitra sp.")
    r"((?:[A-Z][a-zA-Z-]+|\b[A-Z]\.)"  # full Genus OR "A." abbrev
    r"(?:"  # optional epithet / sp. / cf. / aff.
    r"\?\s+(?:cf\.|aff\.)\s+[a-z][a-zA-Z-]+"  # "Genus? cf./aff. epithet"
    # (hollis2006 plate 3:
    # "Theocorys? aff. phyzella")
    r"|"
    r"\s+(?:cf\.|aff\.)\s+[a-z][a-zA-Z-]+"
    r"|"
    r"\?\s+[a-z][a-zA-Z-]+"  # "Genus? epithet" (hollis2006: "Periphaena? duplus")
    r"|"
    # Plain epithet. Two sub-cases:
    #   (a) Real Latin epithet — exclude the bare modifier keywords
    #       "sp", "spp", "cf", "aff", "gr" when followed by "." (the
    #       modifier group then matches " sp." and the trailing-ID
    #       group can match " A. B-F36/0" — hollis2006 plate 3).
    #   (b) Modifier keyword as epithet — allow "sp", "spp" when NOT
    #       followed by ".". This handles danelian2006 "Acastea sp,
    #       Mg-100" (no period) and boughdiri2007 "Sethocapsa sp." (the
    #       parser needs the "sp" token to flow into the modifier).
    r"\s+(?:(?!sp\b|spp\b|cf\b|aff\b|gr\b)(?=[a-z])[a-z][a-zA-Z-]+|sp\b(?!\.)|spp\b(?!\.))"
    r"|"
    # " sp. cf./aff. <W>?. <epithet>" tail (boughdiri2007:
    # "Orbiculiforma sp. aff. mclaughlini", "Archaeodictyomitra sp.
    # aff. minoensis"). Mirrors the BAUMGARTNER Shape 1 tail. The
    # leading " sp." is REQUIRED so this branch only fires after a
    # bare "sp."; " cf./aff. <W>?. <epithet>" without "sp." is
    # handled by the shape above.
    r"\s+sp\.\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s*(?:\(\?\))?\s+)?[A-Z]?[a-z][a-zA-Z\-]+"
    r")*"
    r")"
    # Modifier: standard ``n. sp. / sp. / cf. / aff. / spp.`` plus
    # ``gr.`` (hollis2006 "Haliomma gr. A-K47/4", "Haliomma gr. b")
    # and ``indet.`` (hollis2006 "Spumellarian gen. et sp. indet.").
    r"(\s+(?:n\.\s*sp\.|sp\.\s*nov\.|sp\.|spp\.|cf\.|aff\.|gr\.|indet\.))?"
    # Trailing specimen identifier: hollis2006 uses
    #   "Haliomma gr. b" (single lowercase letter),
    #   "Haliomma gr. A-K47/4" (alphanumeric + dash + slash), AND
    #   "Corythomelissa sp. A. B-F36/0" (letter + ". " + alphanumeric).
    # We accept a leading single letter / digit OR an alphanumeric
    # token with optional dashes/slashes, optionally followed by a
    # ``. ``-separated second segment (e.g. ``A. B-F36/0``).
    # audit 2026-07-31: a single capital letter is rejected as the
    # identifier when it is an author INITIAL of a compared species —
    # "cf. S. excelsa" produced the corrupt pseudo-taxon
    # "Stichocapsa excelsa cf. S". "A. B-F36/0" (capital after the
    # dot) still matches, and the alphanumeric-specimen branch now
    # requires a digit/dash/slash or ". <CAP>" continuation so a bare
    # capital (author initial) can never be consumed by it either.
    r"(\s+(?:[A-Za-z](?!\.\s+[a-z])|\d+|[A-Z](?=\d|[-/]|\.\s+[A-Z])[A-Z\d]*(?:[-/][A-Z0-9]+){0,3})"
    r"(?:\.\s+[A-Z]\d*(?:[-/][A-Z0-9]+){0,3})?"
    r"(?=[\s,;:.()]|$))?",
)


# Baumgartner-style "1, 2- Species; 3- Species" clause. Used in
# Baumgartner 2008 (IRIS) and several other Mesozoic papers that use
# semicolon-separated clauses with a hyphen-minus between the label
# list and the species. Anchored on a non-digit boundary to avoid
# matching inside the prose (e.g. the "1" inside "100 µm").
# The species is constrained to a binomial shape (Genus + optional
# epithet) so that "Plate 1 - Middle and Upper..." prose doesn't
# match. Group 1: label list. Group 2: species.
#
# LABEL-LIST extensions beyond the original comma-separated form:
#   * numeric range "8-10" → 8, 9, 10. The dash BEFORE the species is
#     a separator; the dash INSIDE the label-list is part of the
#     range. The longest-match rule (Python `re` leftmost-first) plus
#     the `(?<![\dA-Za-z])` boundary means a range start "8" only
#     matches when not preceded by another digit; the trailing dash
#     is consumed by the range, so the species pattern starts at the
#     first capital letter ("Zhamoidellum").
#   * zero-width label-to-species gap: "7Williriedellum" with no
#     space. The dash-separator is made optional so the regex still
#     fires when the caption is tight-set.
#   * uncertainty marker "(?)" between genus and epithet:
#     "Stichomitra (?) sp. cf. S. (?) acuta", "Acaeniotyle (?) sp.".
#     The "(?)" is treated as a genus-level uncertainty marker and
#     stripped from the captured species.
_BAUMGARTNER_CLAUSE_RE = re.compile(
    r"(?<![A-Za-z]\s)"  # boundary: not preceded by letter+space (preamble like
    # "Plate 1 -", "Sample 1 -", "Figure 1 -")
    r"(?<![\dA-Za-z])"  # boundary: not preceded by digit/letter (in-word match
    # like the "1" inside "100 µm")
    r"(\d+"  # first label
    r"(?:"  # optional additional labels
    r"\s*[-–—‒]\s*\d+"  #   " - N" (range)
    r"|"
    r"\s*,\s*\d+"  #   ", N"
    r")*"
    r")"
    r"\s*[-–—‒]?\s*"  # separator: optional dash, optional spaces
    # (zero-width gap handles "7Williriedellum"
    #  where the caption has no space)
    r"([A-Z][a-zA-Z\-]{2,}"  # Genus (capitalized, ≥3 chars)
    r"(?:\s*\(\?\))?"  # optional "(?)" uncertainty marker after
    # genus: "Stichomitra (?)", "Acaeniotyle (?)"
    r"(?:"  # optional epithet (one shape)
    # Shape 1: " sp."/"spp." with optional "cf./aff. <W>. <epithet>" tail
    # Handles "Williriedellum sp. S", "Williriedellum sp. cf. W. sp. S",
    # "Sethocapsa sp. cf. S. dorysphaeroides", "Linaresia sp. cf. L. chrafatensis".
    r"\s+spp?\."  #   " sp." / " spp."
    r"(?:"  #   optional modifier tail
    r"\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s*(?:\(\?\))?\s+)?[A-Z]?[a-z][a-z\-]+"  #   " cf. W. epithet" / " cf. W. (?) epithet"
    r"(?:\s*(?:\.\s*[A-Z]|\s+[a-z][a-z\-]{2,}))?"  # optional trailing ". X" identifier
    # (e.g. "W. sp. S") or 2nd epithet
    r")?"
    # standalone trailing identifier: "Williriediedum sp. S" with no
    # cf./aff., OR "Zhamoidellum sp. 2" (numeric) — gold keeps the
    # numeric identifier. Allow either a capital letter or a digit.
    r"(?:\s+(?:[A-Z]|\d+)(?=[\s,;.(\s]|$))?"
    r"|"
    # Shape 2: " cf./aff. <W>. <epithet>" without leading "sp."
    r"\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s*(?:\(\?\))?\s+)?[A-Z]?[a-z][a-z\-]+"
    r"(?:\s+[a-z][a-z\-]{2,})?"
    r"|"
    # Shape 3: " <epithet>" — regular binomial
    r"\s+[a-z][a-z\-]{2,}"
    r")"
    r"?"  # epithet is OPTIONAL (Shape 4 below
    # is "genus only" — see the
    # author-citation guardrail in
    # the post-filter below).
    r"(?:\s+[a-z][a-z\-]{2,})?"  # optional 2nd epithet (Shape 3 only)
    r")"
    # Trailing single-letter or numeric identifier (e.g. "Spumellaria
    # gen. et sp. indet. A", "Nassellaria indet. A", "Zhamoidellum sp. 2").
    # Sits at the species level (not inside any epithet shape) so it
    # works for ALL paths — including the genus-only Shape 4 case which
    # Shape 1's tail doesn't cover.
    r"(?:\s+(?:[A-Z]|\d+)(?=[\s,;.(\s]|$))?"
)



# Pouille-style "Species (Pl. N, figs M)" clause. Used as a fallback
# when the OpenDataLoader pass synthesised a caption shaped like
#   "Syntagentactinia biocculosa (Pl. 1, figs 5)
#    Syntagentactinia? angulata n. sp. (Pl. 1, figs 12–14b) ..."
# i.e. species name FIRST, then the parenthetical plate/fig reference.
# _CAPTION_CLAUSE_RE only matches the inverse "fig N. Species" form.
# Group 1: species (with optional "?" uncertainty marker and a third
#          epithet for trinomial names). Group 2: optional modifier
#          (n. sp., sp., cf., aff., spp., sp. nov.). Group 3: figure
#          label list ("5" or "12-14b" or "8-11, 14").
_POUILE_CLAUSE_RE = re.compile(
    r"^([A-Z][a-z]+"  # Genus (capitalized)
    r"(?:"  # optional uncertainty or epithet
    r"\s*\??\.?\s+sp\."  #   "? sp." or ". sp." (OCR misreads space as ".")
    r"(?:\s+(?:[A-Z]\.|[A-Z]))?"  #     S. abbrev OR " sp. A" form
    r"(?:\s+(?:cf\.|aff\.)\s+(?:[A-Z]\.\s+)?[A-Z]?[a-z][a-z\-]+)?"
    r"|"
    r"\s*\?\s+[a-z][a-z\-]+"  #   "? epithet"
    r"|"
    r"\s+[a-z][a-z\-]+"  #   plain epithet
    r")*"
    r")"
    r"(\s+(?:n\.\s*sp\.|sp\.\s*nov\.|sp\.|spp\.|cf\.|aff\.))?"  # optional modifier
    r"\s*"
    r"\([^)]*?"  # opening paren
    r"[Pp](?:l|late)\.?\s*\d+"  # Pl. N
    r"\s*[,\.]\s*"  # separator ("," or ".")
    r"[Ff]igs?\.?\s*"
    r"(\d+[a-z]?"  # first fig num
    r"(?:\s*[\-–—‒]\s*\d+[a-z]?)?"
    r"(?:\s*,\s*\d+[a-z]?"
    r"(?:\s*[\-–—‒]\s*\d+[a-z]?)?"
    r")*"
    r")\s*\)"
)



# 2026-09-12 (composite captions): one plate, MANY species groups —
# "Plate 1. 1-5–Praenanina? hirsuta nov. sp.; 6–Nodotrisphaera ossispina
# ...; 8, 9–Hindeosphaera venusta ...; 12-17–Glomeropyle algidum ..."
# (Bragin 2020). The clause regex fragments on this shape and Stage-1
# LLMs return only the FIRST group, so the caption set {1..5} fed the
# hallucination filter which killed 12 real panels. This pattern finds
# every "labels–Genus [epithet]" group: a numeric label list (comma /
# range separators) joined by a dash to a capitalised genus.
# 2026-09-12 (letter-label composite captions): SEM-plate captions key
# their panels with PARENTHESISED LETTERS —
#   "Fig. 7. Scanning Electron Micrographs (SEM) of ... . (A)
#    Pseudoalbaillella cf. elegans, PRC552. (B, C) P. cf. elongata,
#    PRC553. (D-G) P. cf. fusiformis ..."
# (Thassanapak 2020). Same composite structure as the numeric style,
# different label FAMILY: single letters, comma lists and letter ranges
# inside parentheses. Parentheses are the unambiguous structural anchor
# — prose initials never sit alone inside parens. The species body may
# carry an ABBREVIATED genus ("P. cf. elongata" for a species whose
# full genus appeared in an earlier group).
_PAREN_LETTER_GROUP_RE = re.compile(
    r"\(\s*([A-Z](?:\s*[,–—-]\s*[A-Z])*)\s*\)\s*"
    r"([A-Z][a-zA-Z-]*\.?)"
    r"(?:\s+(cf\.|aff\.))?"
    r"(?:\s+([a-z][a-zA-Z-]+))?"
)



_PAREN_DIGIT_GROUP_RE = re.compile(
    # Cluster C: "(1) Globotruncana sp. cf. G. bulloides Vogler; (2) ..."
    # paren-wrapped DIGIT labels; the species body is captured verbatim
    # (genus, optional sp./spp., optional cf./aff. with abbreviated genus
    # "G. bulloides", trailing epithet words) and stops at capitalised
    # author surnames and at the next paren-digit group.
    r"\(\s*(\d{1,3}(?:\s*[,–—-]\s*\d{1,3})*)\s*\)\s*"
    r"([A-Z][a-zA-Z-]+(?:\s+(?:sp\.|spp\.))?(?:\s+(?:cf\.|aff\.)\s*(?:[A-Z]\.\s*)?[a-z][a-zA-Z-]+)*(?:\s+[a-z][a-zA-Z-]+)*)"
)



# 2026-09-15 (external review): PDF hyphenation at line breaks splits
# species epithets ("perapedien-\nsis"); parse_caption joins these once
# before any parser runs. Lowercase continuation only — genuinely
# hyphenated compound words at a line end keep their hyphen.
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")


_COMPOSITE_GROUP_RE = re.compile(
    # A group must START at the caption anchor, a semicolon, a colon or
    # a period — the separators journals actually put between species
    # groups. Without this anchor constraint, prose like
    # "Sample 0501-21-03, Middle Jurassic" backtracks into a bogus
    # group (labels="1", genus="Middle").
    r"(?:^|[.;:])\s*"
    r"(\d{1,3}[a-z]?(?:\s*[,–—-]\s*\d{1,3}[a-z]?)*)"
    # 2026-09-12 (Cluster D): the label→species separator is a dash in
    # Bragin-style captions ("1-5–Species") but a PERIOD in others
    # ("Plate 5. 1-3. Dactyliodiscus lenticulatus (Jud)"). Accept both.
    r"(?:\s*[–—-]|\s*\.\s+)\s*"
    r"(?:"
    # Species group: capitalised genus (+ optional epithet).
    r"([A-Z][a-zA-Z-]+\??)(?:\s+([a-z][a-zA-Z-]{3,}))?"
    r"|"
    # Open-nomenclature placeholder head: "gen. et sp. indet. A" /
    # "sp. indet. B" — journals routinely key plates with these
    # morphotype identifiers; they are real taxa groups, not prose.
    r"((?:gen\.\s*)?(?:(?:et\s+)?sp\.|gen\.)\s+indet\.?\s*[A-Z]?)"
    r")"
)


# Specimen-type words that head description entries ("2–paratype, GIN
# no ..."), not species groups.
_COMPOSITE_NON_SPECIES = {
    "paratype",
    "holotype",
    "specimen",
    "detail",
    "type",
    # 2026-09-12 (Cluster D): specimen-catalogue repository acronyms —
    # "1 – GIN, no. 4870/269" clauses matched "GIN" as a genus and
    # fabricated bogus species groups.
    "gin",
    "pin",
    "nhm",
    "usp",
}



# ---------------------------------------------------------------------------
# Data classes for stage I/O
# ---------------------------------------------------------------------------


# 2026-12-19 (P0): match_panel re-renders the SAME candidate list once per
# panel of a figure (a 20-panel plate rendered a 20-entry list 20 times with
# indent=2). Memoise the rendered string by content; the cache is bounded and
# cleared wholesale when full, so a long run cannot grow it without limit.
_PAIRS_JSON_CACHE: dict[tuple, str] = {}

_PAIRS_JSON_LOCK = RLock()

_PAIRS_JSON_CACHE_MAX = 256



_NOMENCLATURE_STRENGTH_BY_MODIFIER: dict[str, str] = {
    "cf.": "cf.",
    "sp. cf.": "cf.",
    "aff.": "aff.",
    "ex gr.": "ex gr.",
    "?": "?",
    "(?)": "?",
}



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



def _parse_paren_digit_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse paren-wrapped digit-label composite captions —
    "(1) Globotruncana sp. cf. G. bulloides Vogler; (2) ..." with heavy
    cf. open nomenclature (Palaeoworld/Brežđe style). Fires only with
    >= 2 groups; fewer falls through to the existing parsers."""
    if not text:
        return None
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._PAREN_DIGIT_GROUP_RE.finditer(text):
        labels = _compat._regex_expand_label_list(m.group(1))
        species = (m.group(2) or "").strip()
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_paren_digit",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs



def _parse_paren_letter_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse paren-letter composite captions ("(A) Species ... (B, C)
    Species ..."). Fires only when >= 2 well-formed groups exist —
    single groups fall through to the existing parsers. Acronym parens
    ("(SEM)") cannot match because the label grammar requires a SINGLE
    letter."""
    if not text:
        return None
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._PAREN_LETTER_GROUP_RE.finditer(text):
        labels = _compat._expand_letter_labels(m.group(1))
        genus = m.group(2)
        cf_aff = (m.group(3) or "").strip()
        epithet = (m.group(4) or "").strip()
        if cf_aff and not epithet:
            # "P. cf." with the epithet truncated — unusable group.
            continue
        species = " ".join(x for x in (genus, cf_aff, epithet) if x)
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_paren_letter",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs



def _parse_composite_caption(text: str) -> list[_compat.CaptionPair] | None:
    """Parse a composite plate caption (one plate, many species groups).

    Fires only when the text is anchored by ``Plate N.`` AND at least
    TWO distinct label groups match — single-group captions follow the
    existing clause/reconstruction parsers. Returns None when the
    composite shape is absent, so the caller falls through.
    """
    if not text:
        return None
    m_anchor = _compat.re.match(r"^\s*(?:Explanation\s+of\s+)?Plate\s+\d+", text, _compat.re.IGNORECASE)
    if not m_anchor:
        return None
    pairs: list[_compat.CaptionPair] = []
    seen: set[str] = set()
    for m in _compat._COMPOSITE_GROUP_RE.finditer(text):
        labels = _compat._regex_expand_label_list(m.group(1))
        open_nom = (m.group(4) or "").strip()
        if open_nom:
            # "4, 5–gen. et sp. indet. A" — an author-assigned
            # morphotype identifier; a real taxa group, kept verbatim.
            species = _compat.re.sub(r"\s+", " ", open_nom)
        else:
            # 2026-09-15 (external review): the "?" uncertainty marker is
            # part of the author's taxon concept ("Noritus? sp.",
            # "Plafkerium? sp.", "Savaryella? nikishini") — stripping it
            # silently upgraded an uncertain identification to a certain
            # one. Keep the marker verbatim.
            genus = (m.group(2) or "").strip()
            if genus.lower() in _compat._COMPOSITE_NON_SPECIES:
                # "2–paratype, GIN no ..." — a specimen-type entry, not
                # a species group.
                continue
            epithet = (m.group(3) or "").strip()
            species = f"{genus} {epithet}".strip()
            # Nomenclatural modifier tails: "Savaryella? nikishini nov. sp."
            # / "… nov" (Bragin prints "nov" without the dot). Without this
            # the composite parser cut "nov. sp." off, degrading a new-species
            # designation to a bare binomial.
            tail_consumed = 0
            tail = text[m.end() : m.end() + 24]
            m_nov = _compat.re.match(r"\s+(nov\.?\s*(?:sp\.?)?|sp\.\s*nov\.?|n\.\s*sp\.)", tail)
            if m_nov:
                species = f"{species} {m_nov.group(1).strip()}"
                tail_consumed = m_nov.end()
            # Open-nomenclature tail: "3- Williriedellum sp. S; 4- ..."
            # the short-code tail ("sp. S", "sp. cf. W.") sits right
            # after the group match and is part of the species name.
            # (Skipped when the modifier tail above already consumed the
            # " sp." — otherwise "Noritus? sp." would gain a second "sp.".)
            tail = text[m.end() + tail_consumed : m.end() + tail_consumed + 48]
            m_tail = _compat.re.match(
                r"\s+((?:sp|spp)\.\s*(?:cf\.\s*|aff\.\s*)?[A-Z](?:\.\s*[A-Za-z][a-zA-Z-]*|\.\s*[A-Z])?|(?:sp|spp)\.)",
                tail,
            )
            if m_tail:
                species = f"{species} {m_tail.group(1).strip()}"
        if not labels or not species:
            continue
        new_labels = [lbl for lbl in labels if lbl not in seen]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.7,
                notes="regex_fallback_composite",
                raw_text=m.group(0)[:120],
            )
        )
    if len(pairs) < 2:
        return None
    return pairs



def _regex_parse_caption(caption_text: str) -> list[CaptionPair]:
    """Regex-only caption parser (cached; see _regex_parse_caption_cached).

    2026-10-24 (code audit B5): this parser was invoked at 4+ separate
    call sites per region with no memoisation, re-running the full
    clause regex pass over the same caption text. The parse is a pure
    function of the string, so results are cached on the string and
    returned as FRESH CaptionPair copies — callers may freely mutate
    the returned list and pairs without contaminating the cache.
    """
    return [
        _compat._dc_replace(cp, labels=list(cp.labels)) for cp in _compat._regex_parse_caption_cached(caption_text)
    ]



@lru_cache(maxsize=512)
def _regex_parse_caption_cached(caption_text: str) -> tuple[_compat.CaptionPair, ...]:
    """Regex-only caption parser used as a fallback when the LLM is unavailable.

    Returns ``CaptionPair`` objects with ``confidence=0.7`` (lower than the
    LLM's typical 0.9) so the caller can prefer LLM results when both are
    present.  Handles:
        "figs 1-3. Entactinia itsukichiensis: ..."
        "fig 1, 4. Trilonche crassispinosa (Sashida & Tonishi): ..."
        "figs 5-8. Provisocyntra densa Feng n. sp.: ..."
        "1. Amphisphaera coronata EHRENBERG gr. ..."  (Hollis 2006
         numbered-list form without a "Fig." prefix — added in Round 8
         with the (?=[A-Z]) lookahead gate so prose like
         "1. Introduction" doesn't match as a panel label)
    """
    if not caption_text:
        return ()
    # Normalise ligatures ("ﬁgs" → "figs") and curly punctuation first;
    # otherwise the U+FB01 ligature in OpenDataLoader output makes
    # _CAPTION_CLAUSE_RE miss every clause and return zero pairs.
    text = _compat._normalize_caption_text(caption_text)
    # 2026-09-15 (external review): join PDF hyphenation so epithets split
    # across line breaks ("perapedien-\nsis") parse as one word.
    text = _compat._HYPHEN_BREAK_RE.sub(r"\1\2", text)
    # 2026-09-12 (composite captions): "Plate 1. 1-5–Species A ...;
    # 6–Species B ...; 12-17–Species D" — one plate, many numbered
    # species groups separated by specimen-catalogue prose. The clause
    # regex fragments on this shape and Stage-1 LLMs return only the
    # first group, so the caption set starved the hallucination filter
    # (Bragin: 12/17 real panels dropped). When the composite shape
    # yields >= 2 groups it IS the correct parse — return it directly.
    composite = _compat._parse_composite_caption(text)
    if composite:
        return tuple(_compat._reject_non_taxon_pairs(composite))
    # 2026-09-12: paren-letter composite captions ("(A) Species ...
    # (B, C) Species ...") — SEM-plate style, letter label family.
    paren_letter = _compat._parse_paren_letter_caption(text)
    if paren_letter:
        return tuple(_compat._reject_non_taxon_pairs(paren_letter))
    # 2026-09-12: paren-digit composite captions ("(1) Genus sp. cf.
    # G. epithet ...; (2) ...") — Brežđe/Palaeoworld style.
    paren_digit = _compat._parse_paren_digit_caption(text)
    if paren_digit:
        return tuple(_compat._reject_non_taxon_pairs(paren_digit))
    # audit 2026-07-31: period-separated DISCRETE labels —
    # "Figs 1-3. 5. 8. 10. 12: Archaespongoprunum sp." — are a real
    # caption convention that the clause regex cannot parse (it stops
    # at the first period). Normalise the trailing "N. N. N." run to
    # the comma form before the clause regex runs. Only fires when a
    # digit follows a period, so "figs 1-2. Entactinia sp." (species
    # after the period) is untouched.
    text = _compat.re.sub(
        r"(\bfigs?\s+(?:\d+[a-z]?(?:\s*[,\-–—]\s*(?:\d+[a-z]?|[a-z]))*))"
        r"\.\s+((?:\d+[a-z]?\.\s*)*(?:\d+[a-z]?))"
        r"(?=[:A-Z])",
        lambda m: m.group(1) + ", " + ", ".join(x.rstrip(".") for x in m.group(2).split()),
        text,
        flags=_compat.re.IGNORECASE,
    )
    # Strip leading "Explanation of Plate N." so the regex doesn't anchor on
    # the word "Explanation" (which is not a real label).
    text = _compat.re.sub(
        r"^\s*Explanation\s+of\s+Plate\s+\d+\s*[\.:,]?\s*",
        "",
        text,
        count=1,
        flags=_compat.re.IGNORECASE,
    )
    pairs: list[_compat.CaptionPair] = []
    seen_labels: set[str] = set()
    for m in _compat._CAPTION_CLAUSE_RE.finditer(text):
        labels_raw = m.group(1)
        species = (m.group(2) or "").strip()
        modifier = (m.group(3) or "").strip()
        # Group 4: trailing identifier after the modifier ("sp. 1" →
        # identifier " 1"). When present, the species is already the
        # gold form ("Entactinia sp. 1"): the modifier is folded into
        # the species string and the modifier field is cleared so the
        # caller doesn't double-count it (e.g. "Entactinia sp. 1 sp.").
        trailing_id = (m.group(4) or "").strip() if m.lastindex and m.lastindex >= 4 else ""
        if trailing_id:
            species = (species + " " + modifier + " " + trailing_id).strip()
            modifier = ""
        if not species:
            continue
        # Drop "Genus & species indet." type names (not a binomial).
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # 2026-09-11 header-number fix: a SINGULAR "Fig. N." anchor makes
        # N the figure header number, not a panel label — using it as the
        # pair key collided with panel ids derived from the same header
        # (od_plate_..._p003_pl02 keyed by "2") and mis-tagged panels.
        # When the caption carries an in-text panel enumeration
        # ("... in the Kondurovka (1–3)"), those are the real labels.
        # Plural anchors ("figs 1-3") and bare numbered lists keep the
        # existing behaviour — there the numbers ARE panel labels. A
        # singular caption with no enumeration keeps the header number:
        # single-panel figures legitimately key their only panel by it
        # ("Fig. 1. Entactinia itsukichiensis: ..." pinned test).
        prefix_match = _compat.re.match(r"^[Ff]ig(?:ure)?\.", m.group(0))
        if prefix_match and len(labels) == 1:
            enum_match = _compat.re.search(r"\((\d+[a-z]?(?:\s*[,\-–—]\s*\d+[a-z]?)+)\)", text)
            if enum_match:
                enum_labels = _compat._regex_expand_label_list(enum_match.group(1))
                if enum_labels:
                    labels = enum_labels
        # Phase 64 audit: skip labels already assigned to a previous
        # species, but KEEP the non-conflicting ones so the partial
        # overlap case (e.g. "1,2" followed by "2,3") doesn't silently
        # drop label 3 — the previous "skip entire clause on any conflict"
        # strategy caused valid species-label mappings to be lost.
        new_labels = [lbl for lbl in labels if lbl not in seen_labels]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen_labels.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier=modifier,
                confidence=0.7,
                notes="regex_fallback",
                raw_text=m.group(0)[:120],
            )
        )

    # Pouille-style caption fallback: when the OpenDataLoader pass
    # couldn't find a real "Plate N" header (Pouille 2014 has none) it
    # reconstructs a synthetic caption shaped like
    #   "Plate 1. (Reconstructed from systematic descriptions)
    #    Syntagentactinia biocculosa (Pl. 1, figs 5)
    #    Syntagentactinia? angulata n. sp. (Pl. 1, figs 12–14b) ..."
    # where the species comes BEFORE the "(Pl. N, figs M)" reference.
    # _CAPTION_CLAUSE_RE only matches the inverse "Fig. N. Species" form,
    # so without this pass the regex parser returns zero pairs and the
    # order-based fallback tags every panel with taxa[0].
    seen_lines: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line in seen_lines:
            continue
        seen_lines.add(line)
        m = _compat._POUILE_CLAUSE_RE.match(line)
        if not m:
            continue
        species = m.group(1).strip()
        modifier = (m.group(2) or "").strip()
        labels_raw = m.group(3)
        # Filter: skip the synthetic header line "Plate N. (Reconstructed ...)"
        # (matched by the regex when the only "fig" mention is in the
        # reconstructed-from marker) and obvious non-species rows.
        if "Reconstructed" in species or "Reconstructed" in modifier:
            continue
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # Phase 64 audit: filter conflicting base labels instead of
        # skipping the entire clause. "14b" consumes "14" as well so
        # later "fig 14" mentions don't get a new species — but any
        # OTHER base labels in the same clause are still valid.
        base_labels: set[str] = set()
        for lbl in labels:
            base = _compat.re.match(r"(\d+)", lbl)
            if base:
                base_labels.add(base.group(1))
        # Consuming a base label (e.g. "14" from "14b") also blocks
        # bare "fig 14" references from creating a duplicate species.
        conflicting_bases = base_labels & seen_labels
        for lbl in conflicting_bases:
            seen_labels.add(lbl)
        # Filter to only the labels whose base is not yet consumed.
        new_labels = [
            lbl
            for lbl in labels
            if not (
                _compat.re.match(r"(\d+)", lbl) and _compat.re.match(r"(\d+)", lbl).group(1) in conflicting_bases
            )
        ]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen_labels.add(lbl)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier=modifier,
                confidence=0.65,
                notes="regex_fallback_pouille",
                raw_text=line[:120],
            )
        )

    # Danelian-style caption fallback: each species clause starts a
    # new line with a bare number + ")" (no "Fig." prefix), e.g.
    #   "1) Acastea sp.cf. A. remusa HULL, Mg-100;
    #    2-3) Archaeodictyomitra apiarium (RÜST), Mg-2; ..."
    # _CAPTION_CLAUSE_RE requires a "Fig" anchor which these clauses
    # don't have, and a non-anchored scan matches the wrong "1" in
    # "100 µm for all figures" (line above). Danelian's clauses are
    # all on one long line (separated by ";") so a single finditer
    # pass with MULTILINE only finds the first one — split on ";"
    # and match each clause independently.
    danelian_clauses: list[str] = []
    # The optional leading "Plate N\b" lets the lead regex skip a
    # "Plate I. (1) Species" preamble (Bragin 2025 puts the labels
    # after a "Plate I." heading on the same line). The non-capturing
    # group is consumed by the regex match but does not affect
    # `_DANELIAN_CLAUSE_RE.match` which re-anchors on the captured
    # label.
    danelian_lead_re = _compat.re.compile(
        r"(?:Plate\s+[IVXivx\d]+\.?\s*)?"
        r"(?:\s*\(\d+(?:\s*[,\-–—]\s*\d+)*\s*\)\s+\??[A-Z]"
        r"|"
        r"\d+(?:\s*[,\-–—]\s*\d+)*\s*[)\.:]\s+\??[A-Z])"
    )
    plate_preamble_re = _compat.re.compile(r"^\s*(?:Plate\s+[IVXivx\d]+\.?\s*)?")
    for chunk in _compat.re.split(r"[;\n]", text):
        chunk = chunk.strip()
        if not chunk:
            continue
        # Only consider chunks that contain a label (possibly a
        # range like "2-3" or a list like "2, 3") + ")" / ".)" — the
        # label may be preceded by a long preamble (Bragin 2025's
        # "Plate I. ...prose... (1‒3) family Parvicingulidae: (1)
        # Species, ..." has the first label in the middle of the
        # chunk). Find the first label-anchored position and slice
        # the chunk from there.
        m_lead = danelian_lead_re.search(chunk)
        if not m_lead:
            continue
        chunk = chunk[m_lead.start() :]
        # Strip a leading "Plate I. " preamble so the inner
        # _DANELIAN_CLAUSE_RE.match can anchor on the label.
        chunk = plate_preamble_re.sub("", chunk, count=1)
        danelian_clauses.append(chunk)
    for clause in danelian_clauses:
        # Use finditer (not just .match at the start) so multiple
        # "(N) Species" pairs inside a single chunk (separated by
        # ", ") all get captured. Bragin 2025's "Plate I." preamble
        # has up to 11 such pairs in one chunk; Danelian's
        # "; "-separated chunks usually have just 1. The preamble-
        # word filter below prevents baum-style "(1-7) Sample" prose
        # from being (mis)matched as a (label, species) clause.
        for m in _compat._DANELIAN_CLAUSE_RE.finditer(clause):
            labels_raw = m.group(1)
            # Group 2: optional "?" prefix (uncertainty marker on genus).
            # Group 3: the species itself. Group 4: the sp./cf./aff. modifier.
            # Group 5: trailing specimen identifier (e.g. "Haliomma gr. b",
            # "Corythomelissa sp. A. B-F36/0") — folded into the species
            # string so the caller sees the gold form.
            species = m.group(3).strip()
            modifier = (m.group(4) or "").strip()
            trailing_id = (m.group(5) or "").strip() if m.lastindex and m.lastindex >= 5 else ""
            if modifier:
                # audit 2026-07-31: cf./aff. are comparison qualifiers
                # whose target follows in the text — folding the bare
                # "cf." into the species string produced the dangling
                # pseudo-taxon "Stichocapsa excelsa cf.". Keep the
                # primary species only (gold convention); gr./indet./
                # sp. etc. still fold (hollis "Haliomma gr. b" needs
                # "gr.").
                if modifier.lower() not in ("cf.", "aff."):
                    species = (species + " " + modifier).strip()
                modifier = ""
            if trailing_id:
                species = (species + " " + trailing_id).strip()
            if not species:
                continue
            if "indet" in species.lower() or "& species" in species.lower():
                continue
            # Filter common preamble words that start with a capital
            # letter but are not Latin genera.
            if species.lower() in {
                "sample",
                "plate",
                "scale",
                "figure",
                "section",
                "bar",
                "upper",
                "lower",
                "middle",
                "all",
                "see",
                "cf",
                "aff",
                "et",
                "al",
                "vol",
                "no",
            }:
                continue
            labels = _compat._regex_expand_label_list(labels_raw)
            if not labels:
                continue
            # Phase 64 audit: keep non-conflicting labels (same fix as above).
            new_labels = [lbl for lbl in labels if lbl not in seen_labels]
            if not new_labels:
                continue
            for lbl in new_labels:
                seen_labels.add(lbl)
            pairs.append(
                _compat.CaptionPair(
                    labels=new_labels,
                    species=species,
                    modifier=modifier,
                    confidence=0.65,
                    notes="regex_fallback_danelian",
                    raw_text=m.group(0)[:120],
                )
            )

    # Baumgartner-style caption fallback: semicolon-separated clauses
    # shaped like "1, 2- Williriedellum marcucciae; 3- Williriedellum
    # sp. S; ..." — used in Baumgartner 2008 (IRIS) and other Mesozoic
    # papers. _CAPTION_CLAUSE_RE requires "Figs" or ":"/".", neither
    # of which appears in this convention. Run finditer over the full
    # text; the regex's lookbehind boundary already prevents matches
    # inside prose like "100 µm for all illustrations".
    for m in _compat._BAUMGARTNER_CLAUSE_RE.finditer(text):
        labels_raw = m.group(1)
        species = m.group(2).strip()
        if not species:
            continue
        # Filter obvious non-species: location words, lithology, etc.
        # 2026-09-17 (parse review): keep morphotype forms ("Spumellaria
        # indet. A" — the gold convention); drop only bare indet mentions.
        _is_morphotype = _compat.re.search(r"indet\.?\s*[A-Z]\s*$", species or "")
        if ("indet" in species.lower() and not _is_morphotype) or "& species" in species.lower():
            continue
        if species.lower() in {"sample", "plate", "scale"}:
            continue
        # Genus-only matches (no epithet and no "sp.") are accepted if:
        #   1. The species is followed by an author citation in
        #      parentheses — e.g. "Archaeodictyomitra (Mizutani)".
        #   2. The species is followed by an uncertainty marker — e.g.
        #      "Triactoma" followed by ";" (next clause) or
        #      "(?)" / "(?) sp." patterns.
        #   3. The species is preceded by a species-list preamble
        #      (i.e. NOT the "Plate N - <prose>" preamble, which is
        #      already blocked by the regex's lookbehind boundary).
        # The original filter only accepted option (1), which
        # over-rejected real single-word genera like "Triactoma" in
        # the baum pl02 caption ("1, 2- Triactoma; 8-10- ..."). Adding
        # the additional accept paths lifts that without re-enabling
        # the original "Plate 1 - Middle" false positive (the
        # lookbehind `(?<![A-Za-z]\s)` on the regex already blocks
        # that preamble pattern).
        tokens = species.split()
        if len(tokens) == 1 and tokens[0][0].isupper():
            tail = text[m.end() : m.end() + 8].lstrip()
            tail_first = tail[:1]
            # Accept if the next non-space character is one of:
            #   "(" — author citation or "(?)" uncertainty marker
            #   ";" — next clause
            #   "." — sentence end
            #   digit — next label
            #   end-of-text — final clause
            # Reject otherwise (prose continuation like
            # "Middle and Upper..." or "Ferresium in Baumgartner...").
            if tail_first not in ("(", ";", ".", ""):
                # Special case: a digit at the start of the tail is
                # the start of the next label.
                if not (tail_first.isdigit()):
                    continue
        labels = _compat._regex_expand_label_list(labels_raw)
        if not labels:
            continue
        # Phase 64 audit: keep non-conflicting labels (same fix as above).
        new_labels = [lbl for lbl in labels if lbl not in seen_labels]
        if not new_labels:
            continue
        for lbl in new_labels:
            seen_labels.add(lbl)
        # Patch up missing A/B identifier for Spumellaria / Nassellaria
        # "gen. et sp. indet." forms. The regex stops at "gen" (because
        # "et" is 2 chars and doesn't match the epithet shape), so the
        # "A" / "B" suffix at the end of the clause is unreachable.
        # We look ahead up to 30 chars in the caption for a single
        # capital letter identifier; if found we append it to the
        # species so the post-normalize step yields "Spumellaria
        # indet. A" (matching gold). The previous pattern ``\b([A-Z])\b``
        # was too loose — it could grab the leading "P" of "Plate", the
        # "M" of "Mizutani", or any other capital letter that happened
        # to be in the next 30 chars. Tighten the boundary to require
        # the identifier to be at the end of the clause: followed by
        # a clause terminator (``;``, ``.``, or end-of-text), never
        # by a word that would indicate we matched the wrong capital.
        if _compat.re.match(r"^(Spumellaria|Nassellaria)\s+gen\.?$", species, flags=_compat.re.IGNORECASE):
            tail_window = text[m.end() : m.end() + 30]
            m_id = _compat.re.search(r"\b([A-Z])\b(?=\s*[;.,]|\s*$)", tail_window)
            if m_id:
                species = species + " " + m_id.group(1)
        pairs.append(
            _compat.CaptionPair(
                labels=new_labels,
                species=species,
                modifier="",
                confidence=0.65,
                notes="regex_fallback_baumgartner",
                raw_text=m.group(0)[:120],
            )
        )
    # Normalize species strings across all parsers to strip "(?)" markers,
    # "sensu <Author>" tails, and normalize Spumellaria / Nassellaria
    # "gen. et sp. indet." forms to "indet." (the gold convention).
    normalized: list[_compat.CaptionPair] = []
    for p in pairs:
        sp = _compat._normalize_species(p.species)
        if not sp:
            continue
        if sp != p.species:
            p2 = _compat.CaptionPair(
                labels=p.labels,
                species=sp,
                modifier=p.modifier,
                confidence=p.confidence,
                notes=p.notes,
                raw_text=p.raw_text,
            )
            normalized.append(p2)
        else:
            normalized.append(p)
    # 2026-09-11 caption-quality gate: drop regex pairs whose "species"
    # is prose (stopword tokens) or a geologic time term mis-read as a
    # genus — see _species_candidate_rejected.
    return tuple(_compat._reject_non_taxon_pairs(normalized))



def _caption_pairs_json_cached(pairs: list[CaptionPair]) -> str:
    """Render caption pairs as pretty JSON, memoised by content."""
    key_parts: list[tuple] = []
    for p in pairs:
        try:
            conf = round(float(p.confidence or 0.0), 4)
        except (TypeError, ValueError):
            # A malformed confidence (str/None/NaN) must not break the
            # prompt build; it only costs a cache miss.
            conf = 0.0
        labels = p.labels or ()
        if isinstance(labels, str):
            labels = (labels,)
        key_parts.append(
            (
                tuple(str(x) for x in labels),
                str(p.species or ""),
                str(p.modifier or ""),
                conf,
            )
        )
    key = tuple(key_parts)
    with _compat._PAIRS_JSON_LOCK:
        hit = _compat._PAIRS_JSON_CACHE.get(key)
    if hit is not None:
        return hit
    rendered = _compat.json.dumps([p.to_dict() for p in pairs], ensure_ascii=False, indent=2)
    with _compat._PAIRS_JSON_LOCK:
        if len(_compat._PAIRS_JSON_CACHE) >= _compat._PAIRS_JSON_CACHE_MAX:
            _compat._PAIRS_JSON_CACHE.clear()
        _compat._PAIRS_JSON_CACHE[key] = rendered
    return rendered



def caption_nomenclature_strength_for_label(
    caption_text: str, label: str
) -> tuple[str | None, str]:
    """Return the caption's species string for a panel label + open-nomenclature strength.

    2026-12-20 live-test fix: LLM-first output dropped the ``sp. cf.``
    qualifier (Ito 2021 Fig.6/Fig.10) and stamped the bare binomial with
    confidence 0.98. This helper recovers the caption-side wording so the
    pipeline can keep the qualifier and cap confidence.
    """
    if not caption_text:
        return None, "none"
    target = str(label or "").strip()
    if not target:
        return None, "none"
    try:
        pairs = _compat._regex_parse_caption(caption_text) or []
    except Exception:
        pairs = []
    for pair in pairs:
        labels = [str(x).strip() for x in (getattr(pair, "labels", None) or [])]
        if target not in labels:
            continue
        species = (getattr(pair, "species", None) or "").strip()
        mod = (getattr(pair, "modifier", None) or "").strip().lower()
        strength = _compat._NOMENCLATURE_STRENGTH_BY_MODIFIER.get(mod, "none")
        low = species.lower()
        if strength == "none":
            if "sp. cf." in low or low.startswith("cf.") or " cf. " in low:
                strength = "cf."
            elif " aff. " in low or low.startswith("aff."):
                strength = "aff."
            elif "ex gr." in low or "ex gr" in low:
                strength = "ex gr."
            elif "?" in species:
                strength = "?"
        return (species or None), strength
    return None, "none"
