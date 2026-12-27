from __future__ import annotations

import re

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
    r"(?:\s*[–—-]|\s*\.\s+|\s*,\s+)\s*"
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


_NOMENCLATURE_STRENGTH_BY_MODIFIER: dict[str, str] = {
    "cf.": "cf.",
    "sp. cf.": "cf.",
    "aff.": "aff.",
    "ex gr.": "ex gr.",
    "?": "?",
    "(?)": "?",
}
