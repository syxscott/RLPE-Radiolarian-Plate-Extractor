"""Taxon name parsing and taxon record conversion."""

from __future__ import annotations

from . import _compat


def _normalise_species_name(species: str | None) -> str | None:
    if not species:
        return None
    return " ".join(str(species).split()).strip(" .,;") or None


def _normalize_dwc_name(species: str | None) -> str | None:
    """DwC-friendly normalized name for ``TaxonRecord.normalized_name``.

    Audit 2026-08-19 B-2 fix: separate ``verbatim_name`` (raw OCR
    string, preserves ``?`` / ``cf.`` / OCR capitalisation errors)
    from ``normalized_name`` (cleaned form used for entity linking).

    Differentiates from :func:`_normalise_species_name` by:

    * Stripping the ICZN open-nomenclature uncertainty marker
      ``?`` (a reviewer's flag, not part of the scientific name).
    * Lower-casing the trailing characters of the genus token so
      common OCR case errors like ``pHractus`` → ``Phractus`` are
      corrected while valid mixed-case forms are preserved.
    * Preserving ICZN qualifier markers (``cf.``, ``aff.``,
      ``sp.``, ``spp.``, ``n. sp.``).

    Returns ``None`` when the input is empty / whitespace-only.
    """
    base = _compat._normalise_species_name(species)
    if not base:
        return None
    # Strip the ICZN open-nomenclature ``?`` marker on the genus
    # (e.g. ``Theocorys? phyzella`` → ``Theocorys phyzella``).  The
    # marker is preserved in ``verbatim_name`` so reviewers can see
    # the original OCR.
    base = base.replace("?", "").strip()
    if not base:
        return None
    # 2026-10-21 (B12): removing the ICZN "?" marker can leave an
    # EMPTY parenthesis pair behind — "Acaeniotyle (?) sp." became
    # "Acaeniotyle () sp." and the residue was carried into
    # ``normalized_name`` (34 of the 486 gold rows were affected).
    # Drop the empty bracket pairs (ASCII and full-width) and
    # collapse the whitespace they leave behind. A bracket pair that
    # still has content ("Acaeniotyle (sp.)") is kept verbatim.
    base = _compat.re.sub(r"\(\s*\)|（\s*）", " ", base)
    base = " ".join(base.split())
    # Fix common OCR case errors on the leading genus token: only
    # adjust when the token has uppercase letters in the trailing
    # positions (e.g. ``pHractus`` or ``ACTINOMMA``).  Leave
    # well-formed names like ``Phractus`` untouched.
    tokens = base.split()
    if tokens and len(tokens[0]) > 1:
        first = tokens[0]
        if first[0].isalpha() and any(c.isupper() for c in first[1:]):
            tokens[0] = first[0].upper() + first[1:].lower()
            base = " ".join(tokens)
    return base or None


def _verbatim_species_name(species: str | None) -> str | None:
    """Build the literal OCR string for ``TaxonRecord.verbatim_name``.

    Audit 2026-08-19 B-2 fix: verbatim_name must preserve the raw
    source text (including ``?``, ``cf.``, OCR case errors, and
    surrounding whitespace patterns) so reviewers can round-trip
    back to the caption.  We only collapse internal whitespace and
    strip leading/trailing whitespace — punctuation (``?``, ``.``
    in ``sp.``) and case are left untouched.
    """
    if not species:
        return None
    s = " ".join(str(species).split()).strip()
    return s or None


def _taxon_parts(species: str | None) -> dict[str, str | None]:
    """Conservative taxon string decomposition for the data-package view.

    The earlier dual-loop heuristic broke on nested-author citations
    such as ``"Genus species cf. S. excelsa"`` (bandini2011 pl08 / pl09)
    because the second loop would treat ``S.`` (a single-letter author
    initial) as the start of a qualifier and emit
    ``qualifier="S. excelsa"`` while overwriting the real epithet.

    This implementation is a single left-to-right scan that recognises
    the well-known micropalaeontology shapes and prefers silence
    (None) over invention when the shape is ambiguous:

      * ``"Genus species"``                       → genus + epithet, no qualifier
      * ``"Genus cf. species"``                    → genus only, qualifier="cf. species"
      * ``"Genus species cf. S. excelsa"``         → genus + epithet, qualifier="cf. S. excelsa"
      * ``"Theocorys? phyzella"``                  → genus="Theocorys", epithet="phyzella", qualifier="?"
      * ``"Genus sp."`` / ``"Genus spp."``          → genus only, qualifier="sp."/"spp."

    Anything that does not match one of these shapes falls back to the
    safest projection: genus = first token (if capitalised), epithet
    = the first lower-cased token after the genus, qualifier = None.
    The full input string is preserved in ``TaxonRecord.verbatim_name``
    so no information is lost on the research side.
    """
    name = _compat._normalise_species_name(species)
    if not name:
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": None,
            "authority": None,
            "generic_name": None,
        }

    # Audit 2026-08-01 M1/M2: pre-extract authority and subgenus from
    # the raw name string before tokenization, so they do not get
    # swept into the qualifier field.  Authority lives in
    # ``authority`` (parens preserved), subgenus in ``generic_name``.
    # The remaining (cleaned) name flows through the existing token
    # loop below.  Order matters: postfix-subgenus must be checked
    # BEFORE authority, otherwise ``(Podocyrtites)`` would match the
    # authority surname pattern and steal the subgenus field.
    working = name
    authority: str | None = None
    generic_name: str | None = None

    # M1 (postfix subgenus): ``Podocyrtis amphora (Podocyrtites)``
    # → ``generic_name="Podocyrtites"``.  Anchored at end of string
    # so we don't grab the epithet's own parentheses.  Require a
    # binomial (genus + epithet) before the paren — bare "X (Smith)"
    # is an authority citation, not a subgenus.
    postfix_m = _compat.re.search(r"\s\(([A-Z][\w\-']+)\)\s*$", working)
    if postfix_m:
        # astroid loses the str narrowing of `working` across the guards above
        prefix_tokens = working[: postfix_m.start()].strip().split()  # pylint: disable=unsubscriptable-object
        if len(prefix_tokens) >= 2:
            generic_name = postfix_m.group(1).strip()
            working = working[: postfix_m.start()].rstrip()  # pylint: disable=unsubscriptable-object

    # M2 (authority in parens): ``(Haeckel, 1887)`` or ``(Smith)``.
    # Require either a 4-digit year OR a leading capitalised
    # surname, so that ``(Podocyrtites)`` (now stripped above) and
    # ``(?)`` (qualifier marker) do not match.  Parens are kept in
    # the ``authority`` value to mirror ICZN's parenthesised-author
    # convention.
    auth_m = _compat.re.search(
        r"\(([^()]*\d{4}[a-z]?|[A-Z][a-z]+(?:[,\s]+\d{4}[a-z]?)?)\)\s*$",
        working,
    )
    if auth_m:
        authority = auth_m.group(0).strip()
        working = (working[: auth_m.start()] + working[auth_m.end() :]).strip()

    # Prefix subgenus (already worked for the authorship helper;
    # mirror here so ``generic_name`` is populated for the prefix
    # shape too): ``Podocyrtis (Podocyrtites) amphora``.
    if generic_name is None:
        prefix_m = _compat.re.match(r"^([A-Z][\w\-']+)\s+\(([A-Z][\w\-']+)\)\s+", working)
        if prefix_m:
            generic_name = prefix_m.group(2).strip()
            working = (prefix_m.group(1) + " " + working[prefix_m.end() :]).strip()

    # The cleaned name drives the token loop below.
    name = working

    def _is_author_initial(token: str) -> bool:
        bare = token.rstrip(".")
        return len(bare) == 1 and bare.isalpha() and bare.isupper()

    qualifier_starts = {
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
        # audit 2026-07-31: "gen" is the ICZN "genus" abbreviation
        # (LLM truncation shape "Spumellarian gen"). Without it the
        # token was eaten as an epithet and the validity guard let
        # the truncated form through.
        "gen",
    }

    def _is_qualifier_token(token: str) -> bool:
        bare = token.rstrip(".,;?").lower()
        return bare in qualifier_starts or "?" in token

    tokens = name.split()
    if not tokens:
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": None,
            "authority": None,
            "generic_name": None,
        }

    # 2026-12-20 live-test fix (Ito 2021 / Zhang 2021): descriptive phrases,
    # lithology / figure-furniture words and prose fragments are not Latin
    # binomials. Treating their second word as a specific epithet minted a
    # fake species rank. Keep the whole string in qualifier and leave
    # genus/epithet None.
    from ..taxon import non_taxon_reason

    if non_taxon_reason(name):
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": " ".join(tokens),
            "authority": authority,
            "generic_name": generic_name,
        }

    # Audit 2026-08-19 M-2: merge the ICZN "ex grege" open-naming
    # group marker ("ex gr." / "ex group" / "ex gr") into a single
    # qualifier token.  ICZN uses the construction "Genus ex gr.
    # species" to mean "Genus species, of the species group of
    # species" — the species belongs to a named group whose type is
    # ``species``.  Without this merge, ``_taxon_parts`` would treat
    # "ex" as a stray lower-case epithet (or, depending on the loop
    # path, drop the species) and emit qualifier="gr." instead of
    # the canonical "ex gr.".
    merged: list[str] = []
    i = 0
    while i < len(tokens):
        cur = tokens[i]
        if (
            cur.lower() == "ex"
            and i + 1 < len(tokens)
            and tokens[i + 1].lower() in ("gr.", "group", "gr")
        ):
            merged.append("ex gr.")
            i += 2
            continue
        merged.append(cur)
        i += 1
    tokens = merged

    # Genus heuristic: only accept the first token if it starts with an
    # upper-case letter. Strip a trailing ``?`` so "Theocorys?" produces
    # genus "Theocorys" with the ``?`` carried separately as an
    # open-nomenclature marker. Reject strings like "cf." with no real
    # genus to avoid emitting genus="cf." in the data package.
    #
    # 2026-12-14 (audit import_norm P1-6): skip a LEADING open-nomenclature
    # marker first. "cf. Podocyrtis amphora" / "aff. Entactinia" used to
    # return an all-None projection, so the record had a name (and a
    # taxon_id derived from normalize_species_key, which resolves the same
    # input to "podocyrtis amphora") but no searchable genus/epithet - the
    # archive exported genus="" specificEpithet="" for a fully named taxon.
    # The marker itself is not lost: verbatim_name keeps the input string.
    _lead_qualifiers = {"cf", "aff", "sp", "spp", "indet", "gen"}
    while len(tokens) > 1 and tokens[0].rstrip(".,;?").lower() in _lead_qualifiers:
        tokens.pop(0)
    # Stripping must not leave a bare placeholder behind: "cf. species" has
    # no genus at all, and inventing "Species" from the placeholder would
    # hand the archive a genus that does not exist.
    if tokens[0].rstrip(".,;?").lower() in _lead_qualifiers | {"species"}:
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": None,
            "authority": None,
            "generic_name": None,
        }

    first = tokens[0]
    if not first[:1].isalpha():
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": None,
            "authority": None,
            "generic_name": None,
        }
    if first[:1].islower():
        # OCR drops the leading capital often enough to matter ("podocyrtis
        # amphora"). The genus is a proper noun; restore the shape instead of
        # discarding the whole name.
        first = first[:1].upper() + first[1:]
        tokens[0] = first
    genus = first.rstrip("?")
    if not genus:
        return {
            "genus": None,
            "specific_epithet": None,
            "qualifier": None,
            "authority": None,
            "generic_name": None,
        }

    # If the genus itself ended in "?", capture the marker as a
    # separate qualifier. The remaining tokens (if any) are treated as
    # the binomial/trinomial continuation.
    if first.endswith("?"):
        rest = tokens[1:]
        # If the rest starts with a qualifier token, absorb it into
        # the qualifier field; otherwise the ``?`` itself is the
        # qualifier and the rest is the epithet (or empty).
        if rest and _is_qualifier_token(rest[0]):
            return {
                "genus": genus,
                "specific_epithet": None,
                "qualifier": " ".join(rest),
                "authority": authority,
                "generic_name": generic_name,
            }
        if not rest:
            return {
                "genus": genus,
                "specific_epithet": None,
                "qualifier": "?",
                "authority": authority,
                "generic_name": generic_name,
            }
        # Locate the next qualifier boundary inside rest. The first
        # lower-cased token (after the optional initial author-prefix)
        # becomes the epithet; everything from the next qualifier /
        # author-initial onwards is the qualifier. We use scoped
        # ``__`` names here so they do not collide with the
        # function-scope ``epithet``/``qualifier`` declared below.
        gen_epithet: str | None = None
        for i, tok in enumerate(rest):
            if _is_qualifier_token(tok) or _is_author_initial(tok):
                break
            bare = tok.rstrip(".,;?")
            if bare and bare[0].islower():
                gen_epithet = bare
                break
        gen_qualifier = "?"
        if rest and (rest[0] != "?"):
            # The "?" is on the genus; no separate qualifier token to
            # emit beyond the marker itself.
            gen_qualifier = "?"
        return {
            "genus": genus,
            "specific_epithet": gen_epithet,
            "qualifier": gen_qualifier,
            "authority": authority,
            "generic_name": generic_name,
        }

    # If the second token is itself a qualifier (e.g. "cf."), the
    # binomial is incomplete; emit the qualifier as everything from
    # there onward and leave the epithet empty.
    # audit 2026-07-31: EXCEPT when the qualifier is a parenthesised
    # marker — "Sethoconus (?) amphora" — where the epithet follows
    # and must not be dropped. (The "(?)" sets the qualifier start and
    # the walk below keeps scanning for the epithet.)
    if len(tokens) >= 2 and _is_qualifier_token(tokens[1]) and not tokens[1].startswith("("):
        return {
            "genus": genus,
            "specific_epithet": None,
            "qualifier": " ".join(tokens[1:]),
            "authority": authority,
            "generic_name": generic_name,
        }

    # Walk the rest. The qualifier is everything from the first
    # qualifying token onward; the epithet is the contiguous lowercase
    # block right after the genus, stopping at the qualifier or at an
    # author-initial boundary.
    epithet: str | None = None
    qualifier: str | None = None
    qualifier_idx: int | None = None
    # Audit 2026-08-19 M-2: when "ex gr." is the qualifier marker, the
    # epithet that FOLLOWS it must remain in ``specific_epithet`` (it is
    # the species name assigned to the group, not a continuation of the
    # qualifier).  We track this with a sentinel value so the post-loop
    # branch can emit just "ex gr." as the qualifier string instead of
    # joining every token from ``qualifier_idx`` onward.
    ex_gr_qualifier = False
    for i, token in enumerate(tokens[1:], start=1):
        # audit 2026-07-31: parenthesised tokens are subgenus /
        # uncertainty markers — "Podocyrtis (Podocyrtites) amphora",
        # "Sethoconus (?) amphora" (Haeckel's classic subgenus shape).
        # They start the qualifier but must NOT stop the scan: the
        # epithet comes after the closing paren.
        if token.startswith("(") and token.endswith(")"):
            if qualifier_idx is None:
                qualifier_idx = i
            continue
        # Audit 2026-08-19 M-2: the merged "ex gr." marker is a
        # multi-word qualifier that PRECEDES the epithet rather than
        # replacing it.  Treat it as a qualifier boundary (so the
        # pre/post-loop branch knows where the qualifier starts) but
        # KEEP scanning for the epithet instead of breaking.  The
        # ``ex_gr_qualifier`` flag tells the post-loop branch to emit
        # only the "ex gr." string, not join everything from
        # ``qualifier_idx`` onward (which would otherwise eat the
        # species name into the qualifier).
        if token == "ex gr.":
            qualifier_idx = i
            ex_gr_qualifier = True
            continue
        if _is_qualifier_token(token) or _is_author_initial(token):
            qualifier_idx = i
            break
        bare = token.rstrip(".,;?")
        # P1-2 fix: "n. sp." is ICZN "new species" — token "n" followed
        # by "sp" (stripped) forms a unit qualifier.  Do NOT treat bare="n"
        # as an epithet; instead emit the whole "n. sp." as the qualifier.
        if bare.lower() == "n" and i + 1 < len(tokens):
            next_bare = tokens[i + 1].rstrip(".,;?").lower()
            if next_bare == "sp":
                qualifier_idx = i
                break
        if bare and bare[0].islower():
            epithet = bare
            # Continue scanning to see if a qualifier follows.
            continue
        # Token is capitalised but is not a single-letter initial and
        # not a qualifier. Stop scanning; this is not a canonical
        # binomial/trinomial shape and we should not invent one.
        break

    if ex_gr_qualifier and qualifier_idx is not None:
        # Audit 2026-08-19 M-2: emit only the merged "ex gr." marker,
        # not the species that follows.  The species is already in
        # ``epithet`` (it was captured during the continue branch).
        qualifier = "ex gr."
    elif qualifier_idx is not None:
        if tokens[qualifier_idx].startswith("("):
            # audit 2026-07-31: parenthesised subgenus/uncertainty
            # markers are qualifiers that END at the closing paren —
            # the epithet after them was already captured and must not
            # be re-included ("(Podocyrtites) amphora" → qualifier
            # "(Podocyrtites)", epithet "amphora").
            end = qualifier_idx + 1
            while end < len(tokens) and tokens[end].startswith("("):
                end += 1
            qualifier = " ".join(tokens[qualifier_idx:end])
        else:
            qualifier = " ".join(tokens[qualifier_idx:])

    return {
        "genus": genus,
        "specific_epithet": epithet,
        "qualifier": qualifier,
        "authority": authority,
        "generic_name": generic_name,
    }


def _extract_authorship(species: str | None) -> tuple[str | None, str | None, str | None]:
    """Best-effort split of an ICZN authorship out of a species string.

    Returns ``(genus, subgenus, authorship)``. The input shape is::

        ``Genus species (Smith, 1900)``
        ``Genus (Subgenus) species Smith, 1900``
        ``Podocyrtis (Podocyrtites) species Haeckel, 1887``

    Phase 63 Plan 6.17/6.18 (Bugs 6.17/6.18) decompose this shape into
    DwC-compatible fields: ``genericName`` (subgenus),
    ``scientificNameAuthorship`` (the author/year string).

    Returns ``(None, None, None)`` when no clear authority is found
    — caller stores ``None`` and downstream reviewers see the
    verbatim_name carrying the full string.
    """
    name = _compat._normalise_species_name(species)
    if not name:
        return None, None, None

    # Look for an authorship block in parentheses ``(Smith, 1900)`` or
    # ``(Haeckel)`` (no year — common for 19th-century ICZN citations
    # where the original work is the canonical reference), or as a
    # trailing Smith, 1900. We scan from the right.
    authorship: str | None = None
    subgenus: str | None = None
    rest = name

    # 0. Audit 2026-08-19 B-3: parenthesised authority WITHOUT a year
    # e.g. ``(Haeckel)``, ``(Ehrenberg)``, ``(Smith)``.  19th-century
    # ICZN citations routinely omit the year when the original work
    # is the canonical reference (Haeckel 1887, Ehrenberg 1838).
    #
    # Disambiguation from the postfix-subgenus shape
    # (``Podocyrtis amphora (Podocyrtites)``) relies on the
    # parenthesised word being a likely surname.  In practice the
    # postfix subgenus is a derivative of the genus name (e.g.
    # ``Podocyrtis`` → ``Podocyrtites``) — when the parenthetical
    # shares a meaningful prefix with the genus, we skip this branch
    # and let branch 4 (postfix subgenus) handle it.  Otherwise we
    # treat the parenthetical as an authority citation.
    paren_bare = _compat.re.search(r"\(([A-Z][a-z]{2,})\)\s*$", name)
    if paren_bare:
        candidate = paren_bare.group(1)
        # Heuristic: if the candidate looks like a subgenus (shares
        # at least 4 leading characters with the genus, and is longer
        # than the genus), prefer branch 4.
        first_word = name.split(" ", 1)[0] if name else ""
        looks_like_subgenus = (
            len(first_word) >= 4
            and len(candidate) > len(first_word)
            and candidate.lower().startswith(first_word[:4].lower())
        )
        if not looks_like_subgenus:
            authorship = paren_bare.group(0).strip()
            rest = name[: paren_bare.start()].strip()  # pylint: disable=unsubscriptable-object

    # 1. Parenthesised authority e.g. ``(Smith, 1900)``
    if authorship is None:
        m = _compat.re.search(r"\(([^()]+(?:,\s*\d{4}[a-z]?))\)\s*$", name)
        if m:
            authorship = m.group(1).strip()
            rest = name[: m.start()].strip()  # pylint: disable=unsubscriptable-object

    # 2. Trailing ``, 1900`` style (Smith, 1900) without parens — only
    # when there's no parenthesised match above.
    if authorship is None:
        m = _compat.re.search(r"([A-Z][\w\-']*(?:,\s*\d{4}[a-z]?))\s*$", name)
        if m:
            authorship = m.group(1).strip()
            rest = name[: m.start()].strip()  # pylint: disable=unsubscriptable-object

    # 3. Subgenus in parentheses e.g. ``Podocyrtis (Podocyrtites) species``
    if rest:
        sm = _compat.re.match(r"^([A-Z][\w\-']+)\s+\(([A-Z][\w\-']+)\)\s+", rest)
        if sm:
            subgenus = sm.group(2).strip()

    # 4. Audit 2026-08-01 M1: POSTFIX subgenus e.g.
    # ``Podocyrtis amphora (Podocyrtites)`` — the parenthesised
    # subgenus trails the epithet instead of following the genus
    # (Sanfilippo & Riedel 1985, O'Dogherty 1994, De Wever et al.
    # 2001 routinely use this shape).  Only fires when no prefix
    # subgenus was matched above, and only on the trailing
    # parenthetical (anchored at end-of-string with whitespace
    # before the opening paren).  Require at least 2 tokens before
    # the paren — a single-token prefix like ``X (Smith)`` is an
    # authority citation, not a postfix subgenus.
    if subgenus is None and rest:
        pm = _compat.re.search(r"\s\(([A-Z][\w\-']+)\)\s*$", rest)
        if pm:
            prefix_tokens = rest[: pm.start()].strip().split()
            if len(prefix_tokens) >= 2:
                subgenus = pm.group(1).strip()

    # 2026-12-14 (import_norm P2-9): the first element used to be a hard-coded
    # ``None`` while the docstring advertised ``genus``, so every caller had to
    # unpack-and-discard it. It now carries the actual genus (empty string when
    # the name does not start with a Capitalised token), which keeps the arity
    # stable for existing callers and makes the documented field true.
    genus = name.split(" ", 1)[0] if name[:1].isupper() else ""
    return genus or None, subgenus, authorship


def _canonical_taxon_id(species: str | None) -> str | None:
    """Stable taxon id, hashed from the canonical binomial.

    2026-12-14 audit (P0 follow-up): the id has to come from the SAME key in
    both producers. ``taxon_records_from_matches`` was switched to
    ``normalize_species_key`` while ``panel_record_from_match`` kept hashing
    the raw normalised string, so every species carrying an author citation,
    a subgenus or a caption letter case minted a panel ``taxon_id`` that
    matched no row in the taxa table. ``exporters/analysis.py`` joins the two
    on exactly that pair, so it silently fell back to ``_taxa[0]`` and could
    attribute a synonym or sibling taxon authorship to the row.
    """
    name = _compat._normalise_species_name(species)
    if not name:
        return None
    return _compat._stable_id("taxon", _compat.normalize_species_key(name)[2] or name)


def taxon_records_from_matches(matches: list[_compat.MatchResult]) -> list[dict[str, _compat.Any]]:
    """Build one TaxonRecord per unique species.

    Round 25: when the pipeline has PBDB metadata attached
    (``m.metadata["paleodb"]["taxonomy"]``), the family / order /
    class_name fields are populated from PBDB. Without PBDB, these
    three fields stay ``None`` — the rest of the fields
    (verbatim_name / genus / specific_epithet / qualifier) are
    always populated from the species string itself.

    PBDB lookups are rate-limited (30 req/min on the public
    endpoint); the pipeline caches results to disk and a
    second run is instant. See ``rlpe.paleodb.PaleoDB``.
    """
    seen: dict[str, dict[str, _compat.Any]] = {}
    for m in matches:
        sp = _compat._normalise_species_name(m.species)
        if not sp:
            continue
        # Audit 2026-08-19 B-2: split verbatim_name (raw OCR) from
        # normalized_name (cleaned form for entity linking). DwC
        # requires the two fields to remain distinct — verbatim
        # round-trips back to the caption while normalized drives
        # downstream taxonomy linking.
        verbatim_name_raw = _compat._verbatim_species_name(m.species)
        normalized_name = _compat._normalize_dwc_name(m.species) or sp
        # 2026-12-14 audit (P0): hash the canonical match key, not the raw
        # string. sp still carries the author citation, a subgenus in
        # parentheses and the caption letter case, so one species minted up
        # to four taxon_ids ("Podocyrtis amphora (Haeckel, 1887)" vs
        # "Podocyrtis amphora Haeckel, 1887" vs
        # "Podocyrtis (Podocyrtites) amphora" vs "PODOCYRTIS amphora"), and
        # the "if taxon_id in seen" guard below then kept whichever variant
        # arrived first - silently discarding the later row's PBDB
        # family/order/class. normalize_species_key is the canonical
        # genus/epithet splitter the GBDB index already uses.
        taxon_id = _compat._canonical_taxon_id(m.species) or _compat._stable_id("taxon", sp)
        if taxon_id in seen:
            continue
        parts = _compat._taxon_parts(sp)
        # Round 25: read PBDB taxonomy from match metadata. The
        # pipeline (``_attach_paleodb_metadata``) attaches the
        # full payload (``taxonomy`` / ``occurrences`` /
        # ``occurrence_count``) when ``use_paleodb=True`` is set
        # in the job options. Without PBDB, all three are None.
        meta = m.metadata or {}
        pbdb = meta.get("paleodb") or {}
        pbdb_tax = pbdb.get("taxonomy") or {}
        # Audit 2026-08-02: collect morphology_ids attached to this
        # species by the Stage-6 morphology enrichment. The pipeline
        # helper attaches morphology records at the paper level
        # (``_apply_morphology_enrichment``) but we also accept
        # per-row ``m.metadata["morphology_ids"]`` for backwards
        # compatibility with tests that wire morphology at the
        # MatchResult level.
        morph_ids = list(meta.get("morphology_ids") or [])
        # Phase 63 Plan 6.17/6.18 (Bugs 6.17/6.18): extract the
        # authority/year and subgenus from the verbatim species
        # string. ``_extract_authorship`` recognises both
        # parenthesised ``(Smith, 1900)`` and trailing ``Smith, 1900``
        # shapes; ``subgenus`` is the parenthetical after the genus
        # (``Podocyrtis (Podocyrtites) species Haeckel``).
        _, subgenus, authorship = _compat._extract_authorship(sp)
        # Phase 63 Plan 6.19 (Bug 6.19): taxon_remarks captures the
        # extraction method so DwC reviewers can see how the taxon
        # was determined. The Round-1 default was ``source`` on
        # ``TaxonRecord`` for the same purpose; ``taxon_remarks`` is
        # the explicit DwC term so the export self-documents.
        extraction_method = meta.get("extraction_method") or ""
        taxon_remarks = f"extraction_method={extraction_method}" if extraction_method else None
        # P3-4 fix: when PBDB provides taxonomy, tag source as "paleodb"
        pbdb_provided_taxonomy = bool(
            pbdb_tax.get("family") or pbdb_tax.get("order") or pbdb_tax.get("class")
        )
        # Audit 2026-08-19 M-3: ``source`` now means the **taxonomic
        # data source** in the Darwin Core sense — where the higher-rank
        # classification (family / order / class) and authority came
        # from.  Values: ``"paleodb"`` when PBDB populated the
        # taxonomy, ``"none"`` otherwise.  The pipeline-side
        # extraction method (regex | llm_first | hybrid) is now a
        # separate structured field — see the ``extraction_method``
        # argument below.  Previously these two concepts were
        # conflated, which made DwC downstream consumers unable to
        # filter by data source.
        taxonomic_source = "paleodb" if pbdb_provided_taxonomy else "none"
        rec = _compat.TaxonRecord(
            taxon_id=taxon_id,
            verbatim_name=verbatim_name_raw,
            normalized_name=normalized_name,
            genus=parts["genus"],
            specific_epithet=parts["specific_epithet"],
            qualifier=parts["qualifier"],
            authority=pbdb_tax.get("authority") or authorship,
            rank=(
                pbdb_tax.get("rank")
                or (
                    "species"
                    if parts["specific_epithet"]
                    else (
                        "informal"
                        if parts["genus"] is None and parts["qualifier"]
                        else "genus_or_other"
                    )
                )
            ),
            # P3-4 fix: when PBDB provides taxonomy, tag source as "paleodb"
            # so consumers can distinguish PBDB-sourced family/order from
            # caption-parsed values.
            family=pbdb_tax.get("family"),
            order=pbdb_tax.get("order"),
            class_name=pbdb_tax.get("class"),
            # Audit 2026-08-19 M-3: split the legacy "source" conflation.
            # ``source`` now = taxonomic data source; ``extraction_method``
            # is the structured pipeline provenance.  ``taxon_remarks``
            # below still carries the same ``"extraction_method=..."``
            # string for backwards-compat with the Phase 63 Plan 6.19
            # field contract.
            source=taxonomic_source,
            extraction_method=extraction_method or None,
            confidence=float(m.confidence),
            needs_review=bool(meta.get("needs_review", False)),
            review_reasons=list(meta.get("review_reasons", []) or []),
            taxon_group=_compat.taxon_group_for_species(m.species, meta),
            # Phase 63 Plan 6.16 (Bug 6.16): ICZN is the default;
            # explicit so the export self-documents.
            nomenclatural_code="ICZN",
            # Phase 63 Plan 6.17 (Bug 6.17)
            scientific_name_authorship=authorship,
            # Phase 63 Plan 6.18 (Bug 6.18): subgenus extracted from
            # the parenthetical shape ``Podocyrtis (Podocyrtites)``.
            generic_name=subgenus,
            # Phase 63 Plan 6.19 (Bug 6.19)
            taxon_remarks=taxon_remarks,
            # Audit 2026-08-02: link to MorphologyRecord entries
            # produced by Stage 6. May be empty when Stage 6 is off,
            # the species had no anchorable description, or LLM
            # returned an empty dict.
            morphology_ids=morph_ids,
        )
        seen[taxon_id] = rec.model_dump()
    return list(seen.values())
