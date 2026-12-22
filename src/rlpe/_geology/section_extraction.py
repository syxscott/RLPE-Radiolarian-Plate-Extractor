"""Section Extraction helpers for ``rlpe.geology_extraction``."""

from __future__ import annotations

import re

from ..text_filters import (
    looks_like_placeholder_caption as _is_placeholder_caption,  # noqa: E402,F401
)
from . import _compat


def _age_classification_has_name(classification: _compat.Any) -> bool:
    """Return whether a classifier result carries a usable age name."""
    return bool(
        classification.period
        or classification.epoch
        or classification.age
        or classification.rank == "range"
    )


def _classify_coordinate_age(text: str, match_start: int, match_end: int) -> str | None:
    """Return ``"paleo"``, ``"modern"``, or ``None`` based on
    keywords within ~400 chars BEFORE OR AFTER the coordinate
    match (line-level scan of the lines overlapping the windows).

    Audit 2026-08-01 (Bug M4 / M5):
      * Window widened from 120 to 400 chars so an age label
        in the plate header (often 200+ chars before the
        coordinate) is still detected.
      * Line-level scan (split on ``\n``) so headers like
        "Tertiary" or "Pleistocene" are searched regardless of
        position within the 400-char window.
      * When neither paleo nor modern keyword appears, returns
        ``None`` instead of silently defaulting to ``"modern"``.
        A wrong default would cause paleo-reconstruction to
        seed off modern coordinates, producing meaningless
        paleo maps. Downstream callers leave both
        ``modern_latitude`` and ``paleo_latitude`` unset in
        the ambiguous case.
      * Keyword matching uses pre-compiled word-boundary
        regexes so ``paleogeneously`` / ``subpaleogene``
        don't match the bare substring ``paleogene``.

    Audit 2026-08-19 (Phase 3D Bug M4): the previous version
    only looked at the 400 chars BEFORE the coord. Real captions
    frequently put the age AFTER the coord — e.g. "at 38°N, 14°E
    during the Late Triassic" or "Locality 35.7 N, 110.3 E
    (Middle Jurassic)" — so the post-coord tail is now also
    scanned with the same 400-char window + line-level split.
    Both windows are checked; paleo from either side wins.
    """
    before = text[max(0, match_start - 400) : match_start]
    after = text[match_end : min(len(text), match_end + 400)]
    # Line-level scan: search each line separately so header lines
    # like "Tertiary" or "Pleistocene" are searchable regardless of
    # their position within the 400-char window. Phase 3D
    # (audit 2026-08-19 Bug M4): both the BEFORE window and the
    # AFTER window are scanned so an age label sitting AFTER the
    # coord ("at 38°N, 14°E during the Late Triassic") is
    # detected.
    #
    # 2026-10-25 (round-6 P3): paleo wins REGARDLESS of line order —
    # the previous single pass returned the FIRST keyword hit, so a
    # modern keyword early in the window ("present-day coordinates
    # ... reconstructed to Middle Jurassic positions") beat a paleo
    # keyword on a later line, contradicting the docstring.
    lines = (before + "\n" + after).split("\n")
    if any(_compat._PALEO_KEYWORDS_RE.search(line) for line in lines):
        return "paleo"
    if any(_compat._MODERN_KEYWORDS_RE.search(line) for line in lines):
        return "modern"
    # Neither keyword found — return None so the caller can flag
    # the record for manual review rather than silently classifying
    # as "modern" (which would feed modern coords into a paleo
    # reconstruction seed).
    return None


_AUTHOR_INITIALS_TOKEN_RE = re.compile(r"^[A-Z](?:\.[A-Z])*\.?$")


def _is_author_line_title(title: str) -> bool:
    """True when *title* looks like an author/affiliation line rather
    than a section heading.

    Observed artifact (afanasieva2020c): OD promoted the byline
    ``"M. S. Afanasieva*"`` to a section; its text yielded
    ``locality="Isakova"`` (a cited author) plus the Russia
    country-centroid coordinate — a fabricated locality at the centre
    of a continent. Multi-signal and conservative: dotted-initial
    leading tokens, or a footnote marker on a name-shaped line. Real
    section headings ("Kondurovka Section", "Geological Setting",
    "Materials and Methods") never match. Long titles are exempt
    (bylines are short).
    """
    t = (title or "").strip()
    if not t or len(t) > 80:
        return False
    has_footnote = t.rstrip().endswith(("*", "†"))
    tokens = t.rstrip("*† .,").split()
    if len(tokens) < 2:
        return False
    leading_initials = sum(1 for tok in tokens[:-1] if _compat._AUTHOR_INITIALS_TOKEN_RE.match(tok))
    surname_shaped = _compat.re.fullmatch(r"[A-Z][a-z]{2,}", tokens[-1]) is not None
    if leading_initials >= 1 and surname_shaped:
        return True
    if has_footnote and len(tokens) == 2 and all(tok.isalpha() for tok in tokens):
        # "Corresponding author*" style footnote lines — the footnote
        # marker is the discriminating signal (real section headings
        # do not end in author-footnote asterisks).
        return True
    return False


def extract_geology_from_sections(sections: list[dict[str, str]]) -> list[_compat.GeologyRecord]:
    out: list[_compat.GeologyRecord] = []
    # Lazy import to avoid circular
    try:
        from ..stratigraphy import classify_age_string, find_ages_in_text
    except Exception:
        find_ages_in_text = None
        classify_age_string = None
    for sec in sections:
        text = sec.get("text", "")
        if not text:
            continue
        # Round 20: skip references / bibliography sections entirely.
        # Citation paragraphs mention formation names, countries, and
        # localities as part of bibliographic titles — they are
        # NOT geology facts of THIS paper. The Danelian 2006 paper
        # leak (country=Japan, formation="Fonzaso Formation") was
        # traced to a Beccaro 2002 reference being extracted as if
        # it were Danelian's own geology. References must be
        # filtered out at this point so no downstream code can
        # confuse them with the paper's actual stratigraphy.
        sec_type = (sec.get("section_type") or "").lower()
        sec_title = (sec.get("title") or "").lower()
        if sec_type == "references" or any(
            kw in sec_title for kw in ("reference", "bibliograph", "cited work", "literature cited")
        ):
            _compat.logger.debug(
                "Skipping section %r (type=%r): bibliography / references section "
                "cannot be a source of geology facts",
                sec.get("title"),
                sec_type,
            )
            continue
        # 2026-09-12 (locality quality): author-line-shaped sections.
        # OD turns heading-like lines into sections; an author/affiliation
        # line ("M. S. Afanasieva*") became a section whose text yielded
        # locality="Isakova" (a cited author) + the Russia country
        # centroid (60N/100E, conf 0.3) — a fabricated "locality" at the
        # centre of a continent. Author-shaped titles (dotted-initial
        # patterns, trailing affiliation markers) carry no geology facts
        # of THIS paper.
        if _compat._is_author_line_title(sec.get("title") or ""):
            _compat.logger.debug(
                "Skipping section %r: author/affiliation line, not a geology source",
                sec.get("title"),
            )
            continue
        # Round 20: validate each AGE_PATTERN match against the ICS
        # stratigraphy lexicon. The raw regex would match anything
        # that looks like "Late <Capitalized>" or a period name; in
        # real text, phrases like "lower part of the section",
        # "upper reaches of the formation", or "Late effects of
        # diagenesis" all match the first alternative and were
        # leaking into the ``age`` column of GeologyLinkRecord. We
        # classify each match through ``classify_age_string`` and
        # keep only those that the lexicon recognises (confidence
        # > 0). Empty / unrecognised ages are dropped, not stored
        # as literal strings — geologists cannot interpret
        # ``age="lower part"`` meaningfully.
        age_matches: list[tuple[int, str]] = []
        valid_range_spans: list[tuple[int, int]] = []
        if classify_age_string is not None:
            for m in _compat._AGE_RANGE_PATTERN.finditer(text):
                raw = m.group(0).strip()
                cls = classify_age_string(raw)
                if cls.confidence > 0 and cls.rank == "range":
                    age_matches.append((m.start(), raw))
                    valid_range_spans.append(m.span())
        for m in _compat.AGE_PATTERN.finditer(text):
            if any(start <= m.start() and m.end() <= end for start, end in valid_range_spans):
                continue
            age_matches.append((m.start(), m.group(0).strip()))
        raw_age_matches = [raw for _, raw in sorted(age_matches, key=lambda item: item[0])]
        if classify_age_string is not None:
            ages: list[str] = []
            for raw in raw_age_matches:
                cls = classify_age_string(raw)
                if cls.confidence > 0 and _compat._age_classification_has_name(cls):
                    ages.append(raw)
                else:
                    _compat.logger.debug(
                        "AGE_PATTERN matched %r but stratigraphy lexicon "
                        "rejected it (confidence=%.2f); dropping",
                        raw,
                        cls.confidence,
                    )
        else:
            ages = raw_age_matches
        # Round 20: filter locality matches against the stratigraphy
        # lexicon. ``LOCALITY_PATTERN`` (e.g. ``from <Capitalized>``)
        # over-matches when the preposition "from" / "in" / "at"
        # precedes a known stratigraphic term. The Bandini 2006
        # SPECIES LIST section starts with "Acaeniotyle ... from
        # Upper Cretaceous formations" — the phrase "from Upper
        # Cretaceous" was captured as locality=``"Upper Cretaceous"``
        # even though it's a stratigraphic age, not a place. We
        # reject any locality that the ICS lexicon recognises as a
        # real period / epoch / age.
        locs: list[str] = []
        for _loc_m in _compat.LOCALITY_PATTERN.finditer(text):
            loc = _loc_m.group(1).strip(" .,;")
            if classify_age_string is not None:
                cls = classify_age_string(loc)
                if cls.confidence > 0 and (cls.period or cls.epoch or cls.age):
                    _compat.logger.debug(
                        "LOCALITY_PATTERN matched %r but stratigraphy "
                        "lexicon recognised it as %s; treating as age, "
                        "not locality",
                        loc,
                        cls.rank,
                    )
                    continue
            # 2026-10-24 (live validation, Tekin 2020): a locality
            # candidate immediately followed by an author-year citation
            # ("… kennecottense Carter, 1993, …") is an AUTHOR NAME, not
            # a place — the ICZN authorship tail is unambiguous evidence.
            # Same false-positive class as the "Isakova" byline case
            # (audit 2026-07-31) but inside running text.
            _tail = text[_loc_m.end() : _loc_m.end() + 16]
            # 2026-10-24 (self-review hardening): the year must be
            # introduced by punctuation (comma / semicolon / colon /
            # opening paren) — an ICZN authorship tail is always
            # punctuated ("Carter, 1993", "Carter (1993)"). A bare
            # space means the number is something else and must NOT
            # reject the locality. Year span 1800-2049.
            if _compat.re.match(r"\s*(?:[,;:]|\()\s*\(?(?:1[89]\d{2}|20[0-4]\d)\b", _tail):
                _compat.logger.debug(
                    "LOCALITY_PATTERN matched %r but it is followed by an "
                    "author-year citation; rejecting as author name",
                    loc,
                )
                continue
            locs.append(loc)

        # Round 18: split the formation regex into rank-specific
        # matches so a single text span yields separate
        # ``group`` / ``formation`` / ``member`` fields instead of
        # collapsing all three into ``formation``. The legacy greedy
        # FORMATION_PATTERN was retired — it matched across sentence
        # boundaries (e.g. "The Sicanian Group contains the Lower
        # Member which is siliceous limestone" swallowed the whole
        # sentence as ``formation``).
        #
        # Round 20 hardening: post-filter to drop any match whose
        # name prefix contains digits. The regex uses
        # ``[A-Z][A-Za-z\-]{0,30}?`` which can absorb tokens like
        # "19" / "20" in page references or sample IDs
        # ("Karnezeika-19 Formation", "Bed 5 Formation"). Real
        # formation names never start with a digit in the first
        # capitalised token, so a digit anywhere in the prefix is a
        # strong signal that the match is misaligned with the
        # "Formation/Fm." keyword that follows.
        def _formation_name_ok(name: str) -> bool:
            # Strip the trailing "Formation"/"Fm." and check the
            # remaining name. The trailing keyword is removed first
            # so its presence doesn't pollute the digit check.
            stripped = name
            for kw in ("Formation", "Fm.", "Group", "Gp.", "Member", "Mb."):
                if stripped.endswith(kw):
                    stripped = stripped[: -len(kw)].rstrip()
                    break
            # Phase 62 Plan 5 (Bug 5.5): reject stopword prefixes
            # (The, A, An, Of, In, And, From, Near, By). Real
            # formation/group/member names never begin with these;
            # a match that does is almost always the regex catching
            # a sentence-spanning phrase.
            if _compat._starts_with_stopword(stripped):
                return False
            return not any(ch.isdigit() for ch in stripped)

        groups = [
            m.group(1).strip()
            for m in _compat._GROUP_RE.finditer(text)
            if _formation_name_ok(m.group(1))
        ]
        formations = [
            m.group(1).strip()
            for m in _compat._FORMATION_RE.finditer(text)
            if _formation_name_ok(m.group(1))
        ]
        members = [
            m.group(1).strip()
            for m in _compat._MEMBER_RE.finditer(text)
            if _formation_name_ok(m.group(1))
        ]
        # ``forms`` is only used as a "did we find ANY formation
        # keyword at all" gate in the skip-check below. We use the
        # union of the three rank lists so we don't drop records that
        # only mentioned "Group" or "Member".
        forms = formations or groups or members
        # Lithology: pick the first match (dedup case-insensitive).
        lithology = None
        seen_litho: set[str] = set()
        for m in _compat.LITHOLOGY_PATTERN.finditer(text):
            lit = m.group(0).strip()
            # Round 23 fix: rename ``key`` → ``lit_key`` so mypy can
            # disambiguate from the later ``key`` tuple used for
            # ``rec not in out`` dedup. The previous name shadowed
            # the outer-scope tuple and tripped the
            # ``assignment has type tuple / variable has type str``
            # error on line 622.
            lit_key = lit.lower()
            if lit_key in seen_litho:
                continue
            seen_litho.add(lit_key)
            lithology = lit
            break
        # Biozone: pick first match
        bio_match = _compat._BIOZONE_RE.search(text)
        biozone = bio_match.group(0).strip() if bio_match else None
        # Round 24: paleoenvironment / redox / chemostrat / facies
        # proxies. Each is matched case-insensitive whole-word.
        # First match wins (the operator cares about the dominant
        # signal, not every mention). All four are optional — the
        # section is not penalised for missing these.
        paleoenv_match = _compat.PALEOENV_PATTERN.search(text)
        paleoenvironment = paleoenv_match.group(0).strip() if paleoenv_match else None
        redox_match = _compat.REDOX_PATTERN.search(text)
        redox = redox_match.group(0).strip() if redox_match else None
        chemostrat_match = _compat.CHEMOSTRAT_PATTERN.search(text)
        chemostrat = chemostrat_match.group(0).strip() if chemostrat_match else None
        facies_match = _compat.FACIES_PATTERN.search(text)
        facies = facies_match.group(0).strip() if facies_match else None
        # Round 25: isotope values (δ13C / δ18O / 87Sr/86Sr / TOC
        # / Hg). The user audit specifically called out "geochem
        # values" as a missing data point for P/T boundary
        # research. We capture the FIRST match per section and
        # append it to evidence_text so the operator can see the
        # exact value without re-parsing the paper.
        iso_match = _compat._ISOTOPE_PATTERN.search(text)
        isotope_value = iso_match.group(0).strip() if iso_match else None
        # Country: search anywhere in the section text. Order
        # matters only when a paper names both a country and a
        # sub-region locality — we keep the first match in the text.
        country_match = _compat._COUNTRY_RE.search(text)
        country = country_match.group(1) if country_match else None
        # Round 18: if a region name (e.g. "Sicily") is mentioned
        # but no country, fall back to the region->country override
        # table so the operator still gets a country on a Sicily /
        # Tuscany / Bohemia paper. The check is whole-word and
        # case-insensitive on the lowercased text.
        if country is None:
            text_l = text.lower()
            for region, fallback_country in _compat._REGION_TO_COUNTRY:
                # 2026-09-17 (geology review): \b regex — the padded-
                # substring check missed sentence-final mentions
                # ("…western Sicily." has no trailing space).
                if _compat.re.search(rf"\b{_compat.re.escape(region)}\b", text_l):
                    country = fallback_country
                    break

        # Stratigraphy enrichment — resolve chronostratigraphy + Ma from the
        # SAME age mention that becomes the record's ``age`` field.
        # 2026-09-15 (field-consistency): the previous "most specific mention
        # anywhere in the section" heuristic let a stage-rank mention from one
        # sentence ("Campanian–Maastrichtian" in a Fig. 1 map legend) outrank
        # the section headline age ("upper Albian radiolarians"), baking
        # contradictions like age="upper Albian" + chronostratigraphy=
        # "Maastrichtian" + ma 66–72.1 into a SINGLE record. When the AGE regex
        # already produced hits, chrono/Ma are now classified from ages[0];
        # the whole-text scan only runs when no AGE mention exists.
        chrono = None
        chrono_rank = None
        ma_top = ma_base = ma_mid = None
        if find_ages_in_text is not None and classify_age_string is not None:
            try:
                cls_list = find_ages_in_text(text)
                if ages:
                    best = classify_age_string(ages[0])
                    if best.confidence <= 0:
                        best = None
                    elif best.rank == "period":
                        # AGE_PATTERN sees the parent period first in text
                        # such as "Permian Cisuralian". Promote only a
                        # same-parent middle-rank division; unrelated ages
                        # elsewhere in the section must not override it.
                        specific = [
                            c
                            for c in cls_list
                            if c.confidence > 0
                            and c.rank in {"series", "subsystem"}
                            and c.period == best.period
                        ]
                        if specific:
                            best = max(specific, key=lambda c: c.confidence)
                            ages[0] = best.raw
                else:
                    # Pick the most specific one. Series/subsystem are
                    # middle-rank divisions just like epochs and must not
                    # lose to their parent period.
                    rank_order = {
                        "age": 3,
                        "epoch": 2,
                        "series": 2,
                        "subsystem": 2,
                        "period": 1,
                    }
                    best = max(
                        [c for c in cls_list if c.confidence > 0],
                        key=lambda c: rank_order.get(c.rank or "", 0),
                        default=None,
                    )
                if best is not None:
                    # audit 2026-07-31: ``best.age or best.period``
                    # downgraded epoch-level hits to their parent
                    # period — "Miocene radiolarians from Cyprus"
                    # produced chronostratigraphy="Neogene"
                    # (rank="epoch"). Keep the most specific name for
                    # every rank; the rank field tells consumers the
                    # resolution.
                    chrono = (
                        best.raw
                        if best.rank == "range"
                        else (best.age or best.epoch or best.period)
                    )
                    chrono_rank = best.rank
                    # Carry numeric Ma values from the matched ICS row.
                    # These flow through to_dict() -> converters and
                    # reach the published GeologyLinkRecord.ma_* fields.
                    ma_top = best.ma_top
                    ma_base = best.ma_base
                    ma_mid = best.ma_mid
            except Exception:
                # 2026-10-24 (code audit): a resolver crash here silently
                # dropped ma_top/ma_base/ma_mid from published
                # GeologyLinkRecord rows — consumers cannot distinguish
                # "the paper gives no numeric ages" from "the resolver
                # died". Surface it.
                _compat.logger.warning(
                    "Chrono rank resolution failed; ma_top/ma_base/ma_mid will be missing for text: %r",
                    (text or "")[:120],
                    exc_info=True,
                )
        # Coordinate parsing. ``_extract_first_coord`` already validates
        # the latitude/longitude ranges (rejects e.g. lat=200, lon=400)
        # and applies hemisphere flips. The previous code re-ran the
        # regex and overwrote lat/lon with values that BYPASSED the
        # range check, which let invalid coordinates leak into
        # GeologyRecord.latitude/longitude.
        lat, lon, coord_start, coord_end, coord_hemisphere_assumed = _compat._extract_first_coord(
            text
        )
        # 2026-09-15 (honest coordinates): the country-centroid fallback
        # (Russia → 60,100; Cyprus → 35,33) emitted national centre points as
        # if they were section coordinates — unusable and misleading for
        # palaeogeographic analysis (external review 2026-09-15 flagged 6
        # papers where every row carried Russia's centroid). The fallback now
        # leaves lat/lon empty; the section's country is still recorded and
        # ``coord_source`` stays empty so consumers can distinguish "no
        # coordinates in source" from real extracted coordinates.
        centroid_source = ""
        # Round 18: classify the coordinate as paleo vs modern based
        # on surrounding keywords ("at deposition time" → paleo,
        # "today / present-day" → modern). Without this, both
        # modern_latitude and paleo_latitude hold the same value
        # and the user can't tell which is which.
        if lat is not None and lon is not None:
            if coord_start is not None and coord_end is not None:
                coord_age = _compat._classify_coordinate_age(text, coord_start, coord_end)
            else:
                coord_age = "modern"
        else:
            coord_age = "modern"

        if (
            not ages
            and not forms
            and not locs
            and chrono is None
            and lat is None
            and not groups
            and not formations
            and not members
            and lithology is None
            and biozone is None
            and country is None
            # Round 24+25: also pass the skip-check if the new
            # proxies are populated. Otherwise a record with ONLY
            # chemostrat / paleoenvironment / redox / facies would
            # be silently dropped. The proxies are the entire point
            # of the new extraction so a record with no other
            # fields but a useful proxy is still valuable.
            and paleoenvironment is None
            and redox is None
            and chemostrat is None
            and facies is None
        ):
            continue

        # 以句子级片段做证据，先走规则抽取。
        # If we have chrono from stratigraphy, use that as age.
        primary_age = chrono if chrono else (ages[0] if ages else None)
        # Shared field values for every GeologyRecord emitted from this
        # section. The per-age loop below and the "chrono-only" record after
        # it used to duplicate this ~25-field constructor verbatim (and the
        # comments at both sites had to remind editors to keep them in sync).
        # One dict now guarantees they cannot drift.
        record_common: dict[str, _compat.Any] = {
            "group": _compat._strip_leading_article(groups[0]) if groups else None,
            "formation": _compat._strip_leading_article(formations[0]) if formations else None,
            "member": _compat._strip_leading_article(members[0]) if members else None,
            "lithology": lithology,
            # Round 24: environment / geochem proxies.
            "paleoenvironment": paleoenvironment,
            "redox": redox,
            "chemostrat": chemostrat,
            "facies": facies,
            "locality": locs[0] if locs else None,
            # 2026-10-24: every locality keyword match, not just the first —
            # a section naming three localities previously lost two with no
            # diagnostic.
            "localities_all": list(locs) if len(locs or []) > 1 else None,
            "country": country,
            "biozone": biozone,
            "latitude": lat,
            "longitude": lon,
            # 2026-10-24: sign-assumed coordinate flag (see
            # geo_coords._hemisphere_assumed).
            "hemisphere_assumed": bool(coord_hemisphere_assumed),
            "modern_latitude": lat if coord_age == "modern" else None,
            "modern_longitude": lon if coord_age == "modern" else None,
            "paleo_latitude": lat if coord_age == "paleo" else None,
            "paleo_longitude": lon if coord_age == "paleo" else None,
            "section_type": sec.get("section_type"),
            "section_title": sec.get("title"),
            # Round 25: append the captured isotope value to the evidence
            # text so the operator can see "δ13C = -3.2 ‰" without
            # re-parsing the paper. Truncated to 600 chars (2026-10-24
            # audit: the previous 300-char cap often cut the verbatim
            # locality/age sentence off before it started).
            "evidence_text": (
                (text + (f"  [isotope: {isotope_value}]" if isotope_value else ""))[:600]
            ),
            "coord_source": centroid_source,
        }
        for age in ages or [None]:
            # 2026-10-25 (round-6 P1): every record used to share the
            # FIRST age mention's chronostratigraphy + Ma — "Triassic
            # and Jurassic" emitted a row with age='Jurassic' +
            # chrono='Triassic' + ma 201.4–251.9, internally
            # contradictory and unflagged. Each record now classifies
            # its OWN age; when that age does not classify, the shared
            # first-mention values stay ONLY for the record that owns
            # them (ages[0]) — other records get honest blanks.
            rec_chrono, rec_chrono_rank = chrono, chrono_rank
            rec_ma_top, rec_ma_base, rec_ma_mid = ma_top, ma_base, ma_mid
            if ages and age and age != ages[0] and classify_age_string is not None:
                best_i = classify_age_string(age)
                if best_i is not None and best_i.confidence > 0:
                    rec_chrono = (
                        best_i.raw
                        if best_i.rank == "range"
                        else (best_i.age or best_i.epoch or best_i.period)
                    )
                    rec_chrono_rank = best_i.rank
                    rec_ma_top = best_i.ma_top
                    rec_ma_base = best_i.ma_base
                    rec_ma_mid = best_i.ma_mid
                else:
                    rec_chrono = rec_chrono_rank = None
                    rec_ma_top = rec_ma_base = rec_ma_mid = None
            # Round 21: country-centroid fallback coords are tagged with
            # lower confidence (0.3); regex-extracted values stay at
            # 0.7 (age resolved) / 0.55 (no chronostratigraphy).
            rec = _compat.GeologyRecord(
                age=age or primary_age,
                chronostratigraphy=rec_chrono,
                chronostratigraphy_rank=rec_chrono_rank,
                ma_top=rec_ma_top,
                ma_base=rec_ma_base,
                ma_mid=rec_ma_mid,
                confidence=0.3 if centroid_source else (0.7 if rec_chrono else 0.55),
                **record_common,
            )
            out.append(rec)
        # If no ages were found but chrono was, still emit a record.
        # Build the dedup key first to avoid creating a record that
        # duplicates the one already emitted by the loop above.
        if not ages and chrono:
            key = (
                primary_age,
                chrono,
                formations[0] if formations else None,
                locs[0] if locs else None,
                sec.get("title"),
            )
            existing_keys = {
                (r.age, r.chronostratigraphy, r.formation, r.locality, r.section_title) for r in out
            }
            if key not in existing_keys:
                rec = _compat.GeologyRecord(
                    age=primary_age,
                    chronostratigraphy=chrono,
                    chronostratigraphy_rank=chrono_rank,
                    ma_top=ma_top,
                    ma_base=ma_base,
                    ma_mid=ma_mid,
                    confidence=0.3 if centroid_source else (0.7 if chrono else 0.55),
                    **record_common,
                )
                out.append(rec)
    return _compat.dedup_geology_records(out)


def _extract_first_coord(
    text: str,
) -> tuple[float | None, float | None, int | None, int | None, bool]:
    """Best-effort coordinate extraction.

    Returns ``(lat, lon, start, end, hemisphere_assumed)`` or
    ``(None, None, None, None, False)``.  ``start`` and ``end`` are the
    character offsets of the matched coordinate in ``text`` so callers
    can pass them directly to ``_classify_coordinate_age`` without
    re-searching.  ``hemisphere_assumed`` is True when the hemisphere
    was inferred from context rather than an explicit N/S/E/W letter or
    sign (audit 2026-10-24).

    Audit 2026-08-16 (Plan B): previously this function held its own
    ``COORDINATE_PATTERN`` regex inline (lines 39-41) that duplicated
    the DMS + decimal-degrees parsing already implemented in
    ``rlpe.geo_coords.parse_coordinate``. The two paths had
    already drifted once (audit 2026-08-01 Bug C6 had to be fixed
    in both). Now we delegate to ``parse_coordinate`` and re-locate
    the match in the source text for the offset pair that
    ``_classify_coordinate_age`` expects.

    The hemisphere/degree-symbol guard (rejects bare number pairs
    like "45, 90" page numbers) is preserved by re-validating the
    raw match string from ``parse_coordinate`` — if it contains no
    hemisphere letter AND no ``°`` / OCR ``º`` character, we reject it. In
    practice this branch is rarely hit because ``parse_coordinate``
    itself requires a hemisphere letter for DMS, and decimal-degrees
    coordinates almost always include ``°`` in radiolarian papers.
    """
    if not text:
        return None, None, None, None, False
    coord = _compat.parse_coordinate(text)
    if coord is None:
        return None, None, None, None, False
    # Hemisphere/degree-symbol guard: bare decimal pairs without
    # either signal get rejected to avoid mis-parsing page numbers,
    # specimen dimensions, or figure counts. ``parse_coordinate``
    # already enforces valid ranges, but does NOT enforce this
    # specific signal requirement.
    raw = coord.raw or ""
    # Audit 2026-09-04 geo-5: the previous ``\b[NSEWnsew]\b`` regex
    # required word boundaries on BOTH sides of the hemisphere
    # letter. The standard cartographic form ``"35.7N, 110.3E"``
    # glues the letter to the digit; between ``7`` (word char) and
    # ``N`` (word char) there is no word boundary, so the regex
    # never matched and the coordinate was rejected as "no
    # hemisphere, no degree sign". The bare-space form ``"35.7 N"``
    # worked. Allow the digit-glued form by requiring only that the
    # letter NOT be surrounded by alphabetic chars (so "Northeast"
    # still doesn't count). The cartographic convention permits
    # ``5N`` glued to the digit.
    has_hemisphere = bool(_compat.re.search(r"(?<![A-Za-z])[NSEWnsew](?![A-Za-z])", raw))
    has_degree = any(sign in raw for sign in ("°", "º"))
    if not has_hemisphere and not has_degree:
        return None, None, None, None, False
    # Locate the match in the source text so callers can pass
    # ``start`` to ``_classify_coordinate_age`` for the keyword
    # look-back scan. ``text.find`` returns the first occurrence,
    # which matches the "first parseable coordinate" contract.
    start = text.find(raw)
    if start < 0:
        return None, None, None, None, False
    # 2026-10-24: 5th element — whether any component's sign was
    # assumed (no hemisphere letter / no explicit minus). See
    # ``geo_coords.Coordinate.hemisphere_assumed``.
    return (
        coord.latitude,
        coord.longitude,
        start,
        start + len(raw),
        bool(getattr(coord, "hemisphere_assumed", False)),
    )
