"""Round 20 paper-metadata cleanup helpers.

Three systemic issues were identified in the 4-paper sampling:

  1. **Title extraction returns garbage.**
     Bandini 2006 → ``title="001_020"`` (page numbers)
     Danelian 2006 → ``title="035_048"`` (page numbers)
     Bragin 2025 → ``title="StrtEng2470030Bragin.fm"`` (filename)
     The GROBID TEI parser failed silently and returned whatever
     text happened to be in the ``<title>`` element. We detect the
     three known garbage patterns and flag the paper for review.

  2. **Author markers leak into the author list.**
     Bragin 2025 → ``authors=["Input2"]``
     The OpenDataLoader fulltext extraction returns placeholder
     strings when it cannot identify a real author. We strip the
     known markers so they don't pollute the author list.

  3. **Journal is missing or wrong.**
     Bragin 2025 → ``journal="Scale"`` (a stray word from the
     publisher field, not the journal name). When GROBID misses the
     journal and we have a DOI, we fall back to the Crossref public
     API (``https://api.crossref.org/works/{doi}``) which returns
     ``container-title[0]``. The lookup is cached per-process.

These helpers are imported by ``paper_records_from_matches`` in
``converters.py`` so the fixes apply to every export.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

logger = logging.getLogger(__name__)

# Phase 54 audit m19 — TTL constant for the Crossref cache.
# 1 hour: long enough to dedupe a single run's repeated DOI lookups
# (one paper with 5 species of bad DOIs hits the network once instead
# of 5 times), short enough that transient Crossref outages self-heal
# without a process restart.
_CROSSREF_CACHE_TTL_SEC: int = 3600

# Phase 62 Plan 5 (Bug 5.14): split the Crossref TTL into positive
# (real journal) and negative (None / non-200 / network error)
# buckets. A transient Crossref outage at the start of a batch
# run was tagging every paper with ``journal=None`` for the next
# hour. The negative TTL of 60s is short enough to recover from
# outages within one minute but long enough to dedupe a single
# paper's 5 bad-DOI retries into 1 network call.
_CROSSREF_POSITIVE_TTL_SEC: int = 3600
_CROSSREF_NEGATIVE_TTL_SEC: int = 60


# --- 1) Title garbage detection --------------------------------------------

# Title extracted by GROBID is one of these three patterns when the
# TEI parse failed. They are NOT real titles.
_TITLE_GARBAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "001_020" / "035_048" — page-range strings from the running
    # header. 2-3 digits + underscore + 2-3 digits, with no letters.
    re.compile(r"^\d{1,3}[_-]\d{1,3}$"),
    # "StrtEng2470030Bragin.fm" — filename ends in .fm / .tex / .pdf.
    re.compile(r"^.*\.(fm|tex|pdf|dvi)$", re.IGNORECASE),
    # Pure page numbers like "542" or "15" (1-4 digits, no letters).
    re.compile(r"^\d{1,4}$"),
    # 2026-09-26 (production audit P2): publisher-cover and filename
    # classes seen when the first page is a cover sheet, not the
    # article. Generic classes, not corpus strings:
    re.compile(r"^\s*(?:PII|DOI|doi)\s*[:\s]", re.IGNORECASE),  # "PII: S0031-..."
    re.compile(r"^https?://|^www\.", re.IGNORECASE),  # bare URL
    re.compile(
        r"^.*\.(fm|tex|pdf|dvi|tif|tiff|cdr|pmd|doc|docx|indd|qxd|eps|png|jpg)$",
        re.IGNORECASE,
    ),  # extended filename endings
    re.compile(r"^[\s•·\-—=,_|.:;()~^*#]+$"),  # bullet / dash / punctuation-only
    re.compile(r"^\s*test\s*[\"'“”]*title", re.IGNORECASE),  # template placeholder
    re.compile(r"^<[0-9A-Fa-f]{8,}>$"),  # hex-encoding mojibake ("<96BC8FCC...>")
)

# A real title is usually longer than 8 characters and contains at
# least one alphabetic character. We use this as a final filter
# rather than a primary check (some short titles like "GIS data" are
# legitimate).
_MIN_TITLE_LEN = 8

# Phase 62 Plan 5 (Bug 5.13): apply _MIN_TITLE_LEN as a final
# alphanumeric-only filter. Titles shorter than this that contain
# NO alphabetic characters (or that have no run of 3+ consecutive
# alphabetic characters) are flagged as parse artifacts.
# Examples caught:
#   - "1234567" (digits only, 7 chars)
#   - "a1b2c3" (alternating single letters + digits, no real word)
# Examples NOT caught (real titles):
#   - "GIS data" (8 chars, contains "GIS" — 3 consecutive letters)
#   - "A 2-D map" (contains real words)
_RUN_OF_LETTERS_RE = re.compile(r"[A-Za-z]{3,}")


def looks_like_garbage_title(title: str | None) -> bool:
    """Return True if ``title`` looks like a parse-failure artifact.

    Detected patterns (Round 20 sampling):
      - Page-range strings (``"001_020"``, ``"035_048"``)
      - Filenames ending in ``.fm`` / ``.tex`` / ``.pdf`` / ``.dvi``
      - Pure digits (``"15"``, ``"542"``)
      - Phase 62 Plan 5 (Bug 5.13): alphanumeric gibberish. Titles
        shorter than ``_MIN_TITLE_LEN`` characters that contain no
        run of 3+ consecutive letters (e.g. ``"a1b2c3"``,
        ``"1234567"``) are flagged. Real short titles like
        ``"GIS data"`` are preserved because they contain
        consecutive-letter runs.

    Returns False for ``None``, empty string, or any plausible
    title that does not match the patterns above.
    """
    if not title:
        return True
    t = title.strip()
    if not t:
        return True
    for pat in _TITLE_GARBAGE_PATTERNS:
        if pat.match(t):
            return True
    # Phase 62 Plan 5 (Bug 5.13): short alphanumeric titles with
    # no real word are garbage. Real titles always contain at
    # least one run of 3+ consecutive letters (e.g. "Late",
    # "Triassic", "GIS", "Italy").
    if len(t) < _MIN_TITLE_LEN and not _RUN_OF_LETTERS_RE.search(t):
        return True
    return False


def cleanup_title(
    title: str | None, *, paper_id: str | None = None
) -> tuple[str | None, str | None]:
    """Return ``(cleaned_title, review_reason_or_None)``.

    If the title looks like a parse artifact, returns
    ``(None, "title_extraction_failed")`` so the consumer can flag
    the paper for review. Otherwise returns the title unchanged.
    """
    if looks_like_garbage_title(title):
        logger.info(
            "paper %s: title %r looks like a parse artifact; flagging for review",
            paper_id,
            title,
        )
        return (None, "title_extraction_failed")
    if looks_like_running_header(title):
        logger.info(
            "paper %s: title %r looks like a journal running header; flagging for review",
            paper_id,
            title,
        )
        return (None, "title_looks_like_running_header")
    return (title, None)


# 2026-12-20 live-test fix (Ito 2021): the PDF page header
# ("地質調査研究報告　第72巻　第4号　2021年") was extracted as the paper title.
# Running headers carry a volume/issue marker AND a year; a real title doesn't.
_RUNNING_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"第\s*\d+\s*[巻卷]\s*第\s*\d+\s*[号號]"),
    re.compile(r"第\s*\d+\s*[巻卷].*(?:19|20)\d{2}\s*年"),
    re.compile(r"\bVol\.?\s*\d+\b.*\b(?:19|20)\d{2}\b", re.IGNORECASE),
    re.compile(r"\bNo\.?\s*\d+\b.*\b(?:19|20)\d{2}\b", re.IGNORECASE),
)


def looks_like_running_header(title: str | None) -> bool:
    if not title:
        return False
    t = title.strip()
    if len(t) > 120:
        return False
    return any(p.search(t) for p in _RUNNING_HEADER_PATTERNS)


# --- 1b) Cover-page boilerplate detection ----------------------------------

# 2026-09-26 (production audit P2): repository/CD-ROM cover sheets carry
# a terms-of-use or copyright paragraph that the "first big paragraph"
# abstract heuristic happily adopts (27 production papers had the JSTOR
# Terms-of-Use text as their abstract).  These marker classes identify
# repository-cover boilerplate generically — the same classes fire on
# any corpus downloaded from these repositories.
_COVER_BOILERPLATE_MARKERS: tuple[str, ...] = (
    "your use of the jstor archive",
    "jstor's terms and conditions",
    "terms and conditions of use",
    "this content downloaded from",
    "publisher contact",
    "please contact the publisher",
    "all use subject to",
    "中国知网",
    "知网空间",
    "万方数据",
)


def is_cover_boilerplate(text: str | None) -> bool:
    """Return True if ``text`` is repository-cover terms/copyright text.

    Only the first 300 characters are examined — the markers are
    leading phrases of the cover sheet, and checking a window keeps the
    cost negligible for the per-paragraph call sites.
    """
    if not text:
        return False
    head = text.strip().lower()[:300]
    if not head:
        return False
    return any(mk in head for mk in _COVER_BOILERPLATE_MARKERS)


def clean_abstract(abstract: str | None) -> tuple[str | None, str | None]:
    """Return ``(cleaned_abstract, review_reason_or_None)``.

    An abstract that is actually a repository cover sheet's terms text
    is replaced by ``None`` (honest missing beats misleading value) and
    flagged with ``"abstract_is_cover_boilerplate"``.
    """
    if abstract and is_cover_boilerplate(abstract):
        return (None, "abstract_is_cover_boilerplate")
    return (abstract, None)


# --- 2) Author marker strip ------------------------------------------------

# OpenDataLoader returns placeholder strings when it cannot identify
# a real author. We strip them so they don't pollute the author list.
_AUTHOR_MARKERS: frozenset[str] = frozenset(
    {
        "input",
        "input2",
        "input3",
        "unknown",
        "unknown author",
        "n/a",
        "na",
        "no author",
        "anonymous",
        "[no author]",
    }
)


def cleanup_authors(authors: list[str] | None) -> list[str]:
    """Strip placeholder markers from a list of author names.

    The check is case-insensitive and ignores surrounding
    whitespace. The original list is not mutated; a new list is
    returned.
    """
    if not authors:
        return []
    cleaned: list[str] = []
    for a in authors:
        if not a:
            continue
        norm = a.strip().lower()
        if not norm:
            continue
        if norm in _AUTHOR_MARKERS:
            logger.debug("Stripping author marker %r", a)
            continue
        # 2026-12-20 live-test fix (Liang 2021): a title fragment split on
        # " and " ("... deformation and tectonic implications") reached the
        # author list. Drop entries that are not person-name shaped.
        _s = a.strip()
        if len(_s) > 60 or len(_s.split()) > 6:
            logger.debug("Stripping title-like author entry %r", a)
            continue
        if not _s[:1].isupper() or ":" in _s or ";" in _s:
            logger.debug("Stripping non-name author entry %r", a)
            continue
        cleaned.append(_s)
    return cleaned


# --- 3) Crossref DOI → journal ---------------------------------------------

# In-memory cache so repeated lookups for the same DOI don't hit
# the network. The cache is intentionally per-process (not
# persistent) — the journal name rarely changes once published.
# Phase 54 audit m19 — value + timestamp tuple for TTL support.
_CROSSREF_CACHE: dict[str, tuple[str | None, float]] = {}
# Audit 2026-09-01 CR-22: module-level lock for the Crossref cache
# stampede guard. Acquired once per call site so concurrent
# cross-figure-linker / LLM enrichment callers don't all hit
# api.crossref.org with the same DOI.
import threading as _threading

_CROSSREF_LOOKUP_LOCK: _threading.Lock = _threading.Lock()

# In-flight fetch markers keyed by (kind, doi). A sentinel value in the cache
# dict cannot distinguish "fetch in progress" from "cached failure" — the old
# (None, now) placeholder made concurrent callers return None immediately
# instead of waiting for the real result.
_CROSSREF_INFLIGHT: dict[tuple[str, str], _threading.Event] = {}


def _crossref_claim_lookup(
    doi: str,
    cache: dict[str, tuple[Any, float]],
    kind: str,
    *,
    timeout_sec: float,
) -> tuple[bool, Any, _threading.Event | None]:
    """Claim a TTL cache lookup with single-flight coordination.

    Returns (hit, value, event). When hit is True the caller should return
    value. When hit is False the caller owns the fetch and MUST call
    _crossref_store_result(..., event) when finished so waiters wake up.
    Concurrent callers for the same (kind, doi) wait on the owner's event
    rather than treating an in-flight lookup as a negative cache hit.
    """
    deadline = time.time() + max(0.1, timeout_sec + 1.0)
    while True:
        with _CROSSREF_LOOKUP_LOCK:
            if doi in cache:
                cached, cached_at = cache[doi]
                ttl = _CROSSREF_NEGATIVE_TTL_SEC if cached is None else _CROSSREF_POSITIVE_TTL_SEC
                if (time.time() - cached_at) < ttl:
                    return True, cached, None
                cache.pop(doi, None)
            key = (kind, doi)
            event = _CROSSREF_INFLIGHT.get(key)
            if event is None:
                event = _threading.Event()
                _CROSSREF_INFLIGHT[key] = event
                return False, None, event
        remaining = deadline - time.time()
        if remaining <= 0 or not event.wait(timeout=remaining):
            return True, None, None


def _crossref_store_result(
    doi: str,
    cache: dict[str, tuple[Any, float]],
    kind: str,
    value: Any,
    event: _threading.Event,
) -> None:
    with _CROSSREF_LOOKUP_LOCK:
        cache[doi] = (value, time.time())
        key = (kind, doi)
        if _CROSSREF_INFLIGHT.get(key) is event:
            _CROSSREF_INFLIGHT.pop(key, None)
        event.set()


def _crossref_get_journal(doi: str, *, timeout_sec: float = 5.0) -> str | None:
    """Fetch the journal name for a DOI via the Crossref public API.

    Returns ``container-title[0]`` from the Crossref response, or
    ``None`` on any failure (network error, 404, malformed JSON).

    Round 20 sampling showed that GROBID sometimes returns the
    publisher name in the journal field (e.g. ``journal="Scale"``
    for Bragin 2025, which is actually the publisher "Pleiades
    Publishing"). When GROBID's journal is None, empty, or
    suspiciously short, this function provides a fallback.

    Phase 62 Plan 5 (Bug 5.14): the cache TTL is split into
    positive (real journal name → 1 hour) and negative (None,
    non-200, network error → 60s) buckets. A transient Crossref
    outage at the start of a batch run no longer tags every paper
    with ``journal=None`` for the next hour.
    """
    hit, cached_value, event = _crossref_claim_lookup(
        doi, _CROSSREF_CACHE, "journal", timeout_sec=timeout_sec
    )
    if hit:
        return cached_value
    if event is None:
        return None
    result: str | None = None
    try:
        try:
            import requests  # local import to keep cold-import cheap
        except ImportError:
            # Round 23 audit: missing requests library is operationally
            # important (papers will keep GROBID's null journal) so we
            # upgrade to warning.
            logger.warning("requests not available; cannot call Crossref")
            return None
        url = f"https://api.crossref.org/works/{doi}"
        try:
            resp = requests.get(url, timeout=timeout_sec)
            if resp.status_code != 200:
                # Round 23 audit: non-200 from Crossref is also
                # operationally relevant (the DOI may be invalid or the
                # service is degraded); upgrade to warning.
                logger.warning(
                    "Crossref returned HTTP %s for DOI=%s; journal stays empty",
                    resp.status_code,
                    doi,
                )
                return None
            data = resp.json().get("message", {})
            container = data.get("container-title") or []
            result = container[0] if container else None
            return result
        except Exception as exc:
            # Round 23 audit: network / JSON / TLS errors should be
            # visible to operators (not silent debug-level).
            logger.warning("Crossref lookup failed for DOI=%s: %s", doi, exc)
            return None
    finally:
        _crossref_store_result(doi, _CROSSREF_CACHE, "journal", result, event)


# Treat GROBID's journal field as "needs enrichment" when it's
# None, empty, or shorter than 4 characters. These are the cases
# where Crossref is most likely to help.
def needs_journal_enrichment(journal: str | None) -> bool:
    """Return True if the GROBID-extracted journal is missing,
    suspiciously short, or contains publisher-name vocabulary that
    Round-20 sampling showed leaked into the journal field.

    Round 20 cases that triggered enrichment:
      - ``journal=None`` (Boughdiri)
      - ``journal="Scale"`` (Bragin — that's a publisher name, not
        a journal; the real journal is "Stratigraphy and Geological
        Correlation")
      - ``journal="Pleiades"`` (a publisher name)
      - ``journal=""`` (empty)

    The threshold is 6 characters (most legitimate journal names
    are at least that long — "Nature", "Science", "Geology") plus
    a blacklist of common publisher words.
    """
    if not journal:
        return True
    j = journal.strip()
    if len(j) < 6:
        return True
    lower = j.lower()
    publisher_words = (
        "scale",
        "pleiades",
        "publishing",
        "press",
        "elsevier",
        "springer",
        "wiley",
        "taylor",
        "francis",
        "mdpi",
        "hindawi",
    )
    if any(pw in lower for pw in publisher_words):
        return True
    return False


_CROSSREF_WORK_CACHE: dict[str, tuple[dict[str, Any] | None, float]] = {}


def _crossref_get_work(doi: str, *, timeout_sec: float = 5.0) -> dict[str, Any] | None:
    """Fetch bibliographic metadata for a DOI from Crossref (cached).

    2026-12-20 live-test fix (Liang 2021): OD-only runs had title/year/doi
    but no journal/volume/issue/pages, and a stray cover line produced
    volume="00206" / pages="814". Crossref carries the authoritative
    container-title / volume / issue / page / issued date / author list.
    Returns None on any failure (same TTL policy as the journal cache).
    """
    if not doi:
        return None
    hit, cached_work, event = _crossref_claim_lookup(
        doi, _CROSSREF_WORK_CACHE, "work", timeout_sec=timeout_sec
    )
    if hit:
        return cached_work
    if event is None:
        return None
    result: dict[str, Any] | None = None
    try:
        try:
            import requests  # local import to keep cold-import cheap
        except ImportError:
            return None
        try:
            resp = requests.get(f"https://api.crossref.org/works/{doi}", timeout=timeout_sec)
            if resp.status_code != 200:
                logger.warning("Crossref work lookup HTTP %s for DOI=%s", resp.status_code, doi)
                return None
            msg = resp.json().get("message", {}) or {}
        except Exception as exc:
            logger.warning("Crossref work lookup failed for DOI=%s: %s", doi, exc)
            return None

        def _first(seq: Any) -> Any:
            if isinstance(seq, list):
                return seq[0] if seq else None
            return seq if isinstance(seq, str) else None

        authors: list[str] = []
        for a in msg.get("author") or []:
            if not isinstance(a, dict):
                continue
            fam = (a.get("family") or "").strip()
            giv = (a.get("given") or "").strip()
            if fam and giv:
                authors.append(f"{giv} {fam}")
            elif fam:
                authors.append(fam)
        year: int | None = None
        for key in ("published-print", "published-online", "issued"):
            dp = ((msg.get(key) or {}).get("date-parts") or [[None]])[0]
            if dp and dp[0]:
                try:
                    year = int(dp[0])
                    break
                except Exception:
                    pass
        work = {
            "journal": _first(msg.get("container-title")),
            "title": _first(msg.get("title")),
            "year": year,
            "authors": authors,
            "volume": msg.get("volume") or None,
            "issue": msg.get("issue") or None,
            "pages": msg.get("page") or None,
        }
        result = work
        return work
    finally:
        _crossref_store_result(doi, _CROSSREF_WORK_CACHE, "work", result, event)


def enrich_journal(journal: str | None, doi: str | None) -> str | None:
    """Return the journal name, falling back to Crossref when GROBID's
    value is missing or implausibly short (or a known publisher name).

    Returns ``None`` when both GROBID and Crossref have no answer.
    """
    if not needs_journal_enrichment(journal):
        return journal
    if not doi:
        return journal or None
    crossref_journal = _crossref_get_journal(doi)
    if crossref_journal and not needs_journal_enrichment(crossref_journal):
        logger.info(
            "enriched journal for DOI=%s: %r (was GROBID=%r)",
            doi,
            crossref_journal,
            journal,
        )
        return crossref_journal
    return journal or None


# --- Combined entry point --------------------------------------------------


def cleanup_paper_metadata(paper_dict: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Apply all three cleanups to a paper record.

    Returns ``(cleaned_dict, review_reasons)``. The ``review_reasons``
    list contains any flags raised (e.g. ``"title_extraction_failed"``)
    so the caller can stamp them onto the paper record or surface
    them in the UI.
    """
    review_reasons: list[str] = []
    cleaned = dict(paper_dict)

    # Title
    title, title_reason = cleanup_title(cleaned.get("title"), paper_id=cleaned.get("paper_id"))
    if title_reason:
        review_reasons.append(title_reason)
        cleaned["title"] = title  # None
    else:
        cleaned["title"] = title

    # Authors
    cleaned["authors"] = cleanup_authors(cleaned.get("authors") or [])

    # 2026-12-20 live-test fix (Liang 2021): Crossref bibliographic backfill.
    # Fill missing/implausible journal, authors, year, volume, issue, pages
    # from the DOI record (authoritative); never fabricate when offline.
    _doi = (cleaned.get("doi") or "").strip() or None
    _work = _crossref_get_work(_doi) if _doi else None
    if _work:
        if _work.get("journal") and needs_journal_enrichment(cleaned.get("journal")):
            cleaned["journal"] = _work["journal"]
        if not cleaned.get("authors") and _work.get("authors"):
            cleaned["authors"] = list(_work["authors"])
        if not cleaned.get("year") and _work.get("year"):
            cleaned["year"] = _work["year"]
        _vol = cleaned.get("volume")
        if _work.get("volume") and (not _vol or not re.match(r"^[1-9]\d{0,3}$", str(_vol).strip())):
            cleaned["volume"] = _work["volume"]
        _iss = cleaned.get("issue")
        if _work.get("issue") and (not _iss or not re.match(r"^\d{1,4}$", str(_iss).strip())):
            cleaned["issue"] = _work["issue"]
        _pg = str(cleaned.get("pages") or "").strip()
        _wpg = str(_work.get("pages") or "").strip()
        if _wpg and (
            not _pg
            or not re.match(r"^\d{1,5}(?:\s*[–—\-]\s*\d{1,5})?$", _pg)
            or (not re.search(r"[–—-]", _pg) and re.search(r"[–—-]", _wpg))
        ):
            cleaned["pages"] = _wpg

    # Journal via DOI
    if _work is not None:
        # _crossref_get_work already fetched the same /works/{doi} record
        # (container-title included); enrich_journal would request the
        # identical URL a second time.
        pass
    else:
        cleaned["journal"] = enrich_journal(cleaned.get("journal"), cleaned.get("doi"))
    # audit 2026-07-31: a real run shipped journal="Explanation of
    # Plate" — the caption header leaked into the journal field and
    # went straight into CSV/DwC/EML exports. Drop caption-fragment
    # values here.
    journal, journal_reason = cleanup_journal(cleaned.get("journal"))
    cleaned["journal"] = journal
    if journal_reason:
        if journal_reason not in review_reasons:
            review_reasons.append(journal_reason)
    elif _is_garbage_journal(cleaned.get("journal")):
        cleaned["journal"] = None
        if "journal_extraction_failed" not in review_reasons:
            review_reasons.append("journal_extraction_failed")

    return cleaned, review_reasons


# audit 2026-07-31: journal values polluted by caption fragments —
# "Explanation of Plate 1", "Plate 2", "Fig. 1", page-range strings.
# These are never journal names.
_JOURNAL_GARBAGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^explanation\s+of\s+plate", re.IGNORECASE),
    re.compile(r"^plates?\s+\d+", re.IGNORECASE),
    re.compile(r"^figs?\.?\s*\d+", re.IGNORECASE),
    re.compile(r"^\d{1,3}[_-]\d{1,3}$"),
)


# 2026-12-20 live-test fix (Ito 2021): journal was extracted as
# "Archaeodictyomitra sp. Fig" — a caption/taxon fragment, not a journal.
_TAXON_FRAGMENT_JOURNAL_RE = re.compile(
    r"(?:\bsp\.|\bcf\.|\baff\.|\bgen\.|\bn\.\s*sp\.|\bFig\.?\b)"
)


def cleanup_journal(journal: Any) -> tuple[str | None, str | None]:
    """Return (cleaned_journal, review_reason_or_None).

    A journal name containing taxon/caption abbreviations ("sp.", "cf.",
    "Fig.") is a caption fragment that leaked into the metadata; drop it
    rather than exporting a bogus journal to CSV/DwC/EML.
    """
    if journal is None:
        return None, None
    s = str(journal).strip()
    if not s:
        return None, None
    if _TAXON_FRAGMENT_JOURNAL_RE.search(s):
        return None, "journal_looks_like_taxon_fragment"
    return s, None


def _is_garbage_journal(journal: Any) -> bool:
    if journal is None:
        return True
    s = str(journal).strip()
    if not s or len(s) < 3:
        return True
    return any(p.match(s) for p in _JOURNAL_GARBAGE_PATTERNS)
