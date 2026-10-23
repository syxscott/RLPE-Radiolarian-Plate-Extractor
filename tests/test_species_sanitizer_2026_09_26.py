"""2026-09-26 production-audit P1: central species sanitizer.

Contract (anti-overfit):
- every drop/flag rule is justified by a CLASS (rank suffix, script,
  verdict echo, table-header/measure vocabulary, article/preposition
  prose, verbatim-evidence reattachment) — never by a corpus string;
- the positive fixture set (real taxa and open-nomenclature forms,
  including awkward ones) must ALL survive untouched;
- borderline classes (≤3-char tokens, ALL-CAPS tokens, -aria-shaped
  tokens) FLAG for review instead of dropping.
"""

import pytest

from rlpe.taxon import sanitize_species_value

# --- positive fixtures: real taxa / legitimate citation forms --------
POSITIVE = [
    "Archaeodictyomitra sp.",
    "Mirifusus mediodilatatus",
    "Follicucullus scholasticus",
    "Cycladophora davisiana",
    # single-word genera (bare-genus citation form)
    "Lithocampe",
    "Dictyoprora",
    "Hsuum",
    # open nomenclature, awkward shapes
    "Tricolocapsa (?) sp. aff. T. (?) fusiformis",
    "Spumellaria gen. et sp. indet. sp. A",
    "Nassellaria gen. et sp. indet.",
    "Albaillella sp. cf. Albaillella undulata Deflandre",
    "Mirifusus sp. A aff. M. fragilis",
    "Multi-segmented Nassellaria gen. et sp. indet.",
    "Eucecryphalus sp. sensu Itaki et al., 2010",
    # diacritics-free Latin, hyphens, digits in form labels
    "Pseudodictyomitrella (?) sp. aff. P. spinosa",
]


@pytest.mark.parametrize("name", POSITIVE)
def test_positive_fixtures_survive(name):
    res = sanitize_species_value(name)
    assert res.action == "keep", f"{name!r} -> {res}"
    assert res.species == name


# --- R1: LLM verdict echoes -----------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        "not a radiolarian",
        "not a radiolarian — image content not radiolarian",
        "non-radiolarian",
        "non_radiolarian_text_page",
        "is_radiolarian=false",
        "no indication",
        "No indication",
        "table_artifact",
        "not a fossil",
    ],
)
def test_verdict_echo_dropped(bad):
    res = sanitize_species_value(bad)
    assert res.action == "drop"
    assert res.reason == "verdict_echo"


# --- R2: nomenclature rank suffixes ----------------------------------
@pytest.mark.parametrize(
    "bad",
    ["Entactiniidae", "Collosphaeridae", "Hagiastridae", "Somegroupinae", "Xyzgroupoidea"],
)
def test_rank_suffix_dropped(bad):
    res = sanitize_species_value(bad)
    assert res.action == "drop"
    assert res.reason in ("higher_rank_name", "higher_rank_suffix")


def test_order_shape_aria_flagged_not_dropped():
    # -aria: order names end in -aria but so could a genus — soft flag
    res = sanitize_species_value("Nassellariiformia")  # not in curated set
    # curated set catches the real ones outright
    assert sanitize_species_value("Radiolaria").action == "drop"
    assert sanitize_species_value("Nassellaria").action == "drop"
    # an unknown -aria-shaped token is flagged, never silently kept
    fake = "Rogenaria"
    res = sanitize_species_value(fake)
    assert res.action == "flag"
    assert res.reason == "suspect_higher_rank_name"


# --- R3: script validity ---------------------------------------------
@pytest.mark.parametrize(
    "bad",
    [
        "Pαmh躍鉱ηz",
        "Dぎ6砂oηz",
        "Z白川町",
        "Псевдоакулическая форма",
    ],  # Greek+CJK / kana+CJK / CJK / Cyrillic
)
def test_non_latin_script_flagged(bad):
    # OCR homoglyphs occur INSIDE real names ("Trαcerinα horrida",
    # "sp. γ" form labels) — the class flags for review/repair, never
    # drops.
    res = sanitize_species_value(bad)
    assert res.action == "flag"
    assert res.reason == "non_latin_script"


def test_transliterated_cyrillic_flagged_not_dropped():
    # Latin-letters imitation of Russian text is NOT detectable by the
    # script class — it stays in the data but the heuristic low-conf
    # review flag covers it (tiered handling; see finalize).
    res = sanitize_species_value("HAKOmJeHMA taKTHYeCKHX")
    assert res.action in ("keep", "flag")


# --- R4: measure units / numbers / table-header vocabulary -----------
@pytest.mark.parametrize(
    "bad",
    ["Scm", "mm", "5cm", "Width", "type", "Range", "Total", "Diameter"],
)
def test_table_header_and_units_dropped(bad):
    res = sanitize_species_value(bad)
    assert res.action == "drop"
    assert res.reason in ("measure_unit", "table_header_token", "not_a_name")


@pytest.mark.parametrize(
    "bad",
    ["All rights", "rights reserved", "WWW cnki", "See https://example.com"],
)
def test_watermark_phrases_dropped(bad):
    res = sanitize_species_value(bad)
    assert res.action == "drop"


# --- R5: article-initial / trailing-preposition prose ----------------
@pytest.mark.parametrize(
    "bad",
    [
        "Les grands traits blancs repr",
        "Il porte une petite ouverture lat",
        "Berge von",
        "Auftrieb von",
        "Aspect de",
        "Reaktion de",
    ],
)
def test_prose_fragments_dropped(bad):
    res = sanitize_species_value(bad)
    assert res.action == "drop"
    assert res.reason in ("prose_article_initial", "truncated_prose")


# --- R5b: abbreviated-genus citation forms (validation round 1 fix) ---
def test_abbreviated_genus_forms_survive():
    # "L. pylomaticus" — a single-letter genus initial + epithet is a
    # real citation form; the French article "l'" must not eat it.
    res = sanitize_species_value("L. pylomaticus")
    assert res.action == "keep", res
    # ...and a form label after an open-nom marker is not a Spanish "y"
    res = sanitize_species_value("Cannartus sp. Y")
    assert res.action == "keep", res


# --- R6: bare epithets ------------------------------------------------
def test_bare_epithet_reattached_on_verbatim_caption_evidence():
    cap = "... Haliomma medusa and related forms; aculeata group is not used here"
    res = sanitize_species_value("medusa", caption=cap)
    assert res.action == "keep"
    assert res.species == "Haliomma medusa"


def test_bare_epithet_ambiguous_genera_flagged_not_guessed():
    # 2026-10-23 (P3): TWO distinct genera directly precede the epithet
    # in the caption. The old first-match reattachment silently picked
    # "Haliomma"; the correct behaviour is to flag for review instead
    # of guessing the genus.
    cap = "Haliomma medusa and Praehaliomma medusa are compared here"
    res = sanitize_species_value("medusa", caption=cap)
    assert res.action == "flag"
    assert res.reason == "reattachment_ambiguous"


def test_bare_latin_epithet_flagged_not_dropped():
    # a lone Latin-looking epithet is recoverable from the caption —
    # flag (kept out of the clean export) rather than drop
    res = sanitize_species_value("aculeata")
    assert res.action == "flag"
    assert res.reason == "bare_latin_epithet"


def test_open_nomenclature_leading_forms_flagged():
    for v in ("sp. indet.", "cf. Canoptum", "g. sp. indet.", "L. sp"):
        res = sanitize_species_value(v)
        assert res.action == "flag", f"{v!r} -> {res}"
        assert res.reason == "open_nomenclature_no_genus"


def test_descriptive_lowercase_phrase_dropped():
    res = sanitize_species_value("pillow lava")
    assert res.action == "drop"
    assert res.reason == "bare_epithet"


# --- tiered handling: borderline classes flag, never silently drop ----
def test_short_token_flagged():
    res = sanitize_species_value("Xio")
    assert res.action == "flag"
    assert res.reason == "short_species_token"


def test_all_caps_token_flagged():
    res = sanitize_species_value("KONGL")
    assert res.action == "flag"
    assert res.reason == "all_caps_token"


def test_none_and_empty_passthrough():
    assert sanitize_species_value(None).action == "keep"
    assert sanitize_species_value("   ").action == "keep"


def test_whitespace_normalised():
    res = sanitize_species_value("  Archaeodictyomitra   sp.  ")
    assert res.action == "keep"
    assert res.species == "Archaeodictyomitra sp."
