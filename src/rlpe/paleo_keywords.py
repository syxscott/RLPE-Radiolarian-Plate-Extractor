"""Shared paleo-context keyword tables for coordinate-age classification.

Two modules historically maintained separate copies of the paleo keywords:

* ``geology_extraction._PALEO_KEYWORDS`` classifies a coordinate against a
  wide 400-char before/after window (``_classify_coordinate_age``). It
  deliberately keeps only QUALIFIED forms ("in the eocene", ...) so a bare
  epoch noun in a present-day descriptor sentence ("Cretaceous basalt ...")
  does not flip a modern coordinate into a paleo one (audit 2026-09-04
  geo-3).
* ``geo_coords._PALEO_KEYWORDS_GEO`` classifies the 120-char prefix in
  ``_is_paleo_text`` and also accepts bare epoch names plus British / French
  spellings (audit 2026-09-03 BLOCKER-#9).

Keeping both tables here stops the copies from drifting: the geology
classifier used to miss British spellings ("Palaeogene", "Palaeocene",
"Palaeozoic", "palaeolatitude") that the geo_coords copy already accepted,
so one path called a caption paleo while the other left it ambiguous.
"""

from __future__ import annotations

# Qualified / descriptive forms safe for the wide-window geology classifier.
# Every entry either carries a temporal qualifier ("in ...", "during ...",
# "pendant le ...") or is itself an unambiguous paleo descriptor.
QUALIFIED_PALEO_KEYWORDS: tuple[str, ...] = (
    "during the ",
    "at that time",
    "at the time",
    "in the late ",
    "in the early ",
    "in the middle ",
    "paleogeographic",
    "paleolatitude",
    "paleolongitude",
    "during deposition",
    "reconstructed",
    "was located",
    "lay at",
    "was situated",
    "at deposition",
    "in triassic",
    "in jurassic",
    "in cretaceous",
    "in permian",
    "in devonian",
    "in ordovician",
    "in silurian",
    "in cambrian",
    "in carboniferous",
    "in mesozoic",
    "in the mesozoic",
    "in cenozoic",
    "in the cenozoic",
    "in paleocene",
    "in the paleocene",
    "in paleozoic",
    "in the paleozoic",
    "in paleogene",
    "in the paleogene",
    "in neogene",
    "in the neogene",
    "in eocene",
    "in the eocene",
    "in oligocene",
    "in the oligocene",
    "in miocene",
    "in the miocene",
    "in pliocene",
    "in the pliocene",
    "in pleistocene",
    "in the pleistocene",
    # British spellings (audit 2026-09-03 BLOCKER-#9) — qualified or
    # descriptive only, mirroring the American entries above so the geo-3
    # bare-epoch guard stays intact for the geology classifier.
    "palaeogeographic",
    "palaeolatitude",
    "palaeolongitude",
    "palaeontological",
    "in palaeocene",
    "in the palaeocene",
    "in palaeozoic",
    "in the palaeozoic",
    "in palaeogene",
    "in the palaeogene",
    "in cainozoic",
    "in the cainozoic",
    "in caenozoic",
    "in the caenozoic",
    # French temporal phrase ("pendant le Paléocène") — same temporal role as
    # "during the " above.
    "pendant le ",
)

# Bare epoch / era names and French spellings accepted only by the compact
# 120-char geo_coords classifier (``_is_paleo_text``). These are NOT added to
# QUALIFIED_PALEO_KEYWORDS: a bare "Cretaceous" in a modern-context sentence
# must not trigger the wide-window geology classifier (audit 2026-09-04).
EXTENDED_PALEO_KEYWORDS: tuple[str, ...] = (
    "mesozoic",
    "cenozoic",
    "paleozoic",
    "paleogene",
    "neogene",
    "eocene",
    "oligocene",
    "miocene",
    "pliocene",
    "pleistocene",
    "palaeocene",
    "palaeogene",
    "palaeozoic",
    "cainozoic",
    "caenozoic",
    "paléocène",
    "paléogène",
    "paléozoïque",
    "mésozoïque",
    "cénozoïque",
    "cainozoïque",
)


def _dedupe(keywords: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(keywords))


# ``geo_coords._PALEO_KEYWORDS_GEO``: qualified core + bare epoch spellings.
GEO_PALEO_KEYWORDS: tuple[str, ...] = _dedupe(QUALIFIED_PALEO_KEYWORDS + EXTENDED_PALEO_KEYWORDS)
