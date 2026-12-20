"""Companion (non-radiolarian) taxon-group classification.

2026-12-20 (D): non-radiolarian genera (conodonts, foraminifera,
ostracods) that co-occur on radiolarian plates are kept as rows but
tagged with a ``taxon_group`` label and kept OUT of the radiolarian
``taxa`` main table (they go to ``companion_taxa`` instead).
"""

from __future__ import annotations

from typing import Any

RADIOLARIA_GROUP = "Radiolaria"

# Curated, unambiguous non-radiolarian genera observed in radiolarian
# papers. Deliberately conservative: anything ambiguous is NOT listed and
# therefore defaults to Radiolaria (review reasons catch the rest).
NON_RADIOLARIAN_GENERA: dict[str, str] = {
    # conodonts
    "Mockina": "Conodonta",
    "Paragondolella": "Conodonta",
    "Neogondolella": "Conodonta",
    "Gondolella": "Conodonta",
    "Drepanoistodus": "Conodonta",
    "Histiodella": "Conodonta",
    "Periodon": "Conodonta",
    "Panderodus": "Conodonta",
    # foraminifera
    "Globotruncana": "Foraminifera",
    "Marginotruncana": "Foraminifera",
    "Orbitolina": "Foraminifera",
    "Archaeoglobigerina": "Foraminifera",
    "Belorussiella": "Foraminifera",
    "Protopeneroplis": "Foraminifera",
    "Heterohelix": "Foraminifera",
    "Lenticulina": "Foraminifera",
    # ostracods
    "Bairdia": "Ostracoda",
    "Cytherella": "Ostracoda",
    "Bythocypris": "Ostracoda",
}

_COMPANION_GROUP_ALIASES: dict[str, str] = {
    "conodont": "Conodonta",
    "conodonta": "Conodonta",
    "foraminifera": "Foraminifera",
    "foraminifer": "Foraminifera",
    "ostracoda": "Ostracoda",
    "ostracod": "Ostracoda",
}


def taxon_group_for_species(species: str | None, meta: dict[str, Any] | None = None) -> str:
    """Return the taxon_group for a species string.

    Precedence: explicit ``meta["taxon_group"]`` (normalized) -> curated
    genus table -> "Radiolaria".
    """
    meta = meta or {}
    explicit = meta.get("taxon_group")
    if explicit:
        raw = str(explicit).strip()
        return _COMPANION_GROUP_ALIASES.get(raw.lower(), raw)
    sp = (species or "").strip()
    if not sp:
        return RADIOLARIA_GROUP
    genus = sp.split()[0].rstrip(".,;:?!")
    return NON_RADIOLARIAN_GENERA.get(genus, RADIOLARIA_GROUP)


def is_companion_taxon(species: str | None, meta: dict[str, Any] | None = None) -> bool:
    return taxon_group_for_species(species, meta) != RADIOLARIA_GROUP
