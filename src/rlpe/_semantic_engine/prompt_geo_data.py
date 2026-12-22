from __future__ import annotations

PLATE_GEO_PROMPTS: dict[str, str] = {
    "plate_geo": (
        "You are a geology assistant. Given a SEM plate image of "
        "radiolarians and its caption, extract any geological context "
        "visible in the caption (formation, member, group, lithology, "
        "locality, country). Return strict JSON only:\n\n"
        # Audit 2026-09-04 llm-4: do NOT invent coordinates from
        # locality / country strings. Emit latitude / longitude as
        # null unless the figure explicitly prints coordinates
        # (graticule tick, scale-bar, or "X° N, Y° E" in the
        # caption). Invented coordinates pollute Darwin Core
        # exports with fabricated values that look like measurements.
        "Do not invent or guess latitude / longitude from a locality "
        "or country name. Emit them as null unless the figure or "
        "caption explicitly states coordinates.\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "Use only information visible in the caption. Output JSON only."
    ),
    "range_chart_geo": (
        "You are a geology assistant reading a stratigraphic range chart "
        "or species-distribution diagram. The chart shows species ranges "
        "across measured sections on a vertical axis (top = young, base = "
        "old). Read the age axis carefully and emit numeric Ma bounds "
        "(ma_top = younger boundary, ma_base = older boundary, ma_mid = "
        "(top+base)/2). Also emit biozone names, formation, member, group, "
        "lithology, locality, country when visible. Return strict JSON only:\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "If the age axis is unreadable, set ma_top/ma_base/ma_mid to null. "
        "Do NOT guess. Output JSON only."
    ),
    "map_geo": (
        "You are a geology assistant reading a geographic / location map. "
        "Extract every place name, country, latitude, longitude, and any "
        "geological context visible (formation, lithology, locality). "
        "Return strict JSON only:\n\n"
        '{"geo": [{"age": str|null, "chronostratigraphy": str|null, '
        '"chronostratigraphy_rank": str|null, "ma_top": float|null, '
        '"ma_base": float|null, "ma_mid": float|null, '
        '"formation": str|null, "member": str|null, "group": str|null, '
        '"lithology": str|null, "locality": str|null, "country": str|null, '
        '"latitude": float|null, "longitude": float|null, '
        '"biozone": str|null, "confidence": 0.0-1.0}]}\n\n'
        "Prioritize country and locality fields; only fill others if the "
        "map legend / labels show them. Output JSON only."
    ),
}
