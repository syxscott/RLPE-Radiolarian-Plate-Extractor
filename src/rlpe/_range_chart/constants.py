"""Constants helpers for ``rlpe.range_chart_extractor``."""

from __future__ import annotations

import re

# --- Figure type classification ------------------------------------------------

# audit 2026-07-31: whole-word "plate"/"plates" matcher for the plate
# keyword, plus the common words that contain "plate" as a substring
# and must NOT count ("pelagic plateau", "carbonate platform").
_PLATE_WORD_RE = re.compile(r"\bplates?\b")
_PLATE_SUBSTRING_VETO_WORDS = ("plateau", "platform")

_FIGURE_TYPE_PROMPT_KEYWORDS = {
    # Map: keyword -> figure type. Checked in order; first hit wins.
    "plate": (
        # NOTE: "plate" must be first so that "Plate N" captions
        # match before any range_chart keyword (e.g. "distribution
        # of radiolarians" in a plate caption). The word "plate"
        # alone is specific enough because radiolarian papers
        # consistently use "Plate N" for SEM figures.
        "plate",
        "scanning electron micrograph",
        "sem images",
        "sem micrograph",
        "transmitted light",
        "secondary electron",
        "back-scattered",
    ),
    "range_chart": (
        # NOTE: keywords here must be SPECIFIC enough to NOT match
        # generic radiolarian-plate captions. Beccaro2006 Plate 1's
        # caption mentions "stratigraphic sections" — single-word
        # "section" / "column" / "range" would over-match and send
        # the plate down the range_chart path. We require multi-word
        # context (stratigraphic column, range chart, etc.).
        "distribution of",
        "stratigraphic range",
        "range chart",
        "species range",
        "occurrence chart",
        "range distribution",
        "stratigraphic distribution",
        "species distribution",
        "biozone",
        "biostratigraphy",
        "conodont zone",
        "ammonoid zone",
        "bed-by-bed",
        "bed distribution",
        # Multi-word only — removed single-word "column" / "section"
        # because they over-match plate captions that mention
        # "stratigraphic sections" in passing.
        "columnar section",
        "chronostratigraphic column",
        "stratigraphic column",
        "fossil range",
        "taxon range",
        "biostratigraphic",
    ),
    "map": (
        # NOTE: "paleogeographic map" is intentionally NOT here — it
        # goes to the more specific "paleogeographic_map" type below.
        # Geographic place names ("Range" in "Great Dividing Range")
        # can over-match range-chart keywords, so we keep map
        # detection conservative first.
        "location map",
        "geographic distribution",
        "geological map",
        "study area",
        "index map",
        "map of",
        "sketch map",
        "location map of",
        # Less obvious map captions
        "route map",
        "outcrop map",
        "distribution map",
        "locations of outcrop",
        "location of outcrop",
        "outcrop location",
        "sample location",
        # Round 20 sampling: Boughdiri 2007 Fig 1 "Location of
        # studied sections..." missed the bare "location map"
        # pattern. Add "location of studied" / "location of section"
        # so generic location-map captions route correctly.
        "location of studied",
        "location of section",
        "location of the studied",
        "study area map",
    ),
    # Stratigraphic column / litholog column — more specific than
    # "range_chart" so we route them to the proper vision prompt.
    "strat_column": (
        # Round 20 sampling: the previous list missed 3 of the 4
        # strat-column captions we found in real papers (overview
        # captions, composite column captions, zone columns). Add
        # the missing phrases below. ``overview of.*strat`` and
        # ``strat.*overview`` are matched as two substrings; the
        # classifier uses plain ``in`` so each is checked
        # independently and the order doesn't matter.
        "stratigraphic column",
        "columnar section",
        "measured section",
        "generalized stratigraphy",
        "stratigraphic log",
        "composite column",
        "composite strat",
        "lithostratigraphic column",
        "composite lithostrat",
        "zones and beds",
        "zone column",
        "stratigraphic overview",
        "overview of the strat",
        "overview of",
        "tunisian jurassic strat",
        "jurassic stratigraphy",
        "jurassic strat",
        "cretaceous stratigraphy",
        "cretaceous strat",
        "stratigraphic framework",
        "chronostratigraphic",
    ),
    "litholog_column": (
        # Round 20 sampling: Boughdiri 2007's "Lithological sections
        # from Jebels Jédidi..." was missed by the old list. Add
        # the multi-word variants below. We keep multi-word only
        # because single-word "section" over-matches plate captions.
        "litholog column",
        "litholog log",
        "lithology column",
        "lithologic log",
        "lithology log",
        "lithological section",
        "lithological log",
        "lithologic column",
        "lithologic sections",
    ),
    "paleogeographic_map": (
        # Round 20 sampling: Bragin 2025's "The most important
        # localities of Oxfordian-Valanginian Boreal radiolarians
        # in Russia" was missed (no map keyword). Add locality-map
        # patterns. We keep "paleogeographic" / "palaeogeographic"
        # intact for the strict paleogeographic-map type, plus
        # locality/distribution patterns that often co-occur.
        "paleogeographic map",
        "palaeogeographic",
        "paleogeographic reconstruction",
        "palaeogeographic map",
        "locality map",
        "localities of",
        "localities in",
        "important localities",
        "main localities",
        "distribution of the",
    ),
    "photo": (
        "field photograph",
        "outcrop photograph",
        "field photo",
        # Round 20 sampling: Boughdiri 2007 Fig 5 "Exposures from
        # Oued Tazega section. a) General view..." was classified as
        # "other" because the photo keyword list only had three
        # variants. Add broader patterns so outcrop / field exposure
        # photos route correctly.
        "exposures from",
        "exposure of",
        "general view",
        "outcrop view",
        "outcrop photo",
        "field exposure",
        # 2026-12-20 live-test fix (Zhang 2021 Fig. 2): lithology-of-section
        # captions are field photographs of rock units, never fossil plates.
        "lithology of",
        "lithological photograph",
        "lithological photo",
        "lithologic photograph",
        "rock photograph",
        "rock photo",
    ),
    # Phase 64 Plan B: schematic / diagram / reconstruction /
    # phylogenetic figure types. These four new types route to a
    # dedicated LLM prompt (``PROMPT_REGISTRY["schematic_geo"]``) that
    # extracts text elements + concept relationships (e.g. "evolved
    # into") + extracted facts (ages, geography, taxa). They are
    # distinct from the existing map / range_chart / strat_column /
    # litholog_column / paleogeographic_map types because their
    # primary content is *conceptual* — boxes, arrows, and labels —
    # not measured stratigraphic sections or geographic shapes.
    #
    # Detection order matters: ``paleogeographic_map`` and ``map``
    # are checked BEFORE ``reconstruction`` so a "paleogeographic
    # reconstruction" caption routes to the existing
    # paleogeographic-map vision path (it carries geographic /
    # continent context that ``reconstruction`` would lose). The
    # plain "reconstruction" keywords below fire only when none of
    # the geographic-map / stratigraphic-column keywords match.
    "schematic": (
        "schematic",
        "schematic diagram",
        "conceptual diagram",
        "schematic reconstruction",
    ),
    "diagram": (
        "diagram",
        "block diagram",
        "flow diagram",
        "schematic diagram",
        # 2026-09-15 (batch_2020 audit, Hernandez-Almeida FAIL): data
        # CHARTS — abundance plots, scatter/line charts — were falling
        # through to the species-clause override and getting mined for
        # species rows ("Acanthodesmia setosa" fabricated from an
        # abbreviated caption genus on an abundance figure). Chart
        # captions must classify as diagram BEFORE the override.
        "abundance of",
        "relative abundance",
        "abundance pattern",
        "plot of",
        "versus",
        "time series",
        "age-depth",
        "age depth",
        "scatter",
    ),
    "reconstruction": (
        "reconstruction",
        # Note: "paleogeographic reconstruction" / "palaeogeographic
        # reconstruction" intentionally NOT listed here — those
        # route to the more specific ``paleogeographic_map`` type.
        "artistic reconstruction",
        "life reconstruction",
    ),
    "phylogenetic": (
        "phylogenetic tree",
        "phylogenies",
        "phylogeny",
        "phylogenetic",
        "phylogenomic",
        "cladogram",
        "cladistic",
        "evolutionary tree",
        # 2026-12-20 live-test fix (Zhang 2021 Fig. 4): molecular-clock /
        # time-calibrated trees carry no specimen panels.
        "time-calibrated tree",
        "time calibrated tree",
        "time-calibrated phylogeny",
        "dated tree",
        "molecular clock",
        "mcmc tree",
        "mcmc",
        "divergence-time",
        "divergence time",
        "bayesian tree",
        "maximum likelihood tree",
        "neighbor-joining tree",
        "neighbour-joining tree",
        "species tree",
    ),
}

# 2026-09-15 (softening): a caption naming CORES / drilling sites /
# marine isotope stages describes a DOWNCORE DATA CHART, never a
# specimen plate — SEM plates label specimens with figure numbers, not
# hole/site identifiers. Checked (as a pair: an abundance/frequency/
# distribution noun + a core-site identifier) before the
# species-clause override so phrasing variants of the Hernandez-Almeida
# abundance-chart class cannot mint species rows.
_CORE_SITE_RE = re.compile(
    r"\b(?:cores?|core\s+tops?|IODP|ODP|DSDP|Site\s+U?\d{3,}|MIS\s*\d)",
    re.IGNORECASE,
)
