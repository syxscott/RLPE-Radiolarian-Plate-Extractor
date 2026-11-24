"""W2 L1 verification layer (2026-11-01): channels, emission policy,
fail-closed semantics, quarantine separation.

Round-8 (2026-11-01 self-review) rewrites: all fixtures now use the
REAL producer payload shapes — TaxonomyMatch.to_dict() keys
name/rank/source, GBDB formation early_intervals, review_reasons
stamps — after the audit found the original tests encoded keys nothing
in the repo writes (tests green, channels 100% dead). Regression tests
added for every round-8 fix.

2026-11-24 (claim-aware gate): the emission rule no longer counts
channels interchangeably — consensus is the only identity evidence,
field channels (temporal/stratigraphic/geographic) can only veto, and a
second model naming a congener is a contradiction. The mis-association
scenarios that auto-accepted under the old rule are pinned below.
"""

from __future__ import annotations

import json
import math

import pytest

from rlpe.verify import (
    AUTO_ACCEPT,
    CONFIRMED,
    CONTRADICTED,
    QUARANTINE,
    TABLE_ROW,
    UNKNOWN,
    check_authority,
    check_consensus,
    check_geographic,
    check_readback,
    check_review_denylist,
    check_stratigraphic,
    check_temporal,
    decide,
    summarize,
    taxon_parts,
    verify_row,
    verify_rows,
)

_ROW_LEVEL_KEYS = ("species", "panel_id", "figure_id", "paper_id", "panel_path")


def _row(**md_overrides):
    md = {
        "association_method": "caption_order_positional",
    }
    row_kwargs = {}
    for key in _ROW_LEVEL_KEYS:
        if key in md_overrides:
            row_kwargs[key] = md_overrides.pop(key)
    md.update(md_overrides)
    return {
        "paper_id": row_kwargs.get("paper_id", "p1"),
        "figure_id": row_kwargs.get("figure_id", "od_plate_p1_p013_pl01"),
        "panel_id": row_kwargs.get("panel_id", "3"),
        "species": row_kwargs.get("species", "Genus species"),
        "panel_path": row_kwargs.get("panel_path"),
        "metadata": md,
    }


class TestReadbackChannel:
    def test_positive_confirmation(self):
        v = check_readback(_row(association_method="printed_number_ocr_readback"))
        assert v.state == CONFIRMED

    def test_mismatch_contradicts(self):
        v = check_readback(
            _row(
                association_method="printed_number_ocr",
                review_reasons=["panel_label_mismatch"],
                needs_review=True,
            )
        )
        assert v.state == CONTRADICTED

    def test_readback_swap_contradicts(self):
        # Round-8 P1-4 regression: the producer stamps the swap in
        # association_method (pipeline.py:8522) — the reader must
        # accept BOTH that and the legacy review_reasons form.
        v = check_readback(_row(association_method="readback_swap"))
        assert v.state == CONTRADICTED
        v2 = check_readback(
            _row(association_method="printed_number_ocr", review_reasons=["readback_swap"])
        )
        assert v2.state == CONTRADICTED

    def test_non_micrograph_contradicts(self):
        v = check_readback(_row(review_reasons=["non_micrograph_crop_readback"]))
        assert v.state == CONTRADICTED

    def test_no_evidence_unknown(self):
        assert check_readback(_row()).state == UNKNOWN


class TestAuthorityChannel:
    """Real serialized shapes: TaxonomyMatch.to_dict() → name/rank/source."""

    def _pbdb(self, **payload):
        return _row(paleodb=payload)

    def test_species_match_confirms(self):
        v = check_authority(
            self._pbdb(
                taxonomy={"name": "Genus species", "rank": "species", "source": "paleodb"},
                occurrences=[],
                occurrence_count=0,
                looked_up=True,
            )
        )
        assert v.state == CONFIRMED

    def test_species_prefix_requires_species_rank(self):
        # Round-8 P1-2c: a genus-rank name prefixing the row species
        # must NOT hard-confirm.
        v = check_authority(
            self._pbdb(
                taxonomy={"name": "Genus", "rank": "species", "source": "paleodb"}, looked_up=True
            )
        )
        assert v.state == CONFIRMED
        v2 = check_authority(
            self._pbdb(
                taxonomy={"name": "Collosphaera", "rank": "genus", "source": "paleodb"},
                looked_up=True,
            )
        )
        assert v2.state == UNKNOWN

    def test_unreachable_is_unknown_and_fail_closed(self):
        v = check_authority(self._pbdb(error="HTTPError: 503", looked_up=False))
        assert v.state == UNKNOWN
        assert v.evidence.get("fail_closed") is True

    def test_not_run_is_unknown(self):
        assert check_authority(_row()).state == UNKNOWN

    def test_genus_fallback_plus_unattested_epithet_contradicts(self):
        # source="genus_fallback" (paleodb.py:489) + the pipeline's
        # review_reasons stamp (pipeline.py:10916).
        v = check_authority(
            _row(
                paleodb={
                    "taxonomy": {"name": "Genus", "rank": "genus", "source": "genus_fallback"},
                    "looked_up": True,
                },
                review_reasons=["epithet_not_in_text"],
            )
        )
        assert v.state == CONTRADICTED

    def test_genus_fallback_without_epithet_flag_unknown(self):
        v = check_authority(
            _row(
                paleodb={
                    "taxonomy": {"name": "Genus", "rank": "genus", "source": "genus_fallback"},
                    "looked_up": True,
                },
            )
        )
        assert v.state == UNKNOWN

    def test_species_absent_from_pbdb_is_unknown_not_contradiction(self):
        # Endemic Tethyan taxa are routinely absent from PBDB; absence
        # alone must NOT quarantine the row.
        v = check_authority(self._pbdb(taxonomy=None, looked_up=True))
        assert v.state == UNKNOWN


class TestTemporalChannel:
    def test_overlap_confirms(self):
        row = _row(
            paleodb={"occurrences": [{"max_ma": 205.0, "min_ma": 195.0}]},
            geology_summary={"ma_top": 201.4, "ma_base": 174.7},
        )
        assert check_temporal(row).state == CONFIRMED

    def test_disjoint_contradicts(self):
        row = _row(
            paleodb={"occurrences": [{"max_ma": 5.3, "min_ma": 2.5}]},
            geology_summary={"ma_top": 201.4, "ma_base": 174.7},
        )
        v = check_temporal(row)
        assert v.state == CONTRADICTED

    def test_disjoint_open_nomenclature_downgrades(self):
        row = _row(
            species="Genus sp.",
            paleodb={"occurrences": [{"max_ma": 5.3, "min_ma": 2.5}]},
            geology_summary={"ma_top": 201.4, "ma_base": 174.7},
        )
        assert check_temporal(row).state == UNKNOWN

    def test_missing_either_side_unknown(self):
        assert check_temporal(_row()).state == UNKNOWN

    def test_non_numeric_ma_is_unknown_not_crash(self):
        # Round-8 regression (empty max() ValueError on string Ma).
        row = _row(
            paleodb={"occurrences": [{"max_ma": "abc", "min_ma": 5.0}]},
            geology_summary={"ma_top": 10.0, "ma_base": 5.0},
        )
        assert check_temporal(row).state == UNKNOWN

    def test_bool_ma_ignored(self):
        # Round-8 regression: bool is an int subclass — max_ma: True
        # counted as 1.0 Ma.
        row = _row(
            paleodb={"occurrences": [{"max_ma": True, "min_ma": False}]},
            geology_summary={"ma_top": 10.0, "ma_base": 5.0},
        )
        assert check_temporal(row).state == UNKNOWN


class TestStratigraphicChannel:
    """Real shape: GBDBFormationInfo.early_intervals (interval names)
    classified to Ma through the ICS table (round-8 P1-3)."""

    def test_formation_overlap_confirms(self):
        row = _row(
            gbdb={"formation": {"name": "Bancheng", "early_intervals": ["Changhsingian"]}},
            geology_summary={"ma_top": 253.0, "ma_base": 252.5},
        )
        v = check_stratigraphic(row)
        assert v.state == CONFIRMED, v.reason

    def test_formation_outside_contradicts(self):
        row = _row(
            gbdb={"formation": {"name": "Bancheng", "early_intervals": ["Changhsingian"]}},
            geology_summary={"ma_top": 100.0, "ma_base": 95.0},
        )
        assert check_stratigraphic(row).state == CONTRADICTED

    def test_no_formation_lookup_unknown(self):
        assert check_stratigraphic(_row()).state == UNKNOWN

    def test_unclassifiable_intervals_unknown(self):
        row = _row(
            gbdb={"formation": {"name": "X", "early_intervals": ["???"]}},
            geology_summary={"ma_top": 100.0, "ma_base": 95.0},
        )
        assert check_stratigraphic(row).state == UNKNOWN


class TestGeographicChannel:
    def test_country_bbox_inside_confirms(self):
        row = _row(
            geology_summary={"modern_latitude": 36.0, "modern_longitude": 138.0, "country": "Japan"}
        )
        assert check_geographic(row).state == CONFIRMED

    def test_country_bbox_gross_outside_contradicts(self):
        row = _row(
            geology_summary={
                "modern_latitude": -40.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            }
        )
        assert check_geographic(row).state == CONTRADICTED

    def test_out_of_physical_bounds_contradicts(self):
        row = _row(geology_summary={"modern_latitude": 123.0, "modern_longitude": 45.0})
        assert check_geographic(row).state == CONTRADICTED

    def test_no_coords_unknown(self):
        assert check_geographic(_row()).state == UNKNOWN

    def test_antimeridian_wraps(self):
        # Round-8 P2-4: Chukotka east of 180 is reported as lon -175;
        # Russia's bbox runs to 190 so lon+360 must be accepted.
        row = _row(
            geology_summary={
                "modern_latitude": 66.0,
                "modern_longitude": -175.0,
                "country": "Russia",
            }
        )
        assert check_geographic(row).state == CONFIRMED

    def test_falsy_zero_coords_from_links(self):
        # Round-8 P2-5: legit (0, 0) must not be skipped by `or`.
        from rlpe.verify import _row_coords_and_country

        pair, _ = _row_coords_and_country(
            _row(geology_links=[{"modern_latitude": 0.0, "modern_longitude": 0.0}])
        )
        assert pair == (0.0, 0.0)


class TestConsensusChannel:
    def test_agreement_confirms(self):
        row = _row(consensus={"models": ["A", "B"], "species": ["Genus species"]})
        assert check_consensus(row).state == CONFIRMED

    def test_second_model_empty_contradicts(self):
        row = _row(consensus={"models": ["A", "B"], "species": []})
        assert check_consensus(row).state == CONTRADICTED

    def test_provider_error_is_unknown_not_contradiction(self):
        # Round-8 P2-1: an outage writes species=[] + error; that must
        # be fail-closed unknown, never "extracted no species".
        row = _row(consensus={"models": ["A", "B"], "species": [], "error": "HTTPError 503"})
        v = check_consensus(row)
        assert v.state == UNKNOWN
        assert v.evidence.get("fail_closed") is True

    def test_different_species_contradicts(self):
        row = _row(consensus={"models": ["A", "B"], "species": ["Other minor"]})
        assert check_consensus(row).state == CONTRADICTED

    def test_same_genus_different_epithet_contradicts(self):
        # 2026-11-24: a second model naming a CONGENER used to score
        # unknown, so a figure-number mis-association inside a plate
        # (the commonest kind — neighbours on a plate are often
        # congeneric) ended in the same band as full agreement.
        row = _row(consensus={"models": ["A", "B"], "species": ["Genus alia"]})
        v = check_consensus(row)
        assert v.state == CONTRADICTED
        assert "same genus" in v.reason

    def test_genus_only_second_model_is_unknown(self):
        # "Genus sp." from the second model cannot confirm an epithet,
        # but it is not a contradiction either.
        row = _row(consensus={"models": ["A", "B"], "species": ["Genus sp."]})
        assert check_consensus(row).state == UNKNOWN

    def test_genus_level_row_confirms_on_genus_agreement(self):
        row = _row(species="Genus sp.", consensus={"models": ["A", "B"], "species": ["Genus alia"]})
        assert check_consensus(row).state == CONFIRMED

    def test_qualifiers_and_authors_are_ignored(self):
        row = _row(
            species="Canoptum cf. poissoni",
            consensus={
                "models": ["A", "B"],
                "species": ["Canoptum poissoni (Nakaseko & Nishimura, 1980)"],
            },
        )
        assert check_consensus(row).state == CONFIRMED

    def test_capitalised_epithet_is_not_read_as_an_author(self):
        # "Canoptum Poissoni" (OCR caps) must NOT degrade to genus-level:
        # that would make it agree with any congener the second model names.
        row = _row(
            species="Canoptum Poissoni",
            consensus={"models": ["A", "B"], "species": ["Canoptum urna"]},
        )
        assert check_consensus(row).state == CONTRADICTED

    def test_letter_designations_are_epithets(self):
        agree = _row(
            species="Albaillella sp. G",
            consensus={"models": ["A", "B"], "species": ["Albaillella sp. G"]},
        )
        differ = _row(
            species="Albaillella sp. G",
            consensus={"models": ["A", "B"], "species": ["Albaillella sp. B"]},
        )
        assert check_consensus(agree).state == CONFIRMED
        assert check_consensus(differ).state == CONTRADICTED

    def test_caption_dump_is_not_an_identification(self):
        # A second model that lists the whole caption must not confirm
        # the row "by inclusion".
        row = _row(
            consensus={
                "models": ["A", "B"],
                "species": ["Genus species", "Genus alia", "Genus tertia", "Other quart"],
            }
        )
        v = check_consensus(row)
        assert v.state == UNKNOWN
        assert "caption dump" in v.reason

    def test_low_second_model_confidence_is_unknown(self):
        row = _row(
            consensus={"models": ["A", "B"], "species": ["Genus species"], "confidence": 0.2}
        )
        assert check_consensus(row).state == UNKNOWN

    def test_no_sidecar_unknown(self):
        assert check_consensus(_row()).state == UNKNOWN


class TestTableCellConsensus:
    """Range-chart rows have no panel image: the second model reads the
    species' range off the chart image (run_consensus --select eligible)."""

    @staticmethod
    def _table_row(**cons):
        return _row(
            occurrence_source="range_chart",
            table_occ={"section": "S", "biozone": "Zone"},
            consensus={"models": ["A", "B"], "kind": "table_cell", **cons},
        )

    def test_present_confirms(self):
        v = check_consensus(self._table_row(present=True, zones=["Zone"]))
        assert v.state == CONFIRMED
        assert v.evidence.get("zones") == ["Zone"]

    def test_absent_contradicts(self):
        assert check_consensus(self._table_row(present=False)).state == CONTRADICTED

    def test_unreadable_unknown(self):
        assert check_consensus(self._table_row(present=None)).state == UNKNOWN

    def test_error_is_fail_closed_unknown(self):
        v = check_consensus(self._table_row(error="HTTPError 503"))
        assert v.state == UNKNOWN
        assert v.evidence.get("fail_closed") is True

    def test_panel_style_sidecar_does_not_confirm_a_table_row(self):
        row = _row(
            occurrence_source="range_chart",
            table_occ={"section": "S"},
            consensus={"models": ["A", "B"], "species": ["Genus species"]},
        )
        assert check_consensus(row).state == UNKNOWN


class TestTaxonParts:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("Canoptum poissoni", ("canoptum", "poissoni")),
            ("Canoptum cf. poissoni Nakaseko & Nishimura, 1980", ("canoptum", "poissoni")),
            ("Canoptum poissoni (Nakaseko & Nishimura, 1980)", ("canoptum", "poissoni")),
            ("Hegleria (?) sp.", ("hegleria", "")),
            ("Albaillella sp. G", ("albaillella", "g")),
            ("Canoptum Poissoni", ("canoptum", "poissoni")),
            ("Albaillella sp. Kozur & Mostler, 1981", ("albaillella", "")),
            ("", ("", "")),
            (None, ("", "")),
            ("12 fig", ("fig", "")),  # first alphabetic token is the genus
        ],
    )
    def test_parts(self, name, expected):
        assert taxon_parts(name) == expected


class TestReviewDenylistChannel:
    def test_epithet_not_in_text_quarantines_even_with_confirmations(self):
        # Round-8 P2-6: the strongest anti-hallucination stamp must
        # gate, regardless of readback/authority confirmations.
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "looked_up": True,
            },
            review_reasons=["epithet_not_in_text"],
        )
        _, verif = verify_rows([row], policy="strict")
        assert verif[0].emit_band == QUARANTINE
        assert "review_denylist" in verif[0].contradicted

    def test_non_paleontological_paper_denies(self):
        row = _row(review_reasons=["non_paleontological_paper"])
        assert check_review_denylist(row).state == CONTRADICTED

    def test_panels_missing_denies(self):
        row = _row(review_reasons=["panels_missing(3/7)"])
        assert check_review_denylist(row).state == CONTRADICTED

    def test_clean_row_unknown(self):
        assert check_review_denylist(_row()).state == UNKNOWN

    def test_denylist_always_runs_on_subset(self):
        # Even when a caller selects a channel subset, the denylist
        # must be appended automatically.
        row = _row(review_reasons=["non_paleontological_paper"])
        v = verify_row(row, channels=("readback",), policy="standard")
        assert v.emit_band == QUARANTINE


class TestEmissionPolicy:
    def test_standard_requires_identity_evidence(self):
        # 2026-11-24: readback + authority used to be enough ("any 2
        # confirmed"). Neither speaks to whether the PANEL depicts the
        # species, so a mis-associated row shipped.
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "looked_up": True,
            },
        )
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == QUARANTINE
        assert "missing:identity(consensus)" in verif[0].reasons
        row["metadata"]["consensus"] = {"models": ["A", "B"], "species": ["Genus species"]}
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == AUTO_ACCEPT

    def test_standard_accepts_consensus_plus_one_hard_channel(self):
        # a new species absent from PBDB (authority unknown) can still
        # pass on consensus + readback
        row = _row(
            association_method="printed_number_ocr_readback",
            consensus={"models": ["A", "B"], "species": ["Genus species"]},
        )
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == AUTO_ACCEPT

    def test_one_contradiction_quarantines_regardless(self):
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "looked_up": True,
            },
            consensus={"models": ["A", "B"], "species": ["Genus species"]},
            geology_summary={
                "modern_latitude": -40.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            },
        )
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == QUARANTINE
        assert "geographic" in verif[0].contradicted

    def test_field_channels_never_count_toward_acceptance(self):
        # temporal + stratigraphic + geographic all confirm (3 >= the
        # old "any 2" bar) and not one of them is about the species.
        row = _row(
            paleodb={
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "occurrences": [{"max_ma": 205.0, "min_ma": 195.0}],
                "looked_up": True,
            },
            geology_summary={
                "ma_top": 201.4,
                "ma_base": 174.7,
                "modern_latitude": 36.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            },
        )
        # add a GBDB formation overlap so stratigraphic confirms too
        row["metadata"]["gbdb"] = {"formation": {"name": "F", "early_intervals": ["Pliensbachian"]}}
        for policy in ("standard", "strict"):
            _, verif = verify_rows([row], policy=policy)
            assert verif[0].emit_band == QUARANTINE, policy
            assert {"temporal", "stratigraphic", "geographic"} <= set(verif[0].confirmed)
            assert "insufficient_confirmations:need_2_have_1" in verif[0].reasons
            assert "missing:identity(consensus)" in verif[0].reasons

    def test_min_confirmed_counts_identity_and_hard_only(self):
        row = _row(
            consensus={"models": ["A", "B"], "species": ["Genus species"]},
            paleodb={
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "occurrences": [{"max_ma": 205.0, "min_ma": 195.0}],
                "looked_up": True,
            },
            geology_summary={"ma_top": 201.4, "ma_base": 174.7},
        )
        _, verif = verify_rows([row], policy="standard", min_confirmed=3)
        # 3 channels confirm (consensus, authority, temporal) but only
        # two testify about the taxon
        assert verif[0].emit_band == QUARANTINE
        assert "insufficient_confirmations:need_3_have_2" in verif[0].reasons

    def test_strict_panel_row_requires_readback_and_authority(self):
        base = {
            "consensus": {"models": ["A", "B"], "species": ["Genus species"]},
            "paleodb": {
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "looked_up": True,
            },
        }
        _, verif = verify_rows([_row(**base)], policy="strict")  # positional fallback
        assert verif[0].emit_band == QUARANTINE
        assert "missing:strict:readback" in verif[0].reasons
        _, verif = verify_rows(
            [_row(association_method="printed_number_ocr_readback", **base)], policy="strict"
        )
        assert verif[0].emit_band == AUTO_ACCEPT

    def test_fail_closed_authority_outage_under_strict(self):
        # readback + consensus confirmed, authority unreachable (503):
        # strict needs all three legs -> quarantine.
        row = _row(
            association_method="printed_number_ocr_readback",
            consensus={"models": ["A", "B"], "species": ["Genus species"]},
            paleodb={"error": "HTTPError: 503", "looked_up": False},
            geology_summary={"modern_latitude": 36.0, "modern_longitude": 138.0},
        )
        _, verif = verify_rows([row], policy="strict")
        assert verif[0].emit_band == QUARANTINE
        assert "authority" not in verif[0].confirmed
        assert "missing:strict:authority" in verif[0].reasons
        # standard tolerates the outage: consensus + readback suffice
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == AUTO_ACCEPT

    def test_table_row_strict_needs_consensus_and_authority(self):
        # no printed label exists on a range-chart cell: readback is
        # structurally impossible, the cell confirmation carries it.
        base = {
            "occurrence_source": "range_chart",
            "table_occ": {"section": "S", "biozone": "Zone"},
            "consensus": {"models": ["A", "B"], "kind": "table_cell", "present": True},
        }
        _, verif = verify_rows([_row(**base)], policy="standard")
        assert verif[0].emit_band == QUARANTINE  # no hard channel
        assert "missing:hard(readback|authority)" in verif[0].reasons
        pbdb = {
            **base,
            "paleodb": {
                "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                "looked_up": True,
            },
        }
        _, verif = verify_rows([_row(**pbdb)], policy="strict")
        assert verif[0].row_kind == TABLE_ROW
        assert verif[0].emit_band == AUTO_ACCEPT
        _, verif = verify_rows([_row(**base)], policy="strict")
        assert "missing:strict:authority" in verif[0].reasons


def _misassociated_row(method="positional_fallback", pbdb=True, cons=None, country="Japan"):
    """A panel the extractor mis-assigned: the caption reads
    '1,2,4. Canoptum poissoni; 3,5. Canoptum urna' and panel 3 was
    given 'Canoptum poissoni'."""
    md = {
        "association_method": method,
        "geology_summary": {
            "ma_top": 234.0,
            "ma_base": 237.0,
            "modern_latitude": 34.5,
            "modern_longitude": 133.0,
            "country": country,
        },
    }
    if pbdb:
        md["paleodb"] = {
            "taxonomy": {"name": "Canoptum poissoni", "rank": "species", "source": "paleodb"},
            "occurrences": [{"max_ma": 237.0, "min_ma": 234.0}],
            "looked_up": True,
        }
    if cons is not None:
        md["consensus"] = {"models": ["model-a", "model-b"], "species": cons}
    return {
        "paper_id": "demo",
        "figure_id": "od_plate_demo_p10_pl1",
        "panel_id": "3",
        "species": "Canoptum poissoni",
        "metadata": md,
    }


class TestMisassociationScenarios:
    """The seven scenarios from the 2026-11-24 review probe. Before the
    claim-aware rule A, C and F auto-accepted under strict, and F was
    indistinguishable from full agreement (G)."""

    @pytest.mark.parametrize(
        ("title", "row"),
        [
            ("A", _misassociated_row()),
            ("B", _misassociated_row(pbdb=False)),
            ("C", _misassociated_row(method="printed_number_ocr_readback")),
            ("D", _misassociated_row(country="Italy")),
            ("E", _misassociated_row(cons=["Follicucullus scholasticus"])),
            ("F", _misassociated_row(cons=["Canoptum urna"])),
        ],
    )
    def test_wrong_species_never_auto_accepts(self, title, row):
        for policy in ("standard", "strict"):
            assert verify_row(row, policy=policy).emit_band == QUARANTINE, (title, policy)

    def test_agreement_is_the_only_way_in(self):
        ok = _misassociated_row(method="printed_number_ocr_readback", cons=["Canoptum poissoni"])
        assert verify_row(ok, policy="strict").emit_band == AUTO_ACCEPT
        # ...and a congener, not only another genus, closes it again
        bad = _misassociated_row(method="printed_number_ocr_readback", cons=["Canoptum urna"])
        v = verify_row(bad, policy="strict")
        assert v.emit_band == QUARANTINE
        assert "consensus" in v.contradicted

    def test_annotate_policy_never_bands(self):
        row = _row(association_method="printed_number_ocr_readback")
        stamped, _ = verify_rows([row], policy="annotate")
        assert stamped[0]["metadata"]["emit_band"] == "annotate_only"

    def test_invalid_policy_raises(self):
        # Round-8 P2-3: misspelled policy silently degraded to standard.
        with pytest.raises(ValueError, match="unknown policy"):
            decide(_mk_verif(), policy="Standard")

    def test_min_confirmed_below_one_raises(self):
        # Round-8 P2-2: min_confirmed=0 auto-accepts zero-evidence rows.
        with pytest.raises(ValueError, match="min_confirmed"):
            decide(_mk_verif(), min_confirmed=0)

    def test_invalid_policy_in_verify_rows_raises(self):
        with pytest.raises(ValueError):
            verify_rows([_row()], policy="annotat")


class TestSummarize:
    def test_channel_rates(self):
        rows = [
            _row(association_method="printed_number_ocr_readback"),
            _row(),
        ]
        _, verifs = verify_rows(rows, policy="annotate")
        s = summarize(verifs)
        assert s["n_rows"] == 2
        assert s["per_channel"]["readback"][CONFIRMED] == 0.5
        assert math.isclose(sum(s["per_channel"]["readback"].values()), 1.0)
        # 2026-11-24: claim-aware rates — the annotate baseline must show
        # how many rows could ever clear the identity requirement
        assert s["hard_confirmed_rate"] == 0.5
        assert s["identity_confirmed_rate"] == 0.0
        assert s["consensus_eligible_rate"] == 0.5
        assert s["row_kinds"] == {"panel": 2}

    def test_denylist_channel_in_summary(self):
        rows = [_row(review_reasons=["epithet_not_in_text"]), _row()]
        _, verifs = verify_rows(rows, policy="annotate")
        s = summarize(verifs)
        assert s["per_channel"]["review_denylist"][CONTRADICTED] == 0.5


class TestBatchFile:
    def test_matches_file_roundtrip(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        rows = [
            _row(
                association_method="printed_number_ocr_readback",
                paleodb={
                    "taxonomy": {"name": "Genus species", "rank": "species", "source": "paleodb"},
                    "looked_up": True,
                },
                consensus={"models": ["A", "B"], "species": ["Genus species"]},
            ),
            _row(association_method="printed_number_ocr_readback"),  # no identity evidence
            _row(),
        ]
        src.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        loaded = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()]
        stamped, verifs = verify_rows(loaded, policy="standard")
        assert stamped[0]["metadata"]["verification"]["emit_band"] == AUTO_ACCEPT
        assert stamped[1]["metadata"]["emit_band"] == QUARANTINE
        assert stamped[2]["metadata"]["emit_band"] == QUARANTINE
        # reasons survive the JSON roundtrip for the audit trail
        assert any(
            r.startswith("confirmed:") for r in stamped[0]["metadata"]["verification"]["reasons"]
        )
        assert any(
            r.startswith("insufficient_confirmations:")
            for r in stamped[1]["metadata"]["verification"]["reasons"]
        )


def _mk_verif():
    from rlpe.verify import RowVerification as RV

    return RV(paper_id="p", figure_id="f", panel_id="1")
