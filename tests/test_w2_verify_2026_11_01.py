"""W2 L1 verification layer (2026-11-01): channels, emission policy,
fail-closed semantics, quarantine separation."""

from __future__ import annotations

import json
import math

import pytest

from rlpe.verify import (
    AUTO_ACCEPT,
    CONFIRMED,
    CONTRADICTED,
    QUARANTINE,
    UNKNOWN,
    check_authority,
    check_consensus,
    check_geographic,
    check_readback,
    check_stratigraphic,
    check_temporal,
    decide,
    summarize,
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

    def test_non_micrograph_contradicts(self):
        v = check_readback(_row(review_reasons=["non_micrograph_crop_readback"]))
        assert v.state == CONTRADICTED

    def test_no_evidence_unknown(self):
        assert check_readback(_row()).state == UNKNOWN


class TestAuthorityChannel:
    def _pbdb(self, **payload):
        return _row(paleodb=payload)

    def test_accepted_species_match_confirms(self):
        v = check_authority(
            self._pbdb(
                taxonomy={"accepted_name": "Genus species", "accepted_rank": "species"},
                occurrences=[],
                occurrence_count=0,
                looked_up=True,
            )
        )
        assert v.state == CONFIRMED

    def test_unreachable_is_unknown_and_fail_closed(self):
        v = check_authority(
            self._pbdb(
                error="HTTPError: 503",
                looked_up=False,
            )
        )
        assert v.state == UNKNOWN
        assert v.evidence.get("fail_closed") is True

    def test_not_run_is_unknown(self):
        assert check_authority(_row()).state == UNKNOWN

    def test_genus_fallback_plus_unattested_epithet_contradicts(self):
        v = check_authority(
            self._pbdb(
                taxonomy={
                    "accepted_name": "Genus",
                    "taxon_rank": "genus",
                    "from_genus_fallback": True,
                },
                looked_up=True,
            )
        )
        assert v.state == CONTRADICTED

    def test_genus_fallback_with_attested_epithet_unknown(self):
        v = check_authority(
            _row(
                paleodb={
                    "taxonomy": {
                        "accepted_name": "Genus",
                        "taxon_rank": "genus",
                        "from_genus_fallback": True,
                    },
                    "looked_up": True,
                },
                epithet_supported_by_text=True,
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


class TestStratigraphicChannel:
    def test_formation_overlap_confirms(self):
        row = _row(
            gbdb={"formation": {"name": "Bancheng", "early_age": 33.9, "late_age": 23.03}},
            geology_summary={"ma_top": 30.0, "ma_base": 25.0},
        )
        assert check_stratigraphic(row).state == CONFIRMED

    def test_formation_outside_contradicts(self):
        row = _row(
            gbdb={"formation": {"name": "Bancheng", "early_age": 33.9, "late_age": 23.03}},
            geology_summary={"ma_top": 201.4, "ma_base": 180.0},
        )
        assert check_stratigraphic(row).state == CONTRADICTED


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


class TestConsensusChannel:
    def test_agreement_confirms(self):
        row = _row(consensus={"models": ["A", "B"], "species": ["Genus species"]})
        assert check_consensus(row).state == CONFIRMED

    def test_second_model_empty_contradicts(self):
        row = _row(consensus={"models": ["A", "B"], "species": []})
        assert check_consensus(row).state == CONTRADICTED

    def test_different_species_contradicts(self):
        row = _row(consensus={"models": ["A", "B"], "species": ["Other minor"]})
        assert check_consensus(row).state == CONTRADICTED

    def test_same_genus_unknown(self):
        row = _row(consensus={"models": ["A", "B"], "species": ["Genus alia"]})
        assert check_consensus(row).state == UNKNOWN

    def test_no_sidecar_unknown(self):
        assert check_consensus(_row()).state == UNKNOWN


class TestEmissionPolicy:
    def test_standard_two_confirmed_passes(self):
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={
                "taxonomy": {"accepted_name": "Genus species", "accepted_rank": "species"},
                "looked_up": True,
            },
        )
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == AUTO_ACCEPT

    def test_one_contradiction_quarantines_regardless(self):
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={
                "taxonomy": {"accepted_name": "Genus species", "accepted_rank": "species"},
                "looked_up": True,
            },
            geology_summary={
                "modern_latitude": -40.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            },
        )
        _, verif = verify_rows([row], policy="standard")
        assert verif[0].emit_band == QUARANTINE
        assert "geographic" in verif[0].contradicted

    def test_strict_requires_hard_channel(self):
        # two soft confirms (temporal+stratigraphic) without readback/authority
        row = _row(
            paleodb={"occurrences": [{"max_ma": 205.0, "min_ma": 195.0}]},
            geology_summary={
                "ma_top": 201.4,
                "ma_base": 174.7,
                "modern_latitude": 36.0,
                "modern_longitude": 138.0,
                "country": "Japan",
            },
        )
        # add a GBDB formation overlap so stratigraphic confirms too
        row["metadata"]["gbdb"] = {"formation": {"early_age": 210.0, "late_age": 190.0}}
        _, verif = verify_rows([row], policy="strict")
        assert verif[0].emit_band == QUARANTINE
        assert any(r == "strict_requires_hard_channel" for r in verif[0].reasons)

    def test_fail_closed_authority_outage_under_strict(self):
        # readback confirmed, authority unreachable (503), geographic
        # has no country to check -> 1 confirmed total: quarantine.
        # The authority outage alone must NOT lower the bar.
        row = _row(
            association_method="printed_number_ocr_readback",
            paleodb={"error": "HTTPError: 503", "looked_up": False},
            geology_summary={"modern_latitude": 36.0, "modern_longitude": 138.0},
        )
        _, verif = verify_rows([row], policy="strict")
        assert verif[0].emit_band == QUARANTINE  # only 1 confirmed < 2
        assert "authority" not in verif[0].confirmed

    def test_annotate_policy_never_bands(self):
        row = _row(association_method="printed_number_ocr_readback")
        stamped, _ = verify_rows([row], policy="annotate")
        assert stamped[0]["metadata"]["emit_band"] == "annotate_only"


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


class TestBatchFile:
    def test_matches_file_roundtrip(self, tmp_path):
        src = tmp_path / "matches.jsonl"
        rows = [
            _row(
                association_method="printed_number_ocr_readback",
                paleodb={
                    "taxonomy": {"accepted_name": "Genus species", "accepted_rank": "species"},
                    "looked_up": True,
                },
            ),
            _row(association_method="printed_number_ocr_readback"),  # 1 confirm only
            _row(),
        ]
        src.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        from rlpe.verify import verify_rows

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
