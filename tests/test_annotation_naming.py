import pytest

from rlpe.annotation.models import AnnotationState
from rlpe.annotation.naming import (
    _numeric_bbox,
    card_taxon_parts,
    image_filename_map,
    plan_specimen_images,
    plate_segment,
    sanitize_author_year,
)


def make_state(cards, regions=None):
    return AnnotationState(
        document_id="doc1",
        revision=2,
        specimen_cards=cards,
        regions=regions or {},
    )


def region(page_id="p1", bbox=None):
    return {
        "page_id": page_id,
        "normalized_bbox": bbox or [0.1, 0.1, 0.2, 0.2],
        "pdf_bbox": [10, 10, 20, 20],
    }


@pytest.mark.parametrize(
    ("label", "expected_part", "expected_missing"),
    [
        ("Plate 1", "plate1", False),
        ("Figure 4", "fig4", False),
        ("12", "plate12", False),
        ("fig. 4B", "fig4b", False),
        ("fig. A", "plate", True),
        ("", "plate", True),
    ],
)
def test_plate_segment_preserves_kind_and_digits(label, expected_part, expected_missing):
    assert plate_segment(label) == (expected_part, expected_missing)


def test_full_filename_uses_taxon_author_plate_and_sequence():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "family": "F",
                "genus": "Pylostephanidium",
                "species": "longispinosum",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {"r1": region()},
    )

    plans = plan_specimen_images(state, author_year="Carter&Orchard2013")

    assert len(plans) == 1
    plan = plans[0]
    assert plan.filename == "Pylostephanidium_longispinosum_Carter&Orchard2013_plate1_01.png"
    assert plan.status == "exported"
    assert plan.warnings == ()
    assert plan.sequence_auto is False


def test_missing_taxon_and_plate_use_placeholders():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "",
                "species": "",
                "figure_label": "fig. A",
                "specimen_number": "2",
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Carter&Orchard2013")[0]

    assert plan.filename == "indet_sp_Carter&Orchard2013_plate_02.png"
    assert {"missing_genus", "missing_species", "plate_missing"} <= set(plan.warnings)


def test_auto_sequence_continues_max_in_same_plate_group():
    base = {"page_id": "p1", "genus": "Genus", "species": "one", "figure_label": "Plate 1"}
    state = make_state(
        {
            "s1": {**base, "region_id": "r1", "specimen_number": "3"},
            "s2": {**base, "region_id": "r2", "specimen_number": ""},
            "s3": {**base, "region_id": "r3", "specimen_number": ""},
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
            "r3": region(bbox=[0.5, 0.1, 0.6, 0.2]),
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")

    assert [plan.sequence for plan in plans] == ["03", "04", "05"]
    assert [plan.sequence_auto for plan in plans] == [False, True, True]
    assert "auto_sequence" in plans[1].warnings


def test_duplicate_filenames_get_suffix():
    base = {
        "page_id": "p1",
        "genus": "Genus",
        "species": "one",
        "figure_label": "Plate 1",
        "specimen_number": "1",
    }
    state = make_state(
        {
            "s1": {**base, "region_id": "r1"},
            "s2": {**base, "region_id": "r2"},
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")

    assert [plan.filename for plan in plans] == [
        "Genus_one_Author2020_plate1_01.png",
        "Genus_one_Author2020_plate1_01-2.png",
    ]
    assert "duplicate_suffix" in plans[1].warnings


def test_duplicate_filenames_are_unique_case_insensitively():
    base = {
        "page_id": "p1",
        "species": "one",
        "figure_label": "Plate 1",
        "specimen_number": "1",
    }
    state = make_state(
        {
            "s1": {**base, "genus": "Genus", "region_id": "r1"},
            "s2": {**base, "genus": "genus", "region_id": "r2"},
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")
    filenames = [plan.filename for plan in plans]

    assert filenames == [
        "Genus_one_Author2020_plate1_01.png",
        "genus_one_Author2020_plate1_01-2.png",
    ]
    assert len({name.casefold() for name in filenames}) == 2
    assert "duplicate_suffix" in plans[1].warnings


def test_long_filenames_are_bounded_to_windows_utf16_limit():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "G" * 300,
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.filename is not None
    assert plan.filename.endswith(".png")
    assert len(plan.filename.encode("utf-16-le")) // 2 <= 255
    assert "filename_truncated" in plan.warnings
    assert plan_specimen_images(state, author_year="Author2020")[0].filename == plan.filename


def test_missing_region_is_skipped():
    state = make_state({"s1": {"page_id": "p1", "region_id": "missing", "genus": "Genus"}})

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.status == "skipped"
    assert plan.filename is None
    assert "missing_region" in plan.warnings


def test_invalid_bbox_is_skipped():
    state = make_state(
        {"s1": {"page_id": "p1", "region_id": "r1", "genus": "Genus"}},
        {"r1": {"page_id": "p1", "normalized_bbox": [0.5, 0.5, 0.1, 0.1]}},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.status == "skipped"
    assert plan.filename is None
    assert "invalid_bbox" in plan.warnings


def test_author_falls_back_to_source_paper_then_unknown():
    card = {
        "page_id": "p1",
        "region_id": "r1",
        "genus": "Genus",
        "species": "one",
        "figure_label": "Plate 1",
        "specimen_number": "1",
    }
    state = make_state({"s1": card}, {"r1": region()})

    from_stem = plan_specimen_images(state, source_paper="Carter & Orchard 2013")[0]
    assert from_stem.author_year == "Carter&Orchard2013"
    assert from_stem.filename == "Genus_one_Carter&Orchard2013_plate1_01.png"
    assert "author_year_fallback" in from_stem.warnings

    unknown = plan_specimen_images(state)[0]
    assert unknown.author_year == "unknown"
    assert unknown.filename == "Genus_one_unknown_plate1_01.png"


def test_legacy_taxon_token_fallback_skips_qualifiers():
    _, genus, species = card_taxon_parts({"taxon_normalized": "Genus cf. species"})

    assert (genus, species) == ("Genus", "species")


def test_sanitize_author_year_removes_spaces_and_illegal_chars():
    assert sanitize_author_year(" Carter & Orchard 2013: ") == "Carter&Orchard2013"
    assert sanitize_author_year("") == ""


def test_image_filename_map_keys_by_specimen_id():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            },
            "s2": {
                "page_id": "p1",
                "region_id": "r2",
                "genus": "Genus",
                "species": "two",
                "figure_label": "Plate 1",
                "specimen_number": "2",
            },
        },
        {
            "r1": region(bbox=[0.1, 0.1, 0.2, 0.2]),
            "r2": region(bbox=[0.3, 0.1, 0.4, 0.2]),
        },
    )

    assert image_filename_map(state, author_year="Author2020") == {
        "s1": "Genus_one_Author2020_plate1_01.png",
        "s2": "Genus_two_Author2020_plate1_02.png",
    }


def test_malformed_normalized_bbox_with_valid_pdf_bbox_does_not_crash():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {
            "r1": {
                "page_id": "p1",
                "normalized_bbox": [0.1, 0.1, None, 0.2],
                "pdf_bbox": [10, 10, 20, 20],
            }
        },
    )

    plans = plan_specimen_images(state, author_year="Author2020")

    assert len(plans) == 1
    plan = plans[0]
    assert plan.status == "exported"
    assert plan.filename == "Genus_one_Author2020_plate1_01.png"
    assert image_filename_map(state, author_year="Author2020") == {
        "s1": "Genus_one_Author2020_plate1_01.png"
    }


def test_skipped_specimen_does_not_consume_auto_sequence_or_sort_first():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "missing",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "",
            },
            "s2": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "",
            },
        },
        {"r1": region(bbox=[0.1, 0.1, 0.2, 0.2])},
    )

    plans = plan_specimen_images(state, author_year="Author2020")
    by_id = {plan.specimen_id: plan for plan in plans}

    assert plans[0].specimen_id == "s2"
    assert by_id["s2"].status == "exported"
    assert by_id["s2"].sequence == "01"
    assert by_id["s2"].filename == "Genus_one_Author2020_plate1_01.png"
    assert by_id["s1"].status == "skipped"
    assert by_id["s1"].filename is None
    assert by_id["s1"].sequence is None


def test_plate_segment_rejects_unbounded_digit_string():
    assert plate_segment("Plate " + "9" * 5000) == ("plate", True)


def test_unbounded_page_id_falls_back_to_region_page():
    state = make_state(
        {
            "s1": {
                "page_id": "p" + "9" * 5000,
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.page_no == 1
    assert plan.status == "exported"
    assert plan.filename == "Genus_one_Author2020_plate1_01.png"


def test_unbounded_page_id_is_skipped_without_valid_fallback():
    huge_page_id = "p" + "9" * 5000
    state = make_state(
        {
            "s1": {
                "page_id": huge_page_id,
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {"r1": region(page_id=huge_page_id)},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.page_no is None
    assert plan.status == "skipped"
    assert plan.filename is None
    assert "invalid_bbox" in plan.warnings


def test_unbounded_specimen_number_uses_auto_sequence():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "9" * 5000,
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.sequence == "01"
    assert plan.sequence_auto is True
    assert "auto_sequence" in plan.warnings
    assert plan.filename == "Genus_one_Author2020_plate1_01.png"


def test_unicode_digit_specimen_number_is_preserved_as_text():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "²",
            }
        },
        {"r1": region()},
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.sequence == "²"
    assert plan.sequence_auto is False
    assert "auto_sequence" not in plan.warnings
    assert plan.filename == "Genus_one_Author2020_plate1_².png"


@pytest.mark.parametrize(
    "bbox",
    [
        [0.1, 0.1, 10**400, 0.2],
        [0.1, 0.1, float("inf"), 0.2],
        [0.1, 0.1, float("nan"), 0.2],
    ],
)
def test_numeric_bbox_rejects_huge_or_non_finite_values(bbox):
    assert _numeric_bbox(bbox) is None


def test_huge_normalized_bbox_with_valid_pdf_bbox_does_not_crash():
    state = make_state(
        {
            "s1": {
                "page_id": "p1",
                "region_id": "r1",
                "genus": "Genus",
                "species": "one",
                "figure_label": "Plate 1",
                "specimen_number": "1",
            }
        },
        {
            "r1": {
                "page_id": "p1",
                "normalized_bbox": [0.1, 0.1, 10**400, 0.2],
                "pdf_bbox": [10, 10, 20, 20],
            }
        },
    )

    plan = plan_specimen_images(state, author_year="Author2020")[0]

    assert plan.status == "exported"
    assert plan.filename == "Genus_one_Author2020_plate1_01.png"
