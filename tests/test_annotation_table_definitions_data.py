from __future__ import annotations

import json
import math
from pathlib import Path

from rlpe.annotation.models import AnnotationState
from rlpe.annotation.table_definitions import cell_bbox, match_table_rows
from rlpe.annotation.table_definitions_data import TABLE_DEFINITIONS

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "annotation_71_card_taxa.json"
PENDING_SOURCE_LABELS = {
    "Capnuchosphaera schenki Blome",
    "Corum fusiforme Tekin",
    "Fontinella n. sp. A",
    "Karnospongella aff. capricornis Bragin",
    "Palaeosaturnalis triassica (Kozur & Mostler)",
    "Praehexasaturnalis tenuispinous (Donofrio & Mo.)",
    "Praeoprotounuma antiqua Tekin",
    "Xiphosphaera? fistulata Carter",
}

VISUAL_ROW_IDENTITY_ANCHORS = (
    ("TABLE 1", 4, "Blechschmidtia raridenticulata (Kozur & Mock)", (0, 0.220328, 1, 0.234533)),
    ("TABLE 1", 4, "Capnuchosphaera tricornis De Wever", (0, 0.536301, 1, 0.550505)),
    ("TABLE 1", 4, "Palaeosaturnalis dotti (Blome)", (0, 0.894887, 1, 0.909091)),
    ("TABLE 1", 5, "Palaeosaturnalis rotundus (Blome)", (0, 0.232323, 1, 0.246528)),
    ("TABLE 1", 5, "Bulbocyrtium reticulatum Kozur & Mostler", (0, 0.557133, 1, 0.571338)),
    ("TABLE 1", 5, "Nabolella trispinosa Bragin", (0, 0.881944, 1, 0.896149)),
    ("TABLE 1", 6, "Pachus longinquus Blome", (0, 0.225694, 1, 0.24053)),
    ("TABLE 1", 6, "Spinopoulpus noricus Kozur & Mock", (0, 0.476957, 1, 0.491478)),
    ("TABLE 1", 6, "Xiphothecaella rugosa (Bragin)", (0, 0.667613, 1, 0.682133)),
    ("TABLE 2", 7, "Blechschmidtia raridenticulata (Kozur & Mock)", (0, 0.207229, 1, 0.222854)),
    ("TABLE 2", 7, "Catoma geometrica Blome", (0, 0.58065, 1, 0.596275)),
    ("TABLE 2", 7, "Palaeosaturnalis dotti (Blome)", (0, 0.907355, 1, 0.92298)),
    ("TABLE 2", 8, "Palaeosaturnalis rotundus (Blome)", (0, 0.256313, 1, 0.27178)),
    ("TABLE 2", 8, "Spongotortilispinus tortilis (Kozur & Mostler)", (0, 0.488952, 1, 0.504419)),
    ("TABLE 2", 8, "Hetalum parvum (Tekin)", (0, 0.907513, 1, 0.92298)),
    ("TABLE 2", 9, "Karnospongella aff. capricornis Bragin", (0, 0.208649, 1, 0.224116)),
    ("TABLE 2", 9, "Pseudosaturniforma carnica Kozur & Mostler", (0, 0.423295, 1, 0.438447)),
    ("TABLE 2", 9, "Xiphothecaella rugosa (Bragin)", (0, 0.729798, 1, 0.745107)),
    ("TABLE 3", 10, "Blechschmidtia raridenticulata (Kozur & Mock)", (0, 0.253914, 1, 0.267929)),
    ("TABLE 3", 10, "Catoma geometrica Blome", (0, 0.602525, 1, 0.616414)),
    ("TABLE 3", 10, "Palaeosaturnalis triassica (Kozur & Mostler)", (0, 0.924558, 1, 0.938447)),
    (
        "TABLE 3",
        11,
        "Praehexasaturnalis tenuispinosus (Donofrio & Mostler)",
        (0, 0.241793, 1, 0.255934),
    ),
    ("TABLE 3", 11, "Bulbocyrtium reticulatum Kozur & Mostler", (0, 0.625473, 1, 0.639678)),
    ("TABLE 3", 11, "Pachus longinquus Blome", (0, 0.924085, 1, 0.938289)),
    ("TABLE 4", 18, "Quadrisaturnalis quadrata Yeh", (0.081503, 0.169343, 0.889542, 0.186237)),
    ("TABLE 4", 18, "Sarla transita (Kozur & Mock)", (0.081503, 0.61096, 0.889542, 0.627841)),
    ("TABLE 4", 18, "Pseudosaturniforma minuta (Blome)", (0.081503, 0.92346, 0.889542, 0.938763)),
    ("TABLE 4", 19, "Trialatus pristinus Sugiyama", (0.088856, 0.14, 0.940196, 0.15625)),
    ("TABLE 4", 19, "Sarla plena Blome", (0.088856, 0.451705, 0.940196, 0.467955)),
    ("TABLE 4", 19, "Corum speciosum Blome", (0.088856, 0.877677, 0.940196, 0.893939)),
    ("TABLE 4", 20, "Veghia sulovensis Kozur & Mock", (0.095392, 0.19649, 0.874837, 0.211338)),
    ("TABLE 4", 20, "Icrioma praecipua Blome", (0.095392, 0.495732, 0.874837, 0.511843)),
    ("TABLE 4", 20, "Xiphosphaera? fistulata Carter", (0.095392, 0.721275, 0.874837, 0.735)),
)


def _fixture_cards() -> list[dict[str, str]]:
    payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return payload["cards"]


def _assert_legal_bbox(bbox: tuple[float, float, float, float]) -> None:
    x0, y0, x1, y1 = bbox
    assert all(math.isfinite(value) for value in bbox)
    assert 0.0 <= x0 < x1 <= 1.0
    assert 0.0 <= y0 < y1 <= 1.0


def test_card_taxa_fixture_has_71_cards_and_70_unique_source_labels():
    cards = _fixture_cards()
    taxa = [card["taxon"] for card in cards]
    source_labels = [card["table_source_label"] for card in cards]

    assert len(cards) == 71
    assert len(set(taxa)) == 70
    assert len(set(source_labels)) == 70
    assert taxa.count("Deflandrecyrtium burnabyense") == 2
    assert source_labels.count("Deflandrecyrtium burnabyense Carter n.sp.") == 2
    assert taxa.count("Praehexasaturnalis tenuispinosus") == 1


def test_table_definitions_cover_all_four_tables():
    assert tuple(table.table_id for table in TABLE_DEFINITIONS) == (
        "TABLE 1",
        "TABLE 2",
        "TABLE 3",
        "TABLE 4",
    )


def test_table_pages_match_pdf():
    assert TABLE_DEFINITIONS[0].pages == (4, 5, 6)
    assert TABLE_DEFINITIONS[1].pages == (7, 8, 9)
    assert TABLE_DEFINITIONS[2].pages == (10, 11)
    assert TABLE_DEFINITIONS[3].pages == (18, 19, 20)


def test_fixture_source_labels_are_covered_by_table_definitions():
    source_labels = {row.source_label for table in TABLE_DEFINITIONS for row in table.rows}
    fixture_labels = {card["table_source_label"] for card in _fixture_cards()}

    assert len(source_labels) == 82
    assert len(fixture_labels) == 70
    assert fixture_labels <= source_labels


def test_visually_transcribed_row_counts():
    assert tuple(len(table.rows) for table in TABLE_DEFINITIONS) == (64, 66, 52, 68)


def test_table_4_column_labels_match_pdf():
    assert tuple(column.label for column in TABLE_DEFINITIONS[3].columns) == (
        "1",
        "2a",
        "2b",
        "2c",
        "3",
        "4",
        "5",
        "6",
        "7",
    )


def test_columns_are_unique_keyed_ordered_and_contiguous_on_every_page():
    for table in TABLE_DEFINITIONS:
        keys = [column.key for column in table.columns]
        assert len(keys) == len(set(keys)), table.table_id
        for page_no in table.pages:
            x0s = [column.bboxes[page_no][0] for column in table.columns]
            assert x0s == sorted(x0s), (table.table_id, page_no, x0s)
            for previous, current in zip(table.columns, table.columns[1:]):
                assert previous.bboxes[page_no][2] == current.bboxes[page_no][0], (
                    table.table_id,
                    page_no,
                    previous.key,
                    current.key,
                    previous.bboxes[page_no],
                    current.bboxes[page_no],
                )


def test_table_3_duplicate_columns_match_pdf_order_and_page_bboxes():
    columns = TABLE_DEFINITIONS[2].columns

    assert tuple(column.label for column in columns) == (
        "87 BI 4C",
        "87 JED 8",
        "87 JED 9",
        "87 KT-A19",
        "87 KT-A19A",
        "87 SHU 6",
        "87 SHU 5",
        "87 SKU-A 8C",
        "86 SKU-A 10",
        "87 SHU 6",
        "CAASP-84-20/15",
        "CAA-SP-84-20/17",
        "87 KT-A27",
        "87 HUX-B9",
        "87 SHU 8",
        "87 SHU 5",
        "87 CRE 4",
        "86-CAA-(EC)-LST-1",
    )
    assert len({columns[index].key for index in (5, 6, 9, 15)}) == 4
    assert columns[5].bboxes == {
        10: (0.548039, 0.0, 0.572876, 1.0),
        11: (0.577451, 0.0, 0.602288, 1.0),
    }
    assert columns[6].bboxes == {
        10: (0.572876, 0.0, 0.597712, 1.0),
        11: (0.602288, 0.0, 0.627778, 1.0),
    }
    assert columns[9].bboxes == {
        10: (0.647059, 0.0, 0.671569, 1.0),
        11: (0.678105, 0.0, 0.702941, 1.0),
    }
    assert columns[15].bboxes == {
        10: (0.797059, 0.0, 0.821895, 1.0),
        11: (0.830392, 0.0, 0.855882, 1.0),
    }


def test_all_row_and_column_bboxes_are_legal_and_page_specific():
    for table in TABLE_DEFINITIONS:
        assert table.columns
        assert table.rows
        for column in table.columns:
            assert set(column.bboxes) == set(table.pages)
            for bbox in column.bboxes.values():
                _assert_legal_bbox(bbox)
        for row in table.rows:
            assert row.page_no in table.pages
            _assert_legal_bbox(row.bbox)
            for column in table.columns:
                _assert_legal_bbox(cell_bbox(table, row, column))


def test_same_page_rows_are_ordered_and_non_overlapping():
    for table in TABLE_DEFINITIONS:
        for page_no in table.pages:
            rows = [row for row in table.rows if row.page_no == page_no]
            for previous, current in zip(rows, rows[1:]):
                assert previous.bbox[3] <= current.bbox[1], (
                    table.table_id,
                    page_no,
                    previous.source_label,
                    current.source_label,
                    previous.bbox,
                    current.bbox,
                )


def test_table_3_page_10_justium_and_kahlerosphaera_rows_are_ordered():
    rows = [
        row
        for row in TABLE_DEFINITIONS[2].rows
        if row.page_no == 10
        and row.source_label.startswith(
            ("Justium novum", "Kahlerosphaera kemerensis", "Kahlerosphaera norica")
        )
    ]

    assert [row.source_label for row in rows] == [
        "Justium novum Blome",
        "Kahlerosphaera kemerensis adentata Tekin",
        "Kahlerosphaera norica Kozur & Mock",
    ]
    assert [row.bbox for row in rows] == [
        (0, 0.729324, 1, 0.743213),
        (0, 0.743213, 1, 0.75726),
        (0, 0.75726, 1, 0.771149),
    ]
    assert rows[0].bbox[3] == rows[1].bbox[1]
    assert rows[1].bbox[3] == rows[2].bbox[1]


def test_near_name_source_labels_are_preserved_and_pending():
    rows_by_label = {
        row.source_label: row
        for table in TABLE_DEFINITIONS
        for row in table.rows
        if row.source_label in PENDING_SOURCE_LABELS
    }

    assert set(rows_by_label) == PENDING_SOURCE_LABELS
    assert all(row.match_key is None for row in rows_by_label.values())


def test_near_name_source_labels_do_not_auto_match_fixture_cards():
    pending_rows = [
        (table, row)
        for table in TABLE_DEFINITIONS
        for row in table.rows
        if row.source_label in PENDING_SOURCE_LABELS
    ]
    state = AnnotationState(
        document_id="fixture",
        revision=1,
        specimen_cards={
            f"pending-{index}": {"taxon_verbatim": row.source_label}
            for index, (_, row) in enumerate(pending_rows)
        },
    )

    for table, row in pending_rows:
        assert row.source_label not in match_table_rows(table, state)


def test_praehexasaturnalis_match_key_policy():
    expected = {
        "TABLE 1": ("Praehexasaturnalis tenuispinous (Donofrio & Mo.)", None),
        "TABLE 2": (
            "Praehexasaturnalis tenuispinosus (Donofrio & Mostler)",
            "Praehexasaturnalis tenuispinosus",
        ),
        "TABLE 3": (
            "Praehexasaturnalis tenuispinosus (Donofrio & Mostler)",
            "Praehexasaturnalis tenuispinosus",
        ),
        "TABLE 4": (
            "Praehexasaturnalis tenuispinosus (Donofrio & Mostler)",
            "Praehexasaturnalis tenuispinosus",
        ),
    }
    for table in TABLE_DEFINITIONS:
        row = next(row for row in table.rows if row.source_label.startswith("Praehexasaturnalis"))
        assert (row.source_label, row.match_key) == expected[table.table_id]

    taxa = [card["taxon"] for card in _fixture_cards()]
    assert taxa.count("Praehexasaturnalis tenuispinosus") == 1
    state = AnnotationState(
        document_id="fixture",
        revision=1,
        specimen_cards={"fixture": {"taxon_verbatim": "Praehexasaturnalis tenuispinosus"}},
    )
    assert expected["TABLE 1"][0] not in match_table_rows(TABLE_DEFINITIONS[0], state)
    for table in TABLE_DEFINITIONS[1:]:
        assert match_table_rows(table, state) == {expected[table.table_id][0]: ["fixture"]}


def test_palaeosaturnalis_match_key_policy():
    expected = {
        ("TABLE 1", 5): ("Palaeosaturnalis triassica (Kozur & Mostler)", None),
        ("TABLE 2", 8): (
            "Palaeosaturnalis triassicus Kozur & Mostler",
            "Palaeosaturnalis triassicus",
        ),
        ("TABLE 3", 10): ("Palaeosaturnalis triassica (Kozur & Mostler)", None),
        ("TABLE 4", 18): (
            "Palaeosaturnalis triassicus (Kozur & Mostler)",
            "Palaeosaturnalis triassicus",
        ),
    }
    rows = [
        (table, row)
        for table in TABLE_DEFINITIONS
        for row in table.rows
        if row.source_label.startswith("Palaeosaturnalis triass")
    ]
    assert len(rows) == 4
    for table, row in rows:
        assert (row.source_label, row.match_key) == expected[(table.table_id, row.page_no)]

    state = AnnotationState(
        document_id="fixture",
        revision=1,
        specimen_cards={"fixture": {"taxon_verbatim": "Palaeosaturnalis triassicus"}},
    )
    for table in TABLE_DEFINITIONS:
        matches = match_table_rows(table, state)
        for row in table.rows:
            if row.source_label.startswith("Palaeosaturnalis triass"):
                assert (row.source_label in matches) is (row.match_key is not None)


def test_visual_row_identity_regression():
    assert len(VISUAL_ROW_IDENTITY_ANCHORS) == 33
    actual = {
        (table.table_id, row.page_no, row.source_label, row.bbox)
        for table in TABLE_DEFINITIONS
        for row in table.rows
    }

    for anchor in VISUAL_ROW_IDENTITY_ANCHORS:
        assert anchor in actual, anchor


def test_exact_source_label_has_explicit_match_key():
    row = next(
        row
        for table in TABLE_DEFINITIONS
        for row in table.rows
        if row.source_label == "Capnuchosphaera colemani Blome"
    )

    assert row.match_key == "Capnuchosphaera colemani"


def test_source_labels_are_unique_within_each_table():
    for table in TABLE_DEFINITIONS:
        labels = [row.source_label for row in table.rows]
        assert len(labels) == len(set(labels))
