"""Behavioural coverage for the OpenDataLoader JSON metadata scraper.

``_extract_paper_metadata_from_json`` was the largest uncovered function
in the OpenDataLoader package (141 statements). It is the metadata path
for every paper that is parsed by OpenDataLoader instead of GROBID, so its
title/author resolution, DOI scan, abstract boundary, keyword split and
journal/volume parsing all run in production without a test.
"""

from __future__ import annotations

from rlpe._opendataloader.metadata import (
    _extract_paper_metadata_from_json,
    _paragraphs_in_order,
    _parse_od_authors,
    _split_authors,
)


def _node(kind: str, content: str) -> dict:
    return {"type": kind, "content": content}


def _tree(*nodes: dict, **top: object) -> dict:
    data: dict = {"kids": list(nodes)}
    data.update(top)
    return data


class TestParagraphsInOrder:
    def test_only_paragraphs_are_returned_in_order(self):
        tree = _tree(
            _node("heading", "A heading"),
            _node("paragraph", "First paragraph."),
            _node("paragraph", "   "),
            _node("paragraph", "Second paragraph."),
        )
        assert _paragraphs_in_order(tree) == ["First paragraph.", "Second paragraph."]

    def test_a_tree_without_kids_yields_nothing(self):
        assert _paragraphs_in_order({}) == []


class TestAuthorSplitting:
    def test_empty_input_yields_no_names(self):
        assert _parse_od_authors("") == []
        assert _split_authors("") == []

    def test_od_authors_split_on_pipes_and_semicolons(self):
        assert _parse_od_authors("Xiao Liang | Genhou Wang") == ["Xiao Liang", "Genhou Wang"]
        assert _parse_od_authors("Xiao Liang; Genhou Wang") == ["Xiao Liang", "Genhou Wang"]

    def test_od_authors_drop_a_single_non_name_block(self):
        # A publisher brand heading ("EAGE") is not a person name.
        assert _parse_od_authors("EAGE") == []

    def test_split_authors_prefers_an_explicit_separator(self):
        assert _split_authors("Xiao, Y. and Suzuki, N.") == ["Xiao, Y.", "Suzuki, N."]
        assert _split_authors("Xiao, Y.; Suzuki, N.") == ["Xiao, Y.", "Suzuki, N."]

    def test_split_authors_keeps_an_ambiguous_comma_string_whole(self):
        assert _split_authors("Xiao, Y., Suzuki, N.") == ["Xiao, Y., Suzuki, N."]


class TestExtractPaperMetadataFromJson:
    def test_empty_tree_yields_an_empty_record(self):
        meta = _extract_paper_metadata_from_json({}, [])
        # An empty tree returns the record before any field is filled, so
        # it keeps the parser's own source label and default confidence.
        assert meta.source == "opendataloader"
        assert meta.confidence == 0.0
        assert not meta.title

    def test_title_prefers_the_json_title(self):
        tree = _tree(
            _node("heading", "Radiolarians of the Changhsingian"),
            _node("heading", "Xiao, Y. and Suzuki, N."),
            title="Radiolarians of the Changhsingian",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.title == "Radiolarians of the Changhsingian"

    def test_an_indd_title_falls_back_to_the_first_heading(self):
        tree = _tree(
            _node("heading", "Radiolarians of the Changhsingian"),
            _node("heading", "Xiao, Y. and Suzuki, N."),
            title="paper.indd",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.title == "Radiolarians of the Changhsingian"

    def test_authors_come_from_the_heading_that_looks_like_names(self):
        tree = _tree(
            _node("heading", "EAGE"),
            _node("heading", "Radiolarians of the Changhsingian"),
            _node("heading", "Xiao Liang and Genhou Wang"),
            title="paper.indd",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.authors == ["Xiao Liang and Genhou Wang"]

    def test_the_json_author_field_is_used_when_present(self):
        tree = _tree(title="A title", author="Xiao Liang and Genhou Wang")
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.authors == ["Xiao Liang and Genhou Wang"]

    def test_a_none_author_field_is_ignored(self):
        tree = _tree(title="A title", author="None")
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.authors == []

    def test_year_from_the_creation_date(self):
        tree = _tree(title="A title", **{"creation date": "2017-05-01"})
        assert _extract_paper_metadata_from_json(tree, []).year == 2017

    def test_year_falls_back_to_scanning_the_paragraphs(self):
        tree = _tree(
            _node("paragraph", "Acta Palaeontol. Pol. 62 (3): 647-656, 2017"),
            title="A title",
        )
        assert _extract_paper_metadata_from_json(tree, []).year == 2017

    def test_page_count_from_the_top_level_key(self):
        tree = _tree(title="A title", **{"number of pages": "12"})
        assert _extract_paper_metadata_from_json(tree, []).page_count == 12

    def test_a_non_numeric_page_count_is_ignored(self):
        tree = _tree(title="A title", **{"number of pages": "many"})
        assert _extract_paper_metadata_from_json(tree, []).page_count is None

    def test_doi_is_scanned_out_of_the_paragraphs(self):
        tree = _tree(
            _node("paragraph", "Some text."),
            _node("paragraph", "https://doi.org/10.1234/abc.567"),
            title="A title",
        )
        assert _extract_paper_metadata_from_json(tree, []).doi == "10.1234/abc.567"

    def test_abstract_is_taken_from_the_abstract_paragraph(self):
        tree = _tree(
            _node("paragraph", "Abstract: Radiolarians are described here."),
            title="A title",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.abstract == "Radiolarians are described here."

    def test_a_very_long_paragraph_is_taken_as_the_abstract(self):
        tree = _tree(
            _node("paragraph", "x" * 400),
            title="A title",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.abstract == "x" * 400

    def test_keywords_are_split_and_deduplicated(self):
        tree = _tree(
            _node("paragraph", "Key words: Radiolaria, Permian, Radiolaria"),
            title="A title",
        )
        assert _extract_paper_metadata_from_json(tree, []).keywords == ["Radiolaria", "Permian"]

    def test_journal_and_volume_come_from_the_doi_line(self):
        tree = _tree(
            _node(
                "paragraph",
                "Acta Palaeontologica Polonica 62 (3): 647-656, 2017 https://doi.org/10.1234/x",
            ),
            title="A title",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.journal == "Acta Palaeontologica Polonica"
        assert meta.volume == "62"
        assert meta.issue == "3"

    def test_volume_is_not_trusted_without_a_journal(self):
        # The 2026-12-20 live-test fix: a cover line produced volume="00206"
        # before this guard existed.
        tree = _tree(
            _node("paragraph", "Copyright 00206, 2019"),
            title="A title",
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.volume is None

    def test_confidence_rises_with_the_number_of_filled_fields(self):
        tree = _tree(
            _node("paragraph", "https://doi.org/10.1234/abc.567"),
            title="A title",
            **{"creation date": "2017-05-01"},
        )
        meta = _extract_paper_metadata_from_json(tree, [])
        assert meta.source == "opendataloader"
        assert 0.0 < meta.confidence <= 0.85
