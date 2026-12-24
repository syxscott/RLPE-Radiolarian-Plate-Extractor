"""Behavioural coverage for the local PDF parser heuristics.

The local (no-GROBID) parser is the fallback path for papers that never
reach a GROBID service, so its heuristics are the only thing standing
between a PDF and a run output. The title/author split, the abstract
boundary rules, the caption walker and the panel-label extraction had
partial or no coverage.
"""

from __future__ import annotations

from rlpe.local_pdf_parser import (
    _extract_panel_labels_from_caption,
    _parse_abstract,
    _parse_captions,
    _parse_title_and_authors,
)


class TestParseTitleAndAuthors:
    def test_empty_page_has_no_title(self):
        assert _parse_title_and_authors([]) == (None, [], 0)

    def test_title_then_caps_author_line(self):
        title, authors, count = _parse_title_and_authors(
            [
                "",
                "Radiolarians from the Changhsingian of southern China",
                "LIU Y., WANG X.",
                "Acta Micropalaeontologica Sinica, 2019",
            ]
        )
        assert title == "Radiolarians from the Changhsingian of southern China"
        assert authors == ["LIU Y., WANG X."]
        assert count == 2

    def test_an_all_caps_line_keeps_its_own_text_as_a_title_line(self):
        # The author-line pattern needs at least one ", X." initial group,
        # so a bare all-caps line without one is treated as title text.
        title, authors, _ = _parse_title_and_authors(
            ["A short paper about radiolarians", "SMITH J. AND BROWN K."]
        )
        assert authors == []
        assert title == "A short paper about radiolarians SMITH J. AND BROWN K."

    def test_an_all_caps_line_with_initials_is_the_author_line(self):
        title, authors, _ = _parse_title_and_authors(
            ["A short paper about radiolarians", "SMITH, J. AND BROWN, K."]
        )
        assert title == "A short paper about radiolarians"
        assert authors == ["SMITH, J. AND BROWN, K."]

    def test_mixed_case_author_line_is_rejected(self):
        # "Smith, J. and Wang, X." is an author list, not a title, but the
        # heuristic refuses it rather than guessing - the caller falls back
        # to the XML path.
        assert _parse_title_and_authors(["Smith, J. and Wang, X."]) == (None, [], 0)

    def test_a_very_long_line_is_not_a_title(self):
        title, authors, count = _parse_title_and_authors(["x" * 300])
        assert title is None
        assert authors == []
        assert count == 0


class TestParseAbstract:
    def test_abstract_stops_at_the_key_words_line(self):
        text = _parse_abstract(
            ["The abstract body goes here.", "", "Key words: Radiolaria, Permian"],
            0,
        )
        assert text == "The abstract body goes here."

    def test_abstract_stops_at_an_email_line(self):
        text = _parse_abstract(["Body text.", "jane.smith@example.com"], 0)
        assert text == "Body text."

    def test_abstract_stops_at_a_copyright_line(self):
        text = _parse_abstract(["Body text.", "Copyright 2019 Elsevier"], 0)
        assert text == "Body text."

    def test_abstract_stops_at_a_received_line(self):
        text = _parse_abstract(["Body text.", "Received 12 March 2019"], 0)
        assert text == "Body text."

    def test_an_incoming_reference_line_is_kept(self):
        # The reference pattern needs a bracketed or parenthesised year
        # right after two capitalised words, so "Smith J (2001) A paper"
        # does not match and stays part of the abstract.
        text = _parse_abstract(["Body text.", "Smith J (2001) A paper"], 0)
        assert text == "Body text. Smith J (2001) A paper"

    def test_abstract_joins_multiple_lines(self):
        text = _parse_abstract(["First line.", "Second line."], 0)
        assert text == "First line. Second line."


class TestExtractPanelLabels:
    def test_empty_caption_has_no_labels(self):
        assert _extract_panel_labels_from_caption("") == []

    def test_single_letters(self):
        assert _extract_panel_labels_from_caption("Plate 1 (A) (B)") == ["A", "B"]

    def test_a_range_expands_to_every_letter(self):
        assert _extract_panel_labels_from_caption("(A-C)") == ["A", "B", "C"]

    def test_a_backwards_range_is_not_expanded(self):
        # Only a forward range (a < b) expands; a backwards one keeps
        # just its first letter.
        assert _extract_panel_labels_from_caption("(C-A)") == ["C"]

    def test_numeric_labels(self):
        assert _extract_panel_labels_from_caption("(1) (2a) (2b)") == ["1", "2a", "2b"]

    def test_duplicates_are_dropped(self):
        assert _extract_panel_labels_from_caption("(A) (A) (B)") == ["A", "B"]


class TestParseCaptions:
    @staticmethod
    def _page(index: int, text: str) -> dict:
        return {"index": index, "text": text}

    def test_a_figure_caption_is_captured_with_its_entities(self):
        pages = [
            self._page(
                1,
                "Fig. 1. Unuma echinatus n. sp. from the Changhsingian of China.\n"
                "A and B are polished sections.\n"
                "Diagnosis. Testate shell with three zones.\n",
            )
        ]
        captions = _parse_captions(pages, "p1")
        assert len(captions) == 1
        cap = captions[0]
        assert cap.figure_number == "1"
        assert cap.figure_id == "local_p001_fig1"
        assert cap.paper_id == "p1"
        assert cap.page_index == 1
        assert "Unuma echinatus" in cap.caption
        # The subheading stops the caption walker.
        assert "Diagnosis" not in cap.caption
        assert [e.text for e in cap.entities] == ["Unuma echinatus"]

    def test_a_short_caption_is_dropped(self):
        pages = [self._page(1, "Fig. 1. Short.\n")]
        assert _parse_captions(pages, "p1") == []

    def test_the_same_figure_number_is_not_taken_twice(self):
        pages = [
            self._page(
                1,
                "Fig. 1. A long enough caption for the first occurrence.\n"
                "Fig. 1. A long enough caption for the second occurrence.\n",
            )
        ]
        captions = _parse_captions(pages, "p1")
        assert len(captions) == 1

    def test_two_figures_on_one_page_both_land(self):
        pages = [
            self._page(
                1,
                "Fig. 1. A long enough caption for the first figure here.\n"
                "Fig. 2. A long enough caption for the second figure here.\n",
            )
        ]
        captions = _parse_captions(pages, "p1")
        assert [c.figure_number for c in captions] == ["1", "2"]

    def test_panel_labels_are_extracted_from_the_caption(self):
        pages = [
            self._page(
                1,
                "Fig. 3. A long enough caption that also carries panel labels (A-C).\n",
            )
        ]
        captions = _parse_captions(pages, "p1")
        assert captions[0].panel_labels == ["A", "B", "C"]

    def test_a_page_without_figures_yields_nothing(self):
        pages = [self._page(1, "Just some body text without any figure caption.\n")]
        assert _parse_captions(pages, "p1") == []
