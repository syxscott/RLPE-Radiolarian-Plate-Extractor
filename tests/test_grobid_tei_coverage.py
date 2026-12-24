"""Behavioural coverage for the GROBID TEI parsers.

``parse_paper_metadata_from_tei`` is the largest uncovered function in the
GROBID module (73 statements): the TEI shape it accepts in practice -
namespaced and flat, article and journal titles, DOI in ``idno`` or only in
the raw text, year from ``date`` or from a regex fallback - had no test at
all.

The fixtures use the default namespace without a prefix, which is what real
GROBID output looks like and what the parser infers the namespace from (it
reads the root tag, not a prefix declaration).
"""

from __future__ import annotations

import pytest

from rlpe.grobid import (
    GrobidParseError,
    parse_fulltext_sections_from_tei,
    parse_paper_metadata_from_tei,
)

NS = "http://www.tei-c.org/ns/1.0"


def _tei(body: str, *, ns: bool = True) -> str:
    head = f'<TEI xmlns="{NS}">' if ns else "<TEI>"
    return head + body + "</TEI>"


FULL_TEI = _tei(
    """
    <teiHeader>
      <fileDesc>
        <titleStmt>
          <title type="article">Radiolarian biostratigraphy of the Changhsingian</title>
          <author><persName><forename>Jane</forename><forename>Q.</forename><surname>Smith</surname></persName></author>
          <author><persName><forename>Li</forename><surname>Wang</surname></persName></author>
        </titleStmt>
        <publicationStmt>
          <publisher>Elsevier</publisher>
          <date type="published" when="2019-04-01" />
        </publicationStmt>
        <monogr>
          <title level="j">Journal of Palaeontology</title>
          <imprint>
            <biblScope unit="volume">12</biblScope>
            <biblScope unit="issue">3</biblScope>
          </imprint>
        </monogr>
      </fileDesc>
      <profileDesc>
        <abstract><p>Radiolarians from the Changhsingian.</p></abstract>
        <textClass><keywords><term>Radiolaria</term><term>Permian</term></keywords></textClass>
      </profileDesc>
    </teiHeader>
    <text><body>
      <pb />
      <pb />
      <div><head>Systematic palaeontology</head>
        <p>Radiolarians are described below.</p>
      </div>
      <div><p>A division without a head.</p></div>
    </body></text>
    """
)


class TestParsePaperMetadataFromTei:
    def test_full_header_is_fully_populated(self):
        meta = parse_paper_metadata_from_tei(FULL_TEI)
        assert meta.title.startswith("Radiolarian biostratigraphy")
        assert meta.authors == ["Jane Q. Smith", "Li Wang"]
        assert meta.journal == "Journal of Palaeontology"
        assert meta.year == 2019
        assert meta.abstract.startswith("Radiolarians")
        assert meta.keywords == ["Radiolaria", "Permian"]
        assert meta.publisher == "Elsevier"
        assert meta.volume == "12"
        assert meta.page_count == 2
        assert meta.source == "grobid"
        assert meta.confidence > 0.0

    def test_empty_and_malformed_input_returns_an_empty_record(self):
        for payload in ("", "   ", "<not-xml", "<TEI><unclosed>"):
            meta = parse_paper_metadata_from_tei(payload)
            assert meta.source == "none"
            assert meta.confidence == 0.0
            assert not meta.title

    def test_doi_from_idno_element(self):
        tei = _tei(
            "<teiHeader><fileDesc><sourceDesc><biblStruct>"
            "<idno type='DOI'>10.1234/abc.567</idno>"
            "</biblStruct></sourceDesc></fileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).doi == "10.1234/abc.567"

    def test_doi_falls_back_to_a_regex_over_the_raw_tei(self):
        tei = _tei("<teiHeader><note>see 10.9999/xyz.123 for data</note></teiHeader>")
        assert parse_paper_metadata_from_tei(tei).doi == "10.9999/xyz.123"

    def test_year_falls_back_to_a_regex_when_no_date_element(self):
        tei = _tei("<teiHeader><note>published in 1987</note></teiHeader>")
        assert parse_paper_metadata_from_tei(tei).year == 1987

    def test_year_uses_the_not_before_attribute(self):
        tei = _tei(
            "<teiHeader><publicationStmt>"
            "<date notBefore='2001-01-01' />"
            "</publicationStmt></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).year == 2001

    def test_flat_tei_without_a_namespace(self):
        flat = (
            "<TEI><fileDesc><titleStmt><title>Flat title</title>"
            "<author>Flat Author</author></titleStmt></fileDesc></TEI>"
        )
        meta = parse_paper_metadata_from_tei(flat)
        assert meta.title == "Flat title"
        assert meta.authors == ["Flat Author"]

    def test_journal_falls_back_to_a_typed_title(self):
        tei = _tei(
            "<teiHeader><fileDesc><titleStmt>"
            "<title>Some article</title>"
            "<title type='j'>Typed Journal</title>"
            "</titleStmt></fileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).journal == "Typed Journal"

    def test_page_count_from_a_measure_element(self):
        tei = _tei("<teiHeader><extent><measure unit='page' quantity='17' /></extent></teiHeader>")
        assert parse_paper_metadata_from_tei(tei).page_count == 17

    def test_abstract_without_paragraph_elements(self):
        tei = _tei(
            "<teiHeader><profileDesc><abstract>Bare abstract</abstract></profileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).abstract == "Bare abstract"

    def test_duplicate_keywords_are_dropped(self):
        tei = _tei(
            "<teiHeader><profileDesc><textClass><keywords>"
            "<term>Radiolaria</term><term>Radiolaria</term>"
            "</keywords></textClass></profileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).keywords == ["Radiolaria"]

    def test_flat_author_without_a_pers_name(self):
        tei = _tei(
            "<teiHeader><fileDesc><titleStmt><author>Ann Li</author></titleStmt></fileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).authors == ["Ann Li"]

    def test_author_without_a_forename_keeps_the_surname(self):
        tei = _tei(
            "<teiHeader><fileDesc><titleStmt>"
            "<author><persName><surname>Solo</surname></persName></author>"
            "</titleStmt></fileDesc></teiHeader>"
        )
        assert parse_paper_metadata_from_tei(tei).authors == ["Solo"]


class TestParseFulltextSectionsFromTei:
    def test_sections_are_extracted_with_their_type(self):
        sections = parse_fulltext_sections_from_tei(FULL_TEI)
        assert len(sections) == 2
        assert sections[0]["section_id"] == "sec_1"
        assert sections[0]["title"] == "Systematic palaeontology"
        assert sections[0]["section_type"] == "systematic_paleontology"
        assert sections[0]["text"] == "Radiolarians are described below."
        # A division without a head falls back to a synthetic title.
        assert sections[1]["title"] == "section_2"

    def test_empty_input_returns_no_sections(self):
        assert parse_fulltext_sections_from_tei("") == []

    def test_malformed_input_raises_so_the_operator_sees_it(self):
        with pytest.raises(GrobidParseError, match="Malformed GROBID TEI"):
            parse_fulltext_sections_from_tei("<not-xml")
