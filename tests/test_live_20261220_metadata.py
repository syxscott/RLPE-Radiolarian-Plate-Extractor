from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rlpe.paper_metadata_cleanup import cleanup_journal, cleanup_title


def test_running_header_title_is_flagged():
    title, reason = cleanup_title("地質調査研究報告　第72巻　第4号　2021年")
    assert title is None and reason == "title_looks_like_running_header"


def test_english_running_header_is_flagged():
    title, reason = cleanup_title("Bulletin of the Geological Survey Vol. 72, No. 4, 2021")
    assert title is None and reason == "title_looks_like_running_header"


def test_journal_taxon_fragment_is_flagged():
    journal, reason = cleanup_journal("Archaeodictyomitra sp. Fig")
    assert journal is None and reason == "journal_looks_like_taxon_fragment"


def test_real_title_and_journal_survive():
    assert cleanup_title("Occurrence report of Triassic and Jurassic radiolarians")[1] is None
    assert cleanup_title("Late Triassic radiolarians from Japan (2021)")[1] is None
    assert cleanup_journal("Bulletin of the Geological Survey of Japan") == (
        "Bulletin of the Geological Survey of Japan",
        None,
    )
    assert cleanup_journal(None) == (None, None)
