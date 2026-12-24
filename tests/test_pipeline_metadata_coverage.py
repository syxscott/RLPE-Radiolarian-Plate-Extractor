"""Coverage for PBDB/GBDB metadata attachment and fallback diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rlpe.pipeline import RadiolarianPipeline
from rlpe.types import MatchResult


def _pipeline(tmp_path: Path, **extra) -> RadiolarianPipeline:
    pipe = object.__new__(RadiolarianPipeline)
    pipe.config = SimpleNamespace(extra=dict(extra))
    pipe.services = SimpleNamespace(config=pipe.config)
    return pipe


def _row(species: str = "Emiluvia orea", **metadata) -> dict:
    return {"species": species, "metadata": dict(metadata)}


def _match(species: str = "Emiluvia orea") -> MatchResult:
    return MatchResult(
        paper_id="p1",
        figure_id="f1",
        panel_id="1",
        species=species,
        panel_path=None,
        bbox=None,
        confidence=0.8,
        metadata={},
    )


def _tax(name: str = "Emiluvia orea") -> SimpleNamespace:
    return SimpleNamespace(
        family="Emiluviidae",
        order="Spumellariida",
        class_="Radiolaria",
        to_dict=lambda: {"name": name, "family": "Emiluviidae"},
    )


def test_attach_paleodb_metadata_handles_init_failure(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    monkeypatch.setattr("rlpe.paleodb.PaleoDB", MagicMock(side_effect=RuntimeError("init down")))
    rows = [_row(), _match()]

    pipe._attach_paleodb_metadata(rows)

    assert rows[0]["metadata"]["paleodb"]["error"] == "init down"
    assert rows[1].metadata["paleodb"]["error"] == "init down"


def test_attach_paleodb_metadata_deduplicates_and_preserves_zero_occurrences(tmp_path, monkeypatch):
    pipe = _pipeline(
        tmp_path, paleodb_max_occurrences=0, paleodb_min_interval=0.5, paleodb_cache_ttl_days=0
    )
    client = MagicMock()
    client.last_meta = {"source": "cache"}
    client.lookup_species.return_value = _tax()
    client.lookup_occurrences.return_value = [SimpleNamespace(to_dict=lambda: {"oid": "1"})]
    factory = MagicMock(return_value=client)
    monkeypatch.setattr("rlpe.paleodb.PaleoDB", factory)
    rows = [_row(), _row(), _match(), _row(None)]

    pipe._attach_paleodb_metadata(rows)

    client.lookup_species.assert_called_once_with("Emiluvia orea")
    client.lookup_occurrences.assert_called_once_with("Emiluvia orea", max_n=0)
    assert rows[0]["metadata"]["paleodb"]["occurrence_count"] == 1
    assert rows[2].metadata["paleodb"]["retrieved"] == {"source": "cache"}
    assert "paleodb" not in rows[3]["metadata"]
    assert factory.call_args.kwargs["min_interval"] == 0.5
    assert factory.call_args.kwargs["cache_ttl_days"] == 0.0


def test_attach_paleodb_metadata_uses_genus_fallback_without_occurrences(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    client = MagicMock()
    client.last_meta = {}
    client.lookup_species.return_value = None
    client.lookup_genus.return_value = _tax("Emiluvia")
    monkeypatch.setattr("rlpe.paleodb.PaleoDB", lambda **_kwargs: client)
    rows = [_row()]

    pipe._attach_paleodb_metadata(rows)

    client.lookup_genus.assert_called_once_with("Emiluvia")
    client.lookup_occurrences.assert_not_called()
    assert rows[0]["metadata"]["paleodb"]["taxonomy"]["name"] == "Emiluvia"


def test_attach_paleodb_metadata_survives_lookup_errors(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    client = MagicMock()
    client.last_meta = {}
    client.lookup_species.side_effect = RuntimeError("lookup down")
    monkeypatch.setattr("rlpe.paleodb.PaleoDB", lambda **_kwargs: client)
    rows = [_row()]

    pipe._attach_paleodb_metadata(rows)

    assert rows[0]["metadata"]["paleodb"]["taxonomy"] is None
    assert rows[0]["metadata"]["paleodb"]["looked_up"] is True


def test_attach_gbdb_metadata_handles_init_failure(tmp_path, monkeypatch):
    from rlpe.gbdb import GBDBError

    pipe = _pipeline(tmp_path, gbdb_db_path="missing.db")
    monkeypatch.setattr("rlpe.gbdb.GBDB", MagicMock(side_effect=GBDBError("bad db")))
    rows = [_row()]
    pipe._attach_gbdb_metadata(rows)
    assert "gbdb" not in rows[0]["metadata"]


def test_attach_gbdb_metadata_attaches_species_and_formation(tmp_path, monkeypatch):
    from rlpe.gbdb import ATTRIBUTION

    pipe = _pipeline(tmp_path, gbdb_max_occurrences=3)
    client = MagicMock()
    client.lookup_formation.return_value = SimpleNamespace(to_dict=lambda: {"name": "Scaglia"})
    client.lookup_species.return_value = _tax()
    client.lookup_occurrences.return_value = [SimpleNamespace(to_dict=lambda: {"oid": "g1"})]
    factory = MagicMock(return_value=client)
    monkeypatch.setattr("rlpe.gbdb.GBDB", factory)
    rows = [
        _row(geology_summary={"formation": "Scaglia"}),
        _match(),
    ]

    pipe._attach_gbdb_metadata(rows)

    client.lookup_formation.assert_called_once_with("Scaglia")
    client.lookup_occurrences.assert_called_once_with("Emiluvia orea", max_n=3)
    assert rows[0]["metadata"]["gbdb"]["attribution"] == ATTRIBUTION
    assert rows[0]["metadata"]["gbdb"]["formation"]["name"] == "Scaglia"
    assert rows[1].metadata["gbdb"]["occurrence_count"] == 1


def test_attach_gbdb_metadata_survives_formation_and_species_errors(tmp_path, monkeypatch):
    pipe = _pipeline(tmp_path)
    client = MagicMock()
    client.lookup_formation.side_effect = RuntimeError("formation down")
    client.lookup_species.side_effect = RuntimeError("species down")
    monkeypatch.setattr("rlpe.gbdb.GBDB", lambda *_a: client)
    rows = [_row(geology_summary={"formation": "Scaglia"})]

    pipe._attach_gbdb_metadata(rows)

    assert rows[0]["metadata"]["gbdb"]["taxonomy"] is None
    assert "formation" not in rows[0]["metadata"]["gbdb"]


def test_collect_fallback_error_info_prefers_error_and_counts_affected_panels():
    matches = [
        _match(),
        _match(),
    ]
    matches[0].metadata = {"gemma_error": "quota", "gemma_error_type": "LLMAPIError"}
    matches[1].metadata = {"gemma_fallback": True, "gemma_reasoning": "low confidence"}

    info = RadiolarianPipeline._collect_fallback_error_info(matches, "p1", "f1")

    assert info["error"] == "quota"
    assert info["error_type"] == "LLMAPIError"
    assert info["context"].endswith("affected_panels=2")
    assert info["is_non_specimen_figure"] is False


def test_collect_fallback_error_info_uses_defaults_and_detects_non_specimen():
    info = RadiolarianPipeline._collect_fallback_error_info([_match()], "p1", "f1")
    assert info["error_type"] == "Unknown"
    assert "fallback_used=True" in info["error"]

    match = _match()
    match.metadata = {"gemma_error": "This is a bar chart, no specimen panels"}
    info = RadiolarianPipeline._collect_fallback_error_info([match], "p1", "f1")
    assert info["is_non_specimen_figure"] is True


@pytest.mark.parametrize(
    ("error", "error_type", "expected"),
    [
        ("", "", False),
        ("API down", "LLMAPIError", False),
        ("该panel为图表，无标签与物种", "", True),
        ("not a radiolarian specimen", "", True),
        ("", "is a map", True),
        ("no panels found", "", True),
    ],
)
def test_looks_like_non_specimen_error(error, error_type, expected):
    assert RadiolarianPipeline._looks_like_non_specimen_error(error, error_type) is expected
