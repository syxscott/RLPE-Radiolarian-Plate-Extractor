"""2026-11-24 review fixes, part 3: library-level provenance.

Findings from the review (all reported, none previously covered by a test):
  * a batch in which the LLM runtime died degraded to the classical engine
    with only a per-row label — nothing at batch level said "mostly fallback"
  * rows carried neither the code version nor the prompt version (the
    prompt registry version was written into LLM telemetry and dropped)
  * ``manifest.json`` said ``config_hash: None``: it read an attribute
    nothing ever defined
  * PBDB answers were cached forever with no retrieval date
  * the strict ``run_output.json`` schema dropped the PBDB/GBDB payloads
    and the verification stamps that the production gates are built on
  * two copies of the ICS timescale existed with nothing keeping them
    from drifting apart
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path

import pytest

from rlpe import stratigraphy
from rlpe.converters import panel_metadata_from_match, run_output_from_provenance
from rlpe.engine_mix import CLASSICAL_MARKERS, engine_label, engine_mix, is_classical
from rlpe.paleodb import DEFAULT_CACHE_TTL_DAYS, PaleoDB
from rlpe.provenance.stamp import config_hash, row_provenance_stamps, stamp_row
from rlpe.schema_models import SCHEMA_VERSION, PanelMetadata, RunOutput
from rlpe.types import MatchResult

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400.0


# ---------------------------------------------------------------------------
# engine composition
# ---------------------------------------------------------------------------


class TestEngineMix:
    def test_label_prefers_the_engine_field(self):
        assert (
            engine_label({"extraction_method": "llm_first", "extraction_source": "opendataloader"})
            == "llm_first"
        )
        assert engine_label({"extraction_source": "grobid"}) == "grobid"
        assert engine_label({}) == "unstamped"
        assert engine_label(None) == "unstamped"
        assert engine_label("not a dict") == "unstamped"

    def test_mix_and_shares(self):
        rows = [{"metadata": {"extraction_method": "llm_first"}}] * 6 + [
            {"metadata": {"extraction_method": "grobid_heuristic"}},
            {"metadata": {"extraction_method": "Heuristic"}},
            {"metadata": {}},
        ]
        mix = engine_mix(rows)
        assert mix["n_rows"] == 9
        assert mix["by_engine"] == {
            "llm_first": 6,
            "grobid_heuristic": 1,
            "Heuristic": 1,
            "unstamped": 1,
        }
        assert mix["classical_share"] == round(2 / 9, 4)
        assert mix["unstamped_share"] == round(1 / 9, 4)

    def test_empty_batch_is_zero_not_a_crash(self):
        assert engine_mix([]) == {
            "n_rows": 0,
            "by_engine": {},
            "classical_share": 0.0,
            "unstamped_share": 0.0,
        }

    def test_classical_markers(self):
        assert is_classical("caption_order_positional") and is_classical("rule_based")
        assert not is_classical("llm_first") and not is_classical("range_chart_vision")
        assert all(is_classical(m) for m in CLASSICAL_MARKERS)


# ---------------------------------------------------------------------------
# row-level provenance
# ---------------------------------------------------------------------------


def _match(md):
    return MatchResult(
        paper_id="p",
        figure_id="f",
        panel_id="1",
        species="Genus species",
        panel_path=None,
        bbox=None,
        confidence=0.0,
        metadata=md,
    )


class TestRowProvenance:
    def test_every_row_gets_version_and_commit(self):
        row = {"paper_id": "p", "metadata": {}}
        stamp_row(row)
        stamps = row_provenance_stamps()
        assert row["metadata"]["rlpe_version"] == stamps["rlpe_version"]
        assert row["metadata"]["git_commit"] == stamps["git_commit"]
        assert stamps["rlpe_version"], "the package version must resolve"

    def test_a_resumed_row_keeps_its_own_stamps(self):
        row = {"metadata": {"rlpe_version": "0.1.0", "git_commit": "abc1234"}}
        stamp_row(row)
        assert row["metadata"]["rlpe_version"] == "0.1.0"
        assert row["metadata"]["git_commit"] == "abc1234"

    def test_rows_without_a_metadata_dict_are_left_alone(self):
        assert stamp_row({"paper_id": "p"}) == {"paper_id": "p"}

    def test_pipeline_stamps_before_both_writes(self):
        # source guard: the final aggregate write AND the per-paper
        # incremental append must be preceded by the stamping loop —
        # matches.jsonl is what the production exports consume
        from rlpe.pipeline import RadiolarianPipeline

        # run() delegates to run_streaming(); the aggregate tail lives there.
        run_src = inspect.getsource(RadiolarianPipeline.run_streaming)
        final = run_src.index("_compat.write_jsonl(manifest_path, rows)")
        assert run_src.rindex("_compat.stamp_row(_row)", 0, final) < final
        append_src = inspect.getsource(RadiolarianPipeline._process_one_pdf_in_context)
        assert append_src.index("_compat.stamp_row(_row)") < append_src.index(
            "_compat._append_jsonl(_matches_path, rows)"
        )

    def test_prompt_version_reaches_llm_rows(self):
        from rlpe.semantic_engine import get_prompt_registry_version

        match = _match({"extraction_method": "llm_first"})
        # the prompt registry version is forwarded by the converter only
        # if it is on the row; the pipeline stamps it at finalization
        assert get_prompt_registry_version()
        match.metadata["llm_prompt_version"] = get_prompt_registry_version()
        assert panel_metadata_from_match(match).llm_prompt_version == get_prompt_registry_version()

    def test_config_hash_is_real_and_stable(self):
        class Cfg:
            def __init__(self, **kw):
                self._d = kw

            def to_dict(self):
                return dict(self._d)

        a = config_hash(Cfg(a=1, b="x", llm_api_key="sk-secret"))
        b = config_hash(Cfg(b="x", a=1, llm_api_key="other"))
        c = config_hash(Cfg(a=2, b="x"))
        assert a and len(a) == 16
        assert a == b, "key order and the API key value must not change the digest"
        assert a != c
        assert config_hash(Cfg()) is None
        assert config_hash(object()) is None  # nothing to hash -> no digest, never a crash


# ---------------------------------------------------------------------------
# canonical data package keeps the gate evidence
# ---------------------------------------------------------------------------


class TestSchemaKeepsEnrichment:
    def test_version_bumped(self):
        assert SCHEMA_VERSION == "1.4.0"

    def test_panel_metadata_forwards_payloads_and_stamps(self):
        md = {
            "paleodb": {
                "taxonomy": {"name": "Genus species"},
                "looked_up": True,
                "retrieved": {"source": "cache", "fetched_at": "2026-11-01T00:00:00+00:00"},
            },
            "gbdb": {"formation": {"name": "F"}},
            "consensus": {"models": ["A", "B"], "species": ["Genus species"]},
            "verification": {"emit_band": "auto_accept", "reasons": []},
            "emit_band": "auto_accept",
            "association_method": "printed_number_ocr_readback",
            "llm_request_id": "req_1",
            "llm_prompt_version": "v1.3.0",
            "rlpe_version": "1.1.0",
            "git_commit": "abc1234",
        }
        out = panel_metadata_from_match(_match(md))
        assert out.paleodb == md["paleodb"]
        assert out.gbdb == {"formation": {"name": "F"}}
        assert out.consensus == md["consensus"]
        assert out.verification == md["verification"]
        assert out.emit_band == "auto_accept"
        assert out.association_method == "printed_number_ocr_readback"
        assert (out.llm_request_id, out.llm_prompt_version) == ("req_1", "v1.3.0")
        assert (out.rlpe_version, out.git_commit) == ("1.1.0", "abc1234")

    def test_legacy_rows_map_to_none(self):
        out = panel_metadata_from_match(_match({}))
        assert out.paleodb is None and out.emit_band is None and out.verification is None

    def test_wrong_types_do_not_leak_into_the_strict_model(self):
        out = panel_metadata_from_match(
            _match({"paleodb": "garbage", "gbdb": [], "emit_band": 3, "verification": {}})
        )
        assert out.paleodb is None and out.gbdb is None
        assert out.verification is None  # empty dict -> None
        assert out.emit_band == "3"

    def test_run_output_carries_engine_mix(self):
        assert "engine_mix" in RunOutput.model_fields
        assert RunOutput.model_fields["engine_mix"].default_factory() == {}
        prov = {
            "pipeline_version": "x",
            "schema_version": SCHEMA_VERSION,
            "git_commit": "c",
            "git_dirty": False,
            "config_snapshot": {},
            "input_sha256": {},
            "timestamp_utc": "t",
            "host": "h",
            "python_version": "3",
        }
        mix = engine_mix([{"metadata": {"extraction_method": "heuristic"}}])
        out = run_output_from_provenance(prov, [], engine_mix=mix)
        assert out["engine_mix"] == mix
        # the caller may forget it: an empty dict, never a crash
        assert run_output_from_provenance(prov, [])["engine_mix"] == {}
        # and the whole dict still validates against the strict model
        RunOutput.model_validate(out)


# ---------------------------------------------------------------------------
# PBDB cache expiry
# ---------------------------------------------------------------------------


def _client(tmp_path, **kw):
    kw.setdefault("min_interval", 0.0)
    return PaleoDB(cache_dir=tmp_path / "cache", **kw)


def _cached(client, key, age_days, records):
    """Write a cache entry as the live path would have ``age_days`` ago."""
    path = client._cache_path(key)
    payload = {
        "records": records,
        "_source": "paleodb",
        "_fetched_at": time.time() - age_days * DAY,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


class TestPbdbCacheExpiry:
    def test_default_ttl(self):
        assert DEFAULT_CACHE_TTL_DAYS == 30.0
        assert PaleoDB(cache_dir="").cache_ttl_days == DEFAULT_CACHE_TTL_DAYS

    def test_fresh_cache_is_used_without_a_request(self, tmp_path, monkeypatch):
        c = _client(tmp_path)
        _cached(c, "k", age_days=1, records=[{"oid": 1}])

        def boom(*a, **k):
            raise AssertionError("a fresh cache entry must not hit the network")

        monkeypatch.setattr(c, "_fetch_json", boom)
        out = c._http_get_json("http://x/taxa", {}, "k")
        assert out["_source"] == "cache"
        assert c.last_meta["source"] == "cache"
        assert c.last_meta["fetched_at"] and c.last_meta["cache_age_days"] < 2

    def test_expired_cache_is_refreshed_when_online(self, tmp_path, monkeypatch):
        c = _client(tmp_path)
        _cached(c, "k", age_days=40, records=[{"oid": "old"}])
        monkeypatch.setattr(c, "_fetch_json", lambda url, params: {"records": [{"oid": "new"}]})
        out = c._http_get_json("http://x/taxa", {}, "k")
        assert out["records"] == [{"oid": "new"}] and out["_source"] == "paleodb"
        assert c.last_meta["source"] == "paleodb" and c.last_meta["cache_age_days"] < 0.01

    def test_expired_cache_is_served_with_its_age_when_offline(self, tmp_path):
        c = _client(tmp_path, offline=True)
        _cached(c, "k", age_days=40, records=[{"oid": "old"}])
        out = c._http_get_json("http://x/taxa", {}, "k")
        assert out["records"] == [{"oid": "old"}]
        assert out["_source"] == "cache_stale"
        assert 39.9 < out["_cache_age_days"] < 40.1
        assert c.last_meta["source"] == "cache_stale"
        assert c.last_meta["cache_age_days"] > 39.9

    def test_failed_refresh_falls_back_to_the_expired_answer(self, tmp_path, monkeypatch):
        c = _client(tmp_path)
        _cached(c, "k", age_days=40, records=[{"oid": "old"}])
        monkeypatch.setattr(c, "_fetch_json", lambda url, params: None)
        out = c._http_get_json("http://x/taxa", {}, "k")
        assert out["_source"] == "cache_stale"

    def test_no_cache_and_no_network_is_still_unknown(self, tmp_path):
        c = _client(tmp_path, offline=True)
        assert c._http_get_json("http://x/taxa", {}, "missing") is None
        assert c.last_meta == {}

    def test_ttl_can_be_disabled(self, tmp_path, monkeypatch):
        c = _client(tmp_path, cache_ttl_days=0)
        _cached(c, "k", age_days=3650, records=[{"oid": "old"}])
        monkeypatch.setattr(
            c, "_fetch_json", lambda url, params: (_ for _ in ()).throw(AssertionError("hit"))
        )
        assert c._http_get_json("http://x/taxa", {}, "k")["_source"] == "cache"

    def test_live_answers_are_stamped_with_the_fetch_time(self, tmp_path, monkeypatch):
        c = _client(tmp_path)
        monkeypatch.setattr(c, "_fetch_json", lambda url, params: {"records": []})
        before = time.time()
        c._http_get_json("http://x/taxa", {}, "k")
        stored = json.loads(c._cache_path("k").read_text(encoding="utf-8"))
        assert before <= stored["_fetched_at"] <= time.time()
        assert stored["_source"] == "paleodb"

    def test_entries_from_before_the_upgrade_are_dated_by_file_mtime(self, tmp_path):
        c = _client(tmp_path)
        path = c._cache_path("k")
        path.write_text(
            json.dumps({"records": [{"oid": 1}], "_source": "paleodb"}), encoding="utf-8"
        )
        old = time.time() - 400 * DAY
        import os

        os.utime(path, (old, old))
        assert c._is_stale("k", {"records": []}) is True
        fresh = time.time() - 3 * DAY
        os.utime(path, (fresh, fresh))
        assert c._is_stale("k", {"records": []}) is False

    def test_taxonomy_source_follows_the_read_path(self, tmp_path):
        c = _client(tmp_path, offline=True)
        key = __import__("rlpe.paleodb", fromlist=["_stable_cache_key"])._stable_cache_key(
            "taxa|genus species"
        )
        _cached(
            c,
            key,
            40,
            [
                {
                    "oid": 1,
                    "nam": "Genus species",
                    "rank": "species",
                    "taxon_no": "1",
                    "accepted_no": "1",
                    "status": "accepted",
                    "lng": "10.0",
                    "lat": "20.0",
                }
            ],
        )
        tax = c.lookup_species("Genus species")
        assert tax is not None and tax.source == "cache_stale"


# ---------------------------------------------------------------------------
# one timescale, two copies
# ---------------------------------------------------------------------------


class TestTimescaleCopiesAgree:
    def test_production_json_matches_the_pipeline_table(self):
        """``production/export/ics_timescale.json`` (workbook export) and
        ``rlpe.stratigraphy._ICS_ROWS`` (pipeline) must not drift apart.
        The JSON uses PBDB's inverted naming: ``old`` is the SMALLER Ma
        number (the younger bound), ``young`` the larger one."""
        published = {
            u["name"]: u
            for u in json.loads(
                (ROOT / "production" / "export" / "ics_timescale.json").read_text(encoding="utf-8")
            )
        }
        shared = sorted(set(published) & {r["name"] for r in stratigraphy._ICS_ROWS})
        assert len(shared) > 100, "the two copies are supposed to share the Phanerozoic"
        drift = []
        for row in stratigraphy._ICS_ROWS:
            unit = published.get(row["name"])
            if not unit:
                continue
            if (
                abs(row["ma_top"] - unit["old"]) > 0.05
                or abs(row["ma_base"] - unit["young"]) > 0.05
            ):
                drift.append(
                    (row["name"], row["ma_top"], row["ma_base"], unit["old"], unit["young"])
                )
        assert not drift, f"ICS boundary drift between the two copies: {drift}"

    def test_permo_triassic_boundaries_are_the_published_ones(self):
        published = {
            u["name"]: u
            for u in json.loads(
                (ROOT / "production" / "export" / "ics_timescale.json").read_text(encoding="utf-8")
            )
        }
        for stage in ("Changhsingian", "Induan", "Olenekian", "Wuchiapingian"):
            assert stage in published
        assert published["Permian"]["young"] > published["Permian"]["old"], (
            "old < young numerically"
        )
        assert published["Permian"]["old"] == published["Changhsingian"]["old"] == 251.902
