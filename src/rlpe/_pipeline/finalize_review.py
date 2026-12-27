from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import _compat


class FinalizeReviewMixin:
    def _stamp_review_and_confidence(self, rows: list[dict[str, Any]]) -> None:
        """Stamp the calibrated confidence profile and review_tier on each row.

        Shared rlpe.review helpers keep matches.jsonl, run_output.json panels and
        figures consistent (2026-12-20 C).
        """
        # 2026-09-26 (review_tier): classify each row into a quality tier
        # so downstream consumers can filter without reading individual
        # review_reasons. Purely additive (new metadata key), does not
        # change needs_review or any other field.
        # 2026-12-20 (C): single-source review tier + confidence profile.
        # The shared rlpe.review helpers are used here and by converters so
        # matches.jsonl, run_output.json panels and figures agree.
        for r in rows:
            md = r.setdefault("metadata", {})
            _caption = (
                r.get("caption_text")
                or md.get("caption_text")
                or r.get("caption_snippet")
                or md.get("caption_snippet")
            )
            _profile = _compat.compute_confidence_profile(
                raw_confidence=r.get("confidence", md.get("confidence", 0.0)),
                species=r.get("species"),
                caption=_caption,
                panel_path=r.get("panel_path"),
                panel_id=r.get("panel_id") or md.get("panel_id"),
                meta=md,
            )
            _comps = _profile["confidence_components"]
            md["confidence_raw"] = _profile["confidence_raw"]
            md["confidence_calibrated"] = _profile["confidence_calibrated"]
            md["species_confidence"] = _profile["species_confidence"]
            md["panel_association_confidence"] = _profile["panel_association_confidence"]
            md["caption_confidence"] = _profile["caption_confidence"]
            md["confidence_components"] = _comps
            _tier = _compat.compute_review_tier(
                needs_review=bool(md.get("needs_review", False)),
                review_reasons=list(md.get("review_reasons") or []),
                has_species=bool((r.get("species") or "").strip()),
                has_image=bool((r.get("panel_path") or "").strip()),
                species_in_caption=_comps.get("species_in_caption"),
                panel_label_matches=_comps.get("panel_label_match"),
                confidence_calibrated=_profile["confidence_calibrated"],
            )
            md["review_tier"] = _tier
            r["review_tier"] = _tier
            r["confidence_raw"] = _profile["confidence_raw"]
            r["confidence_calibrated"] = _profile["confidence_calibrated"]
            r["confidence_components"] = _comps

    def _cleanup_orphan_panel_dirs(
        self, rows: list[dict[str, Any]], kept: list[dict[str, Any]]
    ) -> None:
        """Remove panel directories that no surviving row references."""
        # 2026-12-20 live-test fix (Liang 2021): panel crops are written during
        # segmentation, BEFORE a figure's rows are validated. A figure whose
        # rows are all dropped (false plate / zero species) left an orphan
        # panels/<paper_id>/<figure_id>/ directory that looks like a real
        # plate to downstream tooling. Remove panel directories that no kept
        # row references.
        try:
            import shutil as _shutil

            _cfg = getattr(self, "config", None)
            _panels_dir = _cfg.panels_dir() if _cfg is not None else None
            if _panels_dir is not None and Path(_panels_dir).is_dir():
                _ref_parents: set[str] = set()
                _scope_dirs: set[str] = set()
                _panels_root = Path(_panels_dir).resolve()
                for _r in kept:
                    _pp = _r.get("panel_path")
                    if _pp:
                        _rp = Path(_pp).resolve()
                        _ref_parents.add(str(_rp.parent))
                        try:
                            _rel = _rp.relative_to(_panels_root)
                        except ValueError:
                            _rel = ()
                        if len(_rel.parts) >= 2:
                            _scope_dirs.add(_rel.parts[0])
                # Scope the sweep to the papers present in this call's rows:
                # _finalize_rows also runs per-paper inside pool workers, and
                # sweeping every directory would delete other papers' panels.
                # Humanized paper directories no longer equal paper_id, so
                # derive the on-disk scope from surviving row paths as well.
                for _r in rows:
                    _scope_dirs.add(str(_r.get("paper_id") or ""))
                    _pp = _r.get("panel_path")
                    if _pp:
                        try:
                            _rel = Path(_pp).resolve().relative_to(_panels_root)
                        except ValueError:
                            continue
                        if len(_rel.parts) >= 2:
                            _scope_dirs.add(_rel.parts[0])
                for _pdir in Path(_panels_dir).iterdir():
                    if not _pdir.is_dir() or _pdir.name not in _scope_dirs:
                        continue
                    for _fdir in _pdir.iterdir():
                        if not _fdir.is_dir():
                            continue
                        if str(_fdir.resolve()) not in _ref_parents:
                            _shutil.rmtree(_fdir, ignore_errors=True)
                            _compat.logger.debug(
                                "removed orphan panel directory %s (no kept row references it)",
                                _fdir,
                            )
        except Exception:
            _compat.logger.debug("orphan panel cleanup failed", exc_info=True)

    def _apply_scope_and_taxon_flags(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Stamp paper-scope, non-plate-figure, and taxon-group review flags.

        Three v4-audit failure classes, all resolved by STAMPING (rows are
        kept, per user decision 2026-09-16 — non-paleo papers stay in the
        table but every row is flagged for review):

        1. paper_type: modern-oceanography / genomics / methods / art papers
           have no specimen-plate structure, yet the pipeline minted rows
           from their charts and maps. Classified once per paper from the
           serialized paper_metadata (title + abstract) that every row
           carries; non-paleo papers get every row flagged.
        2. non-plate figures: rows whose figure_type is a map/chart/column
           cannot hold specimen micrographs.
        3. non-radiolarian taxa: conodont / foraminifer genera mixed into
           radiolarian tables get a taxon_group label.
        """
        for r in rows:
            md = r.setdefault("metadata", {})
            # 1. paper scope (classify once per paper via first row seen)
            if not md.get("paper_type"):
                pm = r.get("paper_metadata") or {}
                md["paper_type"] = _compat._classify_paper_scope(pm)
            if md.get("paper_type") == "non_paleo":
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_paleontological_paper" not in reasons:
                    reasons.append("non_paleontological_paper")
                md["review_reasons"] = reasons
            # 2. non-plate figure types
            ft = (md.get("figure_type") or "").lower()
            if ft in {
                "map",
                "strat_column",
                "litholog_column",
                "paleogeographic_map",
                "diagram",
                "photo",
                "phylogenetic",
                "schematic",
                "reconstruction",
                "range_chart",
                "other",
            }:
                md["needs_review"] = True
                reasons = list(md.get("review_reasons") or [])
                if "non_plate_figure" not in reasons:
                    reasons.append("non_plate_figure")
                md["review_reasons"] = reasons
            # 3. companion taxon group (2026-12-20 D: single source via
            # rlpe.taxon_groups; "Radiolaria" is the default and explicit).
            sp = (r.get("species") or "").strip()
            if sp:
                group = _compat.taxon_group_for_species(sp, md)
                md["taxon_group"] = group
                if group != "Radiolaria":
                    md["needs_review"] = True
                    reasons = list(md.get("review_reasons") or [])
                    if "non_radiolarian_taxon" not in reasons:
                        reasons.append("non_radiolarian_taxon")
                    if f"non_radiolarian_taxon:{group}" not in reasons:
                        reasons.append(f"non_radiolarian_taxon:{group}")
                    md["review_reasons"] = reasons
        return rows

    @staticmethod
    def _dedup_species_panels(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Collapse rows describing the same (species, geology) record
        into one row whose ``panel_path`` is the first image and whose
        ``metadata["additional_panel_paths"]`` holds the rest.

        Grouping key: (paper_id, figure_id, species, canonical
        geology_summary). 2026-10-25 (round-6 P1): figure_id is now in
        the key — the previous (paper, species, geology) key merged the
        SAME species figured on two DIFFERENT plates into one row, and
        the second occurrence lost its figure/plate attribution (the
        collapsed ``additional_panel_paths`` carries no figure_id), so
        exported occurrence tables showed one figured specimen where
        the paper shows two. The intended "one plate, many specimens"
        collapse (Bragin Plate 1 figs 12-17) still works — those rows
        share the figure_id.

        Rows without a species or without a panel image are never
        merged (no identity / nothing to preserve), and stub rows
        (``_ingestion_*`` / RANGE_CHART anchors) are excluded — they
        are not specimen panels.
        """
        import json as _json

        def _is_stub(r: dict[str, Any]) -> bool:
            fid = r.get("figure_id") or ""
            return (
                fid.startswith("_ingestion")
                or (r.get("panel_id") == "RANGE_CHART")
                or not (r.get("panel_path") or "").strip()
            )

        def _geo_key(r: dict[str, Any]) -> str:
            gs = r.get("metadata", {}).get("geology_summary") or {}
            try:
                return _json.dumps(gs, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                return ""

        first_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            primary = first_by_key.get(key)
            if primary is None:
                first_by_key[key] = r
            else:
                extra = primary.setdefault("metadata", {}).setdefault("additional_panel_paths", [])
                pp = r.get("panel_path")
                if pp and pp not in extra:
                    extra.append(pp)
                # Preserve panel ids for traceability (panel 12, 13, ...).
                pid = r.get("panel_id")
                if pid:
                    pids = primary["metadata"].setdefault("additional_panel_ids", [])
                    if pid not in pids:
                        pids.append(pid)
                # Review flags: a merged-away row's review reasons must
                # not silently vanish.
                src_md = r.get("metadata") or {}
                if src_md.get("needs_review"):
                    dst_md = primary.setdefault("metadata", {})
                    dst_md.setdefault("needs_review", True)
                    reasons = list(dst_md.get("review_reasons") or [])
                    for reason in src_md.get("review_reasons") or []:
                        if reason not in reasons:
                            reasons.append(reason)
                    dst_md["review_reasons"] = reasons

        out: list[dict[str, Any]] = []
        seen_passthrough: set[int] = set()
        for r in rows:
            sp = (r.get("species") or "").strip()
            if _is_stub(r) or not sp:
                if id(r) not in seen_passthrough:
                    seen_passthrough.add(id(r))
                    out.append(r)
                continue
            key = (
                r.get("paper_id") or "",
                r.get("figure_id") or "",
                sp,
                _geo_key(r),
            )
            if first_by_key.get(key) is r:
                out.append(r)
        n_before = len(rows)
        n_after = len(out)
        if n_after < n_before:
            _compat.logger.info(
                "species-panel dedup: %d rows collapsed to %d "
                "(same species + same geology; extra panel images kept in "
                "metadata.additional_panel_paths)",
                n_before,
                n_after,
            )
        return out

    @staticmethod
    def _plausible_name_token(token: str) -> bool:
        """True when *token* looks like a person/institution name
        usable in a filename.

        Accepts Unicode letters with internal dots/hyphens/apostrophes
        ("Müller", "Sanz-López", "O'Dogherty"); rejects empty strings,
        tokens starting with an opening bracket (Soeka 2019's
        GROBID-parsed subtitle "(Spesies Baru ...)" → token "(Spesies"),
        tokens containing digits (page numbers, "Input2" author
        markers), and degenerate lengths. 2026-09-12: also rejects
        STRUCTURAL section names that OD metadata extraction sometimes
        leaks into the author field ("Abstract" → "Abstract_2020_..."
        panel prefixes on Thassanapak) — these are generic heading
        words no journal uses as author names.
        """
        raw = token.strip().strip(",;")
        if raw.startswith(("(", "[", "{")):
            return False
        t = raw.strip("()[]{}\"'“”«»")
        if not (2 <= len(t) <= 40):
            return False
        if any(ch.isdigit() for ch in t):
            return False
        if t.lower() in {
            "abstract",
            "highlights",
            "keywords",
            "contents",
            "graphical",
            "introduction",
            "conclusion",
            "conclusions",
        }:
            return False
        # Allow internal separators between letters only.
        core = re.sub(r"[.\-'’]", "", t)
        if not core or not core.replace(" ", "").isalpha():
            return False
        return True

    def _paper_short_name(
        self,
        paper_meta: dict[str, Any] | None,
        pdf_path: Path | None,
    ) -> str:
        """Human-readable citation prefix for panel image filenames.

        Preference order (F16): first author's first word + year
        ("Bandini_2011") → PDF filename stem before the first " - "
        ("Soeka_2019 - ... .pdf" → "Soeka_2019") → year alone → "".
        Every candidate is passed through ``_plausible_name_token``;
        the paper_id hash remains the authoritative key in the JSONL
        either way, so a skipped prefix never misattributes rows.
        """
        pm = paper_meta or {}
        year = pm.get("year")
        year_s = str(year).strip() if year else ""
        if not re.fullmatch(r"\d{4}", year_s or ""):
            year_s = ""

        authors = pm.get("authors") or []
        if authors and isinstance(authors, list) and authors[0]:
            words = str(authors[0]).split()
            first = words[0].rstrip(",").strip() if words else ""
            # 2026-09-11: a leading dotted-initial word ("M." in
            # "M. Afanasieva", "M.S." in "M.S. Afanasieva") is not a
            # usable filename token — prefer the surname that follows
            # it ("Afanasieva_2020", not "M._2020").
            if len(words) > 1 and re.fullmatch(r"(?:[^\W\d_]\.)+", first, re.UNICODE):
                first = words[1].rstrip(",").strip()
            if self._plausible_name_token(first):
                return f"{first}_{year_s}" if year_s else first

        if pdf_path is not None:
            head = pdf_path.stem.split(" - ")[0].strip()
            # Split a trailing year off the head so "Soeka_2019" stays
            # "Soeka_2019" instead of duplicating the metadata year
            # ("Soeka_2019_2019"), and so the digits don't fail the
            # name plausibility check.
            m = re.match(r"^(.*?)[_\s-]?((?:19|20)\d{2})$", head)
            stem_name = (m.group(1) if m else head).strip("_ ")
            stem_year = m.group(2) if m else ""
            use_year = year_s or stem_year
            # Journal-style multi-word heads ("Scientific Contributions
            # Oil and Gas") collapse to their first word.
            words = stem_name.split()
            if len(words) > 2:
                stem_name = words[0]
            if self._plausible_name_token(stem_name):
                return f"{stem_name}_{use_year}" if use_year else stem_name
            if use_year:
                return use_year

        return year_s

    def _apply_review_corrections(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Overlay human review corrections on finalized rows.

        Reads ``<work_dir>/corrections/corrections.jsonl`` (one JSON
        object per line, shape of the ``ReviewCorrection`` API model).
        A correction matches rows whose ``paper_id`` and ``figure_id``
        equal the entry and whose identity the entry names: a given
        ``panel_id`` must equal the row's ``panel_id``, otherwise a
        given ``panel_path`` must name the same panel file. 2026-12-14:
        the web stores ``/jobs/<id>/files/...`` URLs while rows carry
        absolute paths, so the match compares file names; the previous
        ``startswith`` prefix test that this docstring promised never
        matched a web correction (and matched the wrong rows for a
        directory-style entry). An entry with neither field keeps the
        legacy figure-wide semantics used by the CLI corrections file.
        ``corrected_species`` and ``corrected_label`` override the row
        fields; matched rows get
        ``metadata.review_corrected = True`` so the provenance trail
        shows the overlay.

        Audit 2026-09-01 CR-38: the previous ``work.parent /
        "corrections" / "corrections.jsonl"`` was off-by-one for
        ``work_dir = <project_root>/service_work`` — ``work.parent``
        resolved to ``<project_root>/service_work/..`` = ``<project_root>``,
        so the file was looked for at ``<project_root>/corrections/
        corrections.jsonl``. The CLI / GUI ``corrections`` workflow
        actually writes to ``<project_root>/service_work/corrections/
        corrections.jsonl``. Look in both locations (try the
        service_work-resident one first — that's the production
        write path; the project-root one was a Phase 53 leftover).
        """
        cfg = getattr(self, "config", None)
        if cfg is None:
            return rows
        work = Path(getattr(cfg, "work_dir", "") or cfg.resolved_output_dir())
        corr_candidates = [
            work / "corrections" / "corrections.jsonl",  # production path
            work.parent / "corrections" / "corrections.jsonl",  # legacy Phase 53 path
        ]
        corr_path: Path | None = None
        for candidate in corr_candidates:
            if candidate.exists():
                corr_path = candidate
                break
        if corr_path is None:
            return rows
        # P1 2026-12-14: submit_correction rotates corrections.jsonl once it
        # grows past 1 MB (.1 = newest ... .5 = oldest) and its own comment
        # says a restart replays that file. This loader only ever opened the
        # live file, so every rotation silently retired the history behind
        # it - human review decisions disappeared with no warning at all.
        # Replay oldest-first so a later entry still wins over an earlier one.
        corr_paths = [corr_path.with_suffix(corr_path.suffix + f".{i}") for i in range(5, 0, -1)]
        corr_paths.append(corr_path)
        corrections: list[dict[str, Any]] = []
        for one_path in corr_paths:
            if not one_path.exists():
                continue
            try:
                with one_path.open(encoding="utf-8") as fh:
                    corrections.extend(json.loads(line) for line in fh if line.strip())
            except (OSError, json.JSONDecodeError):
                _compat.logger.warning("Review corrections file unreadable: %s", one_path)
        if not corrections:
            return rows
        applied = 0
        verified = 0
        for row in rows:
            # 2026-12-14: ``panel_id`` is BOTH the match key and the
            # payload -- ``corrected_label`` below rewrites
            # ``row["panel_id"]``. Matching against the live field meant a
            # label correction changed which rows the NEXT correction
            # matched: a row relabelled "2" was then hit by the "2"
            # correction meant for another panel (both rows ended up with
            # the same species), and a species-only correction could be
            # dropped because its comparison ran against an already
            # rewritten label. Snapshot the row identity once, before any
            # overlay, and match against the snapshot.
            row_panel_id = str(row.get("panel_id") or "")
            row_panel_name = _compat._correction_basename(row.get("panel_path"))
            # 2026-12-14 (P2-10 / pipeline_b P2-7): one shared predicate, so
            # the replay agrees with the API's live flip. ``allow_suffix``
            # tolerates the exporter rename: a correction captured against
            # ``panel_01.png`` in a previous export is addressed to a row that
            # this run will name ``{属}_{种}_{年}_{作者}_{短名}_panel_01.png``.
            # Without it the documented ``panel_path`` matching silently
            # missed with no warning at all.
            for c in corrections:
                if not _compat.row_matches_correction(
                    c,
                    paper_id=str(row.get("paper_id") or ""),
                    figure_id=str(row.get("figure_id") or ""),
                    panel_id=row_panel_id,
                    panel_name=row_panel_name,
                    allow_suffix=True,
                ):
                    continue
                changed = False
                # 2026-12-14 (pipeline_b P2-5): this was ``if c.get(
                # "corrected_species")``, i.e. a truthiness test, so an empty
                # string could never clear a wrong species - the row kept the
                # OCR/LLM value no matter what the reviewer submitted.
                # The API writes ``model_dump()``, which emits
                # ``"corrected_species": null`` on every correction that has no
                # species opinion (an image-verified-only row), so ``None`` must
                # keep meaning "no opinion" or every verification would wipe the
                # species. ``""`` is the API's explicit "this row has no
                # species" signal and now clears the field.
                if c.get("corrected_species") is not None:
                    _new_species = str(c["corrected_species"]).strip()
                    row["species"] = _new_species
                    if _new_species:
                        # 2026-09-28 (F3): 用户手工 corrected_species 走中央 sanitize
                        # 二次校验,避免人工值带 watermark/verdict echo 渗入导出
                        _compat.sanitize_species_for_writer(row)
                    changed = True
                if c.get("corrected_label"):
                    row["panel_id"] = c["corrected_label"]
                    changed = True
                # 2026-11-01 (W0-1): replay the human verification bit too.
                # The API writes ``image_verified`` into every corrections
                # row (ReviewCorrection.model_dump), but this replay only
                # restored species/label — a re-run lost every "Mark
                # verified" decision, so the verification state survived
                # only in the live API cache. Mirror the API cache-flip
                # semantics: None = no opinion, True/False = set the bit.
                if c.get("image_verified") is not None:
                    md0 = row.setdefault("metadata", {})
                    md0["image_verified"] = bool(c["image_verified"])
                    verified += 1
                    changed = True
                if changed:
                    md = row.setdefault("metadata", {})
                    md["review_corrected"] = True
                    applied += 1
        if applied:
            _compat.logger.info(
                "Applied %d review corrections (%d image_verified flips) from %s",
                applied,
                verified,
                corr_path,
            )
        return rows
