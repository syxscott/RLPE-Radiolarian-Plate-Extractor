"""Table behavior for ResultsTab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QTableWidgetItem,
)

from .. import i18n
from ..constants import (
    RESULT_COLUMNS,
)
from .helpers import (
    _row_key,
)


class _ResultsTableMixin:
    if TYPE_CHECKING:
        _all_rows: Any
        _count_label: Any
        _family_filter: Any
        _has_pbdb: Any
        _log: Any
        _preview: Any
        _render_detail: Any
        _reset_detail_pane: Any
        _row_lookup: Any
        _search_edit: Any
        _species_filter: Any
        _table: Any
        _view_rebuild_timer: Any

    def _refresh_filter_options(self) -> None:
        # Rebuild species + family dropdowns from current rows
        species = sorted({r.get("species", "") for r in self._all_rows if r.get("species")})
        families = sorted(
            {
                (((r.get("metadata") or {}).get("paleodb") or {}).get("taxonomy") or {}).get(
                    "family"
                )
                for r in self._all_rows
                if ((r.get("metadata") or {}).get("paleodb") or {}).get("taxonomy")
            }
        )
        families = [f for f in families if f]
        self._species_filter.blockSignals(True)
        self._species_filter.clear()
        # filter logic compares against "__ALL__" instead of
        # the translated label text.
        self._species_filter.addItem(i18n._tr("restab.filter.all"), userData="__ALL__")
        # audit 2026-10-22 (defect 1): ``addItems(species)`` creates
        # items with ``userData = None``, so ``currentData()`` was
        # ALWAYS None and ``_filter_rows`` never saw a species filter
        # — the dropdown was a no-op. Store the species name as the
        # item's userData so the filter actually bites.
        for sp in species:
            self._species_filter.addItem(sp, userData=sp)
        self._species_filter.setCurrentIndex(0)
        self._species_filter.blockSignals(False)

        self._family_filter.blockSignals(True)
        self._family_filter.clear()
        self._family_filter.addItem(i18n._tr("restab.filter.all"), userData="__ALL__")
        # Same fix as the species dropdown above — the family filter
        # was equally dead without a userData.
        for fam in families:
            self._family_filter.addItem(fam, userData=fam)
        self._family_filter.setCurrentIndex(0)
        self._family_filter.blockSignals(False)

    def _filter_rows(self) -> list[dict[str, Any]]:
        search = self._search_edit.text().lower().strip()
        # ("__ALL__", "__ANY__", "yes", "no") instead of the
        # translated label text. Previously the comparison was
        # against the literal English "(all)"/"(any)"/"yes"/"no"
        # strings, which silently dropped every row after a
        # language switch.
        species_filter = self._species_filter.currentData() or ""
        if species_filter == "__ALL__":
            species_filter = ""
        family_filter = self._family_filter.currentData() or ""
        if family_filter == "__ALL__":
            family_filter = ""
        has_pbdb = self._has_pbdb.currentData() or "__ANY__"
        out: list[dict[str, Any]] = []
        for r in self._all_rows:
            if search:
                blob = " ".join(
                    [
                        str(r.get("species") or ""),
                        str(r.get("panel_id") or ""),
                        str(r.get("caption_snippet") or ""),
                        str(r.get("label_text") or ""),
                        (
                            ((r.get("metadata") or {}).get("paleodb") or {}).get("taxonomy") or {}
                        ).get("family")
                        or "",
                    ]
                ).lower()
                if search not in blob:
                    continue
            if species_filter and r.get("species") != species_filter:
                continue
            if family_filter:
                fam = (((r.get("metadata") or {}).get("paleodb") or {}).get("taxonomy") or {}).get(
                    "family"
                )
                if fam != family_filter:
                    continue
            if has_pbdb != "__ANY__":
                pbdb = (r.get("metadata") or {}).get("paleodb")
                want = has_pbdb == "yes"
                # the truthy dict from pbdb.get("taxonomy"). Without
                # bool(), `True != {'family': 'F1'}` is True and the
                # row is dropped even when it has PBDB data.
                have = bool(pbdb is not None and pbdb.get("looked_up") and pbdb.get("taxonomy"))
                if want != have:
                    continue
            out.append(r)
        return out

    def _refresh_view(self) -> None:
        """Debounced entry point for user-driven view rebuilds.

        M-14 fix: instead of rebuilding the full table synchronously on
        every keystroke or filter change, fire the 200 ms single-shot
        timer. The timer callback runs the actual expensive work. This
        keeps the GUI responsive at 20,000 rows.
        """
        if not self._view_rebuild_timer.isActive():
            self._view_rebuild_timer.start()

    def _do_refresh_view(self) -> None:
        """Actual table refresh — called either directly (load_job) or
        after the 200 ms debounce (user interactions).

        M-14 fix: the entry-point wrapper debounces; this method
        contains the synchronous work that was previously in the entry
        point.
        """
        # M-6: rebuild the stable key → index lookup first so
        # _on_row_selected can find live rows immediately after.
        #
        # audit 2026-10-22 (defect 4): the lookup must be built AFTER
        # the filtered rows are known — it indexes the VISIBLE rows,
        # so the index it returns is a table row index.
        rows = self._filter_rows()
        self._filtered_rows = rows
        self._build_row_lookup()
        # Phase 56 audit: use i18n template with placeholders so the
        # count label translates on language switch (previously a bare
        # English f-string).
        self._count_label.setText(
            i18n._tr("restab.count").format(shown=len(rows), total=len(self._all_rows))
        )
        # Populate table
        self._table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            for c_idx, col in enumerate(RESULT_COLUMNS):
                value = self._extract_column(row, col.key)
                item = QTableWidgetItem(str(value) if value is not None else "—")
                # M-6: store stable identity keys ONLY on the first
                # column's item so _on_row_selected can do a live-row
                # lookup instead of reading the stale QVariant copy.
                if c_idx == 0:
                    item.setData(Qt.UserRole + 1, row.get("paper_id") or "")
                    item.setData(Qt.UserRole + 2, row.get("figure_id") or "")
                    item.setData(Qt.UserRole + 3, row.get("panel_path") or "")
                    item.setData(Qt.UserRole, row)
                if col.key == "confidence" and isinstance(value, (int, float)):
                    # audit 2026-10-22 (defect 11): the detail pane
                    # shows the confidence as a PERCENTAGE ("85%") —
                    # the table used to show the raw 0..1 float
                    # ("0.85"), so the same number read differently
                    # in two places. Use the percentage here too; the
                    # column-header tooltip states the unit.
                    item.setText(f"{float(value) * 100:.0f}%")
                if col.key == "species":
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self._table.setItem(r_idx, c_idx, item)
        if rows:
            self._table.selectRow(0)
            # audit 2026-10-22 (defect 7): when the selected row index
            # does not change (0 → 0 after a re-filter) Qt does NOT
            # emit ``itemSelectionChanged`` → ``_on_row_selected``
            # never ran and the detail pane kept showing the PREVIOUS
            # row's HTML. Force the refresh explicitly.
            self._on_row_selected()
        else:
            # The filter / search matched nothing — clear the detail
            # pane instead of leaving the last selected row's HTML on
            # screen (it was only ever cleared by ``load_job``).
            self._table.clearSelection()
            self._reset_detail_pane()

    def _extract_column(self, row: dict[str, Any], key: str) -> Any:
        """Pull a display value out of a result row dict."""
        if key == "family":
            # "or {}" at each hop: dict.get(k, default) only applies the
            # default when the key is MISSING — real rows carry
            # "taxonomy": null (PBDB reverse-fallback miss), which made
            # this chain raise AttributeError and kill the whole
            # results-table refresh (2026-09-04 user report).
            return (((row.get("metadata") or {}).get("paleodb") or {}).get("taxonomy") or {}).get(
                "family"
            )
        if key == "country":
            geo = (row.get("metadata") or {}).get("geology_links") or []
            for g in geo:
                if g.get("country"):
                    return g["country"]
            return None
        if key == "biozone":
            geo = (row.get("metadata") or {}).get("geology_links") or []
            for g in geo:
                if g.get("biozone"):
                    return g["biozone"]
            return None
        if key == "coord":
            geo = (row.get("metadata") or {}).get("geology_links") or []
            for g in geo:
                if g.get("latitude") is not None and g.get("longitude") is not None:
                    # audit 2026-07-26 M10: lat/lon may arrive as strings
                    # (e.g. "12.345N") from some extractors; :.3f on a str
                    # raises TypeError. Coerce to float and fall back to
                    # the raw value on failure.
                    try:
                        return f"{float(g['latitude']):.3f}, {float(g['longitude']):.3f}"
                    except (TypeError, ValueError):
                        return f"{g['latitude']}, {g['longitude']}"
            return None
        # pipeline output, NOT at the row top level (which is None).
        # Before the fix, the Page column always showed "—" because
        # the code fell through to ``row.get("page_index")`` which
        # returned None for every pipeline-produced row.
        if key == "page_index":
            return (row.get("metadata") or {}).get("page_index")
        return row.get(key)

    @staticmethod
    def _resolve_figure_image_path(row: dict[str, Any]) -> Path | None:
        """Pick the figure-level image path for a row, preferring top-level.

        Audit 2026-08-20 (M-3): the previous lookup only checked
        ``row["metadata"]["figure_image_path"]``. :class:`PanelRecord`
        and :class:`PipelineWorker` (Phase 5D / 6A) emit
        ``figure_image_path`` at the row top-level too — a real-data
        regression: 100% of post-Phase-5D rows had the field at the
        top level only, so the preview silently rendered nothing.

        Resolution order:

        1. ``row["figure_image_path"]`` — top-level (canonical in v1.1.0).
        2. ``row["metadata"]["figure_image_path"]`` — pre-v1.1.0 fallback.
        3. ``row["metadata"]["primary_image"]`` — older fallback.
        4. ``row["metadata"]["image_path"]`` — legacy schema field.

        Returns the first path whose ``Path(...).exists()`` is True,
        or ``None`` if none of the candidates point at a real file.
        """
        if not isinstance(row, dict):
            return None
        md = row.get("metadata") or {}
        candidates: list[Any] = [
            row.get("figure_image_path"),
            md.get("figure_image_path"),
            md.get("primary_image"),
            md.get("image_path"),
        ]
        for v in candidates:
            if v is None:
                continue
            if isinstance(v, (str, os.PathLike)):
                try:
                    p = Path(str(v))
                except Exception:
                    continue
                if p.exists():
                    return p
        return None

    def _build_row_lookup(self) -> None:
        """Rebuild ``self._row_lookup`` from the rows currently SHOWN.

        M-6 fix: used to look up live row dicts in ``_on_row_selected``
        instead of reading a stale QVariant copy from the
        QTableWidgetItem. The lookup key is ``(paper_id, figure_id,
        panel_path)`` — the same triple the flip worker matches on.

        audit 2026-10-22 (defect 4): the lookup used to be built over
        ``self._all_rows`` while the TABLE is filled from
        ``self._filtered_rows``. The two index spaces diverge as soon
        as a filter or a search narrows the view, so the bbox-click
        handler took an all-rows index and used it as a table row
        index → clicking the bbox of panel A selected panel B.
        The lookup is now built over the VISIBLE rows, so the index it
        returns IS the table row index and both callers agree.
        """
        self._row_lookup.clear()
        for idx, r in enumerate(self._filtered_rows):
            key = _row_key(
                r.get("paper_id"),
                r.get("figure_id"),
                r.get("panel_path"),
            )
            self._row_lookup[key] = idx

    def _on_preview_bbox_clicked(self, bbox_data: dict) -> None:
        """Select the table row that a clicked bbox overlay belongs to.

        audit 2026-10-14 (GUI-F3): ``ImagePreviewWidget.bbox_clicked``
        was emitted on every overlay click but had no receiver, so
        clicking a bbox was a silent no-op. The overlay items store the
        whole row dict as ``data(0)`` (``set_bboxes([row])``), so the
        clicked dict carries the same (paper_id, figure_id, panel_path)
        triple ``_row_lookup`` is keyed on — look the row up, scroll to
        it and select it. ``_on_row_selected`` (wired to
        ``itemSelectionChanged``) then re-renders the detail pane.

        audit 2026-10-22 (defect 4): the key is now normalised through
        :func:`_row_key` (the click path used ``str(...)`` while the
        lookup kept the raw values, so a numeric ``paper_id`` never
        matched) and the index is a TABLE row index because
        ``_row_lookup`` is built over the visible rows.
        """
        if not isinstance(bbox_data, dict):
            return
        key = _row_key(
            bbox_data.get("paper_id"),
            bbox_data.get("figure_id"),
            bbox_data.get("panel_path"),
        )
        idx = self._row_lookup.get(key)
        if idx is None:
            self._log.debug("bbox click: no row matches key %r", key)
            return
        if idx >= self._table.rowCount():
            # Stale lookup (the filter changed between the click and
            # the lookup) — nothing sensible to select.
            self._log.debug("bbox click: row %d is outside the table", idx)
            return
        item = self._table.item(idx, 0)
        if item is None:
            return
        self._table.scrollToItem(item, QAbstractItemView.EnsureVisible)
        self._table.selectRow(idx)

    def _on_row_selected(self) -> None:
        items = self._table.selectedItems()
        if not items:
            return
        # M-6 fix: read stable keys from the item, look up the live
        # row in _row_lookup, and render that — never the QVariant
        # copy stored via setData(UserRole, row) which goes stale
        # after _flip_image_verified mutates _all_rows in place.
        #
        # audit 2026-10-22 (defect 4): the identity triple is only
        # stored on column 0, so pick the column-0 item explicitly
        # (``selectedItems()`` does not guarantee an order).
        item = next((i for i in items if i.column() == 0), items[0])
        paper_id = item.data(Qt.UserRole + 1)
        figure_id = item.data(Qt.UserRole + 2)
        panel_path = item.data(Qt.UserRole + 3)
        key = _row_key(paper_id, figure_id, panel_path)
        idx = self._row_lookup.get(key)
        if idx is None:
            return
        # ``_row_lookup`` indexes the VISIBLE rows (see
        # ``_build_row_lookup``) — the filtered list holds the very
        # same dict objects as ``_all_rows``, so the live mutation
        # done by ``_flip_image_verified`` is still visible here.
        row = self._filtered_rows[idx]
        self._render_detail(row)
        # Load image preview. audit 2026-07-31: the row bbox is in
        # PAGE/FIURE coordinates but panel_path is a PANEL CROP —
        # overlaying page coords on the crop drew rectangles far
        # outside the image (real data: 4/5 rows invisible). Prefer
        # the figure-level image for bbox overlays; a crop is shown
        # without overlays.
        #
        # Audit 2026-08-20 (M-3): delegate to the helper which also
        # honours the top-level ``figure_image_path`` key the pipeline
        # emits (the metadata-only lookup missed those rows).
        figure_img = self._resolve_figure_image_path(row)
        if figure_img is not None:
            self._preview.set_image(figure_img)
            self._preview.set_bboxes([row])  # bbox is figure-level
            return
        panel_path = row.get("panel_path")
        if panel_path:
            p = Path(panel_path)
            if p.exists():
                self._preview.set_image(p)
                # crop coords are NOT page coords — no overlay
                self._preview.set_bboxes([])
                return
        self._preview.clear()
        self._preview.set_bboxes([])
