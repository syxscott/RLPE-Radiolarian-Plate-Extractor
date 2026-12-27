"""Tests for human-readable output directory and panel image names."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from rlpe._pipeline.output_naming import figure_slug, paper_slug


def test_paper_slug_uses_pdf_stem():
    pdf = Path("/papers/Carter & Orchard 2013 Carnian-Norian.pdf")
    assert paper_slug(pdf, {}) == "Carter_Orchard_2013_Carnian-Norian"


def test_figure_slug_prefers_caption_number():
    assert figure_slug("od_plate_hash_p020_pl08", "Fig. 8 Facing page.", "8") == "Fig_8"
    assert figure_slug("od_fig_hash_p015_25", "Fig. 5 Radiolarians", "5") == "Fig_5"
    assert figure_slug("od_fig_hash_p004_01", "TABLE 1. Distribution", "1") == "Table_1"


def test_figure_slug_falls_back_to_figure_id():
    assert figure_slug("od_plate_hash_p020_pl08", "", None) == "Plate_08"
    assert figure_slug("od_fig_hash_p015_25", "", None) == "Page_015_Fig_25"


def test_panel_image_name_uses_first_author_not_paper_short_name(tmp_path):
    from rlpe.pipeline import RadiolarianPipeline

    panel_dir = tmp_path / "panels" / "paper-id" / "figure-id"
    panel_dir.mkdir(parents=True)
    panel = panel_dir / "panel_01.png"
    Image.new("RGB", (8, 8), "white").save(panel)
    row = {
        "paper_id": "paper-id",
        "figure_id": "figure-id",
        "panel_id": "1",
        "species": "Genus alpha",
        "panel_path": str(panel),
        "paper_metadata": {"year": 2013, "authors": []},
        "metadata": {},
    }
    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pdf = Path("/papers/Carter & Orchard 2013 Carnian-Norian.pdf")

    pipe._rename_panel_images_to_species([row], pdf)

    assert Path(row["panel_path"]).name == "Genus_alpha_2013_Carter_panel_01.png"


def test_humanize_output_directories_moves_and_rewrites_paths(tmp_path):
    from rlpe.config import PipelineConfig
    from rlpe.pipeline import RadiolarianPipeline

    pipe = RadiolarianPipeline.__new__(RadiolarianPipeline)
    pipe.config = PipelineConfig(pdf_dir=tmp_path, work_dir=tmp_path / "work")
    out = pipe.config.resolved_output_dir()
    old_panel_dir = out / "panels" / "paper-id" / "od_plate_hash_p020_pl08"
    old_panel_dir.mkdir(parents=True)
    panel = old_panel_dir / "panel_01.png"
    Image.new("RGB", (8, 8), "white").save(panel)
    old_od_dir = out / "od_output" / "paper-id"
    old_od_dir.mkdir(parents=True)
    od_image = old_od_dir / "imageFile20.png"
    Image.new("RGB", (8, 8), "white").save(od_image)
    row = {
        "paper_id": "paper-id",
        "figure_id": "od_plate_hash_p020_pl08",
        "panel_id": "1",
        "species": "Genus alpha",
        "panel_path": str(panel),
        "caption_text": "Fig. 8 Facing page.",
        "paper_metadata": {"year": 2013, "authors": []},
        "metadata": {"figure_image_path": str(od_image)},
    }

    pipe._humanize_output_directories([row], Path("/papers/Carter & Orchard 2013 Carnian-Norian.pdf"))

    new_panel = out / "panels" / "Carter_Orchard_2013_Carnian-Norian" / "Fig_8" / "panel_01.png"
    new_od = out / "od_output" / "Carter_Orchard_2013_Carnian-Norian" / "imageFile20.png"
    assert new_panel.exists()
    assert new_od.exists()
    assert row["panel_path"] == str(new_panel)
    assert row["metadata"]["figure_image_path"] == str(new_od)
