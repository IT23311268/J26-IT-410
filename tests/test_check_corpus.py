"""Tests for the corpus checker — scripts/check_corpus.py.

The checker is how "does this generalise?" stops being an opinion. It
has to earn that: a checker that cannot see the bugs it was written for
is worse than none, because a clean run would be taken as evidence.

So these tests reintroduce each bug found so far and assert the checker
notices, then assert it stays quiet on the fixed code.
"""

from collections import defaultdict
from pathlib import Path

import pytest

import ingestion.layout as layout
from scripts.check_corpus import check_page
from tests.test_charts import _build_table_and_chart_pdf


def _flags(pdf: Path) -> list[str]:
    regions = layout.extract_regions(pdf, "x")
    by_page: dict[int, list] = defaultdict(list)
    for region in regions:
        by_page[region.bbox.page].append(region)
    return [p for n in sorted(by_page) for p in check_page(n, by_page[n])]


@pytest.fixture
def page(tmp_path: Path) -> Path:
    return _build_table_and_chart_pdf(tmp_path / "page.pdf")


def test_a_correctly_parsed_page_raises_nothing(page: Path):
    assert _flags(page) == []


def test_it_catches_labels_left_outside_a_figure(page: Path, monkeypatch):
    """Reintroduce the bug: with no halo, the chart's ticks and axis
    title scatter into BODY regions again."""
    monkeypatch.setattr(layout, "FIGURE_HALO", 0.0)
    assert any("tiny BODY regions" in f for f in _flags(page))


def test_it_catches_a_table_swallowing_a_figure(page: Path, monkeypatch):
    """Reintroduce the other bug: let a chart's axes count as table
    rules and the table's box grows down over the chart."""
    monkeypatch.setattr(layout, "_rule_belongs_to_a_figure", lambda rule, figs: False)
    assert any("overlap" in f for f in _flags(page))


def test_it_reports_a_page_with_no_text_layer(tmp_path: Path):
    """Not a bug — the honest signal that a page needs Box 8."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    path = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    c.rect(60, 60, 490, 700, fill=1)
    c.showPage()
    c.save()

    assert any("no-text-layer" in f for f in _flags(path))


def test_short_prose_away_from_a_figure_is_not_flagged(tmp_path: Path):
    """The scatter signature is short text *crowded around an artifact*.
    A page of short lines on its own must not raise it, or the checker
    cries wolf and stops being read."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    path = tmp_path / "list.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    c.rect(72, 520, 450, 220)  # a figure, high on the page
    c.setFont("Helvetica", 10)
    for i in range(10):  # a short list far below it
        c.drawString(72, 400 - i * 16, f"Item {i}")
    c.showPage()
    c.save()

    assert not any("tiny BODY regions" in f for f in _flags(path))


# --- the missed gutter (DPR pages 2 and 3) ---------------------------------


def _two_column_page_under_a_tall_figure(path: Path) -> Path:
    """Two columns beneath a full-width figure tall enough to hide them."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    page_w, page_h = letter
    margin, gutter = 54.0, 30.0
    col_w = (page_w - 2 * margin - gutter) / 2

    c = canvas.Canvas(str(path), pagesize=letter)
    y = page_h - margin
    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "Dense Passage Retrieval")
    y -= 26

    c.setLineWidth(0.8)
    c.rect(margin, y - 400, page_w - 2 * margin, 400)
    for k in range(1, 6):
        c.line(margin + k * 80, y - 394, margin + k * 80, y - 6)
    c.setFont("Helvetica", 8)
    c.drawString(margin, y - 412, "Figure 1: a full-width plot.")
    y -= 430

    for x in (margin, margin + col_w + gutter):
        yy = y
        c.setFont("Helvetica", 9)
        for i in range(8):
            c.drawString(x, yy, f"dense passage retrieval line {i}")
            yy -= 12
    c.showPage()
    c.save()
    return path


def _gutters_before_the_fix(blocks, page_width):
    """find_gutters as it was: every block votes in the rough pass."""
    rough = layout._low_coverage_runs(blocks, page_width, layout.GUTTER_ROUGH_RATIO)
    if not rough:
        return []
    columns = layout.columns_from_gutters(rough, page_width)
    within = [b for b in blocks if not layout._crosses_columns(b, columns)]
    return layout._low_coverage_runs(within, page_width, layout.GUTTER_STRICT_RATIO)


def test_it_catches_a_gutter_the_detector_missed(tmp_path: Path, monkeypatch):
    """Reintroduce the bug: with artifacts voting in the rough pass, the
    figure fills the gutter bin and the page reads as one column."""
    page = _two_column_page_under_a_tall_figure(tmp_path / "missed.pdf")
    monkeypatch.setattr(layout, "find_gutters", _gutters_before_the_fix)
    assert any("corridor runs down the page" in f for f in _flags(page))


def test_the_fixed_detector_leaves_that_page_clean(tmp_path: Path):
    page = _two_column_page_under_a_tall_figure(tmp_path / "fixed.pdf")
    assert not any("corridor runs down the page" in f for f in _flags(page))


def test_a_single_column_page_is_not_flagged_for_a_missing_gutter(tmp_path: Path):
    """One column with no corridor is one column, not a missed gutter."""
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    path = tmp_path / "single.pdf"
    page_w, page_h = letter
    c = canvas.Canvas(str(path), pagesize=letter)
    y = page_h - 54
    c.setFont("Helvetica", 10)
    for i in range(40):
        c.drawString(54, y, "A single column of running text set the full width, %d." % i)
        y -= 13
    c.showPage()
    c.save()
    assert not any("corridor runs down the page" in f for f in _flags(path))
