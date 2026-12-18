"""A full-width figure or table must not hide the gutter beneath it.

This is the DPR failure (arXiv:2004.04906, pages 2 and 3), reproduced on
a page we build so the correct answer is known.

x_coverage weights a block by its height, so one tall artifact spanning
both columns pours its whole height into the gutter bin and fills the
notch that pass 1 looks for. Past 0.50 of peak, find_gutters returned
nothing, the page read as one column, and the columns interleaved in the
reading order. Only text votes in pass 1 now.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from ingestion.layout import extract_regions, find_gutters, x_coverage
from schema.ingestion_schema_v1 import RegionType

PAGE_W, PAGE_H = letter
MARGIN = 54.0
GUTTER = 30.0
COL_W = (PAGE_W - 2 * MARGIN - GUTTER) / 2
LEFT_X = MARGIN
RIGHT_X = MARGIN + COL_W + GUTTER
GUTTER_MID = int(MARGIN + COL_W + GUTTER / 2)


def _column(c: canvas.Canvas, x: float, y: float, marker: str, n: int) -> float:
    c.setFont("Helvetica", 9)
    for i in range(n):
        c.drawString(x, y, f"{marker} dense passage retrieval line {i}")
        y -= 12.0
    return y


def _page(path: Path, figure_height: float, column_lines: int) -> Path:
    """Two columns, optionally under a full-width figure of a given height."""
    c = canvas.Canvas(str(path), pagesize=letter)
    y = PAGE_H - MARGIN
    c.setFont("Helvetica-Bold", 16)
    c.drawString(MARGIN, y, "Dense Passage Retrieval")
    y -= 26

    if figure_height:
        c.setLineWidth(0.8)
        c.rect(MARGIN, y - figure_height, PAGE_W - 2 * MARGIN, figure_height)
        for k in range(1, 6):
            c.line(MARGIN + k * 80, y - figure_height + 6, MARGIN + k * 80, y - 6)
        c.setFont("Helvetica", 8)
        c.drawString(MARGIN, y - figure_height - 12, "Figure 1: a full-width plot.")
        y = y - figure_height - 30

    _column(c, LEFT_X, y, "ALPHA", column_lines)
    _column(c, RIGHT_X, y, "GAMMA", column_lines)
    c.showPage()
    c.save()
    return path


@pytest.mark.parametrize(
    "figure_height,column_lines",
    [(0, 28), (120, 20), (260, 14), (400, 8), (520, 5)],
    ids=["no-figure", "120pt", "260pt", "400pt", "520pt"],
)
def test_the_gutter_survives_a_full_width_figure(
    tmp_path, figure_height, column_lines
):
    """Whatever the figure's height, the page still has one gutter.

    260 pt is where this used to break: at that height the gutter bin
    reaches 0.589 of peak coverage, past the 0.50 rough threshold.
    """
    regions = extract_regions(_page(tmp_path / "p.pdf", figure_height, column_lines), "t")
    columns = {r.column_index for r in regions if r.column_index is not None}
    assert columns == {0, 1}, f"figure {figure_height}pt collapsed the page to one column"


def test_a_tall_figure_really_does_swamp_the_raw_coverage(tmp_path):
    """The bug was real: show the profile the old pass 1 was reading.

    If this stops holding, the fix above is no longer being tested by
    the parametrised case and the thresholds want re-measuring.
    """
    import pymupdf

    import ingestion.layout as layout

    page = pymupdf.open(_page(tmp_path / "tall.pdf", 400, 8))[0]
    page_blocks = page.get_text("dict")["blocks"]
    text_blocks = [b for b in page_blocks if b.get("type") == 0 and layout._block_text(b)]
    blocks = [b for b in page_blocks if b.get("type") == 1 or layout._block_text(b)]
    blocks.extend(layout.vector_figure_blocks(page, text_blocks))

    coverage = x_coverage(blocks, page.rect.width)
    assert coverage[GUTTER_MID] / max(coverage) > 0.50

    # ... and the same blocks, text only, drop back under it.
    text_only = x_coverage([b for b in blocks if b.get("lines")], page.rect.width)
    assert text_only[GUTTER_MID] / max(text_only) < 0.50


def test_reading_order_is_not_shredded_by_a_tall_figure(tmp_path):
    """The symptom that made this visible: ALPHA ... GAMMA, not ALPHA GAMMA
    ALPHA GAMMA."""
    regions = extract_regions(_page(tmp_path / "order.pdf", 400, 8), "t")
    markers = [
        r.text.split()[0]
        for r in sorted(regions, key=lambda r: r.order_index)
        if r.text.strip().startswith(("ALPHA", "GAMMA"))
    ]
    assert markers, "no column text was read at all"
    flips = sum(1 for a, b in zip(markers, markers[1:]) if a != b)
    assert flips <= 1, f"columns interleaved: {markers}"


def test_a_single_column_page_still_reports_no_gutter(tmp_path):
    """The fix must not invent a gutter where there is none."""
    path = tmp_path / "single.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    y = PAGE_H - MARGIN
    c.setFont("Helvetica", 10)
    for i in range(40):
        c.drawString(MARGIN, y, "A single column of running text, line %d, set full width." % i)
        y -= 13
    c.showPage()
    c.save()

    import pymupdf

    page = pymupdf.open(path)[0]
    blocks = [b for b in page.get_text("dict")["blocks"] if b.get("type") == 0]
    assert find_gutters(blocks, page.rect.width) == []


def test_a_page_with_no_text_has_no_gutters(tmp_path):
    """Text is what votes now, so a page with none must not crash."""
    path = tmp_path / "blank.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    c.rect(MARGIN, 300, PAGE_W - 2 * MARGIN, 200)
    c.showPage()
    c.save()

    import pymupdf

    page = pymupdf.open(path)[0]
    blocks = page.get_text("dict")["blocks"]
    assert find_gutters(blocks, page.rect.width) == []


def test_the_figure_is_still_found_as_an_artifact(tmp_path):
    """Excluding artifacts from pass 1 must not stop them being detected."""
    regions = extract_regions(_page(tmp_path / "fig.pdf", 300, 12), "t")
    assert any(r.region_type is RegionType.FIGURE for r in regions)
