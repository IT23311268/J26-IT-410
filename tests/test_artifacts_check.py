"""Artifact extraction and linking measurement — examiner item 15.

The ground truth here is the paper's own figure and table numbering,
read from the raw text. These tests pin that it is read correctly and
that the two things it could get wrong -- miscounting, and calling a
correct empty edge a miss -- behave as claimed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from evaluation.artifacts_check import Result, check, labels_in, raw_text


# --------------------------------------------------- reading the labels

def test_labels_in_reads_the_forms_papers_print():
    text = ("As shown in Figure 1 and Fig. 2, and again in fig.3, "
            "while Table 1 and Tbl. 2 report the numbers.")
    found = labels_in(text)
    assert found["figure"] == {1, 2, 3}
    assert found["table"] == {1, 2}


def test_labels_in_is_case_insensitive():
    assert labels_in("figure 4 FIGURE 5 Figure 6")["figure"] == {4, 5, 6}


def test_labels_in_counts_each_number_once():
    """A figure cited five times is still one figure."""
    text = "Figure 1 ... Figure 1 ... see Figure 1 again"
    assert labels_in(text)["figure"] == {1}


def test_labels_in_ignores_words_that_merely_start_the_same():
    assert labels_in("the figurative table of contents")["figure"] == set()
    assert labels_in("figurehead 3")["figure"] == set()


def test_labels_in_finds_nothing_in_text_without_figures():
    found = labels_in("A paper with no exhibits at all.")
    assert found == {"figure": set(), "table": set()}


# -------------------------------------------------- end to end on a PDF

@pytest.fixture
def paper_with_a_figure(tmp_path: Path) -> Path:
    """One page: prose, a drawn figure, its caption, and a citation."""
    pdf = tmp_path / "p.pdf"
    width, height = letter
    c = canvas.Canvas(str(pdf), pagesize=letter)
    c.setFont("Helvetica", 10)
    y = height - 72
    c.drawString(72, y, "Retrieval accuracy is reported in Figure 1 below.")
    y -= 30
    c.setLineWidth(0.8)
    c.rect(72, y - 180, width - 144, 180)
    for k in range(1, 6):
        c.line(72 + k * 70, y - 172, 72 + k * 70, y - 8)
    y -= 196
    c.setFont("Helvetica", 8)
    c.drawString(72, y, "Figure 1: top-k retrieval accuracy.")
    c.setFont("Helvetica", 10)
    y -= 30
    for i in range(6):
        c.drawString(72, y, f"Body line {i} discussing the result at length.")
        y -= 14
    c.showPage()
    c.save()
    return pdf


def test_raw_text_reads_the_page(paper_with_a_figure: Path):
    assert "Figure 1" in raw_text(paper_with_a_figure)


def test_check_matches_the_figure_by_its_number(paper_with_a_figure: Path):
    res = check(paper_with_a_figure)
    assert res.expected["figure"] == {1}
    assert res.scoreable
    assert res.matched == 1
    assert res.missing == set()


def test_check_returns_a_result_for_a_page_with_no_artifacts(tmp_path: Path):
    pdf = tmp_path / "plain.pdf"
    c = canvas.Canvas(str(pdf), pagesize=letter)
    c.setFont("Helvetica", 11)
    c.drawString(72, letter[1] - 72, "Prose only, with no exhibits.")
    c.showPage()
    c.save()
    res = check(pdf)
    assert res.total_expected == 0
    assert not res.scoreable
    assert res.empty_but_cited == 0


def test_crops_are_written_where_asked(paper_with_a_figure: Path,
                                       tmp_path: Path):
    """image_path is stored relative to the run's output root, so a
    naive copy silently writes nothing."""
    crops = tmp_path / "crops"
    check(paper_with_a_figure, crop_dir=crops)
    assert list(crops.glob("*.png"))


# ------------------------------------------------------- the result type

def test_result_matches_by_number_not_by_count():
    """Seven found against eight expected is not seven of the right
    ones. Matching by number also says which one is missing."""
    r = Result("x",
               expected={"figure": {1, 2, 3}, "table": {1, 2}},
               found={"figure": {1, 2, 9}, "table": {1}})
    assert r.total_expected == 5
    assert r.matched == 3                       # figure 1, 2 and table 1
    assert r.missing == {("figure", 3), ("table", 2)}
    assert r.numbered == 4                      # figure 9 is a false one


def test_a_document_that_numbers_nothing_is_not_scored():
    """A lecture deck has figures and does not caption them
    "Figure 1:", so this method has no ground truth for it. Counting
    its artifacts as false positives measures the method, not the
    stage -- it read as precision 0.183 across the author's corpus."""
    r = Result("slides.pdf", expected={"figure": set(), "table": set()},
               found={"figure": set(), "table": set()}, emitted_total=44)
    assert not r.scoreable


def test_a_document_that_numbers_anything_is_scored():
    r = Result("paper.pdf", expected={"figure": {1}, "table": set()})
    assert r.scoreable


def test_an_empty_edge_is_not_a_miss_when_the_text_never_names_it():
    """Box 7 returns no edge rather than guessing, and that is correct
    for an artifact the paper never refers to. Counting every empty
    edge as a failure would punish the design choice instead of
    measuring it."""
    r = Result("x", empty_edges=4, empty_but_cited=0)
    assert r.empty_edges == 4
    assert r.empty_but_cited == 0


def test_crop_names_are_legal_on_windows():
    """Artifact ids are namespaced with "::", which is a legal
    filename on Linux and an OSError on Windows -- the crops wrote
    fine in development and the test failed on the author's machine."""
    from evaluation.artifacts_check import _crop_name

    name = _crop_name(Path("2004.04906v3-6d06ffdf.pdf"), "chk::artifact::0")
    assert ":" not in name
    assert not set(name) & set('<>:"/\\|?*')
    assert name.endswith(".png")


def test_crop_names_stay_distinct_per_artifact():
    from evaluation.artifacts_check import _crop_name

    pdf = Path("paper.pdf")
    names = {_crop_name(pdf, f"chk::artifact::{i}") for i in range(5)}
    assert len(names) == 5
