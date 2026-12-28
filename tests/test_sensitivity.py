"""Parameter sensitivity sweeps — examiner item 9.

The verdicts this produces go into the paper as the justification for
every tuned constant, so the two ways it could mislead are pinned here:
calling a flat line a plateau, and leaving a constant swept against a
metric that merely restates it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import ingestion.chunking as CH
import ingestion.layout as LAY
from evaluation.sensitivity import SWEEPS, main, plateau

SENTENCES = [
    "The encoder maps each passage to a dense vector of fixed width.",
    "Retrieval is then a maximum inner product search over that index.",
]


@pytest.fixture
def paper(tmp_path: Path) -> Path:
    pdf = tmp_path / "p.pdf"
    c = canvas.Canvas(str(pdf), pagesize=letter)
    y = letter[1] - 72
    c.setFont("Helvetica-Bold", 13)
    c.drawString(72, y, "1 Introduction")
    c.setFont("Helvetica", 10)
    y -= 26
    for s in SENTENCES:
        c.drawString(72, y, s)
        y -= 26
    c.showPage()
    c.save()
    return pdf


# -------------------------------------------------------- the plateau

def test_plateau_finds_the_flat_band():
    values = [1, 2, 3, 4, 5]
    scores = [0.50, 0.90, 0.90, 0.90, 0.40]
    assert plateau(values, scores, higher_is_better=True) == (2, 4)


def test_plateau_takes_the_widest_band_not_the_first():
    values = [1, 2, 3, 4, 5, 6]
    scores = [0.90, 0.10, 0.90, 0.90, 0.90, 0.10]
    assert plateau(values, scores, higher_is_better=True) == (3, 5)


def test_plateau_handles_lower_is_better():
    values = [1, 2, 3, 4]
    scores = [0.90, 0.10, 0.10, 0.90]
    assert plateau(values, scores, higher_is_better=False) == (2, 3)


def test_plateau_ignores_values_that_could_not_be_scored():
    values = [1, 2, 3]
    scores = [float("nan"), 0.90, 0.90]
    assert plateau(values, scores, higher_is_better=True) == (2, 3)


def test_plateau_of_nothing_scoreable_is_empty():
    assert plateau([1, 2], [float("nan"), float("nan")], True) == (None, None)


def test_a_single_best_point_is_not_reported_as_a_band():
    values = [1, 2, 3]
    scores = [0.10, 0.90, 0.10]
    assert plateau(values, scores, higher_is_better=True) == (2, 2)


# ----------------------------------------------------- the sweep table

def test_every_sweep_includes_its_shipped_value():
    """A sweep that steps over the shipped value cannot say whether it
    sits inside the plateau."""
    for sweep in SWEEPS:
        assert sweep.shipped in sweep.values, sweep.name


def test_sweeps_are_ordered_and_free_of_duplicates():
    for sweep in SWEEPS:
        assert sweep.values == sorted(sweep.values), sweep.name
        assert len(set(sweep.values)) == len(sweep.values), sweep.name


def test_no_constant_is_judged_by_a_metric_that_names_it():
    """runt is *defined* by MIN_CHUNK_CHARS and span falls mechanically
    as chunks shrink, so neither can judge the chunking constants --
    swept against runt, MIN_CHUNK_CHARS "wanted" 40, which only means
    that at 40 almost nothing counts as a runt."""
    circular = {"MIN_CHUNK_CHARS": {"runt"},
                "TARGET_CHUNK_CHARS": {"span", "runt"}}
    for sweep in SWEEPS:
        assert sweep.metric not in circular.get(sweep.name, set()), sweep.name


def test_the_sweeps_restore_every_constant(paper: Path, tmp_path: Path):
    before = {(s.module, s.name): s.shipped for s in SWEEPS}
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.pdf").write_bytes(paper.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"p.pdf": SENTENCES}), encoding="utf-8")
    assert main([str(corpus), "--truth", str(truth)]) == 0
    for (module, name), value in before.items():
        assert getattr(module, name) == value, name


def test_main_reports_when_nothing_is_labelled(tmp_path: Path, paper: Path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.pdf").write_bytes(paper.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"other.pdf": SENTENCES}), encoding="utf-8")
    assert main([str(corpus), "--truth", str(truth)]) == 1


# ------------------------------------------- scoring the labelled pages

def test_metrics_ignore_chunks_outside_the_labelled_pages(paper: Path):
    """Labelling covers a few pages while chunking covers the whole
    document, so unlabelled chunks would deflate every per-chunk
    metric: `useful` read 0.30 across the board before this, measuring
    the size of the labelled window and nothing else."""
    from evaluation.ablation import score
    from ingestion.sections import assign_sections

    regions = assign_sections(LAY.extract_regions(paper, "s"))
    s = score(CH.chunk_regions(regions, "s"), SENTENCES)
    assert s["useful"] > 0.5
