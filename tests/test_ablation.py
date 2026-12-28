"""The ablation runner — examiner item 16.

The runner decides which pipeline stages the paper reports as earning
their place, so a bug here is a wrong claim rather than a crash. These
tests pin the two things that would mislead silently: that removing a
stage really does remove it, and that every stage is put back
afterwards, so one configuration cannot leak into the next.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

import ingestion.chunking as CH
import ingestion.layout as LAY
from evaluation.ablation import CONFIGS, _patched, run_config, score
from schema.ingestion_schema_v1 import SectionType

SENTENCES = [
    "The encoder maps each passage to a dense vector of fixed width.",
    "Retrieval is then a maximum inner product search over that index.",
    "We train with in batch negatives and one hard negative per question.",
]


class FakeChunk:
    """Enough of a Chunk for the metrics: text, a section label, and
    the pages it covers -- the per-chunk metrics score only the pages
    the ground truth covers."""

    def __init__(self, text, section=SectionType.METHOD, page=0):
        self.text = text
        self.section = section
        self.page_start = page
        self.page_end = page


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


# ------------------------------------------------------ stage swapping

def test_patched_restores_every_attribute():
    """A configuration that leaked would corrupt every row after it."""
    before_gutters = LAY.find_gutters
    before_target = CH.TARGET_CHUNK_CHARS
    with _patched(targets=[(LAY, "find_gutters", lambda b, w: []),
                           (CH, "TARGET_CHUNK_CHARS", 1)]):
        assert LAY.find_gutters([], 1) == []
        assert CH.TARGET_CHUNK_CHARS == 1
    assert LAY.find_gutters is before_gutters
    assert CH.TARGET_CHUNK_CHARS == before_target


def test_patched_restores_after_an_exception():
    before = CH.TARGET_CHUNK_CHARS
    with pytest.raises(RuntimeError):
        with _patched(targets=[(CH, "TARGET_CHUNK_CHARS", 1)]):
            raise RuntimeError("boom")
    assert CH.TARGET_CHUNK_CHARS == before


def test_removing_column_detection_collapses_the_columns(paper: Path):
    """The stage must actually come out: with no gutter the page is
    reported as a single column."""
    from evaluation.ablation import _no_columns

    with _patched(targets=[(LAY, "find_gutters", _no_columns)]):
        regions = LAY.extract_regions(paper, "abl")
    assert {r.column_index for r in regions} <= {0, None}


def test_every_config_runs_and_produces_chunks(paper: Path):
    for name, targets, sections_on in CONFIGS:
        chunks = run_config(paper, targets, sections_on,
                            keep_section_boundary="section boundary" not in name)
        assert chunks, f"{name} produced no chunks"


def test_configs_do_not_leak_into_each_other(paper: Path):
    """Run the harshest configuration, then the full pipeline, and the
    full pipeline must score as it did before."""
    first = score(run_config(paper, [], True), SENTENCES)
    harsh = next(c for c in CONFIGS if "chunk target" in c[0])
    run_config(paper, harsh[1], harsh[2])
    again = score(run_config(paper, [], True), SENTENCES)
    assert first["n"] == again["n"]
    assert first["intact"] == again["intact"]


# ------------------------------------------------------------- metrics

def test_score_on_a_clean_run_holds_every_sentence(paper: Path):
    s = score(run_config(paper, [], True), SENTENCES)
    assert s["intact"] == 1.0
    assert s["tau"] == 1.0
    assert s["span"] == pytest.approx(1.0)


def test_score_of_no_chunks_is_not_a_perfect_score():
    """An empty result must not read as success."""
    s = score([], SENTENCES)
    assert s["intact"] == 0.0
    assert s["n"] == 0
    assert s["tau"] != s["tau"]          # NaN


def test_span_reports_a_chunk_that_reaches_across_the_document():
    """span is what the section-boundary rule protects: a chunk holding
    the first and last sentence and nothing between them covers the
    whole document to carry two sentences."""
    tight = score([FakeChunk(" ".join(SENTENCES[:2]))], SENTENCES)
    wide = score([FakeChunk(SENTENCES[0] + " " + SENTENCES[2])], SENTENCES)
    assert tight["span"] == pytest.approx(1.0)
    assert wide["span"] > tight["span"]


def test_runt_rate_counts_short_chunks():
    long_enough = " ".join(SENTENCES)          # over MIN_CHUNK_CHARS
    assert len(long_enough) >= CH.MIN_CHUNK_CHARS
    s = score([FakeChunk(long_enough), FakeChunk("x")], SENTENCES)
    assert s["runt"] == 0.5


# --------------------------------------------------------------- entry

def test_main_runs_only_documents_that_have_ground_truth(tmp_path: Path,
                                                         paper: Path):
    from evaluation.ablation import main

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.pdf").write_bytes(paper.read_bytes())
    (corpus / "unlabelled.pdf").write_bytes(paper.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"p.pdf": SENTENCES}), encoding="utf-8")
    assert main([str(corpus), "--truth", str(truth)]) == 0


def test_main_says_so_when_nothing_is_labelled(tmp_path: Path, paper: Path):
    from evaluation.ablation import main

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "p.pdf").write_bytes(paper.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"other.pdf": SENTENCES}), encoding="utf-8")
    assert main([str(corpus), "--truth", str(truth)]) == 1


# ---------------------------------------------- the label Box 4 delivers

def test_label_metric_sees_what_box_4_produces(paper: Path):
    """Box 4 moves no chunk boundary on a well-structured paper, because
    a heading already forces a flush. Without a metric for the label it
    scored 0.000 on everything while emitting 250 unlabelled regions --
    a metric set that cannot see a stage's output reports the stage as
    worthless."""
    with_labels = score(run_config(paper, [], True), SENTENCES)
    without = score(run_config(paper, [], False), SENTENCES)
    assert with_labels["label"] > without["label"]
    assert without["label"] == 0.0


def test_label_metric_is_in_every_score():
    s = score([], SENTENCES)
    assert "label" in s
    assert s["label"] == 0.0
