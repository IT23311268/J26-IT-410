"""Tests for the per-consumer views — /references, /literature, /chunks, /artifacts.

These go through the real pipeline: a PDF is built, posted to /ingest, and
the views are read back off the stored record. A test that hand-built an
IngestionResult would pass while section detection was broken, which is the
one thing these endpoints depend on.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from api import storage
from api.main import app

client = TestClient(app)


def _lines(c, lines, x, y, size=10, leading=13, font="Helvetica"):
    c.setFont(font, size)
    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def _build_paper(path: Path) -> None:
    """A three-page paper with the sections these views read.

    Related Work and References are what matter; the Method section is
    there so the /chunks filter has something to exclude.
    """
    c = canvas.Canvas(str(path), pagesize=LETTER)
    _, height = LETTER
    x, top = 72, height - 90

    c.setFont("Helvetica-Bold", 16)
    c.drawString(x, top, "Section-Aware Ingestion for Manuscript Synthesis")
    _lines(c, ["Jane Researcher, John Example"], x, top - 26, size=11)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, top - 64, "Abstract")
    _lines(
        c,
        [
            "This paper is built by the test suite so that the per-consumer views",
            "have a document with a related-work section and a reference list.",
        ],
        x,
        top - 84,
    )
    c.showPage()

    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, top, "2 Related Work")
    y = _lines(
        c,
        [
            "Early open-domain retrieval relied on sparse term matching, which fails",
            "when the question and the passage share no vocabulary. Dense retrievers",
            "learn a shared space instead and recover those cases, at the cost of an",
            "index that must be rebuilt whenever the encoder changes.",
        ],
        x,
        top - 22,
    )
    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, y - 24, "3 Method")
    _lines(
        c,
        [
            "Each page is rasterised, its layout regions detected, and the resulting",
            "blocks assigned to sections before any text is chunked.",
        ],
        x,
        y - 46,
    )
    c.showPage()

    c.setFont("Helvetica-Bold", 12)
    c.drawString(x, top, "References")
    _lines(
        c,
        [
            "[1] K. Lee, M.-W. Chang, and K. Toutanova, \"Latent retrieval for weakly",
            "supervised open domain question answering,\" in ACL, 2019, pp. 6086-6096.",
            "[2] V. Karpukhin, B. Oguz, S. Min, P. Lewis, L. Wu, S. Edunov, D. Chen,",
            "and W. Yih, \"Dense passage retrieval for open-domain question",
            "answering,\" in EMNLP, 2020, pp. 6769-6781.",
            "[3] P. Lewis, E. Perez, A. Piktus, F. Petroni, and V. Karpukhin,",
            "\"Retrieval-augmented generation for knowledge-intensive NLP tasks,\"",
            "in NeurIPS, 2020.",
        ],
        x,
        top - 22,
        size=9,
        leading=12,
    )
    c.showPage()
    c.save()


@pytest.fixture
def paper_id(tmp_path: Path, monkeypatch) -> str:
    """Ingest the paper into a scratch store and hand back its id."""
    monkeypatch.setattr(storage, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(storage, "RAW_DIR", tmp_path / "raw")

    pdf = tmp_path / "views.pdf"
    _build_paper(pdf)
    with pdf.open("rb") as handle:
        resp = client.post(
            "/ingest", files={"file": ("views.pdf", handle, "application/pdf")}
        )
    assert resp.status_code == 200, resp.text
    return resp.json()["paper"]["paper_id"]


# --- /references -----------------------------------------------------------


def test_references_come_back_one_entry_at_a_time(paper_id):
    body = client.get(f"/paper/{paper_id}/references").json()
    assert body["count"] == 3
    texts = [r["text"] for r in body["references"]]
    assert texts[0].startswith("K. Lee")
    assert texts[1].startswith("V. Karpukhin")
    assert texts[2].startswith("P. Lewis")


def test_a_reference_wrapped_over_three_lines_is_one_entry(paper_id):
    """Entry 2 runs over three lines in the PDF and must not become three."""
    body = client.get(f"/paper/{paper_id}/references").json()
    second = body["references"][1]["text"]
    assert "W. Yih" in second and "EMNLP" in second


def test_references_say_how_many_chunks_they_came_from(paper_id):
    """So a caller can tell "no references" from "we never read the section"."""
    body = client.get(f"/paper/{paper_id}/references").json()
    assert body["source_chunks"] >= 1


def test_references_on_an_unknown_paper_are_404_not_empty(paper_id):
    assert client.get("/paper/no-such-paper/references").status_code == 404


# --- /literature -----------------------------------------------------------


def test_literature_returns_the_related_work_section(paper_id):
    body = client.get(f"/paper/{paper_id}/literature").json()
    assert body["count"] >= 1
    assert "Dense retrievers" in body["text"]


def test_literature_does_not_leak_the_method_section(paper_id):
    """The whole point of the view: Member 2 asked for related work only."""
    body = client.get(f"/paper/{paper_id}/literature").json()
    assert "rasterised" not in body["text"]


def test_literature_keeps_the_papers_own_heading(paper_id):
    """'2 Related Work' is what a reader recognises, not 'related_work'."""
    body = client.get(f"/paper/{paper_id}/literature").json()
    assert "Related Work" in body["heading"]


def test_literature_chunks_are_in_reading_order(paper_id):
    body = client.get(f"/paper/{paper_id}/literature").json()
    order = [c["order_index"] for c in body["chunks"]]
    assert order == sorted(order)


# --- /chunks ---------------------------------------------------------------


def test_chunks_without_a_filter_returns_every_chunk(paper_id):
    whole = client.get(f"/paper/{paper_id}").json()
    body = client.get(f"/paper/{paper_id}/chunks").json()
    assert body["count"] == len(whole["chunks"])


def test_chunks_filtered_by_section_returns_only_that_section(paper_id):
    body = client.get(f"/paper/{paper_id}/chunks?section=related_work").json()
    assert body["count"] >= 1
    assert {c["section"] for c in body["chunks"]} == {"related_work"}


def test_chunks_lists_the_sections_this_paper_actually_has(paper_id):
    """A caller can see which filters will return anything before asking."""
    body = client.get(f"/paper/{paper_id}/chunks").json()
    assert "related_work" in body["sections"]
    assert "references" in body["sections"]


def test_a_section_this_paper_lacks_is_empty_not_an_error(paper_id):
    body = client.get(f"/paper/{paper_id}/chunks?section=appendix")
    assert body.status_code == 200
    assert body.json()["count"] == 0


def test_a_section_that_is_not_a_section_is_rejected(paper_id):
    """FastAPI validates against SectionType, so typos fail loudly."""
    assert client.get(f"/paper/{paper_id}/chunks?section=nonsense").status_code == 422


# --- /artifacts ------------------------------------------------------------


def test_artifacts_view_matches_the_stored_record(paper_id):
    whole = client.get(f"/paper/{paper_id}").json()
    body = client.get(f"/paper/{paper_id}/artifacts").json()
    assert body["count"] == len(whole["artifacts"])


def test_every_artifact_with_an_image_gets_a_fetchable_url(paper_id):
    """Member 4 is reading over HTTP, so a path on our disk is no use to him."""
    body = client.get(f"/paper/{paper_id}/artifacts").json()
    for artifact in body["artifacts"]:
        if artifact["image_path"]:
            assert artifact["image_url"].startswith(f"/paper/{paper_id}/artifact/")
            assert client.get(artifact["image_url"]).status_code == 200


def test_artifacts_carry_their_linked_chunks(paper_id):
    """Box 7's output -- it is what lets him place a figure near its text."""
    body = client.get(f"/paper/{paper_id}/artifacts").json()
    for artifact in body["artifacts"]:
        assert "linked_chunk_ids" in artifact
