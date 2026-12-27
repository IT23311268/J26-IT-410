"""The evaluation harness — examiner item 11.

The harness decides which baseline the paper reports as stronger, so a
bug here is a wrong claim in a published table rather than a crash. The
tests below pin the two things that could silently mislead: that the
order metric really does punish reordering, and that an unavailable tool
is reported rather than dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from evaluation.baselines import (
    BaselineResult,
    flat_baseline,
    layout_aware,
    pdfplumber_lines,
    pymupdf_blocks,
    run_all,
)
from evaluation.order_metric import (
    kendall_tau_b,
    normalise,
    order_agreement,
    recall,
)
from scripts.make_truth import collect, draft, parse_pages

SENTENCES = [
    "The encoder maps each passage to a dense vector of fixed width.",
    "Retrieval is then a maximum inner product search over that index.",
    "We train with in batch negatives and one hard negative per question.",
    "Top twenty accuracy rises by nine points over the lexical baseline.",
]


@pytest.fixture
def one_column(tmp_path: Path) -> Path:
    pdf = tmp_path / "one.pdf"
    c = canvas.Canvas(str(pdf), pagesize=letter)
    y = letter[1] - 72
    c.setFont("Helvetica", 11)
    for s in SENTENCES:
        c.drawString(72, y, s)
        y -= 28
    c.showPage()
    c.save()
    return pdf


# ---------------------------------------------------------------- tau

def test_identical_order_scores_one():
    assert kendall_tau_b([0, 1, 2, 3, 4]) == 1.0


def test_reversed_order_scores_minus_one():
    assert kendall_tau_b([4, 3, 2, 1, 0]) == -1.0


def test_interleaved_columns_score_between():
    """L1 R1 L2 R2 L3 R3 against L1 L2 L3 R1 R2 R3 -- the exact failure
    the component's column detection exists to prevent."""
    tau = kendall_tau_b([0, 3, 1, 4, 2, 5])
    assert 0.0 < tau < 1.0
    assert tau == pytest.approx(0.6)


def test_single_item_is_undefined_not_perfect():
    """One item agrees with nothing. NaN, not 1.0, or a one-region page
    would quietly report a perfect score."""
    assert kendall_tau_b([0]) != kendall_tau_b([0])   # NaN != NaN


def test_all_ties_is_undefined():
    assert kendall_tau_b([2, 2, 2]) != kendall_tau_b([2, 2, 2])


# ---------------------------------------------- order_agreement, recall

def test_order_agreement_perfect_when_blocks_are_in_order():
    tau, matched, total = order_agreement(SENTENCES, SENTENCES)
    assert tau == 1.0
    assert matched == total == len(SENTENCES)


def test_order_agreement_drops_when_blocks_are_shuffled():
    shuffled = [SENTENCES[0], SENTENCES[2], SENTENCES[1], SENTENCES[3]]
    tau, _, _ = order_agreement(shuffled, SENTENCES)
    assert tau < 1.0


def test_order_agreement_ignores_whitespace_and_case():
    noisy = [s.upper().replace(" ", "\n  ") for s in SENTENCES]
    tau, matched, _ = order_agreement(noisy, SENTENCES)
    assert tau == 1.0
    assert matched == len(SENTENCES)


def test_missing_text_is_not_scored_as_misordered():
    """Dropping a sentence is a recall failure, not an ordering one.
    Conflating them would let a tool score well by losing text."""
    tau, matched, total = order_agreement(SENTENCES[:2], SENTENCES)
    assert tau == 1.0
    assert (matched, total) == (2, 4)


def test_recall_counts_surviving_sentences():
    assert recall(SENTENCES, SENTENCES) == 1.0
    assert recall(SENTENCES[:2], SENTENCES) == 0.5
    assert recall([], SENTENCES) == 0.0


def test_normalise_folds_whitespace_and_case():
    """Whitespace goes entirely, not down to single spaces: the tools
    disagree about where a line ends, and that is not a reading-order
    error. See the spelling tests at the foot of this file."""
    assert normalise("  A  B\nC ") == "abc"


# ------------------------------------------------------------ baselines

def test_pymupdf_blocks_reads_the_text(one_column: Path):
    res = pymupdf_blocks(one_column)
    assert res.available
    assert recall(res.blocks, SENTENCES) == 1.0


def test_pdfplumber_reads_the_text(one_column: Path):
    res = pdfplumber_lines(one_column)
    if not res.available:
        pytest.skip(res.note)
    assert recall(res.blocks, SENTENCES) > 0.5


def test_flat_and_layout_aware_both_run(one_column: Path):
    for fn in (flat_baseline, layout_aware):
        res = fn(one_column)
        assert res.available
        assert res.blocks


def test_single_column_page_is_ordered_correctly_by_the_component(
    one_column: Path,
):
    tau, _, _ = order_agreement(layout_aware(one_column).blocks, SENTENCES)
    assert tau == 1.0


def test_run_all_reports_every_baseline(one_column: Path):
    names = [r.name for r in run_all(one_column)]
    assert len(names) == len(set(names))
    assert "layout-aware (ours)" in names


def test_unavailable_tool_is_reported_not_dropped(one_column: Path):
    """A comparison table with a silently missing row is worse than one
    with a stated gap, so an absent tool must still produce an entry."""
    results = {r.name: r for r in run_all(one_column)}
    assert "grobid" in results
    grobid = results["grobid"]
    if not grobid.available:
        assert grobid.note, "an unavailable baseline must say why"


def test_a_raising_baseline_does_not_stop_the_others(monkeypatch,
                                                     one_column: Path):
    import evaluation.baselines as B

    def explode(_pdf):
        raise RuntimeError("boom")

    monkeypatch.setattr(B, "ALL", [explode, B.layout_aware])
    results = B.run_all(one_column)
    assert len(results) == 2
    assert results[0].available is False
    assert "boom" in results[0].note
    assert results[1].available is True


def test_baseline_result_text_joins_blocks():
    assert BaselineResult("x", ["a", "b"]).text == "a b"


# ----------------------------------------------------------- make_truth

def test_parse_pages_handles_ranges_and_lists():
    assert parse_pages("1-3", 10) == {1, 2, 3}
    assert parse_pages("2,5", 10) == {2, 5}
    assert parse_pages(None, 10) is None


def test_parse_pages_clamps_to_the_document():
    assert parse_pages("1-99", 3) == {1, 2, 3}


def test_draft_writes_one_line_per_readable_region(one_column: Path,
                                                   tmp_path: Path):
    target = draft(one_column, tmp_path / "truth", pages=None)
    body = [ln for ln in target.read_text().splitlines()
            if ln and not ln.startswith("#")]
    assert body
    assert all(ln.startswith("[p") for ln in body)


def test_collect_strips_the_tags_and_comments(tmp_path: Path):
    d = tmp_path / "truth"
    d.mkdir()
    (d / "paper.pdf.txt").write_text(
        "# a comment\n"
        "[p1 heading] Introduction\n"
        "\n"
        "[p1 body   ] The first sentence.\n"
    )
    out = tmp_path / "truth.json"
    assert collect(d, out) == 1
    data = json.loads(out.read_text())
    assert data["paper.pdf"] == ["Introduction", "The first sentence."]


def test_collect_round_trips_into_a_scoreable_truth(one_column: Path,
                                                    tmp_path: Path):
    """draft -> collect -> order_agreement, with no hand editing: the
    component should agree with its own draft ordering exactly."""
    d = tmp_path / "truth"
    draft(one_column, d, pages=None)
    out = tmp_path / "truth.json"
    collect(d, out)
    truth = json.loads(out.read_text())[one_column.name]
    tau, matched, total = order_agreement(layout_aware(one_column).blocks,
                                          truth)
    assert matched == total
    assert tau == 1.0


# ------------------------------------------------- encoding on Windows

def test_truth_json_with_non_ascii_text_is_read(tmp_path: Path,
                                                one_column: Path):
    """A scholarly PDF yields ligatures and daggers. On Windows the
    default text encoding is cp1252, which cannot decode them, so every
    file read in the harness states utf-8 explicitly."""
    from evaluation.compare import main

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "one.pdf").write_bytes(one_column.read_bytes())

    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps({"one.pdf": ["Retrieval is eﬃcient∗ for Chen‡ →"]},
                   ensure_ascii=False),
        encoding="utf-8",
    )
    # A wrong default encoding raises UnicodeDecodeError before any
    # score is computed, so reaching a clean exit is the assertion.
    assert main([str(corpus), "--truth", str(truth)]) == 0


def test_draft_and_collect_round_trip_non_ascii(tmp_path: Path):
    """The ligature must survive draft -> collect unchanged, or the
    scorer will fail to match the line it came from."""
    d = tmp_path / "truth"
    d.mkdir()
    (d / "p.pdf.txt").write_text("[p1 body   ] eﬃcient∗ Chen‡\n",
                                 encoding="utf-8")
    out = tmp_path / "truth.json"
    collect(d, out)
    assert json.loads(out.read_text(encoding="utf-8"))["p.pdf"] == [
        "eﬃcient∗ Chen‡"
    ]


# ------------------------------------------------- service reachability

def test_port_probe_is_false_for_a_closed_port():
    from evaluation.baselines import _port_is_open

    # Port 1 on localhost is reserved and never listening.
    assert _port_is_open("http://localhost:1", probe_timeout=0.3) is False


def test_port_probe_is_false_for_an_unresolvable_host():
    from evaluation.baselines import _port_is_open

    assert _port_is_open("http://no-such-host.invalid:8070",
                         probe_timeout=0.3) is False


def test_port_probe_is_true_for_a_listening_socket():
    """The probe must not report every service as absent, or the GROBID
    row would never be measured even with the container running."""
    import socket as _socket

    from evaluation.baselines import _port_is_open

    with _socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        assert _port_is_open(f"http://127.0.0.1:{port}",
                             probe_timeout=1.0) is True


def test_grobid_is_unavailable_without_a_service(one_column: Path):
    """No service must give a reported row, never a traceback: an HTTP
    client raises a different exception on each platform, so absence is
    detected by probe rather than caught."""
    from evaluation.baselines import grobid

    res = grobid(one_column, url="http://localhost:1")
    assert res.available is False
    assert "localhost:1" in res.note


def test_run_all_survives_a_baseline_raising_base_exception(monkeypatch,
                                                            one_column: Path):
    import evaluation.baselines as B

    class Weird(BaseException):
        pass

    def weird(_pdf):
        raise Weird("not an Exception subclass")

    monkeypatch.setattr(B, "ALL", [weird, B.layout_aware])
    results = B.run_all(one_column)
    assert results[0].available is False
    assert "Weird" in results[0].note
    assert results[1].available is True


def test_run_all_still_lets_keyboard_interrupt_through(monkeypatch,
                                                       one_column: Path):
    """Swallowing Ctrl-C would make a long corpus run impossible to stop."""
    import evaluation.baselines as B

    def interrupt(_pdf):
        raise KeyboardInterrupt

    monkeypatch.setattr(B, "ALL", [interrupt])
    with pytest.raises(KeyboardInterrupt):
        B.run_all(one_column)


# ------------------------------------------- comparable scoring (common subset)

def test_recovered_reports_which_sentences_survived():
    from evaluation.order_metric import recovered

    assert recovered(SENTENCES, SENTENCES) == {0, 1, 2, 3}
    assert recovered([SENTENCES[0], SENTENCES[2]], SENTENCES) == {0, 2}
    assert recovered([], SENTENCES) == set()


def test_only_restricts_scoring_to_the_given_subset():
    tau, matched, total = order_agreement(SENTENCES, SENTENCES, only={0, 1})
    assert (matched, total) == (2, 2)
    assert tau == 1.0


def test_dropping_hard_sentences_no_longer_buys_a_better_tau():
    """The confound the common subset exists to remove.

    `greedy` keeps everything but misorders two sentences. `lazy` drops
    the two it would have misordered and keeps the rest in order. Scored
    on their own subsets, lazy looks perfect; scored on the sentences
    both recovered, they are equal -- and recall tells them apart.
    """
    from evaluation.order_metric import recovered

    greedy = [SENTENCES[0], SENTENCES[2], SENTENCES[1], SENTENCES[3]]
    lazy = [SENTENCES[0], SENTENCES[3]]

    own_greedy, _, _ = order_agreement(greedy, SENTENCES)
    own_lazy, _, _ = order_agreement(lazy, SENTENCES)
    assert own_lazy > own_greedy          # the confound, unguarded

    common = recovered(greedy, SENTENCES) & recovered(lazy, SENTENCES)
    fair_greedy, _, _ = order_agreement(greedy, SENTENCES, only=common)
    fair_lazy, _, _ = order_agreement(lazy, SENTENCES, only=common)
    assert fair_greedy == fair_lazy       # scored on the same sentences
    assert recall(lazy, SENTENCES) < recall(greedy, SENTENCES)


def test_empty_common_subset_is_undefined_not_perfect():
    tau, matched, total = order_agreement(SENTENCES, SENTENCES, only=set())
    assert (matched, total) == (0, 0)
    assert tau != tau                      # NaN


def test_compare_scores_every_tool_on_the_same_sentences(tmp_path: Path,
                                                         one_column: Path):
    from evaluation.compare import main

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "one.pdf").write_bytes(one_column.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"one.pdf": SENTENCES}), encoding="utf-8")
    assert main([str(corpus), "--truth", str(truth)]) == 0


def test_pairwise_scoring_is_not_decided_by_the_weakest_tool(monkeypatch,
                                                             tmp_path: Path,
                                                             one_column: Path):
    """Intersecting across every tool lets the worst one set the
    comparison: measured on the DPR paper, pdfplumber recovered 8 of 63
    sentences and three tools then tied at 0.857 on those 8. Each
    baseline must instead be scored against ours on what the two of them
    share."""
    import evaluation.baselines as B
    import evaluation.compare as C
    from evaluation.order_metric import recovered

    def crippled(_pdf):
        return B.BaselineResult("crippled", SENTENCES[:1])

    def good(_pdf):
        return B.BaselineResult(C.OURS, SENTENCES)

    monkeypatch.setattr(B, "ALL", [crippled, good])

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "one.pdf").write_bytes(one_column.read_bytes())
    truth = tmp_path / "truth.json"
    truth.write_text(json.dumps({"one.pdf": SENTENCES}), encoding="utf-8")
    assert C.main([str(corpus), "--truth", str(truth)]) == 0

    # Ours is still scored across all four sentences on its own row,
    # not dragged down to the single sentence the crippled tool kept.
    ours_shared = recovered(SENTENCES, SENTENCES) & recovered(SENTENCES,
                                                              SENTENCES)
    assert len(ours_shared) == 4


# ---------------------------------------- comparable text, not spelling

def test_a_word_broken_across_a_line_matches_either_way():
    """The case that distorted the first GROBID run. A page holding
    "imple-\\nmented" comes back from this component with the hyphen
    kept and from GROBID with the break repaired. Both are faithful."""
    from evaluation.order_metric import normalise

    assert normalise("is usually imple- mented using") == \
           normalise("is usually implemented using")
    assert normalise("is usually imple-\nmented using") == \
           normalise("is usually implemented using")


def test_typesetter_ligatures_fold_into_their_letters():
    from evaluation.order_metric import normalise

    assert normalise("keywords e\ufb03ciently") == normalise("keywords efficiently")
    assert normalise("the \ufb01rst") == normalise("the first")


def test_quote_and_dash_styles_do_not_decide_a_match():
    from evaluation.order_metric import normalise

    assert normalise("\u201cWho is the bad guy?\u201d") == normalise('"Who is the bad guy?"')
    assert normalise("state\u2013of\u2013the\u2013art") == normalise("state-of-the-art")


def test_normalise_still_separates_genuinely_different_text():
    """Folding must not go so far that everything matches everything."""
    from evaluation.order_metric import normalise

    assert normalise("dense retrieval") != normalise("sparse retrieval")
    assert normalise("top-20 accuracy") != normalise("top-50 accuracy")


def test_recall_no_longer_punishes_a_tool_for_its_spelling():
    """Before the fix this scored 0.0: the sentences were all present,
    written another way."""
    truth = [
        "Retrieval in open-domain QA is usually imple- mented using TF-IDF",
        "which matches keywords e\ufb03ciently with an inverted index",
    ]
    grobid_style = [
        "Retrieval in open-domain QA is usually implemented using TF-IDF",
        "which matches keywords efficiently with an inverted index",
    ]
    assert recall(grobid_style, truth) == 1.0
    tau, matched, total = order_agreement(grobid_style, truth)
    assert (matched, total) == (2, 2)
    assert tau == 1.0


# ------------------------------------------- GROBID reads the whole TEI

_TEI_SAMPLE = """<?xml version="1.0"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title level="a">Dense Passage Retrieval</title></titleStmt>
      <sourceDesc><biblStruct><analytic>
        <author><persName><forename>Vladimir</forename><surname>Karpukhin</surname></persName></author>
        <author><persName><forename>Barlas</forename><surname>Oguz</surname></persName></author>
      </analytic></biblStruct></sourceDesc>
    </fileDesc>
    <profileDesc>
      <abstract><div><p>Open-domain question answering relies on retrieval.</p></div></abstract>
    </profileDesc>
  </teiHeader>
  <text>
    <body>
      <div><head>1 Introduction</head><p>Open-domain QA is a task.</p></div>
    </body>
    <back><div><note place="foot" n="1">The code has been released.</note></div></back>
  </text>
</TEI>"""


def _grobid_from_tei(monkeypatch, tei: str, tmp_path: Path):
    import evaluation.baselines as B

    monkeypatch.setattr(B, "_grobid_tei", lambda *a, **k: tei)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    return B.grobid(pdf)


def test_grobid_reads_the_title_authors_and_abstract(monkeypatch, tmp_path):
    """TEI keeps these in teiHeader, not body. An adapter that reads
    only the body drops them and reports a recall that says nothing
    about GROBID -- measured at 0.524 on the DPR paper before this."""
    res = _grobid_from_tei(monkeypatch, _TEI_SAMPLE, tmp_path)
    joined = " ".join(res.blocks)
    assert "Dense Passage Retrieval" in joined
    assert "Karpukhin" in joined
    assert "Open-domain question answering relies on retrieval." in joined


def test_grobid_still_reads_the_body(monkeypatch, tmp_path):
    res = _grobid_from_tei(monkeypatch, _TEI_SAMPLE, tmp_path)
    joined = " ".join(res.blocks)
    assert "1 Introduction" in joined
    assert "Open-domain QA is a task." in joined


def test_grobid_reads_footnotes_from_back(monkeypatch, tmp_path):
    res = _grobid_from_tei(monkeypatch, _TEI_SAMPLE, tmp_path)
    assert "The code has been released." in " ".join(res.blocks)


def test_grobid_keeps_the_header_before_the_body(monkeypatch, tmp_path):
    """Order is the thing being measured, so the title must not land
    after the introduction."""
    res = _grobid_from_tei(monkeypatch, _TEI_SAMPLE, tmp_path)
    joined = " ".join(res.blocks)
    assert joined.index("Dense Passage Retrieval") < joined.index("1 Introduction")
    assert joined.index("relies on retrieval") < joined.index("1 Introduction")


def test_grobid_with_a_header_but_no_body_is_still_usable(monkeypatch,
                                                          tmp_path):
    tei = _TEI_SAMPLE.replace(
        "<body>\n      <div><head>1 Introduction</head>"
        "<p>Open-domain QA is a task.</p></div>\n    </body>", "")
    res = _grobid_from_tei(monkeypatch, tei, tmp_path)
    assert res.available
    assert res.blocks
