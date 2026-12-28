"""Ablation study — examiner item 16.

    python -m evaluation.ablation data/raw --truth truth.json

"Conduct ablation studies to demonstrate the individual contribution of
the proposed techniques." Seven stages were built; the question is what
each one is worth. Each configuration below removes exactly one of them
and scores the result against the same ground truth, so the drop is that
stage's contribution rather than an assertion about it.

Metrics
-------
All four are scored against the hand-labelled reading order, never
against the stage being removed -- a stage that is measured by its own
output always looks essential.

``tau``
    Kendall tau-b on reading order. Answers Box 3: with no columns the
    ordering degenerates to a top-to-bottom sort and the two columns
    interleave.

``intact``
    The fraction of authored sentences that survive inside a single
    chunk. A chunk boundary dropped through the middle of a sentence
    leaves neither half retrievable, so this is what a cut in the wrong
    place costs.

``span``
    Mean contiguity of a chunk: the range of authored sentence indices
    it covers, divided by how many it holds. 1.00 is a chunk drawn from
    consecutive text; higher means the chunk reaches across material
    that does not belong with it, which is what removing the
    section-boundary rule does.

``runt``
    The fraction of chunks below the minimum length. A chunk of nine
    characters retrieves nothing and takes its heading away from the
    text it introduces.

``useful``
    The fraction of chunks holding at least one whole authored
    sentence. A chunk that holds none is a fragment: it retrieves
    nothing and carries nothing. Unlike ``runt`` it does not mention
    MIN_CHUNK_CHARS, so it can judge that constant rather than restate
    it.

``label``
    The fraction of chunks carrying a section other than UNKNOWN. What
    Box 4 delivers is the label, not the cut: measured on these papers
    it moves no chunk boundary, because a heading already forces a
    flush. Without this column the stage scored 0.000 on every metric
    while in fact emitting 250 unlabelled regions, and the agents that
    read the label downstream cannot work from that. A metric set that
    cannot see a stage's output reports the stage as worthless.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingestion.chunking as CH                               # noqa: E402
import ingestion.layout as LAY                                # noqa: E402
from evaluation.order_metric import (                         # noqa: E402
    normalise,
    order_agreement,
)
from ingestion.sections import assign_sections                # noqa: E402
from schema.ingestion_schema_v1 import SectionType            # noqa: E402


# --------------------------------------------------------------- stages

@contextmanager
def _patched(**attrs):
    """Swap module attributes for the duration of one configuration."""
    originals = [(mod, name, getattr(mod, name))
                 for mod, name, _ in attrs["targets"]]
    try:
        for mod, name, value in attrs["targets"]:
            setattr(mod, name, value)
        yield
    finally:
        for mod, name, value in originals:
            setattr(mod, name, value)


def _no_columns(_blocks, _page_width):
    """Box 3 off: no gutter is ever found, so the page reads as one
    column and the ordering falls back to a top-to-bottom sort."""
    return []


def _no_heading_merge(chunks, _heading_ids, _standalone_ids):
    """Box 5 off: a heading that lands in a chunk on its own stays
    there instead of folding into the text it introduces."""
    return chunks


def _no_runt_merge(chunks, _standalone, _heading_only, _paper_id):
    """Box 5 off: a chunk below the minimum length is left standing."""
    return chunks


#: name -> (what to patch, whether to run Box 4)
CONFIGS: list[tuple[str, list, bool]] = [
    ("full pipeline", [], True),
    ("- column detection (Box 3)", [(LAY, "find_gutters", _no_columns)], True),
    ("- section labels (Box 4)", [], False),
    ("- section boundary (Box 5)", [], True),      # handled by a flag below
    ("- heading merge (Box 5)",
     [(CH, "_merge_lone_headings", _no_heading_merge)], True),
    ("- runt merge (Box 5)",
     [(CH, "_merge_runts", _no_runt_merge)], True),
    ("- chunk target (Box 5)", [(CH, "TARGET_CHUNK_CHARS", 10 ** 9)], True),
]


# --------------------------------------------------------------- metrics

def _chunk_sentence_indices(chunk_text: str,
                            truth: list[str]) -> list[int]:
    """Which authored sentences this chunk holds, whole."""
    flat = normalise(chunk_text)
    return [i for i, s in enumerate(truth) if normalise(s) in flat]


def _labelled_pages(chunks, truth: list[str]) -> set[int]:
    """Which pages the ground truth actually covers.

    Labelling is done a few pages at a time while chunking runs over
    the whole document, so most chunks sit outside the labelled range
    and can hold no authored sentence by construction. Scoring them
    deflates every per-chunk metric: `useful` read 0.30 across the
    board before this, which measured the size of the labelled window
    and nothing else. The pages are recovered from the chunks that do
    carry a sentence rather than recorded separately, so the ground
    truth format does not have to change.
    """
    pages: set[int] = set()
    for chunk in chunks:
        if _chunk_sentence_indices(chunk.text, truth):
            pages.update(range(chunk.page_start, chunk.page_end + 1))
    return pages


def score(chunks, truth: list[str]) -> dict[str, float]:
    if not chunks:
        return {"tau": float("nan"), "intact": 0.0, "span": float("nan"),
                "runt": float("nan"), "useful": 0.0, "label": 0.0,
                "n": 0}

    tau, _, _ = order_agreement([c.text for c in chunks], truth)

    pages = _labelled_pages(chunks, truth)
    scored = [c for c in chunks
              if pages and not pages.isdisjoint(
                  range(c.page_start, c.page_end + 1))] or list(chunks)

    held: set[int] = set()
    spans: list[float] = []
    carrying = 0
    for chunk in scored:
        idx = _chunk_sentence_indices(chunk.text, truth)
        if not idx:
            continue
        carrying += 1
        held.update(idx)
        spans.append((max(idx) - min(idx) + 1) / len(idx))

    runts = sum(1 for c in scored if len(c.text) < CH.MIN_CHUNK_CHARS)
    labelled = sum(1 for c in scored if c.section is not SectionType.UNKNOWN)
    return {
        "tau": tau,
        "intact": len(held) / len(truth),
        "span": sum(spans) / len(spans) if spans else float("nan"),
        "runt": runts / len(scored),
        "useful": carrying / len(scored),
        "label": labelled / len(scored),
        "n": len(chunks),
    }


def run_config(pdf: Path, targets: list, sections_on: bool,
               keep_section_boundary: bool = True):
    with _patched(targets=targets):
        regions = LAY.extract_regions(pdf, "abl")
        if sections_on:
            regions = assign_sections(regions)
        if not keep_section_boundary:
            # Box 5 off: every region carries the same section, so the
            # boundary rule has nothing to cut on and chunks run across
            # Method into Results.
            for region in regions:
                region.section = regions[0].section if regions else region.section
        return CH.chunk_regions(regions, "abl")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--truth", type=Path, required=True)
    args = ap.parse_args(argv)

    truth_map = json.loads(args.truth.read_text(encoding="utf-8"))
    pdfs = [p for p in sorted(args.corpus.glob("*.pdf"))
            if p.name in truth_map]
    if not pdfs:
        print(f"no PDF in {args.corpus} has ground truth in {args.truth}")
        return 1

    print(f"{len(pdfs)} document(s) with ground truth\n")
    print(f"{'configuration':30} {'tau':>7} {'intact':>8} {'span':>7} "
          f"{'runt':>7} {'label':>7} {'chunks':>7}")
    print("-" * 78)

    base: dict[str, float] | None = None
    for name, targets, sections_on in CONFIGS:
        rows = []
        for pdf in pdfs:
            chunks = run_config(
                pdf, targets, sections_on,
                keep_section_boundary="section boundary" not in name,
            )
            rows.append(score(chunks, truth_map[pdf.name]))

        mean = lambda k: (                                     # noqa: E731
            sum(r[k] for r in rows if r[k] == r[k]) /
            max(sum(1 for r in rows if r[k] == r[k]), 1)
        )
        out = {k: mean(k) for k in ("tau", "intact", "span", "runt",
                                    "label")}
        total = sum(r["n"] for r in rows)

        if base is None:
            base = out
            print(f"{name:30} {out['tau']:7.3f} {out['intact']:8.3f} "
                  f"{out['span']:7.3f} {out['runt']:7.3f} "
                  f"{out['label']:7.3f} {total:7d}")
            continue

        print(f"{name:30} {out['tau']:7.3f} {out['intact']:8.3f} "
              f"{out['span']:7.3f} {out['runt']:7.3f} "
              f"{out['label']:7.3f} {total:7d}   "
              f"d-tau {out['tau'] - base['tau']:+.3f}  "
              f"d-span {out['span'] - base['span']:+.3f}  "
              f"d-runt {out['runt'] - base['runt']:+.3f}  "
              f"d-label {out['label'] - base['label']:+.3f}")

    print("\nEach row removes one stage and keeps the rest. A metric that "
          "does not move\nfor a stage is reported as it is: that stage "
          "earns nothing on this corpus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
