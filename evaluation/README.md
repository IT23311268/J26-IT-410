# Evaluation harness

Answers examiner item 11 — *"Compare the proposed approaches against
existing research methods and stronger baselines."*

The flat extractor in `ingestion/baseline_extractor.py` is a control, not
a competitor. These are the tools somebody would actually use.

| Baseline | What it is | Needs |
|---|---|---|
| `flat (control)` | in-repo, 800-char chunks | — |
| `pymupdf-blocks` | PyMuPDF's own block ordering | — |
| `pdfplumber` | independent rule-based grouping | `pip install pdfplumber` |
| `grobid` | the standard scholarly structurer | Docker, see below |
| `layout-aware (ours)` | this component | — |

## Metric

**Kendall's tau-b** on reading order, with **recall** beside it.

Every tool recovers nearly all the text on a page. What separates them is
the *order*, and that is exactly what a missed column boundary destroys.
Recall is reported alongside so that a tool cannot score well on ordering
by dropping the text it would have ordered badly.

## Running it

Ground truth first — the scorer needs to know what order a human reads
the page in, and nobody has written that down for a published paper:

```
python scripts/make_truth.py data/raw/paper.pdf --pages 1-4
# reorder truth/paper.pdf.txt beside the PDF, then
python scripts/make_truth.py --collect truth/ -o truth.json
```

Then:

```
python -m evaluation.compare data/raw --truth truth.json
```

GROBID, if you want that row:

```
docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.1
```

It is reported as unavailable, with the reason, when it is not running —
never silently skipped.

## Do not evaluate on generated PDFs

Measured, and worth recording: on synthetic two-column PDFs the **flat
baseline scores tau = 1.000**, beating everything. The generator writes
the content stream in authored order, so reading it straight through is
correct by construction and the layout work has nothing to contribute.

Synthetic pages are fine for *ablations*, where the same PDF is scored
with a stage on and off. They are invalid for *baseline comparison*.
Use real papers.
