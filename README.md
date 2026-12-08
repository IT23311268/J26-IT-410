<<<<<<< HEAD
# Hallucination Detection & Citation Verification

**Claim-level evidence checking for the AI Research Agent Pipeline**

This branch focuses on checking whether statements in a research draft are supported by the original academic sources and whether their citations match the evidence. Its purpose is to flag unsupported or questionable claims before a manuscript is finalized.

## Overview

Academic research drafts can include claims that are not fully supported by their cited papers. This component provides a separate **verification step** rather than generating new research content.

The intended verification workflow is to:

1. Review claims from a research draft.
2. Compare each claim with evidence from the source documents.
3. Check whether the associated citation supports the claim.
4. Flag unsupported or conflicting claims for correction and rechecking.

> **Scope:** This is the hallucination-detection and citation-verification component of the wider research pipeline. The workflow above describes its purpose; individual checks and capabilities depend on the current implementation.

## Project Structure

```text
.
├── api/               # FastAPI backend: models, routes and services
├── data/              # Raw and processed datasets
├── docs/              # Documentation and logs
├── schema/            # Data schemas and sample outputs
├── scripts/           # Utility and maintenance scripts
├── tests/             # Test files
├── web/               # React frontend source
├── .gitignore         # Git ignore rules
├── README.md          # Project documentation
└── requirements.txt   # Root-level Python dependencies
```

## Getting Started

### Prerequisites

- Python and pip
- Node.js and npm
- Git

### 1. Clone the Repository

Clone the repository from GitHub and select the hallucination-detection and citation-verification feature branch.

### 2. Backend Setup

Open a terminal in the project folder:

```bash
cd api
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies and start:

```bash
pip install -r requirements.txt
python main.py
```

### 3. Frontend Setup

Open a separate terminal from the project root:

```bash
cd web
npm install
npm start
```

### Development URLs

- Backend API: http://localhost:8000
- Frontend: http://localhost:3000

Actual ports may vary with configuration.

## Development Notes

- Work on the feature branch instead of main.
- Use meaningful commit messages.
- Do not commit venv/, __pycache__/, .env files or secrets.
- Verify flagged claims against original academic sources.

## Project Context

This component is part of a larger AI Research Agent Pipeline that includes document ingestion, knowledge graph analysis, claim verification and IEEE manuscript generation.

**Main responsibility:** Detect unsupported research claims and verify citations using original source evidence.
=======
# J26-IT-410 — Multimodal Ingestion Engine (Member 1)

Layout-aware multimodal document ingestion engine — the foundational
layer for the J26-IT-410 GraphRAG pipeline. Parses reference PDFs and
produces the structured `IngestionResult` JSON that Members 2 (grounding
verification), 3 (knowledge graph & GNN) and 4 (orchestration & IEEE
output) all build against.

**Branch:** `feature/m1-ingestion`
**Owner:** Senadhira D.O.V (IT23311268)

## What's here (Week 1)

- `schema/ingestion_schema_v1.py` — **the locked contract.** Pydantic
  models for `IngestionResult`, `Chunk`, `Artifact`, etc. Don't change
  field names without telling the group.
- `ingestion/baseline_extractor.py` — flat PyMuPDF extraction (no layout
  awareness, fixed-size chunking). This is the "baseline" every later
  metric in the proposal compares against.
- `ingestion/rasterise.py` — **pipeline Box 2.** Renders each page to a
  PNG. Boxes 3, 6 and 8 all work on these pixels, so the page is
  rendered once here and reused. `PageImage.scale` is the one place the
  points-to-pixels conversion is defined.
- `ingestion/layout.py` — **pipeline Box 3.** Finds the blocks on each
  page, classifies them (heading / body / caption / figure / table /
  equation) and reconstructs reading order, so a two-column paper comes
  out in the order a human reads it instead of interleaved across the
  gutter. Figures, tables and equations absorb the text inside them, so
  axis labels and table cells do not scatter into the prose — and a
  figure is grown to its real extent first, since a chart's ticks and
  axis titles are printed outside its plot frame. Charts and tables are
  told apart by artwork: a cluster of straight lines is a frame or a set
  of rules, a figure has a filled shape or a curve in it — and then by
  their caption, which overrules the drawing, so a table pasted in as a
  screenshot is still filed as a table. Pure geometry, font names and
  the author's own labels — no model, no GPU.
- `scripts/inspect_fonts.py` — diagnostic. Prints every block on a page
  with the fonts it uses. The equation rules were built from its output
  on a real paper rather than from a guess.
- `api/overlay.py` — draws Box 3's regions on the page image, numbered in
  reading order. The way to *see* that detection worked.
- `api/main.py` — FastAPI service: upload a PDF, get back structured
  JSON plus rendered page images.
- `api/gallery.py` — contact-sheet view of every rendered page, for
  showing Box 2's output in one screen at a progress review. A demo
  surface only; Members 2/3/4 read the JSON.
- `ingestion/sections.py` — **pipeline Box 4.** Reads the HEADING
  regions, works out which section of the paper each one opens, and
  tags every region with the section it sits in. The same sentence
  means different things in Related Work and in Results, and Member 2
  cannot tell them apart without this label. Keyword order decides a
  heading that names two sections at once, so the order of
  `SECTION_KEYWORDS` is pinned by tests.
- `ingestion/chunking.py` — **pipeline Box 5.** Cuts the labelled
  regions into the `Chunk` objects Members 2 and 3 retrieve from. The
  cut falls at a section boundary always, and at a paragraph boundary
  when a section runs longer than one chunk — never inside a sentence,
  which is what the fixed-size baseline gets wrong.
- `ingestion/artifacts.py` — **pipeline Box 6.** Cuts each figure,
  table and equation out of the page image Box 2 rendered and writes it
  as a file of its own, with the caption the author printed beside it.
  Nothing here re-reads the PDF: the crop is the region's bbox times
  `PageImage.scale`. The crop margin was measured rather than guessed —
  ink runs 0.7 pt outside a bbox and the nearest caption sits 1.9 pt
  away, so each edge is padded by 6 pt *or half the distance to
  whatever is next to it*, whichever is smaller.
- `api/compare.py` — **baseline against layout-aware, side by side.**
  The same PDF through both paths, with the two numbers that carry the
  claim: how many chunks have no section, and how many start mid-word.
  Open `/compare/{paper_id}`.
- `api/pipeline.py` — **every box's output on one page**, in pipeline
  order, with the baseline comparison at the end. This is the view to
  open at a progress review: six separate demo URLs mean the panel has
  to map each screen onto the component diagram while the presenter
  talks. Open `/pipeline/{paper_id}`.
- `api/home.py` — the front door at `/`: drop a PDF in, or open one
  already ingested. `/docs` is still the contract for Members 2/3/4 and
  is linked from the footer.
- `api/ui.py` — the palette and base styles the three HTML surfaces
  share. No web fonts and no CDN: these pages are opened from localhost
  on a laptop plugged into a projector. One theme, light. A projector's
  lamp adds light to every pixel, so a dark background arrives grey and
  the contrast the palette was measured for is gone.
- `web/` — **the same walkthrough as a React client**, served at
  `/app`. It reads `GET /paper/{id}/walkthrough`, which returns the
  result and a freshly re-run baseline in one response. See
  "Two front ends" below.
- `scripts/check_corpus.py` — runs Box 3 over a folder of papers and
  prints the pages that look wrong. Every threshold in `layout.py` was
  measured on one or two real pages, which is the honest way to pick a
  number but is not evidence that it holds across a corpus. This is how
  that gets checked:

  ```bash
  python scripts/check_corpus.py data/raw
  ```

  It does not know the right answer. It looks for the shapes every bug
  so far produced — short text scattered around a figure, a table and a
  figure overlapping, a page with no text layer — and names the pages
  worth opening in the `/layout` overlay. `tests/test_check_corpus.py`
  reintroduces each of those bugs and asserts it still notices.
- `scripts/generate_sample_pdf.py` — makes a synthetic test PDF so you
  can run everything before a real paper corpus is collected.
- `tests/` — pytest suite covering the schema, the baseline extractor,
  and the API end to end.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the tests

```bash
pytest -v
```

## Run the API locally

```bash
uvicorn api.main:app --reload --port 8000 \
  --reload-dir api --reload-dir ingestion --reload-dir schema
```

On Windows, as one line:

```
python -m uvicorn api.main:app --reload --port 8000 --reload-dir api --reload-dir ingestion --reload-dir schema
```

The `--reload-dir` flags are not optional. A bare `--reload` watches the
whole repo including `data/processed/`, so every ingest writes page
images into the watched tree and restarts the server mid-request.

Open **http://127.0.0.1:8000/** and drop a PDF on the page. It ingests
and takes you straight to the pipeline view for that paper. That is the
whole demo — one URL, one scroll.

`http://127.0.0.1:8000/docs` is still there: the interactive Swagger UI,
and the contract Members 2/3/4 write their clients against.

The individual views, with a `paper_id` from
`http://127.0.0.1:8000/papers`:

- `http://127.0.0.1:8000/pipeline/{paper_id}` — **every box's output in
  order on one page.** The view to open at a progress review.
- `http://127.0.0.1:8000/compare/{paper_id}` — **baseline against
  layout-aware**, the two runs side by side in full.
- `http://127.0.0.1:8000/paper/{paper_id}/artifact/0` — one cropped
  figure or table (Box 6), indexed in reading order.
- `http://127.0.0.1:8000/gallery/{paper_id}` — every page at once.
- `http://127.0.0.1:8000/paper/{paper_id}/page/0` — one page, full size.
- `http://127.0.0.1:8000/paper/{paper_id}/page/0/layout` — **the same page
  with Box 3's detected regions drawn on it**, numbered in reading order.
  On a two-column paper the numbers should run down the left column
  before crossing to the right.

A `paper_id` derived from a filename with spaces must be percent-encoded
in the URL (`Linked%20Lists`). The gallery does this for you.

## Two front ends

There are two walkthroughs and both work:

| | |
|---|---|
| `http://127.0.0.1:8000/pipeline/{paper_id}` | server-rendered, Python |
| `http://127.0.0.1:8000/app/?paper={paper_id}` | React |

They show the same stages from the same data. Keeping both is
deliberate. The server-rendered one has no build step and cannot fail
at a presentation; the React one is what the group builds on from here.
Neither is deleted until the React view has been presented once and
survived it.

The React client is the only thing that uses
`GET /paper/{id}/walkthrough`, which returns the stored result plus a
freshly re-run baseline in one response. The baseline is re-run rather
than stored for the same reason `/pipeline` and `/compare` re-run it —
a stored copy would quietly flatter us as the baseline changed.

**The built client is committed**, in `api/static/app/`. That is what
lets the demo machine serve `/app` with neither Node nor a network.
Only rebuild it after changing something under `web/src/`:

```bash
cd web
npm install        # once
npm run build      # writes api/static/app/
```

Commit the contents of `api/static/app/` along with the source change,
or the deployed page and the source drift apart.

To work on it with hot reload, run uvicorn on 8000 and Vite beside it.
Vite proxies `/paper`, `/papers`, `/ingest` and `/health` to uvicorn, so
both halves are the same origin and no CORS rule is needed:

```bash
cd web && npm run dev     # http://127.0.0.1:5173/
```

The 60-odd tests that assert on rendered HTML cover the Python pages
and are untouched by any of this. `tests/test_api.py` covers the
walkthrough endpoint and the `/app` mount.

## Generate a test PDF and ingest it manually

```bash
python scripts/generate_sample_pdf.py data/raw/sample_paper.pdf

curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@data/raw/sample_paper.pdf"
```

## Regenerate the sample schema output

```bash
python schema/ingestion_schema_v1.py
# writes schema/sample_output.json
```

## Pipeline status

The eight boxes from the component diagram in the proposal:

| # | Stage | State |
|---|-------|-------|
| 1 | PDF input | ✅ `POST /ingest` |
| 2 | Page rasterisation | ✅ `ingestion/rasterise.py` |
| 3 | Layout region detection | ✅ `ingestion/layout.py` |
| 4 | Section identification | ✅ `ingestion/sections.py` |
| 5 | Section-aware chunking | ✅ `ingestion/chunking.py` |
| 6 | Artifact extraction | ✅ `ingestion/artifacts.py` |
| 7 | Artifact binding | ✅ `ingestion/linking.py` |
| 8 | Visual embeddings | ⬜ planned for PP2 — needs a GPU |

Boxes 1–7 run end to end and are the state shown at **Progress
Presentation 1 (22–27 Oct 2026)**.

Box 7 fills `Artifact.linked_chunk_ids` and `Chunk.artifact_ids`, which
Box 6 deliberately leaves empty: cutting the crop and its caption is one
job, deciding which passages discuss it is another. It matches on the
label the author printed — a caption reading "Figure 1: Overview." and a
sentence reading "as shown in Figure 1" name the same thing — so the
link is the paper's own cross-reference rather than a guess about which
chunk sits nearest. A figure the text never names comes back with no
chunks, because an empty list is a true answer and a nearest-chunk guess
would reach Member 2 looking like evidence.

Box 8 is not started. It puts each page image through a ColVision
late-interaction model (ColPali, or the 256M ColSmol variant) so a query
can retrieve a page by what it looks like, not only by its text.
Embedding is a one-off cost at ingest time and wants a GPU; retrieval
afterwards does not. Nothing in boxes 1–7 depends on it.
>>>>>>> origin/main

---

## Member 4 — IEEE Manuscript Composition Engine (orchestration)

Senarath S.P.J.H · IT21245442

Turns the verified content (or a PDF / Word paper) into a two-column IEEE
manuscript, with an IEEE compliance score before and after and a rule-by-rule
rubric review.

| Folder | What it is |
|---|---|
| `schema/orchestration_schema_v1.py` | the contract: input and output JSON (Pydantic, v1.0.0, additive-only) |
| `orchestration/` | the logic: 7 stages, IEEE rulebook, rubric (imports nothing from `api/`) |
| `api/orchestration_server.py` | the service for its web page |
| `web/orchestration/` | its React page (built page in `dist/`) |
| `scripts/run_orchestration.py` | runs the component without the server |

```powershell
python api\orchestration_server.py                                 # web page on http://localhost:8000
python scripts\run_orchestration.py data\raw\sample_paper.pdf       # from a script
pytest -q tests/test_orchestration_schema.py                        # its contract tests
```

Full details: [`orchestration/README.md`](orchestration/README.md).

