"""
FastAPI app — Member 1 ingestion service.

Endpoints:
  GET  /health                           liveness check
  POST /ingest                           upload a PDF -> baseline extract + rasterise -> save + return IngestionResult
  GET  /paper/{paper_id}                 fetch a previously ingested paper's IngestionResult
  GET  /paper/{paper_id}/page/{n}        the rendered PNG of page n (Box 2 output)
  GET  /paper/{paper_id}/page/{n}/layout the same page with detected regions drawn on it (Box 3)
  GET  /paper/{paper_id}/walkthrough     result + re-run baseline as JSON, for the React client
  GET  /gallery/{paper_id}               every rendered page as one contact sheet (demo view)
  GET  /papers                           list all ingested paper_ids
  GET  /app                              the React walkthrough (built from web/)

Run locally:
    uvicorn api.main:app --reload --port 8000 \
        --reload-dir api --reload-dir ingestion --reload-dir schema

The --reload-dir flags matter. A bare --reload watches the whole repo,
including data/processed/ — so every ingest wrote page images into the
watched tree and restarted the server mid-request. Watching only the code
directories keeps the reloader useful without it reacting to our output.

Then open http://127.0.0.1:8000/docs for the interactive Swagger UI —
Members 2/3/4 can try real requests there without writing any client code.
"""

from __future__ import annotations

import html
import shutil
import tempfile
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api import storage
from api.compare import render_comparison
from api.gallery import render_gallery
from api.home import PaperCard, render_home
from api.overlay import render_overlay
from api.pipeline import render_pipeline
from ingestion.artifacts import extract_artifacts
from ingestion.baseline_extractor import extract_baseline
from ingestion.layout import extract_regions
from ingestion.chunking import chunk_regions
from ingestion.linking import link_artifacts
from ingestion.references import join_reference_chunks, split_references
from ingestion.sections import assign_sections, paper_title
from ingestion.rasterise import DEFAULT_DPI, rasterise_pdf, resolve_image_path
from schema.ingestion_schema_v1 import (
    SCHEMA_VERSION,
    ExtractionMethod,
    IngestionResult,
    PageImage,
    SectionType,
)

app = FastAPI(
    title="J26-IT-410 Ingestion Service",
    description="Member 1 — layout-aware multimodal document ingestion engine (Week 1: PyMuPDF flat baseline).",
    version=SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Member 2 — hallucination detection & citation verification
# ---------------------------------------------------------------------------
# Merged 2026-12-02. Everything above this block is Member 1's ingestion
# service; everything below it is Member 2's verification service. The two
# were written against different import roots:
#
#   Member 1  `from api.main import app`   -> run from the repo root
#   Member 2  `from routes.health import`  -> run from inside api/
#
# Rather than rewrite either member's modules, api/ is added to sys.path so
# Member 2's `routes.*` / `services.*` imports resolve while the app is still
# started the Member 1 way (`uvicorn api.main:app` from the repo root).
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

# Member 2's React client is Create React App on :3000; Member 1's Vite
# client is built into api/static/app and served same-origin, so it needs
# no entry here. :5173 is there for `npm run dev` during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        # The app's own origin, both spellings. A browser treats localhost and
        # 127.0.0.1 as different origins, so a page served from one that calls
        # the other is a cross-origin request -- which is exactly what Member
        # 2's client does, since its API host is hard-coded to localhost:8000:
        #
        #   Access to fetch at 'http://localhost:8000/api/papers/upload'
        #   from origin 'http://127.0.0.1:8000' blocked by CORS policy
        #
        # Listing both spellings makes that work whichever one is typed.
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# The verification routers pull in torch / transformers / sentence-transformers /
# faiss. Those are heavy and not installed on every machine, so the import is
# guarded: on a box with only Member 1's dependencies the ingestion endpoints
# still come up, and /health reports which half is live. Unguarded, a missing
# torch would take the whole app down -- including /ingest.
VERIFICATION_AVAILABLE = False
_VERIFICATION_IMPORT_ERROR: str | None = None

try:
    from routes.health import router as m2_health_router
    from routes.literature import router as m2_literature_router
    from routes.papers import router as m2_papers_router

    # Mounted under /api, not at the root.
    #
    # Two reasons, and they happen to be the same reason.
    #
    # First, both halves define GET /health and GET /papers. FastAPI answers
    # with whichever route was registered first, and this block runs before
    # Member 1's route definitions below -- so unprefixed, Member 2's versions
    # won and two of Member 1's tests failed on the shadowing:
    #
    #   test_health            AssertionError: assert 'healthy' == 'ok'
    #   test_ingest_then_fetch KeyError: 'paper_ids'
    #
    # Second, /api is the prefix Member 2's own main.py used, so it is what
    # his committed client already asks for:
    #
    #   POST http://localhost:8000/api/papers/upload
    #
    # Prefixing with anything else -- /verify was tried -- leaves his client
    # 404ing until it is rebuilt. /api keeps it working as-is AND keeps the
    # two halves out of each other's way:
    #
    #   /health  /papers  /ingest  ...   Member 1, ingestion (391 tests)
    #   /api/health  /api/papers/...     Member 2, verification
    app.include_router(m2_health_router, prefix="/api")
    app.include_router(m2_literature_router, prefix="/api")
    app.include_router(m2_papers_router, prefix="/api")
    VERIFICATION_AVAILABLE = True
except Exception as exc:  # pragma: no cover - depends on local installs
    _VERIFICATION_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


# Member 2's original main.py warmed the embedding + NLI models in a startup
# event so the first verification request would be fast. That is removed here,
# deliberately:
#
#   tests/test_api.py drives the app through FastAPI's TestClient, and
#   entering a TestClient context fires the startup events. The preload
#   therefore ran inside the pytest session, which loaded the model stack and
#   executed the verification pipeline mid-run ("Summary: {'real': 2, ...}"
#   printed into the test output). On Windows that chain ends by closing
#   stdout, after which pytest crashes in its own teardown with
#   "ValueError: I/O operation on closed file" and reports no results at all
#   -- not a single pass or failure, for a suite of ~400 tests.
#
# Warming a cache is an optimisation. Being able to run the tests is not. The
# models now load lazily on the first verification request instead, which
# costs that one request a few seconds and nothing else.
#
# If the warm start is wanted back later, do it behind an env var that the
# test suite turns off, e.g.:
#
#     if os.getenv("J26_PRELOAD_MODELS") == "1":
#         ...load here...
#
# and set J26_PRELOAD_MODELS=1 only on the demo machine.


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> HTMLResponse:
    """Upload a PDF, or open one already ingested.

    `/docs` is the contract and stays where it is. This is the page to
    open at a progress review, where the question is what the service
    does rather than what its request bodies look like.
    """
    cards = []
    for paper_id in storage.list_paper_ids():
        try:
            record = storage.load(paper_id)
        except storage.CorruptRecord:
            record = None
        if record is None:
            # A damaged or half-written record still gets a row. Hiding
            # it would make a paper look like it was never ingested.
            cards.append(PaperCard(paper_id=paper_id))
        else:
            cards.append(
                PaperCard(
                    paper_id=paper_id,
                    title=record.paper.title or "",
                    page_count=record.paper.page_count,
                    chunk_count=len(record.chunks),
                    artifact_count=len(record.artifacts),
                )
            )
    return HTMLResponse(render_home(cards))


@app.get("/health")
def health() -> dict:
    """Liveness, plus which half of the merged app is actually live.

    Note on ordering: this is declared *after* Member 2's include_router
    calls, and FastAPI matches routes in registration order. So if Member 2's
    routes/health.py also serves GET /health, his wins and this never runs.
    `report_duplicate_routes()` below prints that at startup instead of
    leaving it to be discovered during a demo.
    """
    return {
        "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "ingestion": True,
        "verification": VERIFICATION_AVAILABLE,
        "verification_error": _VERIFICATION_IMPORT_ERROR,
    }


@app.on_event("startup")
async def report_duplicate_routes() -> None:
    """Name every path served by both members, loudly, at startup.

    Two FastAPI apps merged into one will quietly shadow each other's routes:
    whichever was registered first answers, the other is dead code. Rather
    than assume there are none, this counts them and prints what it finds.
    """
    seen: dict[tuple[str, str], int] = {}
    for route in app.routes:
        for method in getattr(route, "methods", None) or ():
            key = (method, getattr(route, "path", ""))
            seen[key] = seen.get(key, 0) + 1
    clashes = sorted(k for k, n in seen.items() if n > 1)
    if clashes:
        print("[merge] WARNING - these routes are registered twice; the first wins:")
        for method, path in clashes:
            print(f"[merge]   {method} {path}")
    else:
        print(f"[merge] ok - {len(seen)} routes, no duplicates")


@app.post("/ingest", response_model=IngestionResult)
async def ingest(
    file: UploadFile = File(...),
    rasterise: bool = Query(
        True, description="Also render each page to a PNG (pipeline Box 2)."
    ),
    detect_layout: bool = Query(
        True, description="Also detect layout regions and reading order (pipeline Box 3)."
    ),
    dpi: int = Query(DEFAULT_DPI, gt=0, le=600, description="Page render resolution."),
) -> IngestionResult:
    if file.content_type not in ("application/pdf", "application/x-pdf") and not (
        file.filename or ""
    ).lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / (file.filename or "upload.pdf")
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            result = extract_baseline(tmp_path)
        except Exception as exc:  # noqa: BLE001 — surface as a clean 400, don't 500 on a bad PDF
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {exc}") from exc

        # Rasterise while the upload is still on disk — the temp dir is gone
        # once this block exits.
        if rasterise:
            try:
                result.pages = rasterise_pdf(
                    tmp_path,
                    paper_id=result.paper.paper_id,
                    out_root=storage.PROCESSED_DIR,
                    dpi=dpi,
                )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=400, detail=f"Failed to render pages: {exc}"
                ) from exc

        if detect_layout:
            try:
                # Box 3 finds the regions, Box 4 says which section each
                # one sits in, Box 5 cuts them into chunks. Separate
                # calls, so a failure in one is obvious and each stage
                # stays usable on its own.
                regions = extract_regions(tmp_path, result.paper.paper_id)
                result.regions = assign_sections(regions)
                # The baseline cannot find a title; Box 4 can, now that
                # the front matter is marked. Only fill it if the
                # baseline left it empty — a title read out of the PDF's
                # own metadata is better evidence than our guess.
                if not result.paper.title:
                    result.paper.title = paper_title(result.regions) or None
                # The layout-aware chunks replace the baseline's
                # fixed-size ones. `extraction_method` on the paper says
                # which path produced them, so the two runs stay
                # comparable in the same output format.
                result.chunks = chunk_regions(
                    result.regions, result.paper.paper_id
                )
                # Box 6 cuts each figure, table and equation out of the
                # page images Box 2 rendered. It needs `result.pages`,
                # so it has to run after rasterisation — with
                # rasterise=false it still returns the artifacts, just
                # without pictures.
                result.artifacts = extract_artifacts(
                    result.regions,
                    result.pages,
                    result.paper.paper_id,
                    storage.PROCESSED_DIR,
                )
                # Box 7 binds the two together: each artifact learns
                # which chunks cite it and each chunk learns which
                # artifacts it names. It reads only the text already
                # produced, so it runs last and needs nothing from disk.
                result.artifacts, result.chunks = link_artifacts(
                    result.artifacts, result.chunks
                )
                result.paper.extraction_method = ExtractionMethod.LAYOUT_AWARE_V1
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(
                    status_code=400, detail=f"Failed to detect layout: {exc}"
                ) from exc

        # Keep the PDF: /compare re-runs the baseline from it, and a
        # re-ingest after a bug fix needs no second upload.
        storage.save_source(result.paper.paper_id, tmp_path)

    storage.save(result)
    return result


def _load_or_404(paper_id: str) -> IngestionResult:
    """Shared lookup: 404 when never ingested, 500 with an actionable
    message when the record on disk is damaged."""
    try:
        result = storage.load(paper_id)
    except storage.CorruptRecord as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if result is None:
        raise HTTPException(status_code=404, detail=f"No ingested paper with id '{paper_id}'")
    return result


@app.get("/paper/{paper_id}", response_model=IngestionResult)
def get_paper(paper_id: str) -> IngestionResult:
    return _load_or_404(paper_id)


@app.get("/paper/{paper_id}/walkthrough")
def get_walkthrough(paper_id: str) -> JSONResponse:
    """Everything the walkthrough needs, in one request.

    /pipeline renders the same material server-side; this returns it as
    JSON so a client can render it instead. The baseline is re-run here
    rather than stored, exactly as /pipeline and /compare do it — a
    stored copy would quietly flatter us as the baseline changed.

    `baseline` is null when the source PDF was not kept. That is a real
    state, not an error: the walkthrough still has seven stages to show
    and only the comparison at the end is missing, so this returns 200
    and lets the client say so.
    """
    result = _load_or_404(paper_id)

    source = storage.source_path(paper_id)
    baseline = None
    source_bytes = None
    if source is not None:
        source_bytes = source.stat().st_size
        try:
            baseline = extract_baseline(source)
        except Exception:  # noqa: BLE001 — six stages are worth more than the seventh
            baseline = None

    return JSONResponse(
        content={
            "result": result.model_dump(mode="json"),
            "baseline": baseline.model_dump(mode="json") if baseline else None,
            "source_bytes": source_bytes,
        }
    )


# ---------------------------------------------------------------------------
# Per-consumer views
# ---------------------------------------------------------------------------
# /paper/{id} returns the whole IngestionResult, which for a long paper is
# several megabytes. Members 2, 3 and 4 each need one slice of it, and were
# each parsing the whole thing -- or, worse, re-extracting from the PDF and
# throwing this component's section labels away.
#
# These are views, not copies. Nothing new is stored: each reads the one
# record and returns part of it. A second store would have to be rewritten on
# every re-ingest, and the first time someone forgot, Member 2 would be
# verifying last week's references with no way to tell.


@app.get("/paper/{paper_id}/references")
def get_references(paper_id: str) -> JSONResponse:
    """The reference list, one entry per reference. For Member 2.

    He verifies references one at a time, so a block of running text is no
    use to him: the split is the part he cannot do without our section
    labels. `count` is 0, not an error, when the list could not be read --
    see ingestion/references.py for when that happens and why empty is the
    honest answer.
    """
    result = _load_or_404(paper_id)
    texts = [c.text for c in result.chunks if c.section is SectionType.REFERENCES]
    entries = split_references(join_reference_chunks(texts))
    return JSONResponse(
        content={
            "paper_id": paper_id,
            "title": result.paper.title,
            "count": len(entries),
            "source_chunks": len(texts),
            "references": [
                {"index": i + 1, "text": t} for i, t in enumerate(entries)
            ],
        }
    )


@app.get("/paper/{paper_id}/literature")
def get_literature(paper_id: str) -> JSONResponse:
    """The related-work section, in reading order. For Member 2.

    Pages are given because he cites back to them; `section_title_raw` is
    the paper's own heading before classification, which is what a reader
    recognises -- "2 Background" rather than "related_work".
    """
    result = _load_or_404(paper_id)
    chunks = [c for c in result.chunks if c.section is SectionType.RELATED_WORK]
    chunks.sort(key=lambda c: c.order_index)
    return JSONResponse(
        content={
            "paper_id": paper_id,
            "title": result.paper.title,
            "count": len(chunks),
            "heading": chunks[0].section_title_raw if chunks else "",
            "text": "\n\n".join(c.text for c in chunks),
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "order_index": c.order_index,
                }
                for c in chunks
            ],
        }
    )


@app.get("/paper/{paper_id}/chunks")
def get_chunks(
    paper_id: str,
    section: SectionType | None = Query(
        None, description="Only chunks with this section label. Omit for all."
    ),
) -> JSONResponse:
    """Chunks, optionally one section at a time. For Member 3.

    He turns chunks into graph nodes and rarely wants the whole paper at
    once. `sections` lists what this paper actually has, so a caller can
    see which filters will return anything before asking.
    """
    result = _load_or_404(paper_id)
    chunks = sorted(result.chunks, key=lambda c: c.order_index)
    available = sorted({c.section.value for c in chunks})
    if section is not None:
        chunks = [c for c in chunks if c.section is section]
    return JSONResponse(
        content={
            "paper_id": paper_id,
            "section": section.value if section else None,
            "sections": available,
            "count": len(chunks),
            "chunks": [c.model_dump(mode="json") for c in chunks],
        }
    )


@app.get("/paper/{paper_id}/artifacts")
def get_artifacts(paper_id: str) -> JSONResponse:
    """Figures, tables and equations, with a URL for each image. For Member 4.

    He places figures into an IEEE manuscript, so he needs three things:
    what it is, what its caption says, and where the image is. `image_url`
    is given as well as `image_path` because he is fetching over HTTP, not
    reading our disk -- a relative path would be ours, not his.

    `linked_chunk_ids` is Box 7's output: which chunks discuss this
    artifact. That is what lets him place a figure near the text that
    refers to it rather than at the end.
    """
    result = _load_or_404(paper_id)
    artifacts = []
    for i, a in enumerate(result.artifacts):
        item = a.model_dump(mode="json")
        item["image_url"] = (
            f"/paper/{quote(paper_id)}/artifact/{i}" if a.image_path else None
        )
        artifacts.append(item)
    return JSONResponse(
        content={
            "paper_id": paper_id,
            "title": result.paper.title,
            "count": len(artifacts),
            "artifacts": artifacts,
        }
    )


def _page_or_404(result: IngestionResult, paper_id: str, page_index: int) -> PageImage:
    page = next((p for p in result.pages if p.page_index == page_index), None)
    if page is None:
        raise HTTPException(
            status_code=404,
            detail=f"Paper '{paper_id}' has no rendered image for page {page_index}. "
            f"It has {len(result.pages)} page image(s). Re-ingest with rasterise=true.",
        )
    return page


@app.get(
    "/paper/{paper_id}/page/{page_index}",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def get_page_image(paper_id: str, page_index: int) -> FileResponse:
    """The rendered bitmap of one page — open this in a browser to see
    exactly what the layout detector (Box 3) will be looking at."""
    result = _load_or_404(paper_id)
    page = _page_or_404(result, paper_id, page_index)

    path = resolve_image_path(storage.PROCESSED_DIR, page)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Page image '{page.image_path}' is recorded but missing from disk.",
        )
    return FileResponse(path, media_type="image/png")


@app.get(
    "/paper/{paper_id}/page/{page_index}/layout",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def get_layout_overlay(paper_id: str, page_index: int) -> Response:
    """The page image with Box 3's detected regions drawn on it.

    The numbered badges are reading order. On a two-column page they
    should run down the left column before crossing to the right.
    """
    result = _load_or_404(paper_id)
    page = _page_or_404(result, paper_id, page_index)

    path = resolve_image_path(storage.PROCESSED_DIR, page)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Page image '{page.image_path}' is recorded but missing from disk.",
        )

    page_regions = [r for r in result.regions if r.bbox.page == page_index]
    if not page_regions:
        raise HTTPException(
            status_code=404,
            detail=f"No layout regions for page {page_index} of '{paper_id}'. "
            "Re-ingest with detect_layout=true.",
        )

    png = render_overlay(path, page_regions, page.scale)
    return Response(content=png, media_type="image/png")


@app.get(
    "/paper/{paper_id}/artifact/{index}",
    response_class=FileResponse,
    responses={200: {"content": {"image/png": {}}}},
)
def get_artifact_image(paper_id: str, index: int) -> FileResponse:
    """One cropped figure, table or equation — Box 6's output.

    Indexed by position in `artifacts`, which is reading order, so
    artifact 0 is the first one in the paper.
    """
    result = _load_or_404(paper_id)
    if not 0 <= index < len(result.artifacts):
        raise HTTPException(
            status_code=404,
            detail=f"Paper '{paper_id}' has {len(result.artifacts)} artifact(s); "
            f"no artifact {index}.",
        )

    artifact = result.artifacts[index]
    if artifact.image_path is None:
        raise HTTPException(
            status_code=404,
            detail=f"Artifact {index} of '{paper_id}' was detected but never "
            "cropped — the paper was ingested with rasterise=false. "
            "Re-ingest with rasterise=true.",
        )

    path = storage.PROCESSED_DIR / artifact.image_path
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Artifact image '{artifact.image_path}' is recorded but "
            "missing from disk.",
        )
    return FileResponse(path, media_type="image/png")


@app.get("/gallery/{paper_id}", response_class=HTMLResponse, include_in_schema=False)
def gallery(paper_id: str) -> HTMLResponse:
    """Every rendered page of one paper, as a single contact sheet.

    A demo surface for progress reviews — Members 2/3/4 read the JSON, not
    this. Excluded from the OpenAPI schema so it doesn't clutter /docs.
    """
    return HTMLResponse(render_gallery(_load_or_404(paper_id)))


@app.get("/pipeline/{paper_id}", response_class=HTMLResponse, include_in_schema=False)
def pipeline(paper_id: str) -> HTMLResponse:
    """Every box's output for one paper, in pipeline order, on one page.

    The baseline is re-run here for the last section, the same way
    /compare does it, so the comparison is never a stale copy. When the
    source PDF is gone the page still renders — that one section says
    why instead of the whole page 409-ing.
    """
    result = _load_or_404(paper_id)

    source = storage.source_path(paper_id)
    baseline = None
    source_bytes = None
    if source is not None:
        source_bytes = source.stat().st_size
        try:
            baseline = extract_baseline(source)
        except Exception:  # noqa: BLE001 — the page is worth more than the section
            baseline = None

    return HTMLResponse(render_pipeline(result, baseline, source_bytes))


@app.get("/compare/{paper_id}", response_class=HTMLResponse, include_in_schema=False)
def compare(paper_id: str) -> HTMLResponse:
    """The same PDF through both paths, side by side.

    Every other surface shows the pipeline runs. This one shows it beats
    the alternative, which is the claim the proposal actually makes. The
    baseline is re-run here rather than stored, so it always reflects the
    baseline as it stands today — a stale copy would quietly flatter us.
    """
    layout = _load_or_404(paper_id)

    source = storage.source_path(paper_id)
    if source is None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"No stored PDF for '{paper_id}', so the baseline cannot be "
                "re-run. Papers ingested before sources were kept need one "
                "more trip through POST /ingest."
            ),
        )

    baseline = extract_baseline(source)
    return HTMLResponse(render_comparison(baseline, layout))


@app.get("/papers")
def list_papers() -> JSONResponse:
    return JSONResponse(content={"paper_ids": storage.list_paper_ids()})


# --------------------------------------------------------------------------
# the React walkthrough
# --------------------------------------------------------------------------
#
# /app is the same walkthrough as /pipeline, built as a React client
# that reads /paper/{id}/walkthrough. The two are deliberately both
# here: /pipeline needs no build step and cannot fail at a demo, and
# /app is the one the group develops from now on. Nothing is deleted
# until the React view has been presented once and survived it.
#
# The build output is committed, so the demo machine needs neither Node
# nor a network. `cd web && npm run build` regenerates it.
#
# This mount is last on purpose. StaticFiles with html=True answers
# anything under its prefix, so mounting it earlier would be harmless
# here — every route above is outside /app — but the ordering is the
# habit that keeps it that way.
_APP_BUILD = Path(__file__).resolve().parent / "static" / "app"

if (_APP_BUILD / "index.html").exists():
    app.mount("/app", StaticFiles(directory=_APP_BUILD, html=True), name="app")
else:  # pragma: no cover - only hit on a clone that has not built the client
    @app.get("/app", response_class=HTMLResponse, include_in_schema=False)
    def app_not_built() -> HTMLResponse:
        """Say which command is missing rather than 404-ing.

        A 404 here reads as a broken route. The route is fine; the
        client has not been built in this checkout.
        """
        return HTMLResponse(
            "<!doctype html><meta charset='utf-8'>"
            "<title>Client not built</title>"
            "<body style='font:16px/1.6 system-ui;max-width:52ch;margin:14vh auto;padding:0 24px'>"
            "<h1 style='font-size:20px'>The React walkthrough has not been built</h1>"
            "<p>Run <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code>, "
            "then reload this page.</p>"
            "<p><a href='/'>The server-rendered views still work.</a></p>",
            status_code=503,
        )


# ---------------------------------------------------------------------------
# Member 2's verification client
# ---------------------------------------------------------------------------
# Mounted at /verify-ui, beside Member 1's /app. The two clients are built by
# different toolchains -- Member 1's with Vite, Member 2's with Create React
# App -- so they cannot share one source folder or one build folder:
#
#   web/         -> api/static/app/     -> /app        (Vite)
#   web-verify/  -> api/static/verify/  -> /verify-ui  (CRA)
#
# Like /app above, the build output is committed, so the demo machine needs
# neither Node nor a network. `cd web-verify && npm run build` regenerates it.
#
# Member 2's client calls the API with axios; its baseURL must point at the
# prefix his routers are mounted under:
#
#   axios.create({ baseURL: "http://127.0.0.1:8000/verify" })
#
# Same-origin here, so "/verify" alone works too once it is served from this
# app rather than from `npm start` on :3000.
_VERIFY_BUILD = Path(__file__).resolve().parent / "static" / "verify"

if (_VERIFY_BUILD / "index.html").exists():
    app.mount("/verify-ui", StaticFiles(directory=_VERIFY_BUILD, html=True), name="verify_ui")
else:  # pragma: no cover - only hit on a clone that has not built the client
    @app.get("/verify-ui", response_class=HTMLResponse, include_in_schema=False)
    def verify_ui_not_built() -> HTMLResponse:
        """Say which command is missing rather than 404-ing."""
        return HTMLResponse(
            "<!doctype html><meta charset='utf-8'>"
            "<title>Client not built</title>"
            "<body style='font:16px/1.6 system-ui;max-width:52ch;margin:14vh auto;padding:0 24px'>"
            "<h1 style='font-size:20px'>The verification client has not been built</h1>"
            "<p>Run <code>cd web-verify &amp;&amp; npm install &amp;&amp; npm run build</code>, "
            "then reload this page.</p>"
            "<p><a href='/'>The ingestion views still work.</a></p>",
            status_code=503,
        )


# Member 2's CRA build asks for its own assets at absolute root paths:
#
#   GET /static/js/main.ce1fdda4.js    404 Not Found
#   GET /static/css/main.8fcedfa6.css  404 Not Found
#
# Create React App bakes the URL prefix into index.html at build time, and it
# was built with the default prefix of "/". Served from /verify-ui, the page
# loads but every asset 404s, so the client renders blank.
#
# The proper fix belongs in web-verify/package.json:
#
#   "homepage": "/verify-ui",
#
# followed by `npm run build` and committing the result. Until that happens,
# this second mount answers the paths the current build actually asks for.
# It is safe because the ingestion side serves nothing at /static -- its own
# client's assets live under /app/assets/ -- and `[merge] ok` above would
# report a clash if that ever changed.
_VERIFY_STATIC = _VERIFY_BUILD / "static"

if _VERIFY_STATIC.is_dir():
    app.mount("/static", StaticFiles(directory=_VERIFY_STATIC), name="verify_static")

