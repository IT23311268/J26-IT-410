"""External baselines for the ingestion comparison — examiner item 11.

The flat extractor in `ingestion/baseline_extractor.py` is a control, not
a competitor: nobody structures scholarly PDFs that way, so beating it
establishes very little. These are the tools somebody would actually
reach for, wrapped behind one interface so the same metric scores all of
them on the same pages.

Every baseline answers one question: **in what order does this tool
believe the text should be read?** That is the question column detection
exists to answer, so it is the question on which the comparison turns.
Each returns a list of text blocks in the order the tool proposes.

Availability differs by machine, and a baseline that is not installed is
reported as unavailable rather than silently skipped -- a comparison
table with a quietly missing row is worse than one with a stated gap.
"""

from __future__ import annotations

import shutil
import socket
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class BaselineResult:
    """What one tool produced on one document."""

    name: str
    blocks: list[str]
    available: bool = True
    note: str = ""

    @property
    def text(self) -> str:
        return " ".join(self.blocks)


# --------------------------------------------------------------------
# 1. PyMuPDF get_text("blocks") -- the stock ordering
# --------------------------------------------------------------------
def pymupdf_blocks(pdf: Path) -> BaselineResult:
    """The library's own block ordering, taken as given.

    This is the cheapest possible control and the most informative one:
    the component is built on PyMuPDF, so this row shows what the same
    library already does before any of the layout work is added. A small
    margin here is a genuine result; a large one has to be earned.
    """
    import pymupdf

    out: list[str] = []
    with pymupdf.open(pdf) as doc:
        for page in doc:
            # sort=True asks PyMuPDF for its own reading order rather
            # than the order the blocks happen to sit in the file.
            for block in page.get_text("blocks", sort=True):
                text = block[4].strip()
                if text:
                    out.append(" ".join(text.split()))
    return BaselineResult("pymupdf-blocks", out)


# --------------------------------------------------------------------
# 2. pdfplumber -- independent rule-based grouping
# --------------------------------------------------------------------
def pdfplumber_lines(pdf: Path) -> BaselineResult:
    """pdfplumber's own word and line grouping.

    A second rule-based opinion that does not share PyMuPDF's code, so a
    disagreement between this row and the one above is informative about
    the extraction library rather than about the layout logic.
    """
    try:
        import pdfplumber
    except ImportError:
        return BaselineResult(
            "pdfplumber", [], available=False,
            note="not installed: pip install pdfplumber",
        )

    out: list[str] = []
    with pdfplumber.open(str(pdf)) as doc:
        for page in doc.pages:
            text = page.extract_text(layout=False) or ""
            for para in text.split("\n"):
                para = " ".join(para.split())
                if para:
                    out.append(para)
    return BaselineResult("pdfplumber", out)


# --------------------------------------------------------------------
# 3. GROBID -- the purpose-built scholarly structurer
# --------------------------------------------------------------------
GROBID_URL = "http://localhost:8070"

#: TEI puts everything under this namespace; the paths below need it.
_TEI = {"t": "http://www.tei-c.org/ns/1.0"}


def grobid(pdf: Path, url: str = GROBID_URL, timeout: int = 180) -> BaselineResult:
    """GROBID's TEI output, flattened to paragraphs in document order.

    This is the baseline that matters. GROBID is the established tool for
    structuring scholarly PDFs, it has been maintained for over a decade,
    and a reviewer will expect to see it. Losing to it on some measure is
    a more credible result than beating a flat extractor on all of them.

    It runs as a service, so it is unavailable unless the container is
    up::

        docker run --rm --init --ulimit core=0 -p 8070:8070 \
            grobid/grobid:0.8.2-crf

    The CRF-only image is the one to use here: about 500 MB against
    roughly 9 GB for the full image, no GPU needed, and faster. The
    deep-learning models in the full image improve citation and
    affiliation parsing, neither of which this comparison measures.

    The call is made with `requests` if it is importable and with curl
    otherwise, because this repository does not depend on requests for
    anything else.
    """
    tei = _grobid_tei(pdf, url, timeout)
    if tei is None:
        return BaselineResult(
            "grobid", [], available=False,
            note=f"no GROBID service at {url} (docker run --rm --init "
                 f"--ulimit core=0 -p 8070:8070 grobid/grobid:0.8.2-crf)",
        )

    try:
        root = ET.fromstring(tei)
    except ET.ParseError as exc:
        return BaselineResult("grobid", [], available=False,
                              note=f"TEI did not parse: {exc}")

    out: list[str] = []

    # The header first, and in reading order: TEI does not keep the
    # title, the authors and the abstract in <body> -- they live in
    # <teiHeader>, which an adapter that reads only the body silently
    # drops. Measured: reading the body alone put GROBID's recall at
    # 0.524 on the DPR paper, a figure that says nothing about GROBID
    # and everything about the adapter. Anyone who knows the format
    # would see it at once, and it flattered this component.
    out.extend(_header_blocks(root))

    body = root.find(".//t:text/t:body", _TEI)
    if body is None and not out:
        return BaselineResult("grobid", [], available=False,
                              note="TEI contained neither header nor body")

    if body is not None:
        for div in body.iter():
            tag = div.tag.split("}")[-1]
            if tag not in {"head", "p"}:
                continue
            text = " ".join("".join(div.itertext()).split())
            if text:
                out.append(text)

    # Footnotes sit outside the body too, in <back>, and a page's
    # footnotes are part of what a reader reads.
    back = root.find(".//t:text/t:back", _TEI)
    if back is not None:
        for note in back.iter():
            if note.tag.split("}")[-1] != "note":
                continue
            text = " ".join("".join(note.itertext()).split())
            if text:
                out.append(text)

    return BaselineResult("grobid", out)


def _header_blocks(root: ET.Element) -> list[str]:
    """Title, authors and abstract, in the order a reader meets them."""
    blocks: list[str] = []

    title = root.find(".//t:teiHeader//t:titleStmt/t:title", _TEI)
    if title is not None:
        text = " ".join("".join(title.itertext()).split())
        if text:
            blocks.append(text)

    names: list[str] = []
    for author in root.findall(
        ".//t:teiHeader//t:sourceDesc//t:author/t:persName", _TEI
    ):
        name = " ".join("".join(author.itertext()).split())
        if name:
            names.append(name)
    if names:
        blocks.append(", ".join(names))

    abstract = root.find(".//t:teiHeader//t:profileDesc/t:abstract", _TEI)
    if abstract is not None:
        for para in abstract.iter():
            if para.tag.split("}")[-1] != "p":
                continue
            text = " ".join("".join(para.itertext()).split())
            if text:
                blocks.append(text)

    return blocks


def _port_is_open(url: str, probe_timeout: float = 1.0) -> bool:
    """Is anything listening on the service's host and port?

    Asked before the POST rather than inferred from its failure. An HTTP
    client raises a different exception on every platform and version,
    and this harness must report a missing service as a row rather than
    stop the whole comparison -- so the absence is detected rather than
    caught. It also keeps the run fast: with no service, each document
    would otherwise wait out the request timeout.
    """
    parsed = urlparse(url if "//" in url else f"//{url}")
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), probe_timeout):
            return True
    except OSError:
        return False


def _grobid_tei(pdf: Path, url: str, timeout: int) -> str | None:
    """POST the PDF to GROBID; None if the service is not reachable."""
    if not _port_is_open(url):
        return None

    endpoint = f"{url.rstrip('/')}/api/processFulltextDocument"
    try:
        import requests
    except ImportError:
        requests = None

    if requests is not None:
        try:
            with pdf.open("rb") as fh:
                r = requests.post(endpoint, files={"input": fh},
                                  timeout=timeout)
            return r.text if r.status_code == 200 else None
        except Exception:
            return None

    if not shutil.which("curl"):
        return None
    try:
        proc = subprocess.run(
            ["curl", "-sS", "--fail", "--max-time", str(timeout),
             "-F", f"input=@{pdf}", endpoint],
            capture_output=True, text=True, timeout=timeout + 10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return proc.stdout if proc.returncode == 0 else None


# --------------------------------------------------------------------
# 4. The component itself, through the same interface
# --------------------------------------------------------------------
def layout_aware(pdf: Path) -> BaselineResult:
    """This component's own output, as ordered prose blocks."""
    from ingestion.chunking import chunk_regions
    from ingestion.layout import extract_regions
    from ingestion.sections import assign_sections

    regions = assign_sections(extract_regions(pdf, "eval"))
    chunks = chunk_regions(regions, "eval")
    return BaselineResult("layout-aware (ours)",
                          [" ".join(c.text.split()) for c in chunks])


def flat_baseline(pdf: Path) -> BaselineResult:
    """The in-repo control: flat text, fixed-size chunks."""
    from ingestion.baseline_extractor import extract_baseline

    result = extract_baseline(pdf)
    return BaselineResult("flat (control)",
                          [" ".join(c.text.split()) for c in result.chunks])


#: Order matters: weakest control first, this component last, so the
#: printed table reads as a ladder.
ALL = [
    flat_baseline,
    pymupdf_blocks,
    pdfplumber_lines,
    grobid,
    layout_aware,
]


def run_all(pdf: Path) -> list[BaselineResult]:
    """Every baseline on one document, failures reported not raised."""
    out = []
    for fn in ALL:
        try:
            out.append(fn(pdf))
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:  # noqa: BLE001 — one tool must not stop the rest
            out.append(BaselineResult(fn.__name__, [], available=False,
                                      note=f"{type(exc).__name__}: {exc}"))
    return out
