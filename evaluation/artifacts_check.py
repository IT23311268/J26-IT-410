"""Artifact extraction and linking, measured — examiner item 15.

    python -m evaluation.artifacts_check data/raw

"Validate the accuracy and relevance of automatically positioned
figures, tables, and equations."

Where the ground truth comes from
---------------------------------
A paper states how many figures and tables it has, in its own caption
numbering: a document that prints "Figure 1:" through "Figure 5:" has
five figures, and one that cites "Table 3" has at least three tables.
That numbering is read here from the **raw PyMuPDF text**, not from the
pipeline's own caption regions, so it is independent of the stage being
measured. No hand-drawn boxes are needed and the check runs on any
paper, labelled or not.

What this measures
------------------
``recall``
    Of the figures and tables the document numbers, how many did Box 6
    emit *with that number on them*? Matched by number rather than by
    count, so a document where seven were found and eight expected also
    says which one is missing.

``precision``
    Of the numbered artifacts Box 6 emitted, how many carry a number
    the document actually uses? One above the highest number the paper
    prints is a false positive -- a decorative rule or a logo taken for
    a figure.

Documents that number nothing are reported separately and left out of
both. A lecture deck has figures and does not caption them "Figure 1:",
so this method has no ground truth for it; counting its artifacts as
false positives would measure the method, not the stage. Across the
author's corpus that mistake read as precision 0.183.

``link miss``
    Box 7 binds an artifact to a chunk when the text names it, and
    returns no edge otherwise. An empty edge list is correct when the
    text never refers to the artifact and a miss when it does. This
    separates the two by searching the raw text for the label, which
    the linking stage never sees in that form.

What it does not measure
------------------------
Where the crop falls on the page. That needs a hand-drawn box per
artifact and an IoU against it; the counts below say an artifact was
found, not that its boundary is right. `--save-crops` writes the images
out so a sample can be inspected directly.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf                                                # noqa: E402

from ingestion.artifacts import extract_artifacts             # noqa: E402
from ingestion.chunking import chunk_regions                  # noqa: E402
from ingestion.layout import extract_regions                  # noqa: E402
from ingestion.linking import link_artifacts                  # noqa: E402
from ingestion.rasterise import rasterise_pdf                 # noqa: E402
from ingestion.sections import assign_sections                # noqa: E402
from schema.ingestion_schema_v1 import ArtifactType           # noqa: E402

#: "Figure 3", "Fig. 3", "Table 1" -- the forms papers actually print,
#: read from the raw text so the pipeline's own caption detection has
#: no say in the ground truth.
_LABEL_RE = re.compile(r"\b(fig(?:ure|\.)?|table|tbl\.?)\s*(\d{1,2})\b",
                       re.IGNORECASE)

_KIND = {"fig": "figure", "figure": "figure", "fig.": "figure",
         "table": "table", "tbl": "table", "tbl.": "table"}


def labels_in(text: str) -> dict[str, set[int]]:
    """Every figure and table number the document itself uses."""
    found: dict[str, set[int]] = {"figure": set(), "table": set()}
    for word, number in _LABEL_RE.findall(text):
        kind = _KIND.get(word.lower().rstrip("."), None) \
            or _KIND.get(word.lower(), None)
        if kind:
            found[kind].add(int(number))
    return found


def raw_text(pdf: Path) -> str:
    with pymupdf.open(pdf) as doc:
        return " ".join(page.get_text() for page in doc)


#: Characters Windows will not accept in a filename. Artifact ids are
#: namespaced with "::", which is legal on Linux and an OSError on
#: Windows -- the crops wrote fine here and the test failed there.
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _crop_name(pdf: Path, artifact_id: str) -> str:
    return f"{_UNSAFE.sub('_', pdf.stem)[:18]}_" \
           f"{_UNSAFE.sub('_', artifact_id)}.png"


@dataclass
class Result:
    pdf: str
    expected: dict[str, set] = field(default_factory=dict)
    found: dict[str, set] = field(default_factory=dict)
    equations: int = 0
    empty_edges: int = 0
    empty_but_cited: int = 0
    linked: int = 0
    uncaptioned: int = 0
    emitted_total: int = 0

    def _flat(self, which: dict[str, set]) -> set:
        return {(k, n) for k, nums in which.items() for n in nums}

    @property
    def total_expected(self) -> int:
        return len(self._flat(self.expected))

    @property
    def matched(self) -> int:
        return len(self._flat(self.expected) & self._flat(self.found))

    @property
    def numbered(self) -> int:
        return len(self._flat(self.found))

    @property
    def missing(self) -> set:
        return self._flat(self.expected) - self._flat(self.found)

    @property
    def scoreable(self) -> bool:
        """A document that numbers nothing gives this method no ground
        truth, so it is reported and not scored."""
        return self.total_expected > 0


def check(pdf: Path, crop_dir: Path | None = None) -> Result:
    text = raw_text(pdf)
    expected_numbers = labels_in(text)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        regions = assign_sections(extract_regions(pdf, "chk"))
        pages = rasterise_pdf(pdf, "chk", root, dpi=200)
        artifacts = extract_artifacts(regions, pages, "chk", root)
        chunks = chunk_regions(regions, "chk")
        artifacts, chunks = link_artifacts(artifacts, chunks)
        return _score(pdf, text, expected_numbers, artifacts,
                      crop_dir, root)


def _score(pdf, text, expected_numbers, artifacts, crop_dir, root):

    res = Result(pdf.name)
    res.expected = {k: set(v) for k, v in expected_numbers.items()}
    res.found = {"figure": set(), "table": set()}
    res.equations = sum(
        1 for a in artifacts if a.artifact_type is ArtifactType.EQUATION)
    res.emitted_total = sum(
        1 for a in artifacts if a.artifact_type is not ArtifactType.EQUATION)

    # Match by the number on the caption, not by how many came out.
    for artifact in artifacts:
        if artifact.artifact_type is ArtifactType.EQUATION:
            continue
        if not artifact.caption:
            res.uncaptioned += 1
            continue
        for kind, numbers in labels_in(artifact.caption).items():
            res.found[kind].update(numbers)

    for artifact in artifacts:
        if artifact.artifact_type is ArtifactType.EQUATION:
            continue
        if artifact.linked_chunk_ids:
            res.linked += 1
            continue
        res.empty_edges += 1
        if not artifact.caption:
            continue
        # The artifact carries a caption, so it has a number. Does the
        # body of the paper ever name that number?
        numbers = labels_in(artifact.caption)
        cited = any(
            len(re.findall(rf"\b(?:fig(?:ure|\.)?|table|tbl\.?)\s*{n}\b",
                           text, re.IGNORECASE)) > 1
            for kind in numbers for n in numbers[kind]
        )
        res.empty_but_cited += cited

    if crop_dir is not None:
        crop_dir.mkdir(parents=True, exist_ok=True)
        for artifact in artifacts:
            # image_path is stored relative to the run's output root,
            # so it has to be resolved against it before the crop can
            # be copied out of the temporary directory.
            if not artifact.image_path:
                continue
            source = root / artifact.image_path
            if source.exists():
                shutil.copy(source,
                            crop_dir / _crop_name(pdf, artifact.artifact_id))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--save-crops", type=Path, default=None,
                    help="write the extracted images here for inspection")
    ap.add_argument("--min-pages", type=int, default=5,
                    help="skip documents shorter than this (synthetic "
                         "fixtures carry no figure numbering)")
    args = ap.parse_args(argv)

    pdfs = []
    for pdf in sorted(args.corpus.glob("*.pdf")):
        with pymupdf.open(pdf) as doc:
            if doc.page_count >= args.min_pages:
                pdfs.append(pdf)
    if not pdfs:
        print(f"no document of {args.min_pages}+ pages in {args.corpus}")
        return 1

    print(f"{'document':34} {'numbers':>8} {'matched':>8} {'found':>6} "
          f"{'eqn':>5} {'linked':>7} {'no edge':>8} {'missed':>7}")
    print("-" * 88)

    scored, skipped = [], []
    for pdf in pdfs:
        r = check(pdf, args.save_crops)
        (scored if r.scoreable else skipped).append(r)
        if r.scoreable:
            print(f"{r.pdf[:34]:34} {r.total_expected:8d} {r.matched:8d} "
                  f"{r.emitted_total:6d} {r.equations:5d} {r.linked:7d} "
                  f"{r.empty_edges:8d} {r.empty_but_cited:7d}")

    if skipped:
        print("\nnot scored -- these documents number no figures or tables, "
              "so this\nmethod has no ground truth for them:")
        for r in skipped:
            print(f"  {r.pdf[:46]:46} {r.emitted_total:4d} artifacts emitted")

    if not scored:
        print("\nno document in the corpus numbers its figures or tables.")
        return 0

    expected = sum(r.total_expected for r in scored)
    matched = sum(r.matched for r in scored)
    numbered = sum(r.numbered for r in scored)
    uncaptioned = sum(r.uncaptioned for r in scored)
    linked = sum(r.linked for r in scored)
    empty = sum(r.empty_edges for r in scored)
    missed = sum(r.empty_but_cited for r in scored)
    bound = linked + empty

    print()
    print(f"documents scored                         {len(scored)}")
    print(f"figures and tables the papers number     {expected}")
    print(f"  matched by number                      {matched}")
    print(f"  recall                                 {matched / expected:.3f}")
    if numbered:
        print(f"  precision                              "
              f"{matched / numbered:.3f}")
    print(f"artifacts emitted without a caption      {uncaptioned}  "
          f"(not matchable either way)")
    if bound:
        print(f"artifacts bound to at least one chunk    {linked}  "
              f"({linked / bound:.3f})")
        print(f"artifacts with no edge                   {empty}  "
              f"({empty / bound:.3f})")
        print(f"  of those, named in the body anyway     {missed}")
    gaps = [(r.pdf, sorted(r.missing)) for r in scored if r.missing]
    if gaps:
        print("\nnumbered but not emitted:")
        for name, miss in gaps:
            pretty = ", ".join(f"{k} {n}" for k, n in miss)
            print(f"  {name[:40]:40} {pretty}")
    print()
    print("\nGround truth is the paper's own figure and table numbering, "
          "read from the\nraw text, so it is independent of the stage "
          "being measured. These counts say\nan artifact was found and "
          "bound, not where its boundary falls.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
