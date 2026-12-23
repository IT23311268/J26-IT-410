"""Build the reading-order ground truth for a real paper, by hand.

The evaluation in `evaluation/compare.py` scores each tool against the
order a human reads the page in. Nobody has written that order down for
a published paper, so it has to be made once, by eye, and then it serves
every baseline and every ablation afterwards.

This writes a draft ordering and leaves it to be corrected, which is far
faster than typing one from scratch: the component's own output is
usually right, and the work is spotting where it is not.

    python scripts/make_truth.py data/raw/paper.pdf --pages 1-4

That writes `truth/paper.pdf.txt`, one line per region, in the order the
component proposed, each tagged with its page and type::

    [p1 heading] Dense Passage Retrieval for Open-Domain Question ...
    [p1 body   ] Open-domain question answering relies on efficient ...
    [p2 body   ] We show that retrieval can be practically implemented ...

Open it beside the PDF and **reorder the lines** so they read the way a
human reads the paper. Delete a line only if it is not text a reader
reads -- a running header, a page number. Do not edit the words: the
scorer locates each line in a tool's output by matching it, so an edited
line matches nothing and is silently dropped from the score.

When every paper is done::

    python scripts/make_truth.py --collect truth/ -o truth.json
    python -m evaluation.compare data/raw --truth truth.json

A page takes a couple of minutes. Fifteen pages is an afternoon, and it
is the input that corrections 10, 11, 15 and 16 all depend on.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingestion.layout import extract_regions  # noqa: E402
from ingestion.sections import assign_sections  # noqa: E402
from schema.ingestion_schema_v1 import RegionType  # noqa: E402

#: Regions a reader actually reads. Figures and tables are artifacts and
#: carry no words of their own, so they take no place in a reading order.
READABLE = (RegionType.HEADING, RegionType.BODY, RegionType.CAPTION)

LINE = re.compile(r"^\[p(\d+)\s+(\w+)\s*\]\s*(.+)$")


def parse_pages(spec: str | None, page_count: int) -> set[int] | None:
    """"1-4" or "2,5,7" or None for every page. One-based, inclusive."""
    if not spec:
        return None
    wanted: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-", 1))
            wanted.update(range(lo, hi + 1))
        else:
            wanted.add(int(part))
    return {p for p in wanted if 1 <= p <= page_count}


def draft(pdf: Path, out_dir: Path, pages: str | None) -> Path:
    regions = assign_sections(extract_regions(pdf, "truth"))
    page_count = max((r.bbox.page for r in regions), default=0) + 1
    wanted = parse_pages(pages, page_count)

    lines: list[str] = []
    for region in regions:
        if region.region_type not in READABLE:
            continue
        page = region.bbox.page + 1
        if wanted is not None and page not in wanted:
            continue
        text = " ".join(region.text.split())
        if not text:
            continue
        lines.append(f"[p{page} {region.region_type.value:7}] {text}")

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{pdf.name}.txt"
    target.write_text(
        "# Reorder these lines into true reading order. Do not edit the\n"
        "# words -- the scorer matches on them. Delete a line only if it\n"
        "# is not something a reader reads (running head, page number).\n"
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    return target


def collect(truth_dir: Path, out: Path) -> int:
    """Fold the corrected .txt files into the JSON the scorer reads."""
    truth: dict[str, list[str]] = {}
    for path in sorted(truth_dir.glob("*.txt")):
        sentences: list[str] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            match = LINE.match(raw.strip())
            sentences.append(match.group(3).strip() if match else raw.strip())
        if sentences:
            truth[path.stem] = sentences
    out.write_text(json.dumps(truth, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    return len(truth)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="?", type=Path)
    ap.add_argument("--pages", help='e.g. "1-4" or "2,5,7"; default all')
    ap.add_argument("--out-dir", type=Path, default=Path("truth"))
    ap.add_argument("--collect", type=Path, metavar="DIR",
                    help="fold corrected .txt files into JSON")
    ap.add_argument("-o", "--output", type=Path, default=Path("truth.json"))
    args = ap.parse_args(argv)

    if args.collect:
        n = collect(args.collect, args.output)
        print(f"wrote {args.output} covering {n} document(s)")
        return 0

    if not args.pdf:
        ap.error("give a PDF, or --collect DIR")
    if not args.pdf.exists():
        print(f"no such file: {args.pdf}")
        return 1

    target = draft(args.pdf, args.out_dir, args.pages)
    n = sum(1 for line in target.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#"))
    print(f"wrote {target} with {n} lines")
    print("reorder it beside the PDF, then:")
    print(f"  python scripts/make_truth.py --collect {args.out_dir} "
          f"-o truth.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
