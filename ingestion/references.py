"""
Box 4b — split a paper's reference list into individual references.

Member 2 verifies references one at a time: he asks, for each one, whether
that paper exists and whether the citing sentence is supported by it. What
sections.py hands him is not that. It is the REFERENCES section as a handful
of chunks, each a few hundred characters of running text that happens to
contain several references and usually cuts through the middle of one.

So he was doing his own extraction over the raw PDF to get a list — which
throws away the section detection this component exists to provide. This
module closes that gap: chunks in, one string per reference out.

HOW THE SPLIT IS DECIDED

Two reference styles cover almost everything we meet:

    numbered      [1] V. Karpukhin, B. Oguz, ... EMNLP 2020.
                  1. V. Karpukhin, B. Oguz, ... EMNLP 2020.

    author-year   Karpukhin, V., Oguz, B., ... (2020). Dense passage ...

The numbered case looks easy and is not: a marker like "[12]" also appears
inside an entry, in "as shown in [12]", and in the running text of a chunk
that spilled over from the previous section. Splitting on every marker
shreds the list.

What makes a marker real is not how it is written but WHERE IT SITS IN A
SEQUENCE. A reference list numbers its entries 1, 2, 3 ... N in order, with
no repeats and no gaps. A citation inside an entry does not continue that
sequence. So this module finds every marker, then keeps the longest run of
them that climbs by one from a plausible start, and splits only on those.
Everything else is text inside an entry, which is where it belongs.

The author-year case has no markers, so it is split on blank lines, and
failing that on a line that begins like a surname right after a line that
ended like the end of an entry.

WHAT THIS DOES NOT DO

It does not parse an entry into author / title / year / venue. Member 2's
service already resolves entries against arXiv and Semantic Scholar, which
want the string, not our guess at its parts. Splitting is the part he
cannot do without our section labels; parsing is the part he can.
"""

from __future__ import annotations

import re

__all__ = ["split_references", "join_reference_chunks"]


# A marker at the very start of a line: "[12]" or "12." or "12)".
# Anchored to the line start on purpose -- "as shown in [12]" never matches.
_MARKER_RE = re.compile(r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})[.)])\s+")

# A line that starts like a surname: "Karpukhin, V.," or "Lewis P." Used only
# when there are no markers at all.
_SURNAME_RE = re.compile(r"^[A-Z][A-Za-z'’À-ɏ-]{1,24},?\s+[A-Z]")

# A line that ends like the end of an entry: a year, a page range, a DOI or a
# full stop after a lowercase word. Deliberately loose -- it only has to be
# right often enough to beat splitting on nothing.
_ENTRY_END_RE = re.compile(
    r"(?:\(\d{4}\)|\b(?:19|20)\d{2}[a-z]?\.?|\bpp?\.\s*\d+(?:[-–]\d+)?|doi:\S+)\s*\.?\s*$",
    re.IGNORECASE,
)

# A hyphen at a line break inside a word: "Retrieval-\nAugmented".
_SOFT_HYPHEN_RE = re.compile(r"(\w)[-‐‑]\n(\w)")

# A four-digit year, used to tell "one reference" from "a list we failed to
# cut": one reference carries one year, occasionally two.
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")

# Shortest thing we will call a reference. Below this it is a stray marker,
# a page number, or the tail of a heading.
MIN_REFERENCE_CHARS = 20


def join_reference_chunks(texts: list[str]) -> str:
    """Put the REFERENCES chunks back together in reading order.

    Chunking cuts the reference list wherever the chunk size ran out, which
    is usually mid-entry. Joining with a newline rather than a space keeps
    the line structure the marker test depends on, and costs nothing when
    the cut happened at a line break anyway.
    """
    return "\n".join(t for t in texts if t and t.strip())


def _markers(lines: list[str]) -> list[tuple[int, int]]:
    """(line index, number) for every line that opens with a marker."""
    found = []
    for i, line in enumerate(lines):
        m = _MARKER_RE.match(line)
        if m:
            found.append((i, int(m.group(1) or m.group(2))))
    return found


def _longest_ascending_run(markers: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The longest run of markers that climbs by exactly one.

    This is what separates a reference list from numbers that merely look
    like one. A list numbered 1..28 gives a run of 28. A stray "[3]" quoted
    inside entry 11 gives a run of 1, and loses.

    Ties go to the earlier run, so a list that restarts (an appendix with
    its own references) keeps the first one rather than the last.
    """
    if not markers:
        return []

    best: list[tuple[int, int]] = []
    current: list[tuple[int, int]] = [markers[0]]

    for previous, marker in zip(markers, markers[1:]):
        if marker[1] == previous[1] + 1:
            current.append(marker)
        else:
            if len(current) > len(best):
                best = current
            current = [marker]
    if len(current) > len(best):
        best = current

    # A run of one is not evidence of anything.
    return best if len(best) > 1 else []


def _split_on_markers(lines: list[str], run: list[tuple[int, int]]) -> list[str]:
    starts = [i for i, _ in run]
    entries = []
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        body = " ".join(lines[start:end])
        entries.append(_MARKER_RE.sub("", body, count=1))
    return entries


def _split_without_markers(lines: list[str]) -> list[str]:
    """Author-year style: no markers to lean on.

    Blank lines first, because a list that has them is already telling us
    where the entries are. Otherwise start a new entry at a line that looks
    like a surname and whose predecessor looked like the end of an entry --
    both tests must pass, so a two-line entry is not cut in half.
    """
    blocks: list[list[str]] = [[]]
    for line in lines:
        if not line.strip():
            if blocks[-1]:
                blocks.append([])
            continue
        blocks[-1].append(line)
    if len(blocks) > 2:
        return [" ".join(b) for b in blocks if b]

    entries: list[str] = []
    current: list[str] = []
    for i, line in enumerate(lines):
        opens = bool(_SURNAME_RE.match(line.strip()))
        after_end = i > 0 and bool(_ENTRY_END_RE.search(lines[i - 1].strip()))
        if current and opens and after_end:
            entries.append(" ".join(current))
            current = []
        current.append(line)
    if current:
        entries.append(" ".join(current))
    return entries


def split_references(text: str) -> list[str]:
    """One string per reference, in the order they appear.

    Returns [] for empty input, and for a block with nothing in it long
    enough to be a reference. Never raises: a reference list we cannot read
    is a reference list we report as empty, not a 500 for Member 2.
    """
    if not text or not text.strip():
        return []

    text = _SOFT_HYPHEN_RE.sub(r"\1\2", text)
    lines = text.splitlines()

    # Drop a leading "References" / "REFERENCES" / "Bibliography" heading.
    while lines and re.fullmatch(
        r"\s*(?:\d+\.?\s*)?(?:references|bibliography|works cited)\s*",
        lines[0],
        re.IGNORECASE,
    ):
        lines = lines[1:]

    markers = _markers(lines)
    run = _longest_ascending_run(markers)

    if run:
        entries = _split_on_markers(lines, run)
    elif markers:
        # Numbered-looking lines that do not climb by one are not a reference
        # list: "3. Results were mixed ... 17. The remaining gap ..." is body
        # text that survived into this block. Falling through to the
        # markerless path would glue it into one giant "reference", which
        # Member 2 would then try to verify and report as fake. An empty
        # list is the honest answer -- he can tell nothing from something.
        return []
    else:
        entries = _split_without_markers(lines)

    cleaned = []
    for entry in entries:
        entry = " ".join(entry.split())
        if len(entry) >= MIN_REFERENCE_CHARS:
            cleaned.append(entry)

    if len(cleaned) == 1 and len(_YEAR_RE.findall(cleaned[0])) >= 3:
        # One entry holding three or more years is not one reference; it is
        # a list the markerless path failed to cut. Same reasoning as above.
        return []

    return cleaned
