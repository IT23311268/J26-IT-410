"""Reading-order agreement — Kendall's tau-b.

Why this metric and not an extraction metric: a baseline and this
component both recover almost all of the text on a page. What separates
them is the *order* they put it in, and that is what a wrong column
boundary destroys. Counting characters would show the two as equal while
one of them has interleaved the columns.

Tau-b is used rather than tau-a because ground-truth order can contain
ties when two regions genuinely have no required order between them.

Pure Python: this is O(n^2) in the number of ground-truth items, which
for a page of a research paper is a few dozen. Nothing here needs scipy.
"""

from __future__ import annotations

import re
import unicodedata


#: Everything that is not a letter or a digit. Punctuation, spaces,
#: hyphens and line breaks all go, because every tool writes them
#: differently and none of those differences is a reading-order error.
_NOISE = re.compile(r"[^a-z0-9]+")


def normalise(text: str) -> str:
    """Fold a string to the form every tool can be compared on.

    The tools disagree about how to write the same sentence, and an
    exact match punishes that disagreement as if the text were missing.
    A word broken across a line is the clearest case: a page holding

        ...is usually imple-
        mented using TF-IDF...

    comes back from this component as "imple- mented", because it joins
    the lines and leaves the hyphen, and from GROBID as "implemented",
    because it repairs the break. Both are faithful; only one of them
    matched, and the ground truth was drafted from this component's own
    output, so the conventions in it were this component's. Measured on
    the DPR paper before this was fixed: recall 1.000 for us, 0.127 for
    pdfplumber and 0.079 for GROBID, against 105 blocks of perfectly
    reasonable GROBID output. That is not a result about reading order,
    it is a result about spelling, and it flattered this component.

    So the comparison runs on letters and digits alone: NFKC first, so
    that the ligatures a typesetter leaves in a PDF ("eﬃcient") fold
    into their letters, then case, then everything else dropped. Word
    boundaries go with it, which in principle allows a spurious match;
    at the length of a ground-truth sentence that is not a real risk.
    """
    return _NOISE.sub("", unicodedata.normalize("NFKC", text).lower())


def kendall_tau_b(ranks: list[int]) -> float:
    """Agreement between `ranks` and the natural order 0, 1, 2, ...

    +1.0 identical order, 0.0 no better than chance, -1.0 reversed.
    NaN when fewer than two items can be compared, because agreement is
    undefined for a single item rather than perfect.
    """
    n = len(ranks)
    if n < 2:
        return float("nan")

    concordant = discordant = ties = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = ranks[i], ranks[j]
            if a == b:
                ties += 1
            elif a < b:
                concordant += 1
            else:
                discordant += 1

    denominator = concordant + discordant
    if denominator == 0:
        return float("nan")
    return (concordant - discordant) / denominator


def recovered(blocks: list[str], ground_truth: list[str]) -> set[int]:
    """Indices of the authored sentences this tool reproduced intact."""
    joined = normalise(" ".join(blocks))
    return {i for i, s in enumerate(ground_truth)
            if joined.find(normalise(s)) >= 0}


def order_agreement(
    blocks: list[str],
    ground_truth: list[str],
    only: set[int] | None = None,
) -> tuple[float, int, int]:
    """Score one tool's block order against the authored order.

    Each ground-truth sentence is located in the tool's concatenated
    output; the positions it is found at, read in output order, are the
    ranks scored.

    `only` restricts scoring to a given set of ground-truth indices, and
    passing the set every tool recovered is what makes the scores
    comparable. Without it each tool is scored on a different subset,
    and a tool that drops the hard sentences -- the ones spanning two
    columns, which are exactly the ones it would have misordered --
    scores higher for having lost them. Measured on the DPR paper: the
    flat extractor reached 0.987 on the 47 sentences it kept, against
    0.911 on all 63 for the full pipeline. Recall is reported beside
    tau for the same reason.

    Returns (tau, matched, total).
    """
    joined = normalise(" ".join(blocks))
    found: list[tuple[int, int]] = []
    for rank, sentence in enumerate(ground_truth):
        if only is not None and rank not in only:
            continue
        position = joined.find(normalise(sentence))
        if position >= 0:
            found.append((position, rank))

    found.sort()
    total = len(only) if only is not None else len(ground_truth)
    return kendall_tau_b([rank for _, rank in found]), len(found), total


def recall(blocks: list[str], ground_truth: list[str]) -> float:
    """Fraction of authored sentences that survive intact in the output.

    Reported beside tau so that a tool cannot score well on ordering by
    dropping the text it would have ordered badly.
    """
    if not ground_truth:
        return float("nan")
    joined = normalise(" ".join(blocks))
    hits = sum(1 for s in ground_truth if normalise(s) in joined)
    return hits / len(ground_truth)
