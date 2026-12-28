"""Parameter sensitivity — examiner item 9.

    python -m evaluation.sensitivity data/raw --truth truth.json

"Scientifically justify the selected thresholds." The engine carries
more than twenty tuned constants and, before this, one of them was
justified by measurement. The rest were set on a development split and
held fixed, which is honest practice but is not a justification.

What a sweep can establish
--------------------------
Varying a constant across a range and measuring the outcome gives one
of three answers, and all three are worth reporting:

**A plateau.** The metric is flat across a wide band and the chosen
value sits inside it. The exact number does not matter, and saying so
*is* the justification -- a result stronger than defending one value.

**A cliff.** Quality drops sharply past a point. Report where, and why
the chosen value sits on the safe side of it.

**Sensitive everywhere.** No stable band exists. The constant is
fragile; that is a limitation and it belongs in the paper as one.

**No movement at all.** The metric varies less than the noise floor
across the whole range. Reported as "not load-bearing" rather than as
a plateau at whichever end the last decimal favoured -- taking the
argmax of a flat line is reading noise, and it was this harness's own
first mistake: swept against a metric that barely moved,
TARGET_CHUNK_CHARS "wanted" 600 on one run and 2800 on the next.

What a sweep cannot establish
-----------------------------
That the value is optimal for documents unlike these. A plateau
measured on two papers is a plateau on two papers. The sweep narrows
the claim; it does not remove the need for a wider corpus.

Each constant is swept with every other held at its shipped value, so
interactions between them are not explored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingestion.chunking as CH                               # noqa: E402
import ingestion.layout as LAY                                # noqa: E402
from evaluation.ablation import _patched, score               # noqa: E402
from ingestion.sections import assign_sections                # noqa: E402


class Sweep:
    """One constant, the values to try, and the metric that answers for it."""

    def __init__(self, module, name: str, values: list,
                 metric: str, higher_is_better: bool, note: str):
        self.module = module
        self.name = name
        self.values = values
        self.metric = metric
        self.higher_is_better = higher_is_better
        self.note = note

    @property
    def shipped(self):
        return getattr(self.module, self.name)


#: The constants that change the output most, and the metric each one
#: is answerable to. A constant swept against a metric it cannot move
#: produces a flat line that means nothing -- see the section-label
#: stage in the ablation, which scored 0.000 on four metrics until one
#: that could see it was added.
SWEEPS = [
    Sweep(LAY, "GUTTER_ROUGH_RATIO",
          [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70],
          "tau", True,
          "pass 1 of column detection; above it a bin is not a gutter"),
    Sweep(LAY, "MIN_GUTTER_RATIO",
          [0.015, 0.025, 0.035, 0.045, 0.055, 0.070, 0.090],
          "tau", True,
          "narrowest gutter accepted, as a fraction of page width"),
    Sweep(LAY, "HEADING_SIZE_RATIO",
          [1.02, 1.06, 1.10, 1.12, 1.16, 1.20, 1.30, 1.45],
          "label", True,
          "a heading is this much larger than the page's median body size"),
    Sweep(LAY, "BOLD_RATIO_FOR_HEADING",
          [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
          "label", True,
          "or this fraction of its spans are bold"),
    # These two are judged on `useful`, not on `span` or `runt`.
    # Both of those mention the constant being swept -- runt is
    # *defined* by MIN_CHUNK_CHARS, and span falls mechanically as
    # chunks shrink -- so they restate the setting instead of judging
    # it. Measured: swept against runt, MIN_CHUNK_CHARS "wanted" 40,
    # which only means that at 40 almost nothing counts as a runt.
    Sweep(CH, "TARGET_CHUNK_CHARS",
          [400, 600, 800, 1000, 1200, 1600, 2000, 2800],
          "useful", True,
          "chunk length aimed for"),
    Sweep(CH, "MIN_CHUNK_CHARS",
          [40, 80, 120, 160, 200, 280, 400],
          "useful", True,
          "below this a chunk is a runt and is merged away"),
]


def run(pdfs: list[Path], truth: dict) -> dict[str, float]:
    rows = []
    for pdf in pdfs:
        regions = assign_sections(LAY.extract_regions(pdf, "sens"))
        rows.append(score(CH.chunk_regions(regions, "sens"), truth[pdf.name]))
    out = {}
    for key in ("tau", "intact", "span", "runt", "useful", "label"):
        kept = [r[key] for r in rows if r[key] == r[key]]
        out[key] = sum(kept) / len(kept) if kept else float("nan")
    return out


def plateau(values: list, scores: list[float], higher_is_better: bool,
            tolerance: float = 0.01) -> tuple:
    """The widest run of values whose score is within `tolerance` of the
    best. A wide plateau containing the shipped value is the result the
    sweep is looking for: it says the exact number is not load-bearing.
    """
    usable = [(v, s) for v, s in zip(values, scores) if s == s]
    if not usable:
        return (None, None)
    best = max(s for _, s in usable) if higher_is_better \
        else min(s for _, s in usable)

    def good(s: float) -> bool:
        return abs(s - best) <= tolerance

    longest: list = []
    current: list = []
    for value, s in zip(values, scores):
        if s == s and good(s):
            current.append(value)
            if len(current) > len(longest):
                longest = list(current)
        else:
            current = []
    return (longest[0], longest[-1]) if longest else (None, None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--truth", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=0.01,
                    help="how close to the best still counts as the plateau")
    args = ap.parse_args(argv)

    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    pdfs = [p for p in sorted(args.corpus.glob("*.pdf")) if p.name in truth]
    if not pdfs:
        print(f"no PDF in {args.corpus} has ground truth in {args.truth}")
        return 1

    print(f"{len(pdfs)} document(s) with ground truth, "
          f"tolerance {args.tolerance}\n")

    verdicts = []
    for sweep in SWEEPS:
        print(f"{sweep.name}   (shipped {sweep.shipped})")
        print(f"  {sweep.note}")
        print(f"  {'value':>10} {sweep.metric:>9}")

        scores = []
        for value in sweep.values:
            with _patched(targets=[(sweep.module, sweep.name, value)]):
                s = run(pdfs, truth)[sweep.metric]
            scores.append(s)
            mark = "  <- shipped" if value == sweep.shipped else ""
            print(f"  {value:>10} {s:9.3f}{mark}")

        spread = (max(s for s in scores if s == s)
                  - min(s for s in scores if s == s))
        low, high = plateau(sweep.values, scores,
                            sweep.higher_is_better, args.tolerance)

        if spread <= 2 * args.tolerance:
            # The metric barely moves at all. Picking the argmax out of
            # that is reading noise: a narrow "plateau" at one end only
            # says which value the last decimal happened to favour.
            verdict = (f"not load-bearing -- {sweep.metric} varies by only "
                       f"{spread:.3f} across {sweep.values[0]} to "
                       f"{sweep.values[-1]}")
        elif low is None:
            verdict = "no stable band -- fragile, report as a limitation"
        elif low <= sweep.shipped <= high:
            verdict = (f"plateau {low} to {high}, shipped value inside it"
                       if low != high else
                       f"single best value {low}; no plateau")
        else:
            verdict = (f"plateau {low} to {high} -- the shipped value "
                       f"{sweep.shipped} is OUTSIDE it")
        if spread > 2 * args.tolerance:
            # Carry the spread into every verdict: a plateau found
            # inside a 0.03 band on two documents is weak evidence, and
            # the reader should be able to see that without re-running.
            verdict += f"  (spread {spread:.3f})"
        verdicts.append((sweep.name, sweep.shipped, verdict))
        print(f"  => {verdict}\n")

    print(f"{'constant':26} {'shipped':>10}   verdict")
    print("-" * 78)
    for name, shipped, verdict in verdicts:
        print(f"{name:26} {shipped:>10}   {verdict}")
    print("\nEach constant is swept with the others held at their shipped "
          "values, so\ninteractions are not explored. A plateau measured on "
          "this corpus is a\nplateau on this corpus.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
