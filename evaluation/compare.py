"""Run every baseline over a corpus and print the comparison table.

Usage:
    python -m evaluation.compare <corpus-dir> [--truth truth.json]

Ground truth is a JSON mapping of PDF filename -> list of sentences in
the order a human reads them, as `scripts/make_truth.py` produces.
Without it the run reports block counts only, because an order metric
with no reference order is meaningless.

Each baseline is scored against this component on the sentences they
both recovered. Scoring every tool on one subset common to all of them
sounds fairer and is not: the weakest tool then decides the comparison.
Measured on the DPR paper, pdfplumber reproduced 8 of 63 sentences, so
all four tools were scored on those 8 and three of them tied at 0.857.
Pairwise keeps each comparison apples-to-apples. Recall is reported over
the whole ground truth, because a tool that drops the sentences spanning
two columns -- the ones it would have misordered -- must not be rewarded
for losing them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.baselines import run_all                       # noqa: E402
from evaluation.order_metric import (                          # noqa: E402
    order_agreement,
    recall,
    recovered,
)

#: The row every other row is compared against.
OURS = "layout-aware (ours)"

HEAD = (f"  {'baseline':22} {'blocks':>6} {'recall':>7} "
        f"{'tau':>7} {'ours':>7} {'shared':>9}")


def _mean(values: list[float]) -> float:
    kept = [v for v in values if v == v]          # drop NaN
    return sum(kept) / len(kept) if kept else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--truth", type=Path, default=None,
                    help="JSON: {pdf filename: [sentence, ...]}")
    args = ap.parse_args(argv)

    pdfs = sorted(args.corpus.glob("*.pdf"))
    if not pdfs:
        print(f"no PDFs in {args.corpus}")
        return 1

    truth: dict[str, list[str]] = {}
    if args.truth and args.truth.exists():
        # encoding is explicit: on Windows the default is cp1252, and a
        # scholarly PDF yields ligatures and daggers it cannot decode.
        truth = json.loads(args.truth.read_text(encoding="utf-8"))

    totals: dict[str, list[tuple[float, float, float]]] = {}
    unavailable: dict[str, str] = {}

    for pdf in pdfs:
        gt = truth.get(pdf.name)
        print(f"\n{pdf.name}" + ("" if gt else "   (no ground truth)"))

        results = run_all(pdf)
        for res in results:
            if not res.available:
                unavailable.setdefault(res.name, res.note)
                print(f"  {res.name:22} unavailable - {res.note}")

        working = [r for r in results if r.available]
        if not gt:
            for res in working:
                print(f"  {res.name:22} {len(res.blocks):6d} blocks")
            continue

        ours = next((r for r in working if r.name == OURS), None)
        ours_got = recovered(ours.blocks, gt) if ours else set()

        print(HEAD)
        for res in working:
            shared = recovered(res.blocks, gt) & ours_got
            tau, _, _ = order_agreement(res.blocks, gt, only=shared)
            ours_tau = (order_agreement(ours.blocks, gt, only=shared)[0]
                        if ours else float("nan"))
            rec = recall(res.blocks, gt)
            totals.setdefault(res.name, []).append((rec, tau, ours_tau))
            print(f"  {res.name:22} {len(res.blocks):6d} {rec:7.3f} "
                  f"{tau:7.3f} {ours_tau:7.3f} "
                  f"{len(shared):5d}/{len(gt):<3d}")

    if totals:
        print(f"\n{'baseline':24} {'recall':>8} {'tau':>8} {'ours':>8} "
              f"{'docs':>6}")
        print("-" * 60)
        for name, rows in totals.items():
            print(f"{name:24} "
                  f"{_mean([r for r, _, _ in rows]):8.3f} "
                  f"{_mean([t for _, t, _ in rows]):8.3f} "
                  f"{_mean([o for _, _, o in rows]):8.3f} "
                  f"{len(rows):6d}")
        print("\ntau and ours are scored on the sentences that baseline and "
              "ours both\nrecovered, so each row is a fair pairwise "
              "comparison. recall is over\nall ground-truth sentences.")

    if unavailable:
        print("\nnot measured:")
        for name, note in unavailable.items():
            print(f"  {name}: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
