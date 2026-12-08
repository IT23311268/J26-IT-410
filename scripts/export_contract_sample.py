"""
export_contract_sample.py - write schema/orchestration_sample_output.json.

    python scripts/export_contract_sample.py

Runs the component on data/raw/sample_paper.pdf (rules only, no Gemini) in a
temporary folder and saves the OUTPUT CONTRACT it produces, so other members
can see a real example of the JSON without running anything.
"""

from __future__ import annotations

import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from orchestration.contract import to_contract          # noqa: E402
from orchestration.pipeline import run_pipeline          # noqa: E402

SAMPLE = os.path.join(ROOT, "data", "raw", "sample_paper.pdf")
OUT = os.path.join(ROOT, "schema", "orchestration_sample_output.json")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        result = run_pipeline(SAMPLE, outdir=os.path.join(tmp, "sample_paper"), offline=True)
        summary = to_contract(result)
    summary.input_file = "sample_paper.pdf"
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(summary.model_dump_json(indent=2) + "\n")
    print(f"Written: {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
