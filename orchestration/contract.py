"""
contract.py - turn a finished run into the OUTPUT CONTRACT (schema/orchestration_schema_v1.py).

    from orchestration.pipeline import run_pipeline
    from orchestration.contract import to_contract

    result = run_pipeline("data/raw/sample_paper.pdf", outdir="data/processed/sample_paper")
    summary = to_contract(result)          # an OrchestrationResult (Pydantic model)
    summary.model_dump_json(indent=2)      # the JSON other components can read

This only READS the result; it changes nothing in the pipeline.
"""

from __future__ import annotations

import os
from dataclasses import asdict

from schema.orchestration_schema_v1 import (ComplianceCheck, ComplianceSummary, OrchestrationResult,
                                            OutputFiles, PlacementSummary, RubricSummary)

from .rubric.rubric import rubric_score, summary


def _name(path: str) -> str:
    return os.path.basename(path) if path else ""


def to_contract(result) -> OrchestrationResult:
    """Build the output contract from a PipelineResult."""
    paper = result.paper
    kind = "package" if result.is_package else os.path.splitext(result.input_path)[1].lower().lstrip(".")
    report = result.compliance
    yes, applicable, pct = rubric_score(result.rubric)
    placement = getattr(paper, "placement_summary", {}) or {}
    before, after = placement.get("before") or {}, placement.get("after") or {}
    return OrchestrationResult(
        paper_id=result.stem,
        input_file=_name(result.input_path),
        input_kind=kind,
        title=paper.title,
        authors=list(paper.authors),
        outputs=OutputFiles(
            ieee_docx=_name(result.docx_path),
            annotated_docx=_name(result.annotated_path),
            compliance_json=f"{result.stem}_compliance.json",
            rubric_json=f"{result.stem}_rubric.json",
            paper_json=f"{result.stem}_ieee_paper.json",
            assets_dir=_name(result.assets_dir) if result.assets_dir and os.path.isdir(result.assets_dir) else "",
        ),
        compliance=ComplianceSummary(
            before=report.before_score, after=report.after_score,
            checks=[ComplianceCheck(**{k: v for k, v in asdict(c).items()
                                       if k in ComplianceCheck.model_fields})
                    for c in report.checks],
        ),
        rubric=RubricSummary(rules_total=len(result.rubric), rules_applicable=applicable,
                             engine_suggested_yes=yes, engine_score=pct, states=summary(result.rubric)),
        placement=PlacementSummary(
            visuals=placement.get("visuals", 0), moved=placement.get("moved", 0),
            after_first_mention_before=before.get("after_first_mention"),
            after_first_mention_after=after.get("after_first_mention"),
            mean_distance_before=before.get("mean_distance"),
            mean_distance_after=after.get("mean_distance"),
        ),
        references=len(getattr(paper, "references", []) or []),
        warnings=list(getattr(paper, "warnings", []) or []),
    )
