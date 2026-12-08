"""
orchestration_schema_v1.py - the CONTRACT of component 4 (IEEE Manuscript Composition Engine).

Owner:   Senarath S.P.J.H (IT21245442), Member 4 - orchestration/
Version: see SCHEMA_VERSION below

This file is the only thing other components need to read. It describes, as
Pydantic models:

  INPUT   VerifiedContentPackage - the JSON the other agents hand to this
          component (Member 1 ingestion -> Member 3 graph -> Member 2
          verification -> here). It is exactly the format that
          orchestration/stage1_ingest/package_reader.py already reads.
          Example: data/raw/sample_verified_content.json

  OUTPUT  OrchestrationResult - a summary of what this component produced
          for one paper: the IEEE Word files, the compliance score before
          and after, the rubric and the figure-placement numbers.
          Built by orchestration/contract.py.
          Example: schema/orchestration_sample_output.json

RULES FOR CHANGING THIS FILE (additive-only versioning)
  * You may ADD a new field (give it a default, so old JSON still validates).
    Then raise the middle number: 1.0.0 -> 1.1.0.
  * You may NOT remove or rename a field. A field that is no longer used
    stays, and is described as unused.
  * Fixing a description or an example only: raise the last number (1.0.1).
  tests/test_orchestration_schema.py fails if a v1 field disappears.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0.0"
INPUT_SCHEMA_ID = "ieee-composition/verified-content/v1"   # the "schema" value in the input JSON


# =============================================================================
# INPUT - the verified content package (what the other components send)
# =============================================================================

class ContentItem(BaseModel):
    """One piece of content inside a section."""
    model_config = ConfigDict(extra="allow")       # extra keys from other components are kept, not rejected

    type: Literal["paragraph", "figure", "table", "equation", "code"] = Field(
        "paragraph", description="What this item is.")
    text: str = Field("", description="The text (paragraph, equation, code).")
    number: Optional[Union[int, str]] = Field(None, description="Figure / table number, e.g. 1.")
    caption: str = Field("", description="Figure / table caption, without 'Figure 1.'.")
    image: str = Field("", description="Figure image path, relative to the JSON file.")
    verified: Optional[bool] = Field(
        None, description="Set by Member 2 (verification). false = left out of the manuscript.")


class ContentSection(BaseModel):
    """One section of the paper, in the author's order."""
    model_config = ConfigDict(extra="allow")

    heading: str = Field(..., description="The author's own heading; stage 3 maps it to IEEE.")
    number: str = Field("", description="The author's section number, if any.")
    level: Literal[1, 2, 3] = Field(1, description="1 = section, 2 = subsection, 3 = sub-subsection.")
    appendix: bool = Field(False, description="True for appendix sections.")
    content: List[ContentItem] = Field(default_factory=list)


class Verification(BaseModel):
    """What Member 2's verification found. Any extra keys are kept and logged."""
    model_config = ConfigDict(extra="allow")

    verified_by: str = ""
    faithfulness: Optional[float] = Field(None, ge=0, le=1)


class VerifiedContentPackage(BaseModel):
    """INPUT CONTRACT. Only `title` and `sections` are required."""
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    schema_id: str = Field(INPUT_SCHEMA_ID, alias="schema",
                           description=f'Must be "{INPUT_SCHEMA_ID}".')
    title: str = Field(..., min_length=1)
    authors: List[str] = Field(default_factory=list, description='e.g. ["K. M. Perera", "S. Fernando"]')
    affiliations: List[str] = Field(default_factory=list)
    abstract: str = ""
    keywords: List[str] = Field(default_factory=list)
    sections: List[ContentSection] = Field(..., min_length=1)
    references: List[str] = Field(default_factory=list, description="Raw references, any style.")
    verification: Optional[Verification] = None


# =============================================================================
# OUTPUT - what this component produced for one paper
# =============================================================================

class OutputFiles(BaseModel):
    """File names inside data/processed/<paper_id>/."""
    ieee_docx: str = Field(..., description="The IEEE manuscript (Word).")
    annotated_docx: str = Field("", description="The same, with each IEEE rule as a margin comment.")
    compliance_json: str = ""
    rubric_json: str = ""
    paper_json: str = Field("", description="The finished paper as data.")
    assets_dir: str = Field("", description="Folder of figure / table / equation images.")


class ComplianceCheck(BaseModel):
    key: str
    name: str
    group: str
    before: Optional[float] = Field(None, description="0-1 on the paper as received; null = not measurable.")
    after: Optional[float] = Field(None, description="0-1 on the IEEE manuscript.")
    rules: List[str] = Field(default_factory=list, description="IEEE rulebook IDs this check tests.")
    scored: bool = True


class ComplianceSummary(BaseModel):
    before: Optional[float] = Field(None, description="IEEE compliance % before (null for a package).")
    after: Optional[float] = Field(None, description="IEEE compliance % after.")
    checks: List[ComplianceCheck] = Field(default_factory=list)


class RubricSummary(BaseModel):
    rules_total: int
    rules_applicable: int
    engine_suggested_yes: int
    engine_score: Optional[float] = Field(None, description="Suggested Yes / applicable, in %.")
    states: Dict[str, int] = Field(default_factory=dict,
                                   description="applied, met, partly, not_met, review, na -> count")


class PlacementSummary(BaseModel):
    visuals: int = 0
    moved: int = 0
    after_first_mention_before: Optional[float] = Field(None, description="% of visuals after their first mention, before.")
    after_first_mention_after: Optional[float] = None
    mean_distance_before: Optional[float] = Field(None, description="Paragraphs to first mention, before.")
    mean_distance_after: Optional[float] = None


class OrchestrationResult(BaseModel):
    """OUTPUT CONTRACT. One per paper, describing data/processed/<paper_id>/."""
    schema_version: str = SCHEMA_VERSION
    component: Literal["orchestration"] = "orchestration"
    paper_id: str = Field(..., description="The input file name without its extension.")
    input_file: str
    input_kind: Literal["pdf", "docx", "package"]
    title: str
    authors: List[str] = Field(default_factory=list)
    outputs: OutputFiles
    compliance: ComplianceSummary
    rubric: RubricSummary
    placement: PlacementSummary = Field(default_factory=PlacementSummary)
    references: int = Field(0, description="References in the IEEE manuscript.")
    warnings: List[str] = Field(default_factory=list)
