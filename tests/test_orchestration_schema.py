"""
Tests for the component's contract (schema/orchestration_schema_v1.py)
and for the group's two structure rules.

Run with:   pytest -q
"""

from __future__ import annotations

import ast
import json
import os
import sys

import pytest
from pydantic import ValidationError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from schema.orchestration_schema_v1 import (SCHEMA_VERSION, OrchestrationResult,   # noqa: E402
                                            VerifiedContentPackage)
from orchestration.contract import to_contract                                    # noqa: E402
from orchestration.pipeline import run_pipeline                                   # noqa: E402
from orchestration.stage1_ingest import read_package                              # noqa: E402

PACKAGE = os.path.join(ROOT, "data", "raw", "sample_verified_content.json")
SAMPLE_PDF = os.path.join(ROOT, "data", "raw", "sample_paper.pdf")
SAMPLE_OUTPUT = os.path.join(ROOT, "schema", "orchestration_sample_output.json")

# Every field of version 1. Additive-only: fields may be ADDED, never removed or renamed.
V1_INPUT_FIELDS = {"schema_id", "title", "authors", "affiliations", "abstract", "keywords",
                   "sections", "references", "verification"}
V1_OUTPUT_FIELDS = {"schema_version", "component", "paper_id", "input_file", "input_kind", "title",
                    "authors", "outputs", "compliance", "rubric", "placement", "references", "warnings"}


# --- the input contract -------------------------------------------------------

def test_sample_package_matches_the_input_contract():
    with open(PACKAGE, encoding="utf-8") as f:
        package = VerifiedContentPackage.model_validate(json.load(f))
    assert package.title.startswith("Automated Detection")
    assert package.sections and package.sections[0].heading == "Background"


def test_the_contract_and_the_reader_agree():
    """Whatever the contract accepts, the logic can read."""
    with open(PACKAGE, encoding="utf-8") as f:
        package = VerifiedContentPackage.model_validate(json.load(f))
    paper = read_package(PACKAGE)
    assert paper.title == package.title
    assert len(paper.sections) == len(package.sections)


@pytest.mark.parametrize("broken", [
    {"sections": [{"heading": "A"}]},                    # no title
    {"title": "T", "sections": []},                      # no sections
    {"title": "T", "sections": [{"heading": "A", "level": 7}]},   # bad level
    {"title": "T", "sections": [{"heading": "A", "content": [{"type": "video"}]}]},
])
def test_broken_packages_are_rejected(broken):
    with pytest.raises(ValidationError):
        VerifiedContentPackage.model_validate(broken)


# --- the output contract ------------------------------------------------------

def test_a_real_run_produces_a_valid_output_contract(tmp_path):
    if not os.path.exists(SAMPLE_PDF):
        pytest.skip("run scripts/make_orchestration_sample.py first")
    result = run_pipeline(SAMPLE_PDF, outdir=str(tmp_path / "sample_paper"), offline=True)
    summary = to_contract(result)
    again = OrchestrationResult.model_validate_json(summary.model_dump_json())
    assert again.paper_id == "sample_paper" and again.input_kind == "pdf"
    assert again.compliance.after > again.compliance.before
    assert (tmp_path / "sample_paper" / again.outputs.ieee_docx).exists()


def test_a_package_run_produces_a_valid_output_contract(tmp_path):
    result = run_pipeline(PACKAGE, outdir=str(tmp_path / "pkg"), offline=True)
    assert to_contract(result).input_kind == "package"


def test_the_sample_output_file_matches_the_contract():
    with open(SAMPLE_OUTPUT, encoding="utf-8") as f:
        OrchestrationResult.model_validate(json.load(f))


# --- additive-only versioning -------------------------------------------------

def test_no_version_1_field_was_removed_or_renamed():
    assert V1_INPUT_FIELDS <= set(VerifiedContentPackage.model_fields)
    assert V1_OUTPUT_FIELDS <= set(OrchestrationResult.model_fields)
    assert SCHEMA_VERSION.startswith("1.")


# --- group rule 1: the logic imports nothing from api/ or a web framework ----

FORBIDDEN = {"api", "starlette", "fastapi", "uvicorn", "streamlit", "flask"}


def test_logic_folder_never_imports_the_service():
    offenders = []
    for folder, _, files in os.walk(os.path.join(ROOT, "orchestration")):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    roots = [node.module.split(".")[0]]
                else:
                    continue
                offenders += [f"{os.path.relpath(path, ROOT)}: {r}" for r in roots if r in FORBIDDEN]
    assert not offenders, offenders
