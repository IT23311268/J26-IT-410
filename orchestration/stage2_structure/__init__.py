"""
STAGE 2 of 7 - REBUILD THE PAPER  ("Rebuild the paper" on the web page)

Input : the lines read in stage 1 (text + font size + boldness + position)
Output: a StructuredPaper - title, authors, abstract, sections, paragraphs,
        figure/table captions and the reference list

    classifier.py  classify()  label every line: title, author, heading,
                               body, caption, reference ... (rule-based,
                               using font size, boldness, position, patterns)
    assembler.py   assemble()  glue the labelled lines into paragraphs,
                               sections, the author block and references

structure_document() below runs the whole stage.
"""

from __future__ import annotations

from ..models import ParsedDocument, StructuredPaper
from .assembler import assemble
from .classifier import classify, label_counts


def structure_document(doc: ParsedDocument) -> StructuredPaper:
    """Run stage 2: classify the lines, find figure areas, then rebuild the paper."""
    from ..stage5_visuals import detect_regions          # imported here to avoid a circular import

    doc, notes = classify(doc)
    visual_stats = detect_regions(doc)            # Step 6: figure/table areas (PDF only)
    paper = assemble(doc, label_counts(doc), notes)
    paper.visual_stats = visual_stats
    return paper


__all__ = ["structure_document", "classify", "assemble", "label_counts"]
