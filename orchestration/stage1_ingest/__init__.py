"""
STAGE 1 of 7 - READ THE FILE  ("Read the file" on the web page)

Input : the uploaded paper - a PDF, a Word file, or a verified content
        package (.json) from the other agents in the team pipeline
Output: a ParsedDocument - every line of text WITH its font size, boldness
        and position on the page (these clues are used in stage 2)

    pdf_reader.py      read_pdf()      PDF  -> lines (PyMuPDF)
    docx_reader.py     read_docx()     Word -> lines (python-docx)
    package_reader.py  read_package()  content package (.json) from the
                                       other agents -> a ready paper

load_document() below picks the right reader from the file type.
"""


from __future__ import annotations

import os

from ..models import ParsedDocument
from .docx_reader import read_docx
from .package_reader import PackageError, read_package
from .pdf_reader import read_pdf

SUPPORTED_FORMATS = (".pdf", ".docx", ".json")


def load_document(path: str) -> ParsedDocument:
    """Read any supported document and return it as a ParsedDocument."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No such file: {path}")

    extension = os.path.splitext(path)[1].lower()

    if extension == ".pdf":
        return read_pdf(path)
    if extension == ".docx":
        return read_docx(path)
    if extension == ".json":
        raise ValueError("A .json file is a verified content package - "
                         "load it with read_package(), not load_document().")

    raise ValueError(
        f"Unsupported file type '{extension}'. "
        f"This engine accepts: {', '.join(SUPPORTED_FORMATS)}"
    )


__all__ = ["load_document", "read_pdf", "read_docx", "read_package", "PackageError",
           "SUPPORTED_FORMATS"]
