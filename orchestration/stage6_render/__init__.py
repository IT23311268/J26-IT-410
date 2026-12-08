"""
STAGE 6 of 7 - WRITE THE WORD DOCUMENT  ("Write the Word document" on the web page)

Input : the finished paper from stages 4 and 5
Output: a two-column IEEE Word file (.docx) - Times New Roman, IEEE margins,
        Roman-numbered headings, IEEE author block, captions, references -
        and a second copy with every applied rule as a margin comment

    docx_renderer.py  render_docx()  builds the Word document
    ieee_style.py                    every IEEE size and measurement, read
                                     from the rulebook and turned into the
                                     units Word needs
"""


from .docx_renderer import render_docx

__all__ = ["render_docx"]
