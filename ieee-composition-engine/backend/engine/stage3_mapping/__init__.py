"""
STAGE 3 of 7 - MAP TO THE IEEE SKELETON  ("Map to the IEEE skeleton" on the web page)

Input : the rebuilt paper from stage 2, with the author's own headings
        ("Background", "Our Approach", "Final Remarks" ...)
Output: the same paper with IEEE headings and numbering
        (I. INTRODUCTION, II. RELATED WORK, III. METHODOLOGY ...)
        plus a confidence score, a reason for every decision, and the list
        of IEEE sections that are missing

    ieee_mapper.py  map_to_ieee()    run the stage
                    score_section()  the weighted scoring algorithm:
                                     heading words + content clues + position
"""

from .ieee_mapper import map_to_ieee

__all__ = ["map_to_ieee"]
