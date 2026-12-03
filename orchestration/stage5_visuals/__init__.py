"""
STAGE 5 of 7 - PLACE FIGURES AND TABLES  ("Place figures and tables" on the web page)
(the novelty of this component: contextual placement)

Input : the composed paper from stage 4 and the original PDF
Output: every figure / table / algorithm placed right after the paragraph
        that first mentions it, and cut out of the PDF as an image

    regions.py     detect_regions()  find the box on the page each visual
                                     occupies (runs during stage 2, PDF only)
    contextual.py  place_visuals()   CONTEXTUAL PLACEMENT:
                                       1. explicit mention ("Fig. 3") -> after it
                                       2. no mention -> TF-IDF cosine similarity
                                          between caption and paragraphs
                                       3. otherwise keep it where it was
                                     and measure the distance before vs. after
    export.py      export_visuals()  crop each visual (and broken equations)
                                     out of the PDF as a PNG image
"""

from .contextual import mentions, place_visuals, summarise
from .export import export_visuals
from .regions import detect_regions

__all__ = ["detect_regions", "export_visuals", "place_visuals", "mentions", "summarise"]
