"""
classifier.py - STAGE 2 (part 1): give every line a label.

Stage 1 handed us lines with clues (size, bold, position) but every label set
to UNKNOWN. This file replaces UNKNOWN with a real label using RULES - the same
reasoning a person uses when glancing at a printed page:

    the biggest text on page 1 is the title
    text that appears on every page is a running header -> junk
    a line that starts with "Figure 3." is a caption
    a short, bold, larger-than-normal line is a heading
    after the word "References", everything is a reference

The rules run as a series of PASSES over the whole document. Each pass looks
for one kind of thing and only touches lines that are still UNKNOWN, so a
later rule can never overwrite an earlier, more confident decision.

Why rules and not an AI model?
  * they are fast, free and work offline
  * every decision can be explained - each one traces back to an exact rule
  * they give the same answer every time, which makes testing possible
The LLM arrives in Step 5, where it is actually needed: rewriting text.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from ..models import BlockType, ParsedDocument, TextBlock

# ---------------------------------------------------------------------------
# Patterns. Each one is a regular expression: a tiny search language.
#   ^      start of the line          $     end of the line
#   \d+    one or more digits         \s+   one or more spaces
#   ( )    a group we can pull out    ?     "optional"
#   re.I   ignore upper/lower case
# ---------------------------------------------------------------------------

# "Figure 1.", "Fig. 2:", "TABLE III", "Table 4 -"
CAPTION = re.compile(r"^(fig\.?|figure|table|algorithm)\s*([0-9]+|[IVXL]+)\s*[.:\-–—]?", re.I)
CAPTION_STRICT = re.compile(
    r"^(fig\.?|figure|table|algorithm)\s*([0-9]+|[IVXL]+)[a-z]?\s*(?P<sep>[.:\-–—|])?\s*(?P<rest>.*)$",
    re.I)

# "Abstract", "ABSTRACT", "Abstract—This paper ...", "Abstract: We ..."
ABSTRACT_START = re.compile(r"^abstract\b\s*[—–\-:.]?\s*", re.I)

# "Keywords:", "Key words -", "Index Terms—"
KEYWORDS_START = re.compile(r"^(key\s*words?|index\s+terms)\s*[—–\-:.]?\s*", re.I)

# The heading that opens the reference list
REFERENCES_HEADING = re.compile(
    r"^(\d+\.?\s*|[IVXL]+\.\s*)?(references|bibliography|works\s+cited|literature\s+cited)\s*$",
    re.I,
)

# An equation line usually ends with its number in brackets: "... (1)"
EQUATION_NUMBER = re.compile(r"\(\s*\d+\s*\)\s*$")
MATH_SIGNS = re.compile(r"[=<>≤≥∑∫√±×÷∝≈]")

# Signs that a line is mathematics rather than prose
MATH_SIGNAL = re.compile(r"[=≜∈∉≤≥≈∑∏∫∇∂πθλμσαβγδεφψω|^]|\blog\b|\bexp\b|\bmin\b|\bmax\b")
PROSE_WORD = re.compile(r"^[A-Za-z]{4,}[.,;:]?$")

# Page numbers: "3", "- 3 -", "Page 3", "3 of 12"
PAGE_NUMBER = re.compile(r"^(page\s*)?[-–]?\s*\d{1,4}\s*[-–]?(\s*of\s*\d+)?$", re.I)

# Section numbering styles authors use
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")     # "3", "3.1", "3.1.2"
ROMAN = re.compile(r"^([IVXL]+)\.\s+(\S.*)$")                # "IV. RESULTS"
LETTERED = re.compile(r"^([A-H])\.\s+(\S.*)$")               # "B. Dataset"
APPENDIX_SUB = re.compile(r"^([A-Z]\.\d+(?:\.\d+)*)\.?\s+(\S.*)$")  # "A.1 MODEL LICENSE"
APPENDIX_TOP = re.compile(r"^([A-Z])\s+([A-Z][A-Z0-9 :,&\-–]{2,})$")  # "B EXPERIMENTAL DETAILS"

# A bold label that starts an ordinary paragraph, e.g.
#   "Success-conditioned action chunk. Fix a successful trajectory..."
#   "Q1: What is the empirical evidence for ...?"
# It is short, but it is NOT a heading: more text follows the label.
RUN_IN = re.compile(r"[.?!:]\s+\S")

# Footnote lines: "*Equal contribution."  "1https://github.com/..."
FOOTNOTE = re.compile(r"^([*∗†‡§]|\d+[A-Za-z])")

# Affiliation lines that start with a superscript number: "1University of ..."
NUMBERED_AFFILIATION = re.compile(r"^\d+\s?[A-Z]")

AFFILIATION_WORDS = re.compile(
    r"(universit|department|dept\.|institute|college|faculty|school of|laborator|"
    r"centre|center|hospital|@|e-?mail|sri lanka|\bltd\b|\binc\b|corporation)",
    re.I,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lower-case and strip digits so 'Page 1' and 'Page 2' count as the same."""
    return re.sub(r"\d+", "#", text.lower()).strip()


def split_heading_number(text: str) -> tuple:
    """'3.1 Dataset' -> ('3.1', 'Dataset', 2).  'Results' -> ('', 'Results', 0).

    The third value is the level implied by the numbering, or 0 when the
    heading has no number and its level must be guessed from font size.
    """
    match = NUMBERED.match(text)
    if match:
        number = match.group(1)
        return number, match.group(2).strip(), number.count(".") + 1
    match = ROMAN.match(text)
    if match:
        return match.group(1), match.group(2).strip(), 1
    match = APPENDIX_SUB.match(text)
    if match:
        number = match.group(1)
        return number, match.group(2).strip(), number.count(".") + 1
    match = LETTERED.match(text)
    if match:
        return match.group(1), match.group(2).strip(), 2
    match = APPENDIX_TOP.match(text)
    if match:
        return match.group(1), match.group(2).strip(), 1
    return "", text.strip(), 0


def is_caption(block: TextBlock, body_size: float) -> bool:
    """Is this line the start of a figure / table / algorithm caption?

    "Figure 1: Overview..."  "TABLE II"  "Fig. 3. Results"  -> yes
    "Table 7 gives the size of every split we use."         -> no: an ordinary
    sentence that happens to begin with "Table 7". A real caption has a
    separator after the number, or stands alone, or is set in smaller type.
    """
    match = CAPTION_STRICT.match(block.text)
    if not match:
        return False
    if match.group("sep") or not match.group("rest"):
        return True
    if block.font_size <= body_size - 0.4:
        return True
    if match.group(1).lower() == "algorithm":       # "Algorithm 1 COPE training algorithm"
        return block.word_count <= 10 and not block.text.rstrip().endswith(".")
    return block.text[:3].isupper()                 # IEEE style "TABLE I  Results ..."


def is_math_fragment(block: TextBlock) -> bool:
    """A piece of a LaTeX display equation.

    A PDF stores a formula as dozens of separately placed symbols, so it comes
    out as short scraps such as "h P", "i", "t log pθ (at|ht)" or "= EPr+".
    A scrap is short, contains no ordinary words of four or more letters, and
    has at least one mathematical sign. (Table cells like "GRPO" or "50.3"
    have no mathematical sign, so they are not caught here.)
    """
    text = block.text
    if len(text) > 70:
        return False
    if any(PROSE_WORD.match(tok) and tok.lower() not in ("log", "exp", "min", "max")
           for tok in text.split()):
        return False
    tokens = text.split()
    single_letters = sum(1 for t in tokens if len(t) == 1 and t.isalpha())
    # Very short scraps made of 1-3 character pieces ("t CE", ",", "i") are
    # leftovers of a formula too: real sentences are never this short.
    tiny_scrap = len(text) <= 8 and all(len(t) <= 3 for t in tokens)
    return bool(MATH_SIGNAL.search(text)) or (tokens and single_letters == len(tokens)) \
        or tiny_scrap


MONOSPACE_FONT = re.compile(r"mon|courier|mono|consol|code|typewriter|cmtt|inconsolata", re.I)


def is_monospace(block: TextBlock) -> bool:
    """Typewriter-style fonts are used for code, prompts and program output."""
    return bool(MONOSPACE_FONT.search(block.font_name or ""))


def is_small_caps(block: TextBlock) -> bool:
    """LaTeX 'fake small caps': ALL CAPITALS with a bigger first letter,
    e.g. "I" at 12pt followed by "NTRODUCTION" at 9.6pt. Used for headings by
    the ICLR and NeurIPS templates - and never bold, so the bold rule misses it."""
    return block.is_upper and block.max_font_size >= block.font_size + 1.5


WORD_HEADING_STYLE = re.compile(r"^heading\s*(\d)", re.I)


def word_style_level(block: TextBlock) -> int:
    """'Heading 2' -> 2. Anything else -> 0 (meaning: Word gave us no hint)."""
    match = WORD_HEADING_STYLE.match(block.style_name or "")
    return int(match.group(1)) if match else 0


def _looks_like_heading(block: TextBlock, body_size: float) -> bool:
    """Could this line be a section heading, judging by how it looks?

    A heading has to be SHORT and has to STAND OUT - bigger than normal text,
    or bold, or a real Word heading style. It also must not look like the
    middle of a sentence.
    """
    text = block.text
    if block.word_count > 14 or len(text) > 110:
        return False
    if text[0].islower():
        return False                       # sentences continue in lower case
    if CAPTION.match(text):
        return False
    if text.endswith((",", ";")):
        return False

    number, rest, _ = split_heading_number(text)
    has_number = bool(NUMBERED.match(text) or ROMAN.match(text) or APPENDIX_SUB.match(text))
    # A plain sentence that happens to be short and ends with a full stop is
    # NOT a heading - unless it is numbered, like "1. Background".
    if text.endswith(".") and not has_number:
        return False
    # A bold label followed by more text is the start of a paragraph.
    # (All-capital headings like "5 COPE: CO-EVOLVING ACTING" are allowed a colon.)
    if RUN_IN.search(rest) and not block.is_upper:
        return False

    bigger = block.font_size >= body_size + 0.5
    bold_normal_size = block.bold and block.font_size >= body_size - 0.2
    word_heading_style = block.style_name.lower().startswith("heading")
    shouting = block.is_upper and block.word_count <= 8 and (has_number or bool(number))
    small_caps = is_small_caps(block) and block.word_count <= 10

    return bigger or bold_normal_size or word_heading_style or shouting or small_caps


# ---------------------------------------------------------------------------
# The classifier
# ---------------------------------------------------------------------------

class BlockClassifier:
    """Labels every TextBlock in a ParsedDocument, one pass at a time."""

    def __init__(self, doc: ParsedDocument):
        self.doc = doc
        self.blocks: List[TextBlock] = doc.blocks
        self.body_size = doc.body_font_size or 10.0
        self.notes: List[str] = []

    # -- public ---------------------------------------------------------

    def run(self) -> ParsedDocument:
        for block in self.blocks:
            block.block_type = BlockType.UNKNOWN   # always start from a clean slate

        self._pass_junk()
        self._pass_title()
        abstract_index = self._pass_abstract_and_keywords()
        self._pass_front_matter(abstract_index)
        self._pass_references()
        self._pass_captions_and_equations()
        self._pass_caption_continuations()
        self._pass_headings()
        self._pass_body()
        return self.doc

    # -- passes ---------------------------------------------------------

    def _set(self, block: TextBlock, label: BlockType) -> None:
        if block.block_type is BlockType.UNKNOWN:
            block.block_type = label

    def _pass_junk(self) -> None:
        """Running headers, footers and page numbers.

        The giveaway for a running header is repetition: the same short text
        appearing on most pages. Real content never repeats like that.
        """
        if self.doc.page_count >= 2:
            pages_containing: Dict[str, set] = defaultdict(set)
            for b in self.blocks:
                if b.word_count <= 12:
                    pages_containing[_normalise(b.text)].add(b.page)

            threshold = max(2, self.doc.page_count // 2)
            repeated = {t for t, pages in pages_containing.items() if len(pages) >= threshold}
            for b in self.blocks:
                if _normalise(b.text) in repeated:
                    self._set(b, BlockType.JUNK)

        for b in self.blocks:
            if PAGE_NUMBER.match(b.text):
                self._set(b, BlockType.JUNK)

        # Text much smaller than the body text is the lettering INSIDE a figure
        # (axis labels, legends, plotted code). It is part of the picture,
        # not part of the paper's text.
        # Typewriter-font text is code or a prompt listing - real content even
        # when it is printed small - so it is never thrown away here.
        for b in self.blocks:
            if b.font_size < self.body_size * 0.75 and not CAPTION.match(b.text) \
                    and not is_monospace(b):
                self._set(b, BlockType.JUNK)

        # Footnotes: small text starting with a marker, e.g. "*Equal contribution."
        # A long footnote wraps: its following lines - same small size, same
        # page, right below - are part of it too.
        for i, b in enumerate(self.blocks):
            if b.font_size <= self.body_size - 0.8 and FOOTNOTE.match(b.text) \
                    and not CAPTION.match(b.text) and b.block_type is BlockType.UNKNOWN:
                self._set(b, BlockType.JUNK)
                prev = b
                for nxt in self.blocks[i + 1:]:
                    if (nxt.page == b.page and abs(nxt.font_size - b.font_size) <= 0.25
                            and 0 <= nxt.y0 - prev.y0 < 2.2 * b.font_size
                            and nxt.block_type is BlockType.UNKNOWN
                            and not FOOTNOTE.match(nxt.text)):
                        self._set(nxt, BlockType.JUNK)
                        prev = nxt
                    else:
                        break

    def _pass_title(self) -> None:
        """The title is the largest text near the top of page 1.

        A long title wraps onto two or three lines, so we take every
        consecutive line at that same size, not just the first one.
        """
        # A Word paragraph styled "Heading 1" is a section heading, never the
        # title - even when it is the biggest text in a draft with no title.
        candidates = [
            (i, b) for i, b in enumerate(self.blocks)
            if b.page == 1 and b.block_type is BlockType.UNKNOWN and not word_style_level(b)
        ][:25]                                        # only look near the top
        if not candidates:
            return

        # A Word document with a real "Title" style tells us directly.
        for i, b in candidates:
            if b.style_name.lower() == "title":
                self._set(b, BlockType.TITLE)
                return

        largest = max(b.font_size for _, b in candidates)
        if largest < self.body_size + 1.0:
            self.notes.append("No title found: nothing on page 1 is clearly larger than body text.")
            return

        started = False
        for i, b in candidates:
            if abs(b.font_size - largest) < 0.3:
                self._set(b, BlockType.TITLE)
                started = True
            elif started:
                break

    def _pass_abstract_and_keywords(self) -> Optional[int]:
        """Find the abstract and the keywords line. Returns where the abstract starts."""
        abstract_index = None

        for i, b in enumerate(self.blocks):
            if b.block_type is not BlockType.UNKNOWN or b.page > 2:
                continue
            match = ABSTRACT_START.match(b.text)
            if not match:
                continue
            rest = b.text[match.end():].strip()
            if rest:
                # "Abstract—This paper presents..." : heading and text on one line
                self._set(b, BlockType.ABSTRACT)
            else:
                self._set(b, BlockType.ABSTRACT_HEADING)
            abstract_index = i
            break

        if abstract_index is None:
            self.notes.append("No abstract found - one is drafted during composition (needs Gemini).")
        else:
            # Everything after the abstract heading is abstract text, until we
            # hit the keywords line or something that looks like a heading.
            for b in self.blocks[abstract_index + 1:]:
                if b.block_type is BlockType.JUNK:
                    continue
                if b.block_type is not BlockType.UNKNOWN:
                    break
                if KEYWORDS_START.match(b.text) or _looks_like_heading(b, self.body_size):
                    break
                self._set(b, BlockType.ABSTRACT)

        # Keywords may wrap onto a second line written in the same style.
        for i, b in enumerate(self.blocks):
            if b.block_type is BlockType.UNKNOWN and b.page <= 2 and KEYWORDS_START.match(b.text):
                self._set(b, BlockType.KEYWORDS)
                for nxt in self.blocks[i + 1:]:
                    same_style = nxt.italic == b.italic and abs(nxt.font_size - b.font_size) < 0.3
                    if (nxt.block_type is BlockType.UNKNOWN and same_style
                            and not _looks_like_heading(nxt, self.body_size)):
                        self._set(nxt, BlockType.KEYWORDS)
                    else:
                        break
                break

        return abstract_index

    def _pass_front_matter(self, abstract_index: Optional[int]) -> None:
        """Lines between the title and the abstract are authors and affiliations."""
        title_indexes = [i for i, b in enumerate(self.blocks) if b.block_type is BlockType.TITLE]
        if not title_indexes:
            return

        start = title_indexes[-1] + 1
        if abstract_index is not None:
            end = abstract_index
        else:
            # No abstract: front matter ends at the first heading-looking line.
            end = start
            while end < len(self.blocks) and end < start + 10:
                if _looks_like_heading(self.blocks[end], self.body_size):
                    break
                end += 1

        zone = [b for b in self.blocks[start:end] if b.block_type is BlockType.UNKNOWN]

        # Many papers put a figure on page 1, between the authors and the
        # abstract. Its caption and the text drawn inside it are NOT authors:
        # label the caption first, then find the text inside the figure.
        for b in zone:
            if CAPTION.match(b.text) and is_caption(b, self.body_size) and b.word_count >= 2:
                self._set(b, BlockType.CAPTION)
        self._pass_caption_continuations()
        captions = [b for b in zone if b.block_type is BlockType.CAPTION and CAPTION.match(b.text)]
        in_figure = self._front_page_figure_text(zone, captions)

        for b in zone:
            if b.block_type is not BlockType.UNKNOWN or id(b) in in_figure:
                continue
            after_figure = any(c.page == b.page and b.y0 > c.y0 for c in captions)
            if b.italic or AFFILIATION_WORDS.search(b.text) or NUMBERED_AFFILIATION.match(b.text):
                self._set(b, BlockType.AFFILIATION)
            elif not after_figure:
                self._set(b, BlockType.AUTHOR)
            # a plain line after a front-page figure is neither: the body pass decides

    def _front_page_figure_text(self, zone: List[TextBlock], captions: List[TextBlock]) -> set:
        """Lines drawn inside a figure that sits above one of these captions.

        The figure is found from the page's own drawings and images: those
        just above the caption, plus everything touching them going upward.
        Text in that area (axis titles, legends) belongs to the figure.
        """
        figure_captions = [c for c in captions if not re.match(r"(?i)table", c.text)]
        if not figure_captions or self.doc.source_format != "pdf":
            return set()
        try:
            import pymupdf
            pdf = pymupdf.open(self.doc.source_path)
        except Exception:
            return set()
        inside: set = set()
        for cap in figure_captions:
            page = pdf[cap.page - 1]
            area = page.rect.width * page.rect.height
            boxes = [tuple(d["rect"]) for d in page.get_drawings()
                     if d.get("rect") is not None and d["rect"].width * d["rect"].height < 0.8 * area]
            boxes += [tuple(i["bbox"]) for i in page.get_image_info()]
            above = [g for g in boxes if g[3] <= cap.y0 + 2]
            figure = [g for g in above if cap.y0 - g[3] <= 90]       # close above the caption
            if not figure:
                continue
            top = min(g[1] for g in figure)
            grew = True
            while grew:                                              # grow upward while touching
                grew = False
                for g in above:
                    if g not in figure and g[3] >= top - 14 and g[1] < top:
                        figure.append(g)
                        top, grew = g[1], True
            # text inside the figure area, then text stacked just above it
            # (plot titles, legends) - touching the figure, so part of it
            candidates = sorted((b for b in zone if b.page == cap.page and b is not cap
                                 and b.block_type is BlockType.UNKNOWN and b.y1 <= cap.y0 + 1),
                                key=lambda b: -b.y1)
            for b in candidates:
                if b.y0 >= top - 2 or b.y1 >= top - 14:
                    inside.add(id(b))
                    top = min(top, b.y0)
        pdf.close()
        return inside

    def _pass_references(self) -> None:
        """After the 'References' heading, every line is part of a reference,
        unless another clearly larger heading starts (an appendix, say)."""
        for i, b in enumerate(self.blocks):
            if b.block_type is BlockType.UNKNOWN and REFERENCES_HEADING.match(b.text):
                self._set(b, BlockType.HEADING)
                heading_size = b.font_size
                for nxt in self.blocks[i + 1:]:
                    if nxt.block_type is not BlockType.UNKNOWN:
                        continue
                    strong = (nxt.bold and nxt.font_size >= heading_size - 0.2) \
                        or is_small_caps(nxt) or bool(split_heading_number(nxt.text)[0])
                    if _looks_like_heading(nxt, self.body_size) and strong \
                            and nxt.is_upper == b.is_upper:
                        break
                    self._set(nxt, BlockType.REFERENCE)
                return
        self.notes.append("No reference list found.")

    def _pass_captions_and_equations(self) -> None:
        for b in self.blocks:
            if b.block_type is not BlockType.UNKNOWN:
                continue
            if is_caption(b, self.body_size) and (b.word_count >= 2 or b.is_upper):
                self._set(b, BlockType.CAPTION)
            elif (EQUATION_NUMBER.search(b.text) and MATH_SIGNS.search(b.text)
                  and b.word_count <= 25):
                self._set(b, BlockType.EQUATION)
            elif is_monospace(b):
                self._set(b, BlockType.CODE)
            elif is_math_fragment(b):
                self._set(b, BlockType.EQUATION)

    def _pass_caption_continuations(self) -> None:
        """A long caption wraps onto several lines; only the first starts with
        "Figure 3:". The lines that follow - same size, tightly spaced, under
        the caption - belong to the caption, not to the body text."""
        content = [b for b in self.blocks if b.block_type is not BlockType.JUNK]
        for i, cap in enumerate(content):
            if cap.block_type is not BlockType.CAPTION or not CAPTION.match(cap.text):
                continue
            prev = cap
            left, right = cap.x0, cap.x1
            for nxt in content[i + 1:]:
                if nxt.block_type is not BlockType.UNKNOWN or CAPTION.match(nxt.text):
                    break
                if nxt.page != cap.page or abs(nxt.font_size - cap.font_size) > 0.35:
                    break
                # "Table 4:" and "Backbone ablations." can be separate pieces
                # on the SAME line - that is a continuation too.
                same_line = abs(nxt.y0 - prev.y0) < 2 and nxt.x0 >= prev.x1 - 2
                gap = nxt.y0 - prev.y1
                overlap = min(nxt.x1, right + 6) - max(nxt.x0, left - 6)
                below = -2 <= gap < 0.45 * cap.font_size and \
                    overlap >= 0.6 * max(1.0, nxt.x1 - nxt.x0)
                if not (same_line or below):
                    break
                nxt.block_type = BlockType.CAPTION
                left, right = min(left, nxt.x0), max(right, nxt.x1)
                prev = nxt

    def _pass_headings(self) -> None:
        """Find headings, then decide which are sections and which are subsections.

        Numbered headings tell us their level directly: "3" is level 1,
        "3.1" is level 2. Un-numbered headings get their level from font size:
        the biggest heading size in the paper is level 1, the next one down is
        level 2, and so on.
        """
        content = [b for b in self.blocks if b.block_type is not BlockType.JUNK]
        for i, b in enumerate(content):
            if b.block_type is not BlockType.UNKNOWN or not _looks_like_heading(b, self.body_size):
                continue
            # A heading is followed by a NEW sentence. If the next line carries
            # on in lower case ("losses on aggregate..."), this line was really
            # the first line of a bold label inside a paragraph.
            nxt = content[i + 1] if i + 1 < len(content) else None
            if nxt is not None and nxt.text[:1].islower() and not b.is_upper:
                continue
            self._set(b, BlockType.HEADING)

        # Rank heading sizes by the BIGGEST letter on each line: small-caps
        # headings are mostly small letters, but their first letter shows
        # their true size (12pt for sections, 10pt for subsections).
        def size_of(block: TextBlock) -> float:
            return round(max(block.font_size, block.max_font_size), 1)

        all_headings = [b for b in self.blocks if b.block_type is BlockType.HEADING]
        sizes = sorted({size_of(b) for b in all_headings}, reverse=True)

        for b in all_headings:
            _, _, numbered_level = split_heading_number(b.text)
            style_level = word_style_level(b)
            if style_level:
                # A real Word heading style is the most reliable hint of all.
                if style_level >= 2:
                    b.block_type = BlockType.SUBHEADING
            elif numbered_level >= 2:
                b.block_type = BlockType.SUBHEADING
            elif numbered_level == 0 and len(sizes) > 1 and size_of(b) != sizes[0]:
                if not REFERENCES_HEADING.match(b.text):
                    b.block_type = BlockType.SUBHEADING

    def _pass_body(self) -> None:
        """Whatever is left is ordinary body text."""
        for b in self.blocks:
            self._set(b, BlockType.BODY)


def classify(doc: ParsedDocument) -> tuple:
    """Label every line in the document. Returns (doc, notes)."""
    classifier = BlockClassifier(doc)
    classifier.run()
    return doc, classifier.notes


def label_counts(doc: ParsedDocument) -> Dict[str, int]:
    counter = Counter(b.block_type.value for b in doc.blocks)
    return dict(sorted(counter.items(), key=lambda kv: -kv[1]))
