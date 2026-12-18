J26-IT-410 -- three fixes to the ingestion component
18 December 2026

Extract into the repo root. Six files, three of them new or extended tests.

    ingestion/layout.py          column detection fix
    ingestion/chunking.py        lone-heading fix
    scripts/check_corpus.py      new check: a gutter that was missed
    tests/test_wide_artifacts.py NEW -- 10 tests for the column fix
    tests/test_check_corpus.py   +3 tests
    tests/test_chunking.py       +6 tests

    python -m pytest -q      ->  659 passed  (was 640)


1. THE COLUMN DETECTION BUG (the DPR paper, pages 2 and 3)
----------------------------------------------------------
find_gutters runs two passes. Pass 1 proposes rough column boundaries at
0.50 of peak coverage; pass 2 confirms the gutter at 0.08 once blocks that
span those boundaries are set aside.

x_coverage weights a block by its HEIGHT. So one tall figure spanning both
columns pours its whole height into the gutter bin and fills the notch that
pass 1 is looking for. Measured on a two-column page, gutter coverage as a
fraction of peak:

    no figure    0.000     gutter found
    120 pt       0.321     gutter found
    260 pt       0.589     NOTHING FOUND   <- 0.50 crossed
    400 pt       0.787     NOTHING FOUND
    520 pt       0.897     NOTHING FOUND

Past the threshold the page read as one column and the columns interleaved
in the reading order -- every chunk cut from that page was shredded.

Fix: only text votes in pass 1. Blocks with no lines (images, vector
figures, detected tables) are exactly the ones that hide the gutter, so
they are excluded there and nowhere else. Pass 2 still runs over every
block, because by then the columns are known and a spanning artifact can
be recognised as spanning on its own merit.

Two candidate fixes were measured side by side (text-only pass 1, and
counting text lines instead of summed height). Both fixed every case and
both left single-column pages correctly ungutterred; the text-only pass is
the smaller change and leaves x_coverage meaning what it says.

Known limit, measured rather than assumed: a full-width ABSTRACT still
votes, which is correct -- it is text. It can only outweigh the columns
when it is about as tall as they are, which needs a 25-line abstract over
10-line columns. That is not a page layout that occurs.


2. THE CHECKER DID NOT REPORT IT
--------------------------------
This bug was found by opening the overlay, not by the corpus checker --
which is the real failure, because the next one would be found the same
way or not at all.

check_corpus.py now flags a page that reports ONE column while a vertical
corridor at least MIN_GUTTER_RATIO wide (3.5% of page width) runs down it
with no text crossing it. The corridor is measured from the region boxes,
not from the coverage profile the detector reads, so it is a second
opinion rather than the detector agreeing with itself.

Validated both ways: with the old find_gutters restored it flags the page;
with the fix in place it is silent; a genuine single-column page is silent
under both. Corridors on pages that were being missed measured 0.105 and
0.113 of page width, well clear of the 0.035 bar.


3. A CHUNK THAT IS ONLY A HEADING
---------------------------------
Two headings in a row -- "3. Method" then "3.1 Encoder" -- flushed the
first on its own, leaving a 9-character chunk holding nothing but the
heading. It retrieves nothing, and it takes the heading away from the
paragraphs it introduces. _merge_runts could not help: it merges
backwards, and the chunk before a heading belongs to the previous section.

Fix: a heading-only chunk merges FORWARD into the chunk it introduces,
and only when they share a section.

The section condition matters. On a page where "4. Results" is followed
by "4.1 Experimental setup" -- which the section classifier reads as
METHOD -- the heading is left standing rather than carrying the Results
heading into a Method chunk. A stranded heading is a smaller problem than
a chunk whose text and section label disagree, which is the one guarantee
this box makes.


FOUND WHILE DOING THIS, NOT FIXED
---------------------------------
A numbered subsection does not inherit its parent's section. "4.1
Experimental setup" under "4. Results" is classified METHOD on its own
keywords, so the hierarchy is lost. Arguably "experimental setup" IS
method, so this may be correct -- but it is a decision nobody has made on
purpose. Worth a look before PP2; it is in sections.py, not here.
