# Crop inspection — 28 December 2026

The counts in `evaluation/artifacts_check.py` say an artifact was found
and bound. They say nothing about where its boundary falls, and that
needs eyes. This is the record of looking.

## Method

```
python -m evaluation.artifacts_check data/raw --save-crops crops/
```

Every crop the two labelled papers produced — 22 images, no sampling —
laid out on one contact sheet and compared against the source pages. A
crop is counted defective if it holds material belonging to a different
artifact, or body prose, or duplicates another crop.

## Result

| | |
|---|---|
| Crops inspected | **22** |
| Clean | **17** (0.773) |
| Defective | **5** (0.227) |

## The five

| Crop | Defect |
|---|---|
| DPR #0 | An equation region that swallowed the body prose around it — "passage p_i can be viewed as a sequence… Given a question q" sits inside the crop |
| DPR #8 | Two separate tables and the caption between them in one crop: Table 4's body, the "Table 5: Retrieval accuracy…" caption, and Table 5's body |
| RAG #1 | A duplicate of RAG #0 — Figure 1 extracted twice |
| RAG #5 | Figure 2, its caption, and Table 3 with its caption, all in one crop |
| RAG #7 | Table 6's body, its caption, and a second table, in one crop |

## What they have in common

Four of the five are **adjacent artifacts merged into one crop**. The
fifth is the same artifact emitted twice. None is a crop that cut an
artifact short, and none placed a crop on the wrong artifact: the
boundaries are too generous rather than too tight.

That matters for what the defect costs downstream. A merged crop still
contains the artifact a query is looking for, so visual retrieval would
return it; what suffers is the caption-to-artifact pairing, because a
crop holding two captions cannot be bound to one.

It also explains the recall: 16 of the 19 numbers the papers use were
matched, and the three that were not -- DPR table 6, RAG tables 1 and
4 -- are inside a merged crop rather than absent. A crop holding two
tables carries only one caption, so only one number can be read off
it.

## Not measured here

Pixel-level agreement with a hand-drawn boundary. These are whole-crop
judgements — holds foreign material or does not — made against the
source pages, not an IoU.

## Reproducing it

The contact sheet is built from the saved crops:

```python
from PIL import Image
import glob, math
files = sorted(glob.glob("crops/*.png"))
thumbs = [(f, Image.open(f).convert("RGB")) for f in files]
# scale each to 300 px wide, tile four to a row, label with the index
```
