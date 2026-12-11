J26-IT-410 — per-consumer views
11 December 2026

HOW TO APPLY
------------
Extract this zip straight into the repo root (the folder that holds
api\, ingestion\, tests\, requirements.txt). The folders inside line up
with the repo's own, so the four files land where they belong:

    ingestion\references.py        NEW
    api\main.py                    REPLACES the existing one
    tests\test_references.py       NEW
    tests\test_views.py            NEW

Windows will ask to replace api\main.py. Say yes.

api\main.py is built from today's main branch and only adds to it:
134 insertions, 0 deletions. Member 2's routers, the /verify-ui mount,
the /static shim and CORS are all still in there, untouched.

THEN
----
    python -m pytest -q

Expect 634 passed. Four will fail -- tests\test_compose.py, Member 4's,
which needs a Gemini package that is not installed. Those fail on a clean
checkout of main too; they are not from this change.

Then restart the server and open http://localhost:8000/docs -- the four
new endpoints are at the bottom of the /paper section.

WHAT THIS ADDS
--------------
    GET /paper/{id}/references          Member 2 -- one entry per reference
    GET /paper/{id}/literature          Member 2 -- the related-work section
    GET /paper/{id}/chunks?section=...  Member 3 -- chunks, filtered
    GET /paper/{id}/artifacts           Member 4 -- figures/tables + image URLs

Nothing new is stored. Each endpoint reads the one record in
data\processed\ and returns a slice of it, so a re-ingest updates all four
at once and none of them can go stale.

The work is in ingestion\references.py: turning the reference list from
running text into one string per reference. The marker test is explained
at the top of that file -- the short version is that a real list numbers
its entries 1, 2, 3 ... N in order, and a "[12]" quoted inside an entry
does not continue that sequence, so only the longest ascending run of
markers is treated as the list.
