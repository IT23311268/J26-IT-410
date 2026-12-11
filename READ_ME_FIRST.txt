J26-IT-410 — requirements fix + cleanup
11 December 2026

1. THE FILE IN THIS ZIP
-----------------------
Extract into the repo root. It replaces one file:

    requirements.txt

The only change is one added line, `requests>=2.31`, with a comment saying
why. Member 2's arXiv / Semantic Scholar lookups import it but nobody ever
declared it, so on a clean machine /health came back:

    {"verification": false,
     "verification_error": "No module named 'requests'"}

and every /api/... route was missing.


2. FOUR FILES TO DELETE
-----------------------
A zip cannot delete anything, so these have to go by hand. Paste this one
line in cmd, from the repo root:

    del api\requirements.txt files.txt INSTALL.txt README_UI_UPDATE.txt

  api\requirements.txt      Member 2's original file, left behind by the
                            merge. It still pins uvicorn==0.24.0 and
                            python-multipart==0.0.6 -- versions dropped
                            on purpose -- and lists no pytest. Installing
                            from it by mistake breaks the test suite. One
                            requirements file, not two.

  files.txt                 2.2 MB of paths, written during the debugging
                            session that found the committed __pycache__.

  INSTALL.txt               Superseded by README.md.
  README_UI_UPDATE.txt      Superseded by README.md.


3. THEN
-------
    pip install -r requirements.txt
    python -m pytest -q

Expect 638 passed.

Commit message:

    declare requests, drop the stale api/requirements.txt and leftover notes
