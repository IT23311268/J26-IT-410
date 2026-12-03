# IEEE Manuscript Composition Engine

## Project and member details

|                   |                                                              |
| ----------------- | ------------------------------------------------------------ |
| **Project title** | An AI Research Assistant Pipeline Using RAG                  |
| **Group ID**      | J26-IT-410                                                   |
| **Module**        | IT4010 Research Project, SLIIT                               |
| **Component**     | 4: IEEE Manuscript Composition Engine                        |
| **Member**        | **Senarath S.P.J.H**                                         |
| **Student ID**    | **IT21245442**                                               |
| **Supervisor**    | Mr. Eishan Weerasinghe                                       |
| **Co-supervisor** | Ms. Hansi de Silva                                           |
| **Git branch**    | `feature/-IT21245442-IEEE-composition-engine`                |
| **Status**        | All 7 stages built and working · 198 automated tests passing |

---

**Component 4 of _An AI Research Assistant Pipeline Using RAG_**

An unstructured research paper (PDF or Word) goes in. A publication-ready,
two-column **IEEE manuscript** comes out, with an **IEEE compliance score**
(before vs. after) and a **rubric review** that shows exactly where each IEEE
rule was applied.

---

## Contents

1. [What this component does](#1-what-this-component-does)
2. [Novelty](#2-novelty)
3. [Results so far](#3-results-so-far)
4. [Technology stack](#4-technology-stack)
5. [Folder structure](#5-folder-structure)
6. [The 7 stages](#6-the-7-stages)
7. [Algorithms and models](#7-algorithms-and-models)
8. [The IEEE rulebook](#8-the-ieee-rulebook)
9. [The IEEE rubric (guided review)](#9-the-ieee-rubric-guided-review)
10. [Integration with the other components](#10-integration-with-the-other-components)
11. [Setup](#11-setup-once)
12. [How to run](#12-how-to-run)
13. [Outputs](#13-outputs)
14. [Testing](#14-testing)
15. [Gemini API key and security](#15-gemini-api-key-and-security)
16. [Progress and next steps (PP2)](#16-progress-and-next-steps-pp2)
17. [More documentation](#17-more-documentation)

---

## 1. What this component does

**The problem.** Formatting a paper to IEEE style by hand takes hours:
headings, references, citations, captions, the author block, margins and
figure placement. The IEEE guidelines are long and spread over several
documents, so mistakes are common. Existing templates only give an empty
layout; they do not convert a finished paper or show which rules were broken.

**What the engine does.** It reads the paper, rebuilds its structure, maps it
to the IEEE section skeleton, rewrites references, citations and wording to
IEEE rules, places every figure and table after the paragraph that first
mentions it, writes a two-column IEEE Word file, and scores the result.

**Its place in the team pipeline.** It is the **last** component. The other
three components (ingestion, grounding/verification, knowledge graph) produce
**verified content**; this engine turns that content into the final IEEE
manuscript. It accepts their content as a JSON "verified content package"
(see [section 10](#10-integration-with-the-other-components)). Until the
components are integrated, it can also read a PDF or Word paper directly.

## 2. Novelty

**Contextual placement of figures and tables.** In a PDF, figures float and
often land far from the text that discusses them, sometimes before it. The
engine moves each figure, table and algorithm to just after the paragraph that
**first mentions** it (IEEE rule FIG-05). If nothing mentions it, it uses
**TF-IDF cosine similarity** between the caption and the paragraphs, and if
there is still no good match it leaves the visual where it was rather than
guess. The improvement is measured (distance to first mention, before vs.
after).

Also distinctive:

- A **hard-coded IEEE rulebook** of 99 rules, each with its official source,
  that the whole engine reads from.
- **Template-constrained, verified AI:** Gemini is optional, and every number
  or citation it writes is checked against the original paper.
- **Explainable output:** every applied rule leaves a "receipt", which powers
  the highlighted rubric review and the Word file with margin comments.

## 3. Results so far

Rules-only mode (no Gemini), current version:

| Input                                                 | IEEE compliance before | after     | Figures/tables after first mention                 |
| ----------------------------------------------------- | ---------------------- | --------- | -------------------------------------------------- |
| `sample_paper.pdf` (deliberately messy, 3 pages)      | 25.0%                  | **95.7%** | 0% → **100%**                                      |
| Real arXiv paper 2610.20597v1 (31 pages, ICLR style)  | 37.6%                  | **98.5%** | 67% → **100%** (mean distance 5.33 → 0 paragraphs) |
| `sample_verified_content.json` (team content package) | 28.6%                  | **95.7%** | 0% → **100%**                                      |
| `sample_draft.docx` (Word draft)                      | 0.0%                   | **83.3%** | no figures                                         |

On the arXiv paper: 53 references rewritten in IEEE style, 75 citations
converted to `[n]`, and 19 of 20 figure/table areas found on the pages.

## 4. Technology stack

| Part                 | Technology                     | Used for                                                        |
| -------------------- | ------------------------------ | --------------------------------------------------------------- |
| Language             | Python 3                       | the whole engine                                                |
| Reading PDFs         | PyMuPDF                        | text with font, size and position; cutting out figures          |
| Reading/writing Word | python-docx                    | reading drafts; writing the IEEE `.docx` and margin comments    |
| AI (optional)        | Google Gemini (`google-genai`) | reading messy references, abstract, index terms, polish         |
| Config               | python-dotenv                  | loads the Gemini key from `.env`                                |
| Rubric export        | openpyxl                       | the filled rubric as an Excel file                              |
| Web API              | Starlette + uvicorn            | `backend/server.py`, the bridge between the page and the engine |
| Front end            | React 18 + Vite                | the bright white-and-blue web page                              |
| Testing              | pytest                         | 198 automated tests                                             |
| Version control      | Git / GitHub                   | own feature branch                                              |

## 5. Folder structure

```
ieee-composition-engine/
├── backend/
│   ├── server.py                web API for the React page  -> python backend/server.py
│   ├── main.py                  command-line version         -> python backend/main.py <paper>
│   └── engine/                  THE IEEE ENGINE
│       ├── pipeline.py          runs the 7 stages in order (start reading here)
│       ├── stage1_ingest/       1. Read the file
│       ├── stage2_structure/    2. Rebuild the paper
│       ├── stage3_mapping/      3. Map to the IEEE skeleton
│       ├── stage4_compose/      4. Compose in IEEE style (Gemini, checked)
│       ├── stage5_visuals/      5. Place figures and tables (the novelty)
│       ├── stage6_render/       6. Write the Word document
│       ├── stage7_score/        7. Score IEEE compliance
│       ├── rules/ieee_rules.py  THE IEEE RULEBOOK (99 rules)
│       ├── rubric/              rubric-based evaluation
│       ├── models.py            data passed between stages
│       └── web_helpers/         results -> what the web page shows
├── frontend/                    React web page (src/ = code, dist/ = built page)
├── tests/                       198 automated tests (pytest)
├── tools/                       helper scripts (sample paper, rulebook table)
├── data/input/                  sample papers
├── docs/IEEE_RULES.md           every IEEE rule as a table
├── legacy_streamlit_page/       the older dark Streamlit page
├── CODE_GUIDE.md                where to find each part of the code
├── requirements.txt
└── .env.example                 template for the Gemini key
```

## 6. The 7 stages

All stages run through one function, `run_pipeline()` in
`backend/engine/pipeline.py`, so the web page and the command line always do
exactly the same thing.

| #   | Stage (as on the web page) | Folder              | What it does                                                                                                                                                       |
| --- | -------------------------- | ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | Read the file              | `stage1_ingest/`    | Reads every line **with its font size, boldness and position**; handles two-column papers and LaTeX PDFs with missing spaces; also reads the team's JSON package   |
| 2   | Rebuild the paper          | `stage2_structure/` | Labels each line (title, author, heading, caption, body, reference…) and rebuilds paragraphs, sections, the author block and the reference list                    |
| 3   | Map to the IEEE skeleton   | `stage3_mapping/`   | Matches the author's headings to IEEE sections (Introduction, Related Work, Methodology…) with a confidence score and reason; reports missing sections             |
| 4   | Compose in IEEE style      | `stage4_compose/`   | IEEE references, `[n]` citations, wording rules ("Fig. 1", "Table II", no contractions), abstract and index terms; Gemini optional, always checked                 |
| 5   | Place figures and tables   | `stage5_visuals/`   | Finds each figure on the page, places it after its first mention (**novelty**), and cuts it out of the PDF as an image                                             |
| 6   | Write the Word document    | `stage6_render/`    | Two-column IEEE `.docx`: Times New Roman, IEEE sizes and margins, IEEE author block, Roman-numbered headings, captions, references; plus a copy with rule comments |
| 7   | Score IEEE compliance      | `stage7_score/`     | IEEE checks scored 0–100% on the paper before and after; the score is their average                                                                                |

## 7. Algorithms and models

**Pretrained model:** Google Gemini (used through its API, not trained by us).
It is used only in stage 4, it is optional, and every answer is checked.
**No model was trained.** The IEEE rules are known and fixed, there is no
labelled dataset of messy papers paired with IEEE versions, and rules give
explainable, repeatable results.

**Algorithms implemented for this component:**

| Stage | Algorithm                                                   | File → function                                                             |
| ----- | ----------------------------------------------------------- | --------------------------------------------------------------------------- |
| 1     | Two-column reading order (band method)                      | `stage1_ingest/pdf_reader.py` → `_reading_order()`                          |
| 1     | Rebuilding missing spaces from letter gaps                  | `stage1_ingest/pdf_reader.py` → `_rebuild_text()`                           |
| 2     | Multi-pass rule-based line classifier                       | `stage2_structure/classifier.py` → `BlockClassifier`                        |
| 2     | Paragraph rebuilding by gap detection                       | `stage2_structure/assembler.py` → `_group_into_paragraphs()`                |
| 2     | Author / affiliation separation and linking                 | `stage2_structure/assembler.py` → `parse_authors()`, `link_authors()`       |
| 3     | Weighted scoring (heading words + content clues + position) | `stage3_mapping/ieee_mapper.py` → `score_section()`                         |
| 4     | Citation conversion and renumbering in reading order        | `stage4_compose/citations.py` → `convert_citations()`                       |
| 4     | Rule-based reference parser and IEEE formatter              | `stage4_compose/references.py` → `parse_reference_rules()`, `format_ieee()` |
| 4     | Grounding check against hallucination                       | `stage4_compose/grounding.py`                                               |
| 4     | N-gram key-phrase extraction for index terms                | `stage4_compose/front_matter.py` → `extract_terms()`                        |
| 5     | Figure region detection (grow from caption)                 | `stage5_visuals/regions.py` → `_find_region()`                              |
| 5     | **Contextual placement + TF-IDF cosine similarity**         | `stage5_visuals/contextual.py` → `place_visuals()`, `_TfIdf`                |
| 7     | Compliance scoring                                          | `stage7_score/compliance.py` → `evaluate()`                                 |

All paths are under `backend/engine/`. See `CODE_GUIDE.md` for more detail.

## 8. The IEEE rulebook

Every IEEE rule the engine follows is **hard-coded in one file:
`backend/engine/rules/ieee_rules.py`** (supervisor's requirement).

- **99 rules**: 78 applied automatically, 3 checked and reported, 18 left to
  the author's judgement.
- Each rule has an **ID** (e.g. `LAY-02`), the rule, its value, its
  **official IEEE source**, the code file that applies it, and the check that
  tests it.
- All IEEE values (paper size, margins, fonts and sizes, labels, abstract
  length, journal abbreviations, units, contractions, the section skeleton) are
  defined there and nowhere else. Every stage reads from it, so changing an
  IEEE rule is a one-line change.
- Sources: IEEE conference template and author guidelines, IEEE Editorial
  Style Manual, IEEE Reference Guide.

A readable table of every rule is in [`docs/IEEE_RULES.md`](docs/IEEE_RULES.md).
Regenerate it with `python tools/export_rules.py`. The web page shows the same
list in the **IEEE rulebook** tab.

## 9. The IEEE rubric (guided review)

Every change the engine makes leaves a **receipt**: the rule ID, the exact
place, and the text before and after (`backend/engine/rubric/evidence.py`).
The web page turns these into a guided review, one rule at a time:

1. **Left:** the rule and how the text changed (before → after), with buttons
   to step through every place it was applied.
2. **Right:** the finished manuscript with that place **highlighted**.
3. The reviewer clicks **Yes** or **No** (keyboard: Y / N) and moves on.

At the end: **IEEE rubric-based evaluation score = rules confirmed Yes ÷ rules
that apply to this paper**, shown next to the engine's automatic compliance
score. Downloads: the filled rubric (`.xlsx`) and the manuscript with every
rule as a margin comment (`_IEEE_annotated.docx`).

## 10. Integration with the other components

The engine accepts two kinds of input:

1. **A paper** (`.pdf` / `.docx`): the engine reads it itself. This stands in
   for Member 1's ingestion until the components are integrated.
2. **A verified content package** (`.json`) from the other agents. **This is
   the hand-over format for the team.** Only `title` and `sections` are
   required:

```json
{
  "schema": "ieee-composition/verified-content/v1",
  "title": "Paper title",
  "authors": ["K. M. Perera", "S. Fernando"],
  "affiliations": ["University of Colombo, Sri Lanka"],
  "abstract": "...",
  "keywords": ["lung cancer", "deep learning"],
  "sections": [
    {
      "heading": "Background",
      "level": 1,
      "content": [
        { "type": "paragraph", "text": "...", "verified": true },
        {
          "type": "figure",
          "number": 1,
          "caption": "System overview.",
          "image": "figures/fig1.png"
        },
        { "type": "table", "number": 1, "caption": "Detection results." },
        { "type": "equation", "text": "L = a + b (1)" }
      ]
    }
  ],
  "references": ["Sung, H., ... (2021). Global cancer statistics ...", "..."],
  "verification": { "verified_by": "Member 2 - Ragas", "faithfulness": 0.94 }
}
```

Any item marked `"verified": false` by the grounding component is **left out**
and reported, so the engine composes only approved content. A full example is
in `data/input/sample_verified_content.json`, and the reader is
`backend/engine/stage1_ingest/package_reader.py`.

## 11. Setup (once)

Needs **Python 3.10 or newer**. From the project folder (Windows PowerShell):

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

(macOS / Linux: `source venv/bin/activate` instead of the second line.)

Optional: add a Gemini key (see [section 15](#15-gemini-api-key-and-security)).
Without one, the engine runs on rules only.

## 12. How to run

**Web page (recommended for demos)**, from the project folder:

```powershell
venv\Scripts\activate
python backend\server.py
```

The browser opens at <http://localhost:8000>. Upload a PDF or Word file, press
**Compose IEEE manuscript**, watch the 7 stages, then see the score, the tabs,
the rubric review and the downloads. Press **Ctrl + C** to stop.

- The built page (`frontend/dist/`) is included, so **Node.js is not needed**
  to run it.
- To change the React code, install Node.js (LTS) once, then:
  `cd frontend` → `npm install` → `npm run build`.

**Command line:**

```powershell
python backend\main.py data\input\sample_paper.pdf              # IEEE Word file in data\output\
python backend\main.py data\input\sample_paper.pdf --paper a4   # A4 instead of US Letter
python backend\main.py data\input\sample_paper.pdf --offline    # rules only, no Gemini
python backend\main.py data\input\sample_paper.pdf --polish     # Gemini polishes wording (checked)
python backend\main.py data\input\sample_verified_content.json  # team content package
```

**Older Streamlit page** (still works): `cd legacy_streamlit_page` then
`streamlit run app.py`.

## 13. Outputs

Written to `data/output/` for an input named `<paper>`:

| File                          | What it is                                                  |
| ----------------------------- | ----------------------------------------------------------- |
| `<paper>_IEEE.docx`           | **the IEEE manuscript**                                     |
| `<paper>_IEEE_annotated.docx` | the same manuscript with each IEEE rule as a margin comment |
| `<paper>_compliance.json`     | the compliance score, check by check                        |
| `<paper>_rubric.json`         | every rulebook rule: applies? where?                        |
| `<paper>_ieee_paper.json`     | the finished paper as data                                  |
| `<paper>_assets/`             | figure, table and equation images                           |

From the web page you can also download the filled rubric as Excel.

## 14. Testing

```powershell
pytest -q
```

**198 tests, all passing.** They run in a few seconds and never call the real
Gemini API (a fake stands in), so they are free and repeatable.

| Test file                                   | Covers                                |
| ------------------------------------------- | ------------------------------------- |
| `test_ingest.py`                            | stage 1                               |
| `test_structure.py`, `test_real_layouts.py` | stage 2, including real-paper layouts |
| `test_mapper.py`                            | stage 3                               |
| `test_compose.py`                           | stage 4                               |
| `test_visuals.py`                           | stages 5 and 7                        |
| `test_render.py`                            | stage 6                               |
| `test_rules.py`                             | the IEEE rulebook                     |
| `test_authors.py`                           | the IEEE author block                 |
| `test_rubric.py`                            | the rubric and highlights             |
| `test_server.py`                            | the web API                           |
| `test_app.py`                               | the older Streamlit page              |

The engine was also run end to end on a messy sample PDF, a Word draft, the
team JSON package and a real 31-page arXiv paper (see [results](#3-results-so-far)),
and the full web flow was checked in a browser.

## 15. Gemini API key and security

Copy `.env.example` to a new file named `.env` in the project folder and put
your key in it:

```
GEMINI_API_KEY=your_key_here
```

- Get a free key at <https://aistudio.google.com>.
- **`.env` is listed in `.gitignore` and must never be committed.** Never
  paste a key into code, chats or documents.
- Without a key the engine still works (rules only).
- Gemini answers are cached in `data/cache/`, so re-running a paper costs no
  extra requests.

## 16. Progress and next steps (PP2)

**Done**

- [x] Stage 1: read PDF, Word and the team JSON package (single and two-column)
- [x] Stage 2: line classification and paper reconstruction
- [x] Stage 3: IEEE section mapping with confidence and reasons
- [x] Stage 4: IEEE references, citations, wording rules, abstract, index terms (Gemini optional, verified)
- [x] Stage 5: figure detection, contextual placement (novelty), image export
- [x] Stage 6: two-column IEEE Word document with IEEE author block
- [x] Stage 7: IEEE compliance score, before vs. after
- [x] IEEE rulebook: 99 rules in one file, read by the whole engine
- [x] IEEE rubric: guided rule-by-rule review with highlights, Excel and annotated Word
- [x] Bright React front end (white and blue), served by `backend/server.py`
- [x] 198 automated tests; project organised into backend / frontend / tests

**Next (PP2)**

- [ ] Integrate with the other three components through the JSON package
- [ ] Test on a larger set of real papers with different layouts
- [ ] User evaluation with students and researchers (time saved, ease of use)
- [ ] Expert review of output using the IEEE rubric
- [ ] Better handling of complex tables, equations and multi-part figures
- [ ] Final report, user guide and documentation

## 17. More documentation

- [`CODE_GUIDE.md`](CODE_GUIDE.md): which file and function does what, stage
  by stage, including likely questions and where to look.
- [`docs/IEEE_RULES.md`](docs/IEEE_RULES.md): all 99 IEEE rules with their
  sources.
- Each stage folder starts with a short explanation in its `__init__.py`.

---

_Senarath S.P.J.H · IT21245442 · J26-IT-410_
