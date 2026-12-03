# Code Guide: where to find each part (for the viva)

Open the project folder in VS Code (**File → Open Folder** →
`ieee-composition-engine`). Press **Ctrl + P** and type a file name to jump
straight to it, for example `contextual.py`. Inside a file, press
**Ctrl + Shift + O** to list every function and jump to one.

## The big picture

```
User uploads a paper on the React page          frontend/src/
        │
        ▼
backend/server.py  (web API)  calls  run_pipeline()   backend/engine/pipeline.py
        │
        ▼
 1 Read ─► 2 Rebuild ─► 3 Map ─► 4 Compose ─► 5 Place visuals ─► 6 Word file ─► 7 Score
        │
        ▼
Results go back to the React page as JSON: score, tabs, rubric review, downloads
```

**Start with `backend/engine/pipeline.py`.** The function `run_pipeline()`
calls the 7 stages one after another, and each stage is marked with a
comment like `# STAGE 3 - MAP TO THE IEEE SKELETON`.

## The 7 stages

| # | Stage (web page name) | Folder | Main file → function | What to say |
|---|---|---|---|---|
| 1 | Read the file | `backend/engine/stage1_ingest/` | `pdf_reader.py` → `read_pdf()`<br>`docx_reader.py` → `read_docx()`<br>`package_reader.py` → `read_package()` | Reads every line **with its font size, boldness and position** (PyMuPDF / python-docx). Also accepts the verified content package from the other agents. |
| 2 | Rebuild the paper | `backend/engine/stage2_structure/` | `classifier.py` → `BlockClassifier`, `classify()`<br>`assembler.py` → `assemble()`, `parse_authors()` | **Rule-based classifier**: labels each line (title, author, heading, caption, body) from font size against body text, boldness, position and patterns. Then rebuilds paragraphs, sections and the author block. |
| 3 | Map to the IEEE skeleton | `backend/engine/stage3_mapping/` | `ieee_mapper.py` → `score_section()`, `map_to_ieee()` | **Weighted scoring algorithm**: heading words + content clues + position give a score per IEEE section; highest wins, with a reason and confidence. |
| 4 | Compose in IEEE style | `backend/engine/stage4_compose/` | `references.py` → `parse_references()`, `format_ieee()`<br>`citations.py` → `convert_citations()`<br>`ieee_text.py` → `apply_text_rules()`<br>`front_matter.py` → `make_abstract()`, `make_index_terms()`, `extract_terms()`<br>`llm.py` → `GeminiLLM`<br>`grounding.py` → `numbers_supported()` | IEEE references and [n] citations, text rules ("Figure 1" → "Fig. 1"), abstract and index terms. **Gemini is used only here (`llm.py`)**, and every answer is checked by `grounding.py` (no invented numbers or citations). |
| 5 | Place figures and tables | `backend/engine/stage5_visuals/` | `contextual.py` → `place_visuals()`, `_TfIdf`<br>`regions.py` → `detect_regions()`<br>`export.py` → `export_visuals()` | **The novelty.** Explicit mention ("Fig. 3") → place right after it; no mention → **TF-IDF cosine similarity** between caption and paragraphs; otherwise keep. Measures distance before vs. after. |
| 6 | Write the Word document | `backend/engine/stage6_render/` | `docx_renderer.py` → `render_docx()`<br>`ieee_style.py` (sizes, margins) | Two-column IEEE Word file: Times New Roman, IEEE margins, Roman headings, IEEE author block. Also the copy with rule comments in the margin. |
| 7 | Score IEEE compliance | `backend/engine/stage7_score/` | `compliance.py` → `evaluate()`, `checks()` | Each IEEE check scores 0–100 %, before and after; the score is the average. |

## Shared parts

| Part | Where | What to say |
|---|---|---|
| **IEEE rulebook** | `backend/engine/rules/ieee_rules.py` | All 99 IEEE rules in one file, each with an ID (e.g. `LAY-02`), value and official source. Every stage reads from it. Readable table: `docs/IEEE_RULES.md`. |
| **Rubric evaluation** | `backend/engine/rubric/` | `evidence.py` → `record()` saves a "receipt" (rule, place, before, after) every time a rule is applied. `rubric.py` → `build_rubric()`, `rubric_score()`. `export.py` → the Excel file. |
| Data shapes | `backend/engine/models.py` | `ParsedDocument` (stage 1 output), `StructuredPaper` (stages 2–7). |
| Web helpers | `backend/engine/web_helpers/` | `serialize.py` turns results into JSON; `preview.py` draws the manuscript with highlights. |

## Backend (web API)

`backend/server.py`: a small web API. It only **calls** `run_pipeline()`.
No IEEE logic lives here.

| Address | What it does |
|---|---|
| `POST /api/upload` | saves the uploaded PDF / Word file |
| `POST /api/jobs` | starts composing (in the background) |
| `GET /api/jobs/{id}` | live progress of the 7 stages |
| `GET /api/jobs/{id}/result` | everything the page shows |
| `GET /api/jobs/{id}/preview` | the manuscript with one rule highlighted |
| `GET /api/jobs/{id}/file/...` | downloads (Word, annotated Word, report) |
| `POST /api/jobs/{id}/rubric.xlsx` | the filled rubric as Excel |

`backend/main.py`: the same engine from the command line.

## Frontend (React)

| File | What it shows |
|---|---|
| `frontend/src/App.jsx` | the whole page: upload → progress → results |
| `frontend/src/api.js` | every call the page makes to `server.py` |
| `frontend/src/components/PaperPicker.jsx` | the upload box and the Compose button |
| `frontend/src/components/Stages.jsx` | the 7 stage cards, ticking off live |
| `frontend/src/components/Results.jsx` | score bar, downloads, tabs |
| `frontend/src/components/RubricReview.jsx` | guided rubric review: highlight, Yes/No, final score |
| `frontend/src/components/Panels.jsx` | compliance, mapping, figures, references, rulebook tabs |
| `frontend/src/styles.css` | the white and blue design |

`frontend/dist/` is the built page that `server.py` serves. You don't edit it;
it's made by `npm run build`.

## Tests

`tests/`: 198 automated tests. Run them with `pytest -q`.

| File | Tests |
|---|---|
| `test_ingest.py` | stage 1 |
| `test_structure.py`, `test_real_layouts.py` | stage 2 |
| `test_mapper.py` | stage 3 |
| `test_compose.py` | stage 4 (Gemini is replaced by a fake, so the tests are free and repeatable) |
| `test_visuals.py` | stages 5 and 7 |
| `test_render.py` | stage 6 |
| `test_rules.py` | the rulebook |
| `test_authors.py` | the author block |
| `test_rubric.py` | the rubric |
| `test_server.py` | the web API |
| `test_app.py` | the older Streamlit page |

## Likely viva questions → what to open

| Question | Open |
|---|---|
| "Where are the IEEE rules?" | `backend/engine/rules/ieee_rules.py` |
| "How does contextual placement work?" | `backend/engine/stage5_visuals/contextual.py` → `place_visuals()` |
| "How do you stop Gemini from making things up?" | `backend/engine/stage4_compose/grounding.py` |
| "Where do you call the AI model?" | `backend/engine/stage4_compose/llm.py` (the only file that talks to Gemini) |
| "How do you detect headings and titles?" | `backend/engine/stage2_structure/classifier.py` |
| "How do you map sections to IEEE?" | `backend/engine/stage3_mapping/ieee_mapper.py` → `score_section()` |
| "How is the compliance score calculated?" | `backend/engine/stage7_score/compliance.py` → `evaluate()` |
| "How does the rubric know where a rule was applied?" | `backend/engine/rubric/evidence.py` → `record()` |
| "How are references formatted?" | `backend/engine/stage4_compose/references.py` → `format_ieee()` |
| "How is the Word file made?" | `backend/engine/stage6_render/docx_renderer.py` |
| "How does the front end talk to the backend?" | `frontend/src/api.js` and `backend/server.py` |
