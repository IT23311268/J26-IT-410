# Code Guide: where to find each part (for the viva)

Open the project folder in VS Code (**File → Open Folder** →
`J26-IT-410`). Press **Ctrl + P** and type a file name to jump
straight to it, for example `contextual.py`. Inside a file, press
**Ctrl + Shift + O** to list every function and jump to one.

## The group layout in one table

| Folder | What it is | Rule |
|---|---|---|
| `schema/orchestration_schema_v1.py` | **the contract**: input and output JSON as Pydantic models | additive-only: add fields, never remove or rename |
| `orchestration/` | **the logic**: the 7 stages, rulebook, rubric | imports nothing from `api/` or any web framework |
| `api/` | **the service**: the web API, calls the logic and nothing more | |
| `tests/` | tests against the logic | |
| `data/raw/`, `data/processed/<paper id>/` | inputs, outputs | |
| `scripts/` | run without the server, diagnostics | |
| `web/` | the React page (and the older Streamlit page) | |

## The big picture

```
User uploads a paper on the React page          web/orchestration/src/
        │
        ▼
api/orchestration_server.py  (web API)  calls  run_pipeline()   orchestration/pipeline.py
        │
        ▼
 1 Read ─► 2 Rebuild ─► 3 Map ─► 4 Compose ─► 5 Place visuals ─► 6 Word file ─► 7 Score
        │
        ▼
Results go back to the React page as JSON: score, tabs, rubric review, downloads
```

**Start with `orchestration/pipeline.py`.** The function `run_pipeline()`
calls the 7 stages one after another, and each stage is marked with a
comment like `# STAGE 3 - MAP TO THE IEEE SKELETON`.

## The 7 stages

| # | Stage (web page name) | Folder | Main file → function | What to say |
|---|---|---|---|---|
| 1 | Read the file | `orchestration/stage1_ingest/` | `pdf_reader.py` → `read_pdf()`<br>`docx_reader.py` → `read_docx()`<br>`package_reader.py` → `read_package()` | Reads every line **with its font size, boldness and position** (PyMuPDF / python-docx). Also accepts the verified content package from the other agents. |
| 2 | Rebuild the paper | `orchestration/stage2_structure/` | `classifier.py` → `BlockClassifier`, `classify()`<br>`assembler.py` → `assemble()`, `parse_authors()` | **Rule-based classifier**: labels each line (title, author, heading, caption, body) from font size against body text, boldness, position and patterns. Then rebuilds paragraphs, sections and the author block. |
| 3 | Map to the IEEE skeleton | `orchestration/stage3_mapping/` | `ieee_mapper.py` → `score_section()`, `map_to_ieee()` | **Weighted scoring algorithm**: heading words + content clues + position give a score per IEEE section; highest wins, with a reason and confidence. |
| 4 | Compose in IEEE style | `orchestration/stage4_compose/` | `references.py` → `parse_references()`, `format_ieee()`<br>`citations.py` → `convert_citations()`<br>`ieee_text.py` → `apply_text_rules()`<br>`front_matter.py` → `make_abstract()`, `make_index_terms()`, `extract_terms()`<br>`llm.py` → `GeminiLLM`<br>`grounding.py` → `numbers_supported()` | IEEE references and [n] citations, text rules ("Figure 1" → "Fig. 1"), abstract and index terms. **Gemini is used only here (`llm.py`)**, and every answer is checked by `grounding.py` (no invented numbers or citations). |
| 5 | Place figures and tables | `orchestration/stage5_visuals/` | `contextual.py` → `place_visuals()`, `_TfIdf`<br>`regions.py` → `detect_regions()`<br>`export.py` → `export_visuals()` | **The novelty.** Explicit mention ("Fig. 3") → place right after it; no mention → **TF-IDF cosine similarity** between caption and paragraphs; otherwise keep. Measures distance before vs. after. |
| 6 | Write the Word document | `orchestration/stage6_render/` | `docx_renderer.py` → `render_docx()`<br>`ieee_style.py` (sizes, margins) | Two-column IEEE Word file: Times New Roman, IEEE margins, Roman headings, IEEE author block. Also the copy with rule comments in the margin. |
| 7 | Score IEEE compliance | `orchestration/stage7_score/` | `compliance.py` → `evaluate()`, `checks()` | Each IEEE check scores 0–100 %, before and after; the score is the average. |

## Shared parts

| Part | Where | What to say |
|---|---|---|
| **IEEE rulebook** | `orchestration/rules/ieee_rules.py` | All 99 IEEE rules in one file, each with an ID (e.g. `LAY-02`), value and official source. Every stage reads from it. Readable table: `docs/IEEE_RULES.md`. |
| **Rubric evaluation** | `orchestration/rubric/` | `evidence.py` → `record()` saves a "receipt" (rule, place, before, after) every time a rule is applied. `rubric.py` → `build_rubric()`, `rubric_score()`. `export.py` → the Excel file. |
| Data shapes | `orchestration/models.py` | `ParsedDocument` (stage 1 output), `StructuredPaper` (stages 2–7). |
| Web helpers | `api/web_helpers/` | `serialize.py` turns results into JSON; `preview.py` draws the manuscript with highlights. |

## The contract (schema)

`schema/orchestration_schema_v1.py`, version `SCHEMA_VERSION = "1.0.0"`:

| Model | What it describes |
|---|---|
| `VerifiedContentPackage` | **input**: what the other components send (title, authors, sections with items, references, verification). Matches `orchestration/stage1_ingest/package_reader.py`. |
| `OrchestrationResult` | **output**: one paper's result (paper id, output files, compliance before/after, rubric, placement). Built by `orchestration/contract.py` → `to_contract()`. |

Example output: `schema/orchestration_sample_output.json` (rebuild with
`python scripts/export_contract_sample.py`).

## Service (api/)

`api/orchestration_server.py`: a small web API. It only **calls** `run_pipeline()`.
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

`scripts/run_orchestration.py`: the same component from a script, with no server needed.

## Frontend (React)

| File | What it shows |
|---|---|
| `web/orchestration/src/App.jsx` | the whole page: upload → progress → results |
| `web/orchestration/src/api.js` | every call the page makes to `api/orchestration_server.py` |
| `web/orchestration/src/components/PaperPicker.jsx` | the upload box and the Compose button |
| `web/orchestration/src/components/Stages.jsx` | the 7 stage cards, ticking off live |
| `web/orchestration/src/components/Results.jsx` | score bar, downloads, tabs |
| `web/orchestration/src/components/RubricReview.jsx` | guided rubric review: highlight, Yes/No, final score |
| `web/orchestration/src/components/Panels.jsx` | compliance, mapping, figures, references, rulebook tabs |
| `web/orchestration/src/styles.css` | the white and blue design |

`web/orchestration/dist/` is the built page that `api/orchestration_server.py` serves. You don't edit it;
it's made by `npm run build`.

## Tests

`tests/`: 209 automated tests. Run them with `pytest -q`.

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
| `test_schema.py` | the contract, additive-only fields, and the no-`api/`-imports rule |

## Likely viva questions → what to open

| Question | Open |
|---|---|
| "Where are the IEEE rules?" | `orchestration/rules/ieee_rules.py` |
| "How does contextual placement work?" | `orchestration/stage5_visuals/contextual.py` → `place_visuals()` |
| "How do you stop Gemini from making things up?" | `orchestration/stage4_compose/grounding.py` |
| "Where do you call the AI model?" | `orchestration/stage4_compose/llm.py` (the only file that talks to Gemini) |
| "How do you detect headings and titles?" | `orchestration/stage2_structure/classifier.py` |
| "How do you map sections to IEEE?" | `orchestration/stage3_mapping/ieee_mapper.py` → `score_section()` |
| "How is the compliance score calculated?" | `orchestration/stage7_score/compliance.py` → `evaluate()` |
| "How does the rubric know where a rule was applied?" | `orchestration/rubric/evidence.py` → `record()` |
| "How are references formatted?" | `orchestration/stage4_compose/references.py` → `format_ieee()` |
| "How is the Word file made?" | `orchestration/stage6_render/docx_renderer.py` |
| "How does the front end talk to the backend?" | `web/orchestration/src/api.js` and `api/orchestration_server.py` |
| "Where is your contract / schema?" | `schema/orchestration_schema_v1.py` |
| "Does your logic depend on the server?" | No: `orchestration/` imports nothing from `api/` (checked in `tests/test_schema.py`) |
