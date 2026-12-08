"""
THE IEEE MANUSCRIPT COMPOSITION ENGINE  (orchestration/)

An unstructured research paper goes in; an IEEE manuscript comes out.
Everything runs through ONE function: run_pipeline() in pipeline.py.

The 7 stages, in the order they run (same names as on the web page):

    stage1_ingest/      1. Read the file            PDF / Word / content package -> lines
    stage2_structure/   2. Rebuild the paper        label lines, rebuild sections
    stage3_mapping/     3. Map to the IEEE skeleton  author's headings -> IEEE headings
    stage4_compose/     4. Compose in IEEE style     references, citations, abstract (Gemini, checked)
    stage5_visuals/     5. Place figures and tables  contextual placement (the novelty)
    stage6_render/      6. Write the Word document   two-column IEEE .docx
    stage7_score/       7. Score IEEE compliance     before vs. after percentage

Shared by every stage:
    rules/ieee_rules.py   THE IEEE RULEBOOK - all 99 rules in one file
    rubric/               rubric-based evaluation: where each rule was applied
    models.py             the data shapes passed from stage to stage
    contract.py           the finished run -> the output contract (schema/)

Not in here (group rule 1 - the logic never imports the service):
    api/                  the web service that calls run_pipeline()
    api/web_helpers/      turn results into what the web pages show
"""
