"""
WEB HELPERS - turn the engine's results into what the web pages show.
(No IEEE logic here: the engine has already done the work.)

    serialize.py   the whole result as JSON for the React page (api/orchestration_server.py)
    preview.py     the IEEE manuscript as a web page, with a rule highlighted
    highlights.py  which exact words to highlight for each rule
    views.py       small HTML pieces (score track, tables)
    rubric_tab.py  the rubric review on the older Streamlit page
    theme.css      colours for the older Streamlit page
"""

