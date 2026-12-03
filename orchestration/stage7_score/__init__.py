"""
STAGE 7 of 7 - SCORE IEEE COMPLIANCE  ("Score IEEE compliance" on the web page)

Input : the paper as uploaded (before) and the IEEE manuscript (after)
Output: the IEEE compliance score, before vs. after

How it is measured (compliance.py):
    - each IEEE check (from the rulebook) scores 0-100 %
      e.g. 8 of 10 references in IEEE format -> 80 %
    - the same checks run on the paper BEFORE and AFTER
    - score = the average of the checks; a check that cannot be measured
      (e.g. figure placement in a paper with no figures) is "n/a" and left out
"""


from .compliance import ComplianceReport, evaluate

__all__ = ["evaluate", "ComplianceReport"]
