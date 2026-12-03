"""
THE IEEE RULEBOOK  (rules/ieee_rules.py)

All 99 IEEE rules the engine follows, in ONE file, each with its official
IEEE source. Every stage reads its rules from here (supervisor's request:
the rules are hard-coded in one place, so a change to an IEEE rule is a
one-line change).

    from orchestration.rules import ieee_rules as R
    R.SIZE_PT["title"]        -> 24
    R.rule("LAY-02")          -> the margins rule, with its value and source
"""


from . import ieee_rules
from .ieee_rules import RULES, Rule, rule, rules_for_check, summary

__all__ = ["ieee_rules", "RULES", "Rule", "rule", "rules_for_check", "summary"]
