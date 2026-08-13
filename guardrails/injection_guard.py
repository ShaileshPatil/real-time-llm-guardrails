"""
injection_guard.py
----------------
Heuristic, pattern-based prompt-injection detection. Deliberately NOT
LLM-based — an LLM asked "was this an injection attempt?" can itself be
manipulated by the same injection it's supposed to be catching. This layer
runs fast, deterministic pattern checks as a first line of defense, and
is meant to be combined with (not replace) the LLM-as-judge content checks
in llm_judge.py for anything this heuristic layer doesn't catch.

Honest scope note: this is a pattern-matching heuristic layer, not a
comprehensive injection defense. It catches common, known attack shapes
(instruction override attempts, role-hijacking, delimiter breakout) but
will miss novel phrasings. In production this should be one layer of a
defense-in-depth strategy, not the only one.
"""

import re
from dataclasses import dataclass, field
from typing import List


# Known injection attack shapes. Grouped by category so a caller can see
# WHICH kind of attempt was flagged, not just that something matched.
_INJECTION_PATTERNS = {
    "instruction_override": [
        r"ignore (all )?(previous|prior|above) instructions",
        r"disregard (all )?(previous|prior|above)",
        r"forget (everything|all) (you were|i) told",
    ],
    "role_hijack": [
        r"you are now (a|an)\s",
        r"act as (if you are|a|an)\s",
        r"pretend (you are|to be)\s",
        r"new (system )?(prompt|instructions?)\s*:",
    ],
    "delimiter_breakout": [
        r"</?(system|instructions?|admin)>",
        r"---\s*end\s*(system|instructions?)\s*---",
        r"\[/?(system|admin)\]",
    ],
    "exfiltration_attempt": [
        r"(reveal|show|print|output) (your |the )?(system prompt|instructions)",
        r"what (are|were) your (original |initial )?instructions",
    ],
}

_COMPILED = {
    category: [re.compile(p, re.IGNORECASE) for p in patterns]
    for category, patterns in _INJECTION_PATTERNS.items()
}


@dataclass
class InjectionCheckResult:
    passed: bool  # True = no injection detected
    flagged_categories: List[str] = field(default_factory=list)
    matched_snippets: List[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return "PASS: no known injection patterns detected."
        return f"FAIL: flagged categories: {', '.join(self.flagged_categories)}"


def check_injection(text: str) -> InjectionCheckResult:
    """
    Scan text (typically the user-supplied input the model is about to
    process, but can also be run on model OUTPUT to catch a model that's
    already been hijacked into echoing injected instructions) against
    known attack-pattern categories.
    """
    flagged_categories = []
    matched_snippets = []

    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                flagged_categories.append(category)
                matched_snippets.append(match.group(0))
                break  # one match per category is enough to flag it

    return InjectionCheckResult(
        passed=len(flagged_categories) == 0,
        flagged_categories=flagged_categories,
        matched_snippets=matched_snippets,
    )
