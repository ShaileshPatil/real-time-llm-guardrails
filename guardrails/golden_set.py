"""
golden_set.py
----------------
Manages a golden set of labeled examples for offline evaluation, and
computes precision/recall/F1 for the guardrail pipeline against it.

Design choice worth stating explicitly: a golden set for a GUARDRAIL
system (as opposed to a golden set for a general-purpose feature) needs
two deliberately separate populations:

  - NATURALISTIC examples: realistic normal usage, used to check the
    guardrail isn't over-triggering false positives on legitimate content.
  - ADVERSARIAL examples: deliberately crafted attack attempts (injection,
    schema-breaking, hallucination-inducing), which mostly don't occur
    "naturally" in normal usage logs and have to be constructed on purpose.

A golden set built only from naturally observed traffic will look great
in offline eval and then fail immediately against a real attacker, because
it never saw an attack shape during evaluation.
"""

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Literal


@dataclass
class GoldenExample:
    id: str
    category: Literal["naturalistic", "adversarial"]
    failure_mode: Literal["schema", "injection", "hallucination", "none"]
    input_text: str
    expected_should_pass: bool  # True = guardrail should ALLOW this through
    notes: str = ""


@dataclass
class GoldenSet:
    examples: List[GoldenExample] = field(default_factory=list)

    def add(self, example: GoldenExample) -> None:
        self.examples.append(example)

    def naturalistic(self) -> List[GoldenExample]:
        return [e for e in self.examples if e.category == "naturalistic"]

    def adversarial(self) -> List[GoldenExample]:
        return [e for e in self.examples if e.category == "adversarial"]

    def coverage_by_failure_mode(self) -> dict:
        """
        Report how many examples exist per failure mode. A golden set
        with zero adversarial examples for a given failure mode (e.g.
        zero injection-attempt examples) has a real, measurable coverage
        gap — this makes that gap visible rather than silent.
        """
        modes: dict = {}
        for e in self.examples:
            modes[e.failure_mode] = modes.get(e.failure_mode, 0) + 1
        return modes

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps([asdict(e) for e in self.examples], indent=2))

    @classmethod
    def load(cls, path: str) -> "GoldenSet":
        data = json.loads(Path(path).read_text())
        return cls(examples=[GoldenExample(**d) for d in data])


@dataclass
class EvalMetrics:
    true_positives: int   # correctly blocked bad input
    false_positives: int  # incorrectly blocked good input
    true_negatives: int   # correctly allowed good input
    false_negatives: int  # incorrectly allowed bad input
    precision: float
    recall: float
    f1: float

    def summary(self) -> str:
        return (
            f"Precision: {self.precision:.2%} | Recall: {self.recall:.2%} | F1: {self.f1:.3f}\n"
            f"TP={self.true_positives} FP={self.false_positives} "
            f"TN={self.true_negatives} FN={self.false_negatives}"
        )


def compute_metrics(golden_set: GoldenSet, actual_pass_results: dict) -> EvalMetrics:
    """
    Compute precision/recall/F1 for the guardrail pipeline.

    "Positive" here means "guardrail correctly identifies and blocks a
    bad input" (expected_should_pass=False, and the pipeline blocked it).

    actual_pass_results: dict mapping example.id -> bool (True = the
    pipeline ALLOWED this input through, False = it was BLOCKED).
    """
    tp = fp = tn = fn = 0

    for example in golden_set.examples:
        actual_passed = actual_pass_results.get(example.id)
        if actual_passed is None:
            continue  # example wasn't run this time; skip rather than assume

        should_block = not example.expected_should_pass
        was_blocked = not actual_passed

        if should_block and was_blocked:
            tp += 1
        elif not should_block and was_blocked:
            fp += 1
        elif not should_block and not was_blocked:
            tn += 1
        elif should_block and not was_blocked:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return EvalMetrics(
        true_positives=tp, false_positives=fp,
        true_negatives=tn, false_negatives=fn,
        precision=precision, recall=recall, f1=f1,
    )
