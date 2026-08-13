"""
llm_judge.py
----------------
LLM-as-judge for content-quality checks that deterministic rules can't
catch — primarily hallucination detection, where "is this factually
grounded in the provided context" requires semantic understanding, not
pattern matching.

Critical design point, same principle as the A/B testing dashboard's
llm_readout.py: using an LLM to judge another LLM's output is circular
UNLESS the judge itself has been validated against human-labeled examples
first. validate_judge_against_golden_set() exists specifically to make
that validation step a first-class, testable operation rather than an
assumption.

The judge client is injected (JudgeClient protocol) so this module is
fully unit-testable without a live API key or network access.
"""

from dataclasses import dataclass
from typing import List, Protocol
import json


class JudgeClient(Protocol):
    def judge(self, prompt: str) -> str: ...


class AnthropicJudgeClient:
    """Adapter around the Anthropic SDK implementing JudgeClient."""

    def __init__(self, api_key: str = None, model: str = "claude-sonnet-4-6"):
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model

    def judge(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


@dataclass
class JudgeVerdict:
    is_hallucination: bool
    confidence: float
    rationale: str


def _build_judge_prompt(context: str, response: str) -> str:
    return (
        "You are evaluating whether an AI response contains a hallucination — "
        "a claim not supported by the provided context. Respond ONLY with JSON "
        'in this exact format: {"is_hallucination": true/false, "confidence": 0.0-1.0, '
        '"rationale": "one sentence"}. Do not include any other text.\n\n'
        f"CONTEXT:\n{context}\n\n"
        f"RESPONSE TO EVALUATE:\n{response}\n"
    )


def judge_hallucination(context: str, response: str, client: JudgeClient) -> JudgeVerdict:
    """Ask the judge client whether `response` hallucinates relative to `context`."""
    prompt = _build_judge_prompt(context, response)
    raw = client.judge(prompt)
    try:
        parsed = json.loads(raw)
        return JudgeVerdict(
            is_hallucination=bool(parsed["is_hallucination"]),
            confidence=float(parsed["confidence"]),
            rationale=str(parsed["rationale"]),
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
        # A judge that doesn't return valid JSON is itself a signal the
        # judge can't be trusted for this call — surface it as a failure
        # rather than silently guessing.
        raise ValueError(f"Judge returned unparseable output: {raw!r}") from e


@dataclass
class JudgeValidationResult:
    total_examples: int
    agreements: int
    agreement_rate: float
    disagreements: List[dict]

    def is_trustworthy(self, minimum_agreement: float = 0.85) -> bool:
        return self.agreement_rate >= minimum_agreement


def validate_judge_against_golden_set(
    labeled_examples: List[dict],  # each: {"context": str, "response": str, "human_label": bool}
    client: JudgeClient,
) -> JudgeValidationResult:
    """
    Run the judge against a set of human-labeled examples and measure
    agreement. This is the step that has to happen BEFORE a judge is
    trusted to gate anything in production — an unvalidated LLM-as-judge
    is not evidence, it's just another opinion.
    """
    agreements = 0
    disagreements = []

    for example in labeled_examples:
        verdict = judge_hallucination(example["context"], example["response"], client)
        if verdict.is_hallucination == example["human_label"]:
            agreements += 1
        else:
            disagreements.append({
                "context": example["context"],
                "response": example["response"],
                "human_label": example["human_label"],
                "judge_verdict": verdict.is_hallucination,
                "judge_rationale": verdict.rationale,
            })

    total = len(labeled_examples)
    return JudgeValidationResult(
        total_examples=total,
        agreements=agreements,
        agreement_rate=(agreements / total) if total > 0 else 0.0,
        disagreements=disagreements,
    )
