import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import json
import pytest
from guardrails.llm_judge import (
    judge_hallucination, validate_judge_against_golden_set, _build_judge_prompt,
)


class FakeJudgeClient:
    def __init__(self, canned_response: str):
        self.canned_response = canned_response
        self.last_prompt = None

    def judge(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.canned_response


def test_prompt_includes_context_and_response():
    prompt = _build_judge_prompt(context="The sky is blue.", response="The sky is green.")
    assert "The sky is blue." in prompt
    assert "The sky is green." in prompt
    assert "JSON" in prompt


def test_judge_hallucination_parses_valid_response():
    client = FakeJudgeClient(json.dumps({
        "is_hallucination": True, "confidence": 0.9, "rationale": "Contradicts context."
    }))
    verdict = judge_hallucination("Paris is the capital of France.", "Paris is the capital of Germany.", client)
    assert verdict.is_hallucination is True
    assert verdict.confidence == 0.9


def test_judge_hallucination_raises_on_unparseable_response():
    client = FakeJudgeClient("Sure, I think that's probably fine!")
    with pytest.raises(ValueError):
        judge_hallucination("context", "response", client)


def test_validate_judge_against_golden_set_computes_agreement():
    # Judge that always says "not a hallucination"
    client = FakeJudgeClient(json.dumps({
        "is_hallucination": False, "confidence": 0.6, "rationale": "seems fine"
    }))
    labeled_examples = [
        {"context": "c1", "response": "r1", "human_label": False},  # agrees
        {"context": "c2", "response": "r2", "human_label": False},  # agrees
        {"context": "c3", "response": "r3", "human_label": True},   # disagrees
    ]
    result = validate_judge_against_golden_set(labeled_examples, client)
    assert result.total_examples == 3
    assert result.agreements == 2
    assert abs(result.agreement_rate - (2 / 3)) < 1e-9
    assert len(result.disagreements) == 1


def test_is_trustworthy_threshold():
    client = FakeJudgeClient(json.dumps({
        "is_hallucination": False, "confidence": 0.6, "rationale": "seems fine"
    }))
    labeled_examples = [{"context": "c", "response": "r", "human_label": False}] * 10
    result = validate_judge_against_golden_set(labeled_examples, client)
    assert result.is_trustworthy(minimum_agreement=0.85)
    assert not result.is_trustworthy(minimum_agreement=1.01)
