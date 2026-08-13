import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pydantic import BaseModel
from guardrails.schema_guard import validate_schema


class DummyOutputSchema(BaseModel):
    answer: str
    confidence: float


def test_valid_output_passes():
    result = validate_schema({"answer": "Paris", "confidence": 0.95}, DummyOutputSchema)
    assert result.passed
    assert result.parsed.answer == "Paris"


def test_missing_field_fails():
    result = validate_schema({"answer": "Paris"}, DummyOutputSchema)
    assert not result.passed
    assert any("confidence" in e for e in result.errors)


def test_wrong_type_fails():
    result = validate_schema({"answer": "Paris", "confidence": "very sure"}, DummyOutputSchema)
    assert not result.passed


def test_extra_fields_do_not_fail_by_default():
    # Pydantic v2 default ignores extra fields rather than failing —
    # documenting that behavior explicitly via a test rather than leaving
    # it implicit.
    result = validate_schema(
        {"answer": "Paris", "confidence": 0.95, "unexpected_field": "x"}, DummyOutputSchema
    )
    assert result.passed
