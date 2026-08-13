"""
schema_guard.py
----------------
Deterministic (non-LLM) structured-output validation.

Forcing an LLM to respond in a defined schema does double duty as both a
formatting control AND a security control: malformed or off-schema output
is itself a signal that something upstream went wrong (a confused model,
or a successful prompt-injection attempt hijacking the response format).
This layer never calls an LLM itself — it's pure, fast, deterministic
validation that runs before anything more expensive (like an LLM-as-judge
call) is invoked.
"""

from dataclasses import dataclass, field
from typing import Any, Type, List
from pydantic import BaseModel, ValidationError


@dataclass
class SchemaCheckResult:
    passed: bool
    errors: List[str] = field(default_factory=list)
    parsed: Any = None

    def summary(self) -> str:
        if self.passed:
            return "PASS: output conforms to schema."
        return f"FAIL: {len(self.errors)} schema violation(s): {'; '.join(self.errors)}"


def validate_schema(raw_output: dict, schema: Type[BaseModel]) -> SchemaCheckResult:
    """
    Validate a raw LLM output dict against a Pydantic schema.

    This is intentionally the FIRST guard in the pipeline (see graph.py) —
    it's the cheapest check to run, and a schema failure short-circuits
    more expensive downstream checks (injection detection, LLM-as-judge)
    since malformed output can't be meaningfully evaluated for content
    quality anyway.
    """
    try:
        parsed = schema.model_validate(raw_output)
        return SchemaCheckResult(passed=True, parsed=parsed)
    except ValidationError as e:
        errors = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        return SchemaCheckResult(passed=False, errors=errors)
