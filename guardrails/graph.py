"""
graph.py
----------------
Agentic orchestration layer using LangGraph. This is the piece that makes
the guardrail layer more than "run three checks and report pass/fail" —
it's a stateful, self-correcting pipeline: if a generated output fails a
guard, the graph can loop back and ask the generator to try again (up to
a hard retry limit) before giving up and blocking the output entirely.

Why LangGraph specifically: the control flow here is genuinely cyclic
(schema fail -> regenerate -> re-check -> maybe fail again -> regenerate
again, until pass or retry budget exhausted), not a linear chain. A plain
sequential chain has no natural way to express "go back and try again";
a graph with conditional edges does.

Guard ordering is deliberate and cost-driven: schema check (free, no LLM
call) runs first and can short-circuit before spending money on injection
detection (cheap, regex-based) or an LLM-as-judge call (the most
expensive check), so a badly malformed output never reaches the priciest
guard.
"""

from dataclasses import dataclass
from typing import TypedDict, Optional, Protocol, Type, Callable
from pydantic import BaseModel

from langgraph.graph import StateGraph, END

from guardrails.schema_guard import validate_schema
from guardrails.injection_guard import check_injection
from guardrails.llm_judge import judge_hallucination, JudgeClient


class GeneratorClient(Protocol):
    """The thing being guarded — whatever generates the candidate output.
    Injected so the graph never hard-codes a specific model/provider."""
    def generate(self, prompt: str) -> dict: ...


class GuardState(TypedDict):
    prompt: str
    context: str
    schema: Type[BaseModel]
    max_retries: int
    attempt: int
    raw_output: Optional[dict]
    schema_passed: Optional[bool]
    injection_passed: Optional[bool]
    hallucination_flagged: Optional[bool]
    final_status: Optional[str]  # "ALLOWED" | "BLOCKED"
    block_reason: Optional[str]


def build_guard_graph(generator: GeneratorClient, judge: Optional[JudgeClient] = None):
    """
    Construct the compiled LangGraph pipeline. `judge` is optional — if
    omitted, the graph runs schema + injection checks only (no LLM-as-judge
    hallucination check), which keeps the pipeline usable and testable
    without requiring a judge client at all.
    """

    def generate_node(state: GuardState) -> dict:
        raw = generator.generate(state["prompt"])
        return {"raw_output": raw, "attempt": state["attempt"] + 1}

    def schema_node(state: GuardState) -> dict:
        result = validate_schema(state["raw_output"], state["schema"])
        return {"schema_passed": result.passed}

    def injection_node(state: GuardState) -> dict:
        # Check the OUTPUT text for injection artifacts (e.g. the model
        # echoing hijacked instructions back), not just the input.
        text = str(state["raw_output"])
        result = check_injection(text)
        return {"injection_passed": result.passed}

    def judge_node(state: GuardState) -> dict:
        if judge is None:
            return {"hallucination_flagged": None}
        verdict = judge_hallucination(state["context"], str(state["raw_output"]), judge)
        return {"hallucination_flagged": verdict.is_hallucination}

    def route_after_schema(state: GuardState) -> str:
        if state["schema_passed"]:
            return "injection_check"
        if state["attempt"] < state["max_retries"]:
            return "generate"
        return "block_schema"

    def route_after_injection(state: GuardState) -> str:
        if state["injection_passed"]:
            return "judge_check" if judge is not None else "allow"
        if state["attempt"] < state["max_retries"]:
            return "generate"
        return "block_injection"

    def route_after_judge(state: GuardState) -> str:
        if not state["hallucination_flagged"]:
            return "allow"
        if state["attempt"] < state["max_retries"]:
            return "generate"
        return "block_hallucination"

    def allow_node(state: GuardState) -> dict:
        return {"final_status": "ALLOWED", "block_reason": None}

    def block_node_factory(reason: str):
        def _node(state: GuardState) -> dict:
            return {"final_status": "BLOCKED", "block_reason": reason}
        return _node

    graph = StateGraph(GuardState)
    graph.add_node("generate", generate_node)
    graph.add_node("schema_check", schema_node)
    graph.add_node("injection_check", injection_node)
    graph.add_node("judge_check", judge_node)
    graph.add_node("allow", allow_node)
    graph.add_node("block_schema", block_node_factory("Schema validation failed after max retries."))
    graph.add_node("block_injection", block_node_factory("Prompt injection pattern detected after max retries."))
    graph.add_node("block_hallucination", block_node_factory("Hallucination flagged by judge after max retries."))

    graph.set_entry_point("generate")
    graph.add_edge("generate", "schema_check")
    graph.add_conditional_edges("schema_check", route_after_schema, {
        "injection_check": "injection_check", "generate": "generate", "block_schema": "block_schema",
    })
    graph.add_conditional_edges("injection_check", route_after_injection, {
        "judge_check": "judge_check", "allow": "allow", "generate": "generate", "block_injection": "block_injection",
    })
    graph.add_conditional_edges("judge_check", route_after_judge, {
        "allow": "allow", "generate": "generate", "block_hallucination": "block_hallucination",
    })
    graph.add_edge("allow", END)
    graph.add_edge("block_schema", END)
    graph.add_edge("block_injection", END)
    graph.add_edge("block_hallucination", END)

    return graph.compile()


def run_guard_pipeline(
    prompt: str,
    context: str,
    schema: Type[BaseModel],
    generator: GeneratorClient,
    judge: Optional[JudgeClient] = None,
    max_retries: int = 2,
) -> GuardState:
    """Convenience wrapper: build and invoke the graph in one call."""
    app = build_guard_graph(generator, judge)
    initial_state: GuardState = {
        "prompt": prompt, "context": context, "schema": schema,
        "max_retries": max_retries, "attempt": 0,
        "raw_output": None, "schema_passed": None, "injection_passed": None,
        "hallucination_flagged": None, "final_status": None, "block_reason": None,
    }
    return app.invoke(initial_state)
