"""
mcp_server.py
----------------
Exposes the guardrail evaluation logic as an MCP (Model Context Protocol)
tool, so any MCP-compatible agent host — Claude Desktop, an internal
enterprise agent harness, another team's agent — can call
`validate_llm_output` as a tool without needing to import this codebase
directly or know anything about its internals.

This is the "owning the required prompt engineering and/or skill creation
components of the AI harness" piece: rather than every team that needs
output validation re-implementing schema/injection/hallucination checks,
this exposes ONE validated, testable tool that any agent can call.

Deliberately kept separate from graph.py: the MCP tool wraps the
deterministic schema + injection checks (fast, no external generator
dependency needed) rather than the full self-correcting LangGraph
pipeline, since an MCP tool call is a single request/response — it's not
the right place for a multi-turn regenerate loop, which belongs inside
whatever agent is calling this tool.
"""

from typing import Optional
from pydantic import BaseModel, Field

from mcp.server.mcpserver import MCPServer
from guardrails.schema_guard import validate_schema
from guardrails.injection_guard import check_injection


mcp_app = MCPServer(
    name="real-time-llm-guardrails",
    description=(
        "Real-time schema compliance and prompt-injection detection for "
        "LLM outputs. Deterministic, fast checks suitable for gating "
        "output before it's returned to a user or passed to a downstream "
        "system."
    ),
)


class FlexibleOutputSchema(BaseModel):
    """
    Generic pass-through schema used when the caller doesn't supply a
    specific one via the MCP tool call — validates only that the output
    is a well-formed object with a 'content' field. Callers needing
    stricter validation should use schema_guard.validate_schema directly
    against their own Pydantic model rather than this tool.
    """
    content: str = Field(..., description="The text content to validate.")


@mcp_app.tool(
    name="validate_llm_output",
    description=(
        "Validate an LLM output for schema compliance and prompt-injection "
        "patterns. Returns pass/fail for each check plus details on any "
        "violations found. Use this before returning LLM-generated content "
        "to an end user or passing it to a downstream system."
    ),
)
def validate_llm_output(content: str, check_injection_in_output: bool = True) -> dict:
    """
    MCP tool entry point. Kept intentionally simple (string in, dict out)
    since MCP tool calls should have a small, predictable interface —
    complex Python objects (like the Pydantic schema class used internally
    by schema_guard) don't cross the MCP boundary cleanly.
    """
    schema_result = validate_schema({"content": content}, FlexibleOutputSchema)

    response = {
        "schema_check": {
            "passed": schema_result.passed,
            "errors": schema_result.errors,
        },
    }

    if check_injection_in_output:
        injection_result = check_injection(content)
        response["injection_check"] = {
            "passed": injection_result.passed,
            "flagged_categories": injection_result.flagged_categories,
        }

    response["overall_passed"] = schema_result.passed and (
        response.get("injection_check", {}).get("passed", True)
    )

    return response


def run_server() -> None:
    """Entry point for running this as a standalone MCP server process."""
    mcp_app.run()


if __name__ == "__main__":
    run_server()
