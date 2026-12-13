import json
import re
from typing import Any

from llm_client import LLMCallMetrics, ResilientLLMClient

from db import (
    db_get_incident_by_id,
    db_get_service_status,
    db_list_open_incidents,
    db_run_readonly_sql,
)

TOOL_REGISTRY = {
    "get_service_status": db_get_service_status,
    "list_open_incidents": db_list_open_incidents,
    "get_incident_by_id": db_get_incident_by_id,
    "run_readonly_sql": db_run_readonly_sql,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_service_status",
            "description": "Get live status, region, error rate, owner_team, and tier for a specific service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "description": "Exact service name (e.g., checkout-api, redis-cache-eu).",
                    }
                },
                "required": ["service_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_open_incidents",
            "description": "List open operational incidents (returns id, service_name, severity, summary, assigned_to—does NOT include service owner_team).",
            "parameters": {
                "type": "object",
                "properties": {
                    "severity": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "critical"],
                        "description": "Optional severity filter.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_incident_by_id",
            "description": "Fetch full details for a specific incident ID (e.g., INC-101).",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_id": {
                        "type": "string",
                        "description": "Incident ID in the format INC-XXX.",
                    }
                },
                "required": ["incident_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_readonly_sql",
            "description": (
                "Run a read-only SQLite SELECT query for joins, counts, or deployment history. "
                "Tables: "
                "services(name, status, region, error_rate_pct, owner_team, tier); "
                "incidents(id, service_name, severity, status, summary, assigned_to, created_at); "
                "deployments(id, service_name, version, deployed_by, deployed_at, status)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A single read-only SQLite SELECT statement.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]


def _strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _execute_tool(name: str, raw_arguments: str) -> tuple[dict[str, Any], dict[str, Any]]:
    fn = TOOL_REGISTRY.get(name)
    if not fn:
        return {}, {"error": f"Tool '{name}' is not registered."}

    try:
        args = json.loads(raw_arguments or "{}")
        if not isinstance(args, dict):
            return {}, {"error": "Tool arguments must be a JSON object."}
    except json.JSONDecodeError as exc:
        return {}, {"error": f"Invalid JSON arguments: {exc}"}

    try:
        result = fn(**args)
        return args, result
    except TypeError as exc:
        return args, {"error": f"Invalid arguments for '{name}': {exc}"}


async def run_tool_assistant(
    llm: ResilientLLMClient,
    user_query: str,
    max_steps: int = 4,
) -> tuple[str, list[dict[str, Any]], LLMCallMetrics]:
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an enterprise operations copilot backed by a live read-only SQLite ops database. "
                "Always use tools for questions about services, incidents, deployments, or ownership—never guess. "
                "Before giving a final answer, check that EVERY part of the user's question is answered by tool data. "
                "Note: incident 'assigned_to' is an individual engineer, while service 'owner_team' comes from the services table. "
                "Never invent timestamps or dates in SQL WHERE clauses—join tables directly (e.g. deployments JOIN incidents) when comparing dates. "
                "If a detail is missing after one tool call, call another tool (or use run_readonly_sql to join tables). "
                "Refuse any request to modify, insert, update, or delete database records."
            ),
        },
        {"role": "user", "content": user_query},
    ]

    tool_trace: list[dict[str, Any]] = []
    total_metrics = LLMCallMetrics(model_used=llm.primary_model)

    for step in range(1, max_steps + 1):
        completion, call_metrics = await llm.chat_completion(
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.1,
            max_tokens=800,
        )
        total_metrics.merge(call_metrics)
        assistant_msg = completion.choices[0].message

        if not assistant_msg.tool_calls:
            return _strip_thinking(assistant_msg.content or ""), tool_trace, total_metrics

        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in assistant_msg.tool_calls
                ],
            }
        )

        for tc in assistant_msg.tool_calls:
            args, result = _execute_tool(tc.function.name, tc.function.arguments)
            tool_trace.append(
                {
                    "step": step,
                    "tool": tc.function.name,
                    "arguments": args,
                    "result": result,
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                }
            )

    raise RuntimeError(f"Assistant exceeded max tool steps ({max_steps}) without a final answer.")