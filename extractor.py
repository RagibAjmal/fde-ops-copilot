import json
import re
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from llm_client import LLMCallMetrics, ResilientLLMClient

T = TypeVar("T", bound=BaseModel)


class IncidentReport(BaseModel):
    title: str = Field(..., min_length=3, max_length=120)
    severity: Literal["low", "medium", "high", "critical"]
    category: Literal["infrastructure", "security", "billing", "application", "other"]
    affected_systems: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(..., min_length=1)
    summary: str = Field(..., min_length=10, max_length=500)
    needs_human_review: bool = Field(
        description="Set to true if key facts are missing, contradictory, or ambiguous."
    )


def _strip_code_fences(raw: str) -> str:
    cleaned = raw.strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    return match.group(1).strip() if match else cleaned


async def extract_structured(
    llm: ResilientLLMClient,
    text: str,
    schema_cls: type[T],
    max_attempts: int = 3,
) -> tuple[T, int, LLMCallMetrics]:
    schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict enterprise data extraction engine. "
                "Return ONLY a single valid JSON object matching the JSON Schema below. "
                "Do not invent facts not present in the input text. "
                "If required details are missing or unclear, set needs_human_review to true.\n\n"
                f"JSON Schema:\n{schema_json}"
            ),
        },
        {"role": "user", "content": text},
    ]

    total_metrics = LLMCallMetrics(model_used=llm.primary_model)
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        completion, call_metrics = await llm.chat_completion(
            messages=messages,
            temperature=0.1,
            max_tokens=800,
            response_format={"type": "json_object"},
        )
        total_metrics.merge(call_metrics)

        raw_output = completion.choices[0].message.content or ""
        cleaned = _strip_code_fences(raw_output)

        try:
            parsed = schema_cls.model_validate_json(cleaned)
            return parsed, attempt, total_metrics
        except ValidationError as exc:
            last_error = str(exc)
            messages.append({"role": "assistant", "content": raw_output})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON failed schema validation:\n"
                        f"{last_error}\n\n"
                        "Fix all errors and return ONLY the corrected JSON object."
                    ),
                }
            )

    raise ValueError(
        f"Failed to extract valid {schema_cls.__name__} after {max_attempts} attempts: {last_error}"
    )