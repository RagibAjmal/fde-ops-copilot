import asyncio
import json
import logging
import random
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from pydantic import BaseModel

logger = logging.getLogger("fde_ops_copilot")

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class LLMCallMetrics(BaseModel):
    model_used: str
    used_fallback: bool = False
    llm_calls: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_latency_ms: float = 0.0

    def merge(self, other: "LLMCallMetrics") -> None:
        self.model_used = other.model_used
        self.used_fallback = self.used_fallback or other.used_fallback
        self.llm_calls += other.llm_calls
        self.retries += other.retries
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.llm_latency_ms = round(self.llm_latency_ms + other.llm_latency_ms, 2)


class LLMUpstreamError(Exception):
    def __init__(self, message: str, code: str, status_code: int, retryable: bool):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.retryable = retryable


class ResilientLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        primary_model: str,
        fallback_model: str | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        base_backoff_seconds: float = 0.5,
    ):
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=0)
        self.primary_model = primary_model
        self.fallback_model = (
            fallback_model
            if fallback_model and fallback_model != primary_model
            else None
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds

        self._stats: dict[str, Any] = {
            "total_calls": 0,
            "total_retries": 0,
            "fallback_triggers": 0,
            "failed_calls": 0,
            "total_tokens": 0,
            "total_latency_ms": 0.0,
        }

    def get_stats(self) -> dict[str, Any]:
        calls = self._stats["total_calls"]
        avg_latency = (
            round(self._stats["total_latency_ms"] / calls, 2) if calls > 0 else 0.0
        )
        return {
            "primary_model": self.primary_model,
            "fallback_model": self.fallback_model,
            **self._stats,
            "avg_latency_ms": avg_latency,
        }

    def _models_to_try(self) -> list[str]:
        models = [self.primary_model]
        if self.fallback_model:
            models.append(self.fallback_model)
        return models

    def _backoff_delay(self, attempt: int) -> float:
        # Exponential backoff + random jitter to avoid thundering-herd retries
        return round(self.base_backoff_seconds * (2 ** (attempt - 1)) + random.uniform(0, 0.3), 3)

    async def chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 800,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[Any, LLMCallMetrics]:
        total_retries = 0
        last_error: LLMUpstreamError | None = None

        for idx, model_name in enumerate(self._models_to_try()):
            is_fallback = idx > 0
            if is_fallback:
                self._stats["fallback_triggers"] += 1
                logger.warning(
                    json.dumps(
                        {
                            "event": "llm_fallback_triggered",
                            "from_model": self.primary_model,
                            "to_model": model_name,
                        }
                    )
                )

            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "timeout": self.timeout_seconds,
                "extra_body": {"reasoning_effort": "none"},
            }
            if tools is not None:
                kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            if response_format is not None:
                kwargs["response_format"] = response_format

            for attempt in range(1, self.max_retries + 2):
                start = time.perf_counter()
                try:
                    completion = await self.client.chat.completions.create(**kwargs)
                    latency_ms = round((time.perf_counter() - start) * 1000, 2)

                    usage = getattr(completion, "usage", None)
                    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                    total_tokens = getattr(usage, "total_tokens", 0) or (
                        prompt_tokens + completion_tokens
                    )

                    self._stats["total_calls"] += 1
                    self._stats["total_tokens"] += total_tokens
                    self._stats["total_latency_ms"] = round(
                        self._stats["total_latency_ms"] + latency_ms, 2
                    )

                    return completion, LLMCallMetrics(
                        model_used=model_name,
                        used_fallback=is_fallback,
                        llm_calls=1,
                        retries=total_retries,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        llm_latency_ms=latency_ms,
                    )

                except APITimeoutError as exc:
                    last_error = LLMUpstreamError(
                        message=f"Model '{model_name}' timed out after {self.timeout_seconds}s: {exc}",
                        code="llm_timeout",
                        status_code=504,
                        retryable=True,
                    )
                except (APIConnectionError, RateLimitError, InternalServerError) as exc:
                    last_error = LLMUpstreamError(
                        message=f"Model '{model_name}' temporarily unavailable: {exc}",
                        code="llm_unavailable",
                        status_code=503,
                        retryable=True,
                    )
                except NotFoundError as exc:
                    # Model missing/deprecated: skip remaining retries on this model and try fallback immediately
                    last_error = LLMUpstreamError(
                        message=f"Model '{model_name}' not found: {exc}",
                        code="model_not_found",
                        status_code=502,
                        retryable=False,
                    )
                    break
                except APIStatusError as exc:
                    if exc.status_code in RETRYABLE_STATUS_CODES:
                        last_error = LLMUpstreamError(
                            message=f"Upstream HTTP {exc.status_code} on '{model_name}': {exc}",
                            code="llm_upstream_error",
                            status_code=503,
                            retryable=True,
                        )
                    else:
                        self._stats["failed_calls"] += 1
                        raise LLMUpstreamError(
                            message=f"Non-retryable LLM error (HTTP {exc.status_code}): {exc}",
                            code="llm_client_error",
                            status_code=502,
                            retryable=False,
                        ) from exc

                if attempt <= self.max_retries:
                    delay = self._backoff_delay(attempt)
                    total_retries += 1
                    self._stats["total_retries"] += 1
                    logger.warning(
                        json.dumps(
                            {
                                "event": "llm_retry",
                                "model": model_name,
                                "attempt": attempt,
                                "delay_s": delay,
                                "error_code": last_error.code,
                            }
                        )
                    )
                    await asyncio.sleep(delay)

        self._stats["failed_calls"] += 1
        assert last_error is not None
        raise last_error

    async def chat_completion_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 800,
    ):
        last_exc: Exception | None = None
        for idx, model_name in enumerate(self._models_to_try()):
            if idx > 0:
                self._stats["fallback_triggers"] += 1
            try:
                stream = await self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=self.timeout_seconds,
                    stream=True,
                    extra_body={"reasoning_effort": "none"},
                )
                self._stats["total_calls"] += 1
                return stream, model_name
            except (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError, NotFoundError) as exc:
                last_exc = exc
        self._stats["failed_calls"] += 1
        raise LLMUpstreamError(
            message=f"Streaming failed across all configured models: {last_exc}",
            code="llm_stream_unavailable",
            status_code=503,
            retryable=True,
        )