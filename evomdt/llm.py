"""LLM provider with attempt-level accounting (blueprint findings F10-F12).

Every attempt is recorded as an ``AttemptRecord``, including attempts that fail, are truncated, or return
JSON the parser rejects. The records travel on the returned ``LLMTrace`` and, when every attempt fails, on
the raised ``LLMCallError``, so callers can charge and log work that produced no output.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .config import LLMConfig
from .models import AttemptRecord, AttemptStatus

T = TypeVar("T")

__all__ = [
    "AttemptRecord",
    "AttemptStatus",
    "ChatMessage",
    "LLMCallError",
    "LLMTrace",
    "OpenAIChatProvider",
    "ResponseCache",
    "StructuredLLM",
    "attempt_tokens",
    "parse_json_content",
]


class ChatMessage(BaseModel):
    role: str
    content: str


class LLMTrace(BaseModel):
    raw_content: str
    parsed: Any
    model_name: str
    usage: dict[str, Any] = Field(default_factory=dict)
    attempts: list[AttemptRecord] = Field(default_factory=list)
    finish_reason: str | None = None


class LLMCallError(RuntimeError):
    """Raised when every attempt failed. ``attempts`` holds all of them, so their cost is not lost."""

    def __init__(self, message: str, attempts: list[AttemptRecord]):
        super().__init__(message)
        self.attempts = attempts


AttemptCallback = Callable[[AttemptRecord], None]


class StructuredLLM(Protocol):
    async def generate_structured(
        self,
        messages: list[ChatMessage],
        parser: Callable[[str], T],
    ) -> LLMTrace:
        ...


class Pacer(Protocol):
    async def wait(self) -> None: ...

    def record(self, status: int) -> None: ...


def parse_json_content(content: str) -> Any:
    stripped = content.strip()
    if not stripped:
        raise ValueError("Response content was empty.")
    decoder = json.JSONDecoder()
    candidates = [stripped]
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        for index, char in enumerate(candidate):
            if char not in "{[":
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[index:])
                return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError("Response did not contain valid JSON.")


def attempt_tokens(attempt: AttemptRecord) -> int:
    """Billable tokens for one attempt, with unknown parts counted as zero."""
    if attempt.total_tokens is not None:
        return attempt.total_tokens
    return (attempt.prompt_tokens or 0) + (attempt.completion_tokens or 0)


class ResponseCache:
    """Disk cache keyed by the exact request. Used for replay experiments (E3) and to avoid repeat spend.

    A hit returns the stored reply and its recorded usage, marked ``cache_hit`` so cost reports can separate
    replayed tokens from tokens actually billed.
    """

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    @staticmethod
    def key(model: str, messages: list[ChatMessage], options: dict[str, Any]) -> str:
        body = json.dumps(
            {"model": model, "messages": [m.model_dump() for m in messages], "options": options},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(body.encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, payload: dict[str, Any]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _classify_error(exc: BaseException) -> tuple[AttemptStatus, int | None]:
    status_code = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status_code == 429 or name == "RateLimitError":
        return "rate_limited", 429
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or "Timeout" in name:
        return "timeout", None
    return "error", status_code


def _usage_dict(completion: Any) -> dict[str, Any]:
    usage = getattr(completion, "usage", None)
    if usage is None:
        return {}
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def backoff_seconds(failed_attempt: int) -> float:
    """Same bounds as the tenacity policy it replaces: wait_exponential(multiplier=1, min=1, max=8)."""
    return float(min(8, max(1, 2 ** (failed_attempt - 1))))


class OpenAIChatProvider:
    def __init__(
        self,
        config: LLMConfig,
        client: AsyncOpenAI | None = None,
        *,
        cache: ResponseCache | None = None,
        pacer: Pacer | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        if not config.api_key:
            raise ValueError(
                f"Missing API key for model '{config.model_name}'. "
                f"Set {config.api_key_env or 'the configured api_key'}."
            )
        self.config = config
        if client is None:
            kwargs: dict[str, Any] = {"api_key": config.api_key, "base_url": config.base_url}
            if config.timeout is not None:
                kwargs["timeout"] = config.timeout
            if config.sdk_max_retries is not None:
                kwargs["max_retries"] = config.sdk_max_retries
            client = AsyncOpenAI(**kwargs)
        self.client = client
        self.cache = cache
        self.pacer = pacer
        self._sleep = sleep

    def _options(self, max_tokens: int | None) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if self.config.temperature is not None:
            options["temperature"] = self.config.temperature
        if self.config.seed is not None:
            options["seed"] = self.config.seed
        cap = max_tokens if max_tokens is not None else self.config.max_tokens
        if cap is not None:
            options["max_tokens"] = cap
        return options

    async def generate_structured(
        self,
        messages: list[ChatMessage],
        parser: Callable[[str], T],
        *,
        max_tokens: int | None = None,
        on_attempt: AttemptCallback | None = None,
    ) -> LLMTrace:
        options = self._options(max_tokens)
        cap = options.get("max_tokens")
        attempts: list[AttemptRecord] = []

        def record(attempt: AttemptRecord) -> None:
            attempts.append(attempt)
            if on_attempt is not None:
                on_attempt(attempt)

        cache_key = ResponseCache.key(self.config.model_name, messages, options) if self.cache else None
        if self.cache is not None and cache_key is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                usage = cached.get("usage") or {}
                attempt = AttemptRecord(
                    attempt=1,
                    model_name=self.config.model_name,
                    status="ok",
                    finish_reason=cached.get("finish_reason"),
                    max_tokens=cap,
                    cache_hit=True,
                    **{key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
                )
                parsed = parser(cached["raw_content"])
                record(attempt)
                return LLMTrace(
                    raw_content=cached["raw_content"],
                    parsed=parsed,
                    model_name=self.config.model_name,
                    usage=usage,
                    attempts=attempts,
                    finish_reason=cached.get("finish_reason"),
                )

        last_error = ""
        for number in range(1, self.config.max_attempts + 1):
            queue_started = time.perf_counter()
            if self.pacer is not None:
                await self.pacer.wait()
            sent = time.perf_counter()
            queue_seconds = round(sent - queue_started, 4)
            try:
                completion = await self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[message.model_dump() for message in messages],
                    response_format={"type": "json_object"},
                    **options,
                )
            except Exception as exc:  # Provider and transport errors: record, then retry or give up.
                status, code = _classify_error(exc)
                if self.pacer is not None and code is not None:
                    self.pacer.record(code)
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                record(
                    AttemptRecord(
                        attempt=number,
                        model_name=self.config.model_name,
                        status=status,
                        queue_seconds=queue_seconds,
                        service_seconds=round(time.perf_counter() - sent, 4),
                        max_tokens=cap,
                        error=last_error,
                    )
                )
                if number < self.config.max_attempts:
                    await self._sleep(backoff_seconds(number))
                continue

            service_seconds = round(time.perf_counter() - sent, 4)
            if self.pacer is not None:
                self.pacer.record(200)
            usage = _usage_dict(completion)
            choice = completion.choices[0]
            raw_content = choice.message.content or ""
            finish_reason = getattr(choice, "finish_reason", None)
            base = dict(
                attempt=number,
                model_name=self.config.model_name,
                queue_seconds=queue_seconds,
                service_seconds=service_seconds,
                finish_reason=finish_reason,
                max_tokens=cap,
                **{key: usage.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            )
            if finish_reason == "length":
                last_error = "Response truncated at max_tokens."
                record(AttemptRecord(status="truncated", error=last_error, **base))
                if number < self.config.max_attempts:
                    await self._sleep(backoff_seconds(number))
                continue
            try:
                parsed = parser(raw_content)
            except Exception as exc:  # Unparseable or schema-invalid output is a charged failure.
                last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
                record(AttemptRecord(status="parse_error", error=last_error, **base))
                if number < self.config.max_attempts:
                    await self._sleep(backoff_seconds(number))
                continue

            record(AttemptRecord(status="ok", **base))
            if self.cache is not None and cache_key is not None:
                self.cache.put(cache_key, {"raw_content": raw_content, "usage": usage, "finish_reason": finish_reason})
            return LLMTrace(
                raw_content=raw_content,
                parsed=parsed,
                model_name=self.config.model_name,
                usage=usage,
                attempts=attempts,
                finish_reason=finish_reason,
            )

        raise LLMCallError(
            f"All {self.config.max_attempts} attempts failed for {self.config.model_name}: {last_error}",
            attempts,
        )
