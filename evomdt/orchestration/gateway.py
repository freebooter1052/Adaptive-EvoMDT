"""The single doorway from adaptive tasks to LLM providers.

Every call: size the reservation from the real prompt (SRB), charge every attempt as it happens, write every
attempt to the audit log (invariant I9), record Tier 2 data egress, and in privacy mode refuse any hosted
payload that contains raw dossier text (invariant I11, enforced in code rather than trusted to prompt building).
"""
from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ..config import AppConfig
from ..llm import AttemptRecord, ChatMessage, LLMTrace, attempt_tokens
from .audit import AuditLog
from .dag import Task
from .scheduler import BudgetLedger


class PrivacyViolation(RuntimeError):
    """A hosted (Tier 2) payload contained raw dossier text while privacy mode was on."""


@dataclass
class CallStats:
    calls: int = 0
    attempts: int = 0
    tokens: int = 0
    hosted_tokens: int = 0
    by_tier: dict[int, int] = field(default_factory=dict)
    by_task: dict[str, int] = field(default_factory=dict)


def estimate_prompt_tokens(messages: list[ChatMessage], chars_per_token: float, overhead: int) -> int:
    return math.ceil(sum(len(m.content) for m in messages) / chars_per_token) + overhead


def charged_tokens(attempt: AttemptRecord, task: Task) -> int:
    """Tokens charged to the ledger for one attempt. Unknown usage is charged conservatively."""
    if attempt.total_tokens is not None or attempt.prompt_tokens is not None:
        return attempt_tokens(attempt)
    if attempt.status == "rate_limited":
        return 0  # Rejected before generation.
    if attempt.status == "timeout":
        return task.cap  # May have been generated and billed in full.
    return task.prompt_est  # Other errors: assume the prompt was processed.


class LLMGateway:
    def __init__(
        self,
        config: AppConfig,
        provider_factory: Callable[[str], Any],
        audit: AuditLog,
        ledger: BudgetLedger,
        *,
        forbidden_texts: list[str] | None = None,
    ):
        self.config = config
        self.provider_factory = provider_factory
        self.audit = audit
        self.ledger = ledger
        self.forbidden = [t for t in (forbidden_texts or []) if len(t.strip()) >= 12]
        self.stats = CallStats()
        self._providers: dict[str, Any] = {}

    def tier_of(self, model_key: str) -> int:
        entry = self.config.llm_registry.get(model_key)
        return entry.tier if entry is not None else 2

    def is_local(self, model_key: str) -> bool:
        entry = self.config.llm_registry.get(model_key)
        return bool(entry and entry.local)

    def _provider(self, model_key: str):
        if model_key not in self._providers:
            self._providers[model_key] = self.provider_factory(model_key)
        return self._providers[model_key]

    def check_privacy(self, model_key: str, messages: list[ChatMessage]) -> None:
        if not self.config.orchestration.privacy_mode or self.is_local(model_key):
            return
        body = "\n".join(m.content for m in messages)
        leaked = [text[:40] for text in self.forbidden if text in body]
        if leaked:
            raise PrivacyViolation(f"raw dossier text in a hosted payload for {model_key}: {leaked}")

    async def call(
        self,
        task: Task,
        messages: list[ChatMessage],
        parser: Callable[[str], Any],
        *,
        model_key: str,
        purpose: str = "",
        egress_fields: list[str] | None = None,
    ) -> tuple[LLMTrace, Task]:
        tier = self.tier_of(model_key)
        self.check_privacy(model_key, messages)
        estimate = estimate_prompt_tokens(messages, self.config.budget.chars_per_token, self.config.budget.prompt_overhead_tokens)
        task = self.ledger.resize(task, estimate)
        if not self.is_local(model_key):
            body = sum(len(m.content.encode("utf-8")) for m in messages)
            self.audit.append(
                "egress", task=task.id, model_key=model_key, tier=tier, bytes=body,
                fields=egress_fields or ["full_dossier"], raw_text_excluded=bool(self.config.orchestration.privacy_mode),
            )
        provider = self._provider(model_key)
        started = time.perf_counter()
        seen: list[AttemptRecord] = []

        def on_attempt(attempt: AttemptRecord) -> None:
            seen.append(attempt)
            tokens = charged_tokens(attempt, task)
            self.stats.attempts += 1
            self.stats.tokens += tokens
            self.stats.by_tier[tier] = self.stats.by_tier.get(tier, 0) + tokens
            self.stats.by_task[task.id] = self.stats.by_task.get(task.id, 0) + tokens
            if not self.is_local(model_key):
                self.stats.hosted_tokens += tokens
            self.audit.append(
                "llm_attempt", task=task.id, purpose=purpose, model=attempt.model_name, model_key=model_key, tier=tier,
                attempt=attempt.attempt, status=attempt.status, prompt_tokens=attempt.prompt_tokens,
                completion_tokens=attempt.completion_tokens, total_tokens=attempt.total_tokens, charged_tokens=tokens,
                queue_seconds=attempt.queue_seconds, service_seconds=attempt.service_seconds, finish_reason=attempt.finish_reason,
                max_tokens=attempt.max_tokens, cache_hit=attempt.cache_hit, error=attempt.error, prompt_estimate=estimate,
            )
            if attempt.prompt_tokens is not None and attempt.prompt_tokens > task.prompt_est:
                self.audit.append("estimate_violation", task=task.id, reported_prompt_tokens=attempt.prompt_tokens, estimate=task.prompt_est)
            self.ledger.charge_attempt(task, tokens, attempt.status)  # May raise BudgetExhausted.

        self.stats.calls += 1
        if _accepts_kwargs(provider.generate_structured):
            trace = await provider.generate_structured(messages, parser, max_tokens=task.max_tokens, on_attempt=on_attempt)
        else:  # Legacy test fakes: one call, one synthesized attempt.
            trace = await provider.generate_structured(messages, parser)
            usage = trace.usage or {}
            attempt = AttemptRecord(
                attempt=1, model_name=trace.model_name, status="ok", prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"), total_tokens=usage.get("total_tokens"),
                service_seconds=round(time.perf_counter() - started, 4),
            )
            on_attempt(attempt)
            trace.attempts = [attempt]
        if not trace.attempts:
            trace.attempts = seen
        return trace, task


def _accepts_kwargs(function) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return "on_attempt" in parameters or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values())
