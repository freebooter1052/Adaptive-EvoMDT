"""Phase 0: attempt-level accounting (F10-F12), the audit log, plan hashing and configuration."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evomdt.config import AppConfig, GateConfig, GateLevel, LLMConfig
from evomdt.llm import ChatMessage, LLMCallError, OpenAIChatProvider, ResponseCache, attempt_tokens, parse_json_content
from evomdt.models import CaseRunResult
from evomdt.orchestration.audit import AuditLog, plan_hash


class RateLimited(Exception):
    status_code = 429


def completion(content: str, *, finish: str = "stop", prompt: int = 100, completion_tokens: int = 50):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion_tokens, total_tokens=prompt + completion_tokens),
    )


class ScriptedClient:
    """Replays a fixed list of outcomes: an exception to raise or a completion to return."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


async def no_sleep(_seconds):
    return None


def provider(client, **overrides):
    config = LLMConfig(api_key="k", base_url="http://x", model_name="m", **overrides)
    return OpenAIChatProvider(config, client=client, sleep=no_sleep)


MESSAGES = [ChatMessage(role="user", content="hi")]


def test_every_attempt_is_recorded_with_tokens_including_failures():
    client = ScriptedClient(
        [
            RateLimited("slow down"),
            completion('{"a": 1', finish="length", completion_tokens=500),  # truncated at the cap
            completion("not json at all", completion_tokens=40),  # parse failure
            completion('{"a": 2}', completion_tokens=30),
        ]
    )
    seen = []
    trace = asyncio.run(
        provider(client, max_attempts=4).generate_structured(MESSAGES, parse_json_content, max_tokens=500, on_attempt=seen.append)
    )
    assert trace.parsed == {"a": 2}
    assert [a.status for a in trace.attempts] == ["rate_limited", "truncated", "parse_error", "ok"]
    assert seen == trace.attempts
    # Failed attempts that reached the model are charged: 0 + 600 + 140 + 130.
    assert sum(attempt_tokens(a) for a in trace.attempts) == 870
    assert all(request["max_tokens"] == 500 for request in client.requests)
    assert all(a.service_seconds >= 0 and a.queue_seconds >= 0 for a in trace.attempts)


def test_exhausted_attempts_raise_with_every_attempt_attached():
    client = ScriptedClient([completion("{", finish="length")] * 3)
    seen = []
    with pytest.raises(LLMCallError) as caught:
        asyncio.run(provider(client).generate_structured(MESSAGES, parse_json_content, on_attempt=seen.append))
    assert len(caught.value.attempts) == 3 == len(seen)
    assert sum(attempt_tokens(a) for a in caught.value.attempts) == 450


def test_baseline_config_sends_no_max_tokens():
    client = ScriptedClient([completion('{"ok": true}')])
    asyncio.run(provider(client).generate_structured(MESSAGES, parse_json_content))
    assert "max_tokens" not in client.requests[0]


def test_response_cache_replays_with_recorded_usage(tmp_path):
    cache = ResponseCache(tmp_path)
    first = ScriptedClient([completion('{"x": 1}')])
    p1 = OpenAIChatProvider(LLMConfig(api_key="k", base_url="u", model_name="m"), client=first, cache=cache, sleep=no_sleep)
    asyncio.run(p1.generate_structured(MESSAGES, parse_json_content))
    second = ScriptedClient([])  # Any request would fail: the reply must come from the cache.
    p2 = OpenAIChatProvider(LLMConfig(api_key="k", base_url="u", model_name="m"), client=second, cache=cache, sleep=no_sleep)
    trace = asyncio.run(p2.generate_structured(MESSAGES, parse_json_content))
    assert trace.parsed == {"x": 1}
    assert trace.attempts[0].cache_hit and trace.attempts[0].total_tokens == 150


def test_audit_chain_detects_edits_deletions_and_survives_reload(tmp_path):
    log = AuditLog(tmp_path / "run.jsonl")
    log.append("run_start", case_id="c1")
    log.append("llm_attempt", task="treatment", total_tokens=10)
    log.append("release", status="DEFERRED")
    assert log.verify()
    reloaded = AuditLog.load(tmp_path / "run.jsonl")
    assert AuditLog.verify_events(reloaded) and reloaded[-1]["hash"] == log.head

    edited = json.loads(json.dumps(reloaded))
    edited[1]["payload"]["total_tokens"] = 1
    assert not AuditLog.verify_events(edited)
    assert not AuditLog.verify_events(reloaded[:1] + reloaded[2:])


def test_plan_hash_ignores_order_and_formatting_but_not_content():
    a = {"text": "Give  Trastuzumab", "intent": "give", "concepts": ["trastuzumab"], "priority": 1}
    b = {"text": "Monitor LVEF every 3 months", "intent": "monitor", "concepts": [], "priority": 2}
    assert plan_hash([a, b]) == plan_hash([b, {**a, "text": "give trastuzumab", "evidence_ids": ["E1"]}])
    assert plan_hash([a, b]) != plan_hash([a])
    assert plan_hash([a, b]) != plan_hash([{**a, "intent": "conditional"}, b])
    assert plan_hash([a, b]) != plan_hash([{**a, "condition": "if HER2 positive"}, b])


def test_gate_thresholds_must_not_fall_as_risk_rises():
    with pytest.raises(ValidationError):
        GateConfig(
            low=GateLevel(confidence=0.7, agreement=0.4, evidence=0.6),
            medium=GateLevel(confidence=0.6, agreement=0.5, evidence=0.75),
        )


def test_repository_config_defaults_to_the_fixed_baseline():
    config = AppConfig.load("config.toml")
    assert config.orchestration.mode == "fixed"
    assert config.orchestration.guardrail == "legacy_string"
    assert all(entry.max_tokens is None for entry in config.llm_registry.values())


def test_adaptive_mode_always_protects_the_safety_weight():
    raw = AppConfig.load("config.toml").model_dump()
    raw["orchestration"]["mode"] = "adaptive"
    raw["evolution"]["protected_roles"] = []
    assert "safety" in AppConfig.model_validate(raw).evolution.protected_roles


def test_old_run_artifacts_still_load(sample_case):
    """A run saved before Phase 0 has no attempts, intents or fallback flag."""
    old = {
        "run_id": "r1",
        "case": sample_case.model_dump(),
        "agent_traces": [
            {"role": "treatment", "model_name": "m", "raw_content": "{}", "usage": {"total_tokens": 5},
             "parsed_output": {"role": "treatment", "summary": "s", "confidence": 0.5,
                               "candidate_actions": [{"action": "x", "stance": "recommend", "rationale": "r"}]}}
        ],
        "coordinator_decision": {"final_answer": "a", "role_weights": {}, "decision_rationale": "r",
                                 "response_text": "t", "final_confidence": 0.8},
        "duration_seconds": 1.0,
        "artifacts_dir": "x",
    }
    result = CaseRunResult.model_validate(old)
    assert result.agent_traces[0].attempts == []
    assert result.coordinator_decision.fallback_used is False
    assert result.agent_traces[0].parsed_output.candidate_actions[0].intent is None


def test_audit_log_is_safe_under_concurrent_appends(tmp_path):
    import threading

    log = AuditLog(tmp_path / "threads.jsonl")
    workers = [threading.Thread(target=lambda n=n: [log.append("tick", worker=n, i=i) for i in range(200)]) for n in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    events = AuditLog.load(tmp_path / "threads.jsonl")
    assert len(events) == 1600 and AuditLog.verify_events(events) and log.verify()


def test_api_keys_never_appear_in_config_repr():
    config = LLMConfig(api_key="secret-key-123", base_url="u", model_name="m")
    assert "secret-key-123" not in repr(config) and "secret-key-123" not in str(config)
